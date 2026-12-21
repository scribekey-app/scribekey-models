#!/usr/bin/env python3
"""FLEURS streaming accuracy & quiet-audio harness for Apache-2.0 Zipformers (sherpa-onnx 2.0.2).

Matches bench/asr/fleurs/measure.py and bench/asr/multilingual-4gb/bench_fleurs.py:
- google/fleurs test split (parquet conversion), `transcription` reference
- 100 evenly strided clips per language (set --max-clips 0 for full test split)
- 100 ms chunks + 800 ms tail silence, no endpointing, greedy decoding, 1 CPU thread, 80-dim features
- Three gain levels: raw (unnormalized), peak 0.5, peak 0.9
- Whisper EnglishTextNormalizer for `en`, BasicTextNormalizer otherwise
- CER for zh, ko; WER for en, fr
- Records error %, empty-clip count/rate, punctuated-clip rate, punctuation/100 chars, RTF/RTFx
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import sherpa_onnx
import soundfile as sf
from candidates import ALL_MODELS, CandidateSpec, download_candidate
from huggingface_hub import hf_hub_download
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

RATE = 16000
ONLINE_FEED_MS = 100
ONLINE_TAIL_PADDING_MS = 800

FLEURS_CONFIGS = {
    "en": "en_us",
    "fr": "fr_fr",
    "ko": "ko_kr",
    "zh": "cmn_hans_cn",
}
CER_LANGS = {"zh", "yue", "ja", "ko", "th", "km", "lo", "my"}
PUNCT_RE = re.compile(r"[.,!?;:，。！？；：、¿¡]")


def scale_audio(audio: np.ndarray, peak: str) -> np.ndarray:
    if peak == "raw":
        return audio
    target = float(peak)
    mx = max(float(np.abs(audio).max()), 1e-6)
    return (audio * (target / mx)).astype(np.float32)


def load_fleurs_test(
    language: str, cache_dir: Path, max_clips: int = 100
) -> list[tuple[str, np.ndarray, str]]:
    config = FLEURS_CONFIGS[language]
    parquet_path = hf_hub_download(
        "google/fleurs",
        f"{config}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=cache_dir / "hf",
    )
    table_rows = pq.read_table(parquet_path, columns=["path", "audio", "transcription"]).to_pylist()
    if max_clips > 0 and max_clips < len(table_rows):
        idx = np.linspace(0, len(table_rows) - 1, max_clips, dtype=int)
        table_rows = [table_rows[i] for i in idx]

    rows: list[tuple[str, np.ndarray, str]] = []
    for row in table_rows:
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != RATE:
            raise SystemExit(f"{language}: unexpected sample rate {sr}")
        clip_id = Path(row["path"] or row["audio"]["path"]).stem
        rows.append((clip_id, audio, row["transcription"]))
    return rows


def build_online_recognizer(
    spec: CandidateSpec, model_dir: Path, num_threads: int
) -> sherpa_onnx.OnlineRecognizer:
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(model_dir / spec.encoder),
        decoder=str(model_dir / spec.decoder),
        joiner=str(model_dir / spec.joiner),
        tokens=str(model_dir / spec.tokens),
        num_threads=num_threads,
        sample_rate=RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        enable_endpoint_detection=False,
        provider="cpu",
    )


def decode_streaming(rec: sherpa_onnx.OnlineRecognizer, audio: np.ndarray) -> str:
    stream = rec.create_stream()
    step = RATE * ONLINE_FEED_MS // 1000
    for i in range(0, len(audio), step):
        stream.accept_waveform(RATE, audio[i : i + step])
        while rec.is_ready(stream):
            rec.decode_stream(stream)
    stream.accept_waveform(RATE, np.zeros(RATE * ONLINE_TAIL_PADDING_MS // 1000, dtype=np.float32))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    return rec.get_result(stream).strip()


def score_language(language: str, refs: list[str], hyps: list[str]) -> dict[str, object]:
    norm = EnglishTextNormalizer() if language == "en" else BasicTextNormalizer()
    pairs = [(norm(r), norm(h)) for r, h in zip(refs, hyps)]
    if language in CER_LANGS:
        pairs = [("".join(r.split()), "".join(h.split())) for r, h in pairs]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    r_list, h_list = zip(*pairs)
    metric = "cer" if language in CER_LANGS else "wer"
    err = (
        jiwer.cer(list(r_list), list(h_list))
        if metric == "cer"
        else jiwer.wer(list(r_list), list(h_list))
    )

    empty_clips = sum(1 for h in hyps if not h.strip())
    punct_clips = sum(1 for h in hyps if PUNCT_RE.search(h))
    total_chars = sum(len(h) for h in hyps)
    total_punct = sum(len(PUNCT_RE.findall(h)) for h in hyps)
    ref_punct_clips = sum(1 for r in refs if PUNCT_RE.search(r))
    sample_hyps = [h for h in hyps if h.strip()][:3]

    return {
        "metric": metric,
        "errorPercent": round(err * 100, 2),
        "scoredClips": len(pairs),
        "emptyClips": empty_clips,
        "emptyClipRate": round(empty_clips / max(len(hyps), 1) * 100, 2),
        "punctuationClipRate": round(punct_clips / max(len(hyps), 1) * 100, 2),
        "refPunctuationClipRate": round(ref_punct_clips / max(len(refs), 1) * 100, 2),
        "punctuationPer100Chars": round(total_punct / max(total_chars, 1) * 100, 2),
        "sampleTranscripts": sample_hyps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(ALL_MODELS.keys()))
    parser.add_argument("--languages", nargs="+", help="Override candidate default languages")
    parser.add_argument("--peaks", nargs="+", default=["raw", "0.5", "0.9"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-clips", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("BENCH_CACHE", "/tmp/bench-cache")),
    )
    args = parser.parse_args()

    spec = ALL_MODELS[args.model]
    languages = args.languages or list(spec.languages)
    model_dir = download_candidate(spec, args.cache_dir)

    t_load0 = time.perf_counter()
    rec = build_online_recognizer(spec, model_dir, args.threads)
    load_s = round(time.perf_counter() - t_load0, 3)

    if args.out.exists():
        payload = json.loads(args.out.read_text())
    else:
        payload = {
            "model": spec.id,
            "repo": spec.repo,
            "revision": spec.revision,
            "license": spec.license_id,
            "mode": "streaming",
            "threads": args.threads,
            "sherpaOnnx": sherpa_onnx.__version__,
            "provider": "cpu",
            "decodingMethod": "greedy_search",
            "chunkMs": ONLINE_FEED_MS,
            "tailSilenceMs": ONLINE_TAIL_PADDING_MS,
            "enableEndpointDetection": False,
            "dataset": "google/fleurs test",
            "maxClips": args.max_clips,
            "loadSeconds": load_s,
            "measuredOn": datetime.now(UTC).date().isoformat(),
            "results": {},
        }

    for lang in languages:
        rows = load_fleurs_test(lang, args.cache_dir, max_clips=args.max_clips)
        refs = [r[2] for r in rows]
        for peak in args.peaks:
            key = f"{lang}@{peak}"
            hyps = []
            audio_s = 0.0
            t0 = time.perf_counter()
            for _, raw_audio, _ in rows:
                x = scale_audio(raw_audio, peak)
                audio_s += len(x) / RATE
                hyps.append(decode_streaming(rec, x))
            decode_s = time.perf_counter() - t0
            metrics = score_language(lang, refs, hyps)
            metrics.update(
                {
                    "language": lang,
                    "peak": peak,
                    "clips": len(rows),
                    "audioSeconds": round(audio_s, 1),
                    "decodeSeconds": round(decode_s, 2),
                    "rtf": round(decode_s / max(audio_s, 1e-6), 4),
                    "rtfx": round(audio_s / max(decode_s, 1e-6), 2),
                }
            )
            payload["results"][key] = metrics
            print(
                f"{spec.id} {key}: {metrics['metric'].upper()}={metrics['errorPercent']}% "
                f"(clips={len(rows)}, rtf={metrics['rtf']}, rtfx={metrics['rtfx']}x, "
                f"empty={metrics['emptyClips']}/{len(rows)}, "
                f"punctClips={metrics['punctuationClipRate']}%)",
                flush=True,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
