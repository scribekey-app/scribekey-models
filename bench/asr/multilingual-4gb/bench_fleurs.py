#!/usr/bin/env python3
"""Unified FLEURS benchmark harness for the 4 GB Android multilingual suite (sherpa-onnx 2.0.2).

Matches bench/asr/fleurs/measure.py scoring and decoding conventions:
- google/fleurs test split (parquet conversion), `transcription` reference
- Whisper EnglishTextNormalizer for `en`, BasicTextNormalizer otherwise
- CER for zh, yue, ja, ko, th; WER for all other languages
- Offline: 30 s max segment split at quietest 50 ms window
- Streaming: 100 ms chunks + 800 ms tail silence, no endpointing
- Supports raw (unnormalized), 0.5 peak, and 0.9 peak scaling for quiet-audio stability checks
- Measures punctuation density and empty-transcript drop-out rate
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
from huggingface_hub import hf_hub_download
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

RATE = 16000
MAX_SEGMENT_SECONDS = 30
QUIET_SEARCH_SECONDS = 3
QUIET_FRAMES_PER_SECOND = 20
ONLINE_TAIL_PADDING_MS = 800
ONLINE_FEED_MS = 100

FLEURS_CONFIGS = {
    "ar": "ar_eg",
    "de": "de_de",
    "en": "en_us",
    "es": "es_419",
    "fr": "fr_fr",
    "hi": "hi_in",
    "id": "id_id",
    "it": "it_it",
    "ja": "ja_jp",
    "ko": "ko_kr",
    "nl": "nl_nl",
    "pl": "pl_pl",
    "pt": "pt_br",
    "th": "th_th",
    "vi": "vi_vn",
    "yue": "yue_hant_hk",
    "zh": "cmn_hans_cn",
}
CER_LANGS = {"zh", "yue", "ja", "ko", "th", "km", "lo", "my"}
PUNCT_RE = re.compile(r"[.,!?;:，。！？；：、¿¡]")


def quietest_cut(audio: np.ndarray) -> int:
    frame = RATE // QUIET_FRAMES_PER_SECOND
    frames = min(RATE * QUIET_SEARCH_SECONDS, len(audio) // 2) // frame
    if frames == 0:
        return len(audio)
    start = len(audio) - frames * frame
    energy = [
        float(np.sum(audio[start + i * frame : start + (i + 1) * frame] ** 2))
        for i in range(frames)
    ]
    return start + int(np.argmin(energy)) * frame + frame // 2


def segments(audio: np.ndarray, ceiling_seconds: int = MAX_SEGMENT_SECONDS) -> list[np.ndarray]:
    ceiling, out = RATE * ceiling_seconds, []
    while len(audio) > ceiling:
        cut = quietest_cut(audio[:ceiling])
        out.append(audio[:cut])
        audio = audio[cut:]
    return out + [audio]


def scale_audio(audio: np.ndarray, peak: str) -> np.ndarray:
    if peak == "raw":
        return audio
    target = float(peak)
    mx = max(float(np.abs(audio).max()), 1e-6)
    return (audio * (target / mx)).astype(np.float32)


def load_fleurs_test(
    language: str, cache_dir: Path, max_clips: int = 0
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


def build_recognizer(model_kind: str, model_dir: Path, num_threads: int) -> tuple[object, str]:
    if model_kind == "transcribepsy2":
        joiner = model_dir / "joiner.onnx"
        if not joiner.exists():
            joiner = model_dir / "joiner.int8.onnx"
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.int8.onnx"),
            decoder=str(model_dir / "decoder.int8.onnx"),
            joiner=str(joiner),
            tokens=str(model_dir / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=num_threads,
            provider="cpu",
        )
        return rec, "offline"

    if model_kind == "x-asr-zh-en":
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder-epoch-99-avg-1.int8.onnx"),
            decoder=str(model_dir / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(model_dir / "joiner-epoch-99-avg-1.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=num_threads,
            sample_rate=RATE,
            feature_dim=80,
            provider="cpu",
        )
        return rec, "offline"

    if model_kind == "dolphin-small":
        rec = sherpa_onnx.OfflineRecognizer.from_dolphin_ctc(
            model=str(model_dir / "model.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=num_threads,
            provider="cpu",
        )
        return rec, "offline"

    if model_kind == "zipformer-en-live":
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.int8.onnx"),
            decoder=str(model_dir / "decoder.int8.onnx"),
            joiner=str(model_dir / "joiner.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=num_threads,
            sample_rate=RATE,
            feature_dim=80,
            enable_endpoint_detection=False,
            provider="cpu",
        )
        return rec, "streaming"

    if model_kind == "sensevoice-small":
        rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_dir / "model.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            language="",
            use_itn=True,
            num_threads=num_threads,
            provider="cpu",
        )
        return rec, "offline"

    raise SystemExit(f"Unsupported model kind: {model_kind}")


def decode_offline(rec: sherpa_onnx.OfflineRecognizer, audio: np.ndarray) -> str:
    texts = []
    for part in segments(audio):
        stream = rec.create_stream()
        stream.accept_waveform(RATE, part)
        rec.decode_stream(stream)
        texts.append(stream.result.text.strip())
    return " ".join(t for t in texts if t)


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

    return {
        "metric": metric,
        "errorPercent": round(err * 100, 2),
        "scoredClips": len(pairs),
        "emptyClips": empty_clips,
        "emptyClipRate": round(empty_clips / max(len(hyps), 1) * 100, 2),
        "punctuationClipRate": round(punct_clips / max(len(hyps), 1) * 100, 2),
        "refPunctuationClipRate": round(ref_punct_clips / max(len(refs), 1) * 100, 2),
        "punctuationPer100Chars": round(total_punct / max(total_chars, 1) * 100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model kind key")
    parser.add_argument("--model-dir", type=Path, required=True, help="Local model directory")
    parser.add_argument("--languages", nargs="+", required=True, help="FLEURS language codes")
    parser.add_argument("--peaks", nargs="+", default=["0.5"], help="Peak levels: raw, 0.5, 0.9")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads")
    parser.add_argument("--max-clips", type=int, default=0, help="0 = full FLEURS test split")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("BENCH_CACHE", "/tmp/bench-cache")),
    )
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    rec, mode = build_recognizer(args.model, args.model_dir, args.threads)
    load_s = round(time.perf_counter() - t_load0, 3)

    if args.out.exists():
        payload = json.loads(args.out.read_text())
    else:
        payload = {
            "model": args.model,
            "mode": mode,
            "threads": args.threads,
            "sherpaOnnx": sherpa_onnx.__version__,
            "provider": "cpu",
            "dataset": "google/fleurs test",
            "maxClips": args.max_clips,
            "loadSeconds": load_s,
            "measuredOn": datetime.now(UTC).date().isoformat(),
            "results": {},
        }

    for lang in args.languages:
        rows = load_fleurs_test(lang, args.cache_dir, max_clips=args.max_clips)
        refs = [r[2] for r in rows]
        for peak in args.peaks:
            key = f"{lang}" if peak == "0.5" and args.peaks == ["0.5"] else f"{lang}@{peak}"
            hyps = []
            audio_s = 0.0
            t0 = time.perf_counter()
            for _, raw_audio, _ in rows:
                x = scale_audio(raw_audio, peak)
                audio_s += len(x) / RATE
                hyp = decode_streaming(rec, x) if mode == "streaming" else decode_offline(rec, x)
                hyps.append(hyp)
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
                f"{args.model} {key}: {metrics['metric'].upper()}={metrics['errorPercent']}% "
                f"(clips={len(rows)}, rtf={metrics['rtf']}, rtfx={metrics['rtfx']}x, "
                f"empty={metrics['emptyClips']}, punctClips={metrics['punctuationClipRate']}%)",
                flush=True,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
