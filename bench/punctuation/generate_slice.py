"""Generate a noisy FLEURS CTC transcript slice from omnilingual-asr-300m across 9 scripts.

Reuses ``bench/asr/fleurs/measure.py`` for model download, SHA-256 verification, 0.5 peak audio
normalisation, and 30 s offline segmenting (``sherpa-onnx==2.0.2``, 2 CPU threads). Pairs each raw
CTC hypothesis with both FLEURS ``raw_transcription`` (punctuated and cased reference) and
``transcription`` (normalised reference used for WER/CER).

Usage:
    /tmp/punct-venv/bin/python bench/punctuation/generate_slice.py --clips-per-lang 50
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import time
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("BENCH_CACHE", "/tmp/scribekey-punct-bench"))
DEFAULT_LANGS = ("en", "es", "de", "zh", "ja", "hi", "ar", "el", "ru")


def _load_fleurs_measure():
    spec = importlib.util.spec_from_file_location(
        "fleurs_measure", ROOT / "bench/asr/fleurs/measure.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clip_error(lang: str, ref: str, hyp: str, cer_langs: set[str]) -> float:
    norm = EnglishTextNormalizer() if lang == "en" else BasicTextNormalizer()
    r, h = norm(ref), norm(hyp)
    if lang in cer_langs:
        r, h = "".join(r.split()), "".join(h.split())
    if not r.strip():
        return 0.0
    rate = jiwer.cer([r], [h]) if lang in cer_langs else jiwer.wer([r], [h])
    return round(rate * 100, 2)


def _select_indices(total: int, limit: int) -> list[int]:
    if limit <= 0 or limit >= total:
        return list(range(total))
    # Deterministic even stride across the test split to preserve length and topic diversity.
    return sorted({int(i * total / limit) for i in range(limit)})


def load_fleurs_slice(measure, lang: str, clips_per_lang: int) -> list[dict]:
    config = measure.FLEURS[lang]
    path = hf_hub_download(
        "google/fleurs",
        f"{config}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=CACHE / "hf",
    )
    table = pq.read_table(path, columns=["path", "audio", "transcription", "raw_transcription"])
    rows = table.to_pylist()
    indices = _select_indices(len(rows), clips_per_lang)
    selected = []
    for idx in indices:
        row = rows[idx]
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != measure.RATE:
            raise SystemExit(f"{lang}: FLEURS clip at {rate} Hz")
        audio = audio * (measure.PEAK_LEVEL / max(float(np.abs(audio).max()), 1e-6))
        clip_id = Path(row["path"] or row["audio"]["path"]).stem
        selected.append(
            {
                "id": clip_id,
                "index": idx,
                "lang": lang,
                "audio": audio,
                "durationSec": round(len(audio) / measure.RATE, 2),
                "transcription": row["transcription"],
                "rawTranscription": row["raw_transcription"],
            }
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=list(DEFAULT_LANGS))
    parser.add_argument(
        "--clips-per-lang",
        type=int,
        default=50,
        help="Deterministic even-stride clips per language (0 = full FLEURS test split).",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate existing slices.")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for ASR decoding.")
    args = parser.parse_args()

    measure = _load_fleurs_measure()
    measure.THREADS = args.threads
    model = measure.entry("omnilingual-asr-300m")
    model_dir = measure.fetch_model(model)
    rec = measure.offline(model, model_dir, "en")

    slice_dir = CACHE / "slices"
    slice_dir.mkdir(parents=True, exist_ok=True)
    # Also save one long (~25-30 s) English WAV for co-resident 30 s latency/memory profiling.
    longest_en_wav = CACHE / "longest_en_clip.wav"

    for lang in args.langs:
        out_path = slice_dir / f"{lang}.jsonl"
        if out_path.exists() and not args.force:
            print(f"[skip] {lang}: {out_path} already exists", flush=True)
            continue
        rows = load_fleurs_slice(measure, lang, args.clips_per_lang)
        started = time.perf_counter()
        audio_sec = 0.0
        records = []
        longest_audio = None
        for item in rows:
            audio = item["audio"]
            audio_sec += len(audio) / measure.RATE
            if lang == "en" and (longest_audio is None or len(audio) > len(longest_audio)):
                longest_audio = audio
            t0 = time.perf_counter()
            hyp = measure.transcribe_offline(rec, model, audio)
            asr_ms = round((time.perf_counter() - t0) * 1000, 1)
            err = _clip_error(lang, item["transcription"], hyp, measure.CER)
            records.append(
                {
                    "id": item["id"],
                    "index": item["index"],
                    "lang": lang,
                    "durationSec": item["durationSec"],
                    "asrLatencyMs": asr_ms,
                    "metric": "cer" if lang in measure.CER else "wer",
                    "clipErrorPercent": err,
                    "transcription": item["transcription"],
                    "rawTranscription": item["rawTranscription"],
                    "rawHyp": hyp,
                }
            )
        corpus_err, n_scored = measure.score(
            lang, [r["transcription"] for r in records], [r["rawHyp"] for r in records]
        )
        elapsed = time.perf_counter() - started
        with out_path.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        if lang == "en" and longest_audio is not None:
            # Pad or tile to a 30.0 s clip if shorter than 30 s for standardized 30 s profiling.
            sf.write(longest_en_wav, longest_audio, measure.RATE)
        print(
            f"[done] {lang}: clips={n_scored} audio={audio_sec:.0f}s "
            f"{'CER' if lang in measure.CER else 'WER'}={corpus_err:.2f}% "
            f"RTF={audio_sec / max(elapsed, 1e-6):.1f}x ({elapsed:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
