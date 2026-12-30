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
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import sherpa_onnx

ASR_ROOT = Path(__file__).resolve().parents[1]
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common.audio import RATE, decode_offline, decode_streaming, scale_audio
from _common.fleurs import load_fleurs_test
from _common.scoring import score_language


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
