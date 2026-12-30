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
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import sherpa_onnx
from candidates import ALL_MODELS, CandidateSpec, download_candidate

ASR_ROOT = Path(__file__).resolve().parents[1]
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common.audio import (
    ONLINE_FEED_MS,
    ONLINE_TAIL_PADDING_MS,
    RATE,
    decode_streaming,
    scale_audio,
)
from _common.fleurs import load_fleurs_test
from _common.scoring import score_language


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
            metrics = score_language(lang, refs, hyps, include_samples=True)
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
