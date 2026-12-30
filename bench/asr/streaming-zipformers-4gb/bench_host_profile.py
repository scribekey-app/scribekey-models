#!/usr/bin/env python3
"""Fresh-process host profiler for streaming Zipformers on a ~30.8 s 16 kHz mono clip.

Runs one model per isolated subprocess so VmRSS / ru_maxrss reflects each model's isolated
memory footprint (cold load, idle RSS post-load, peak RSS, and 1-thread streaming RTF).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import sherpa_onnx
from candidates import (
    ALL_MODELS,
    BASELINE_ZIPFORMER_EN_LIVE,
    CANDIDATES,
    CandidateSpec,
    disk_bytes_for_candidate,
    download_candidate,
)

ASR_ROOT = Path(__file__).resolve().parents[1]
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common.audio import RATE
from _common.fleurs import ensure_profile_wav
from _common.runner import profile_host_single, run_host_profile_subprocess

TARGET_CLIP_SECONDS = 30.8


def profile_single(
    spec: CandidateSpec, model_dir: Path, wav_path: Path, threads: int, repeats: int
) -> dict[str, object]:
    def _load() -> tuple[object, str]:
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(model_dir / spec.encoder),
            decoder=str(model_dir / spec.decoder),
            joiner=str(model_dir / spec.joiner),
            tokens=str(model_dir / spec.tokens),
            num_threads=threads,
            sample_rate=RATE,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=False,
            provider="cpu",
        )
        return rec, "streaming"

    return profile_host_single(
        _load,
        wav_path,
        repeats,
        base_fields={
            "model": spec.id,
            "role": spec.role,
            "repo": spec.repo,
            "revision": spec.revision,
            "mode": "streaming",
            "threads": threads,
            "sherpaOnnx": sherpa_onnx.__version__,
        },
        disk_bytes=disk_bytes_for_candidate(spec, model_dir),
        include_disk_bytes=True,
        prefer_vmhwm=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", action="store_true", help="Profile a single model in-process")
    parser.add_argument("--model", choices=sorted(ALL_MODELS.keys()))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[BASELINE_ZIPFORMER_EN_LIVE.id, *[c.id for c in CANDIDATES]],
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("BENCH_CACHE", "/tmp/bench-cache")),
    )
    parser.add_argument("--wav", type=Path, help="Optional 30.8 s 16 kHz mono WAV clip")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "results" / "host_profile.json",
    )
    args = parser.parse_args()

    wav_path = args.wav or (args.cache_dir / "profile_30_8s.wav")
    ensure_profile_wav(wav_path, args.cache_dir, target_seconds=TARGET_CLIP_SECONDS)

    if args.single:
        assert args.model
        spec = ALL_MODELS[args.model]
        model_dir = download_candidate(spec, args.cache_dir)
        res = profile_single(spec, model_dir, wav_path, args.threads, args.repeats)
        print(json.dumps(res))
        return

    rows = []
    for mid in args.models:
        cmd = [
            sys.executable,
            __file__,
            "--single",
            "--model",
            mid,
            "--threads",
            str(args.threads),
            "--repeats",
            str(args.repeats),
            "--cache-dir",
            str(args.cache_dir),
            "--wav",
            str(wav_path),
        ]
        row = run_host_profile_subprocess(cmd)
        rows.append(row)
        print(
            f"{mid} ({args.threads}T): disk={row['diskMb']}MB, load={row['loadSeconds']}s, "
            f"idleRss={row['rssAfterLoadMb']}MB, peakRss={row['peakRssMb']}MB, "
            f"rtf={row['rtf']} ({row['rtfx']}x)",
            flush=True,
        )

    payload = {
        "measuredOn": datetime.now(UTC).date().isoformat(),
        "host": os.uname().machine + " / " + os.uname().sysname,
        "cpuCount": os.cpu_count(),
        "sherpaOnnx": sherpa_onnx.__version__,
        "threads": args.threads,
        "repeats": args.repeats,
        "note": (
            "Host Linux x86_64 RSS and 1-thread RTF (ratios carry over; physical 4 GB Android "
            "PSS < 500 MB, cold load <= 4.0 s, and 1T RTF < 0.70 require android_4gb_bench.sh)."
        ),
        "profiles": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
