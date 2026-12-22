"""Measure clean-host CPU decode speed at 2 and 4 threads on sherpa-onnx 2.0.2.

Verifies host 1-minute load average stays strictly below `--max-load` (default 2.0)
before and after each thread pass, and runs each thread count in a fresh subprocess
so peak RSS and timings are isolated.

    python bench_host_speed.py <package_dir> <data_dir> <clip_set> <out_json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import sherpa_onnx
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fleurs"))
import measure

RATE = 16000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wait_for_quiet_host(max_load: float, max_wait_seconds: int) -> float:
    deadline = time.time() + max_wait_seconds
    while True:
        load_1m = os.getloadavg()[0]
        if load_1m < max_load:
            return round(load_1m, 3)
        if time.time() >= deadline:
            raise RuntimeError(
                f"Host 1m load average {load_1m:.2f} did not drop below {max_load:.2f} "
                f"within {max_wait_seconds}s"
            )
        time.sleep(5)


def run_worker(
    package_dir: Path,
    data_dir: Path,
    clip_set: str,
    threads: int,
    limit: int | None,
    max_load: float,
    start_load: float,
    max_wait_seconds: int,
) -> dict:
    load_before = wait_for_quiet_host(min(max_load, start_load), max_wait_seconds)

    rows = [json.loads(line) for line in (data_dir / f"{clip_set}.jsonl").open(encoding="utf-8")]
    if limit is not None:
        rows = rows[:limit]

    load_started = time.perf_counter()
    rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(package_dir / "model.int8.onnx"),
        tokens=str(package_dir / "tokens.txt"),
        num_threads=threads,
    )
    model_load_seconds = time.perf_counter() - load_started

    # Warm-up pass on the last clip (not timed)
    warm_audio = sf.read(rows[-1]["wav"], dtype="float32")[0]
    for part in measure.segments(warm_audio, measure.MAX_SEGMENT_SECONDS):
        stream = rec.create_stream()
        stream.accept_waveform(RATE, part)
        rec.decode_stream(stream)

    total_audio_seconds = 0.0
    total_decode_seconds = 0.0
    clip_rtfs: list[float] = []
    for row in rows:
        audio = sf.read(row["wav"], dtype="float32")[0]
        audio_sec = len(audio) / RATE
        t0 = time.perf_counter()
        for part in measure.segments(audio, measure.MAX_SEGMENT_SECONDS):
            stream = rec.create_stream()
            stream.accept_waveform(RATE, part)
            rec.decode_stream(stream)
            _ = stream.result.text
        dt = time.perf_counter() - t0
        total_audio_seconds += audio_sec
        total_decode_seconds += dt
        clip_rtfs.append(dt / max(audio_sec, 1e-6))

    load_after = round(os.getloadavg()[0], 3)
    # ru_maxrss is KiB on Linux, bytes on macOS
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(raw_rss / (1024 * 1024) if sys.platform == "darwin" else raw_rss / 1024, 1)

    sorted_rtfs = sorted(clip_rtfs)
    p90_idx = min(len(sorted_rtfs) - 1, int(0.9 * len(sorted_rtfs)))
    rtf = total_decode_seconds / max(total_audio_seconds, 1e-6)
    rtfx = total_audio_seconds / max(total_decode_seconds, 1e-6)
    load_valid = load_before < max_load and load_after < max_load

    return {
        "threads": threads,
        "clips": len(rows),
        "audioSeconds": round(total_audio_seconds, 2),
        "decodeSeconds": round(total_decode_seconds, 2),
        "modelLoadSeconds": round(model_load_seconds, 3),
        "realTimeFactor": round(rtf, 4),
        "rtfx": round(rtfx, 2),
        "clipRtfMedian": round(statistics.median(clip_rtfs), 4),
        "clipRtfP90": round(sorted_rtfs[p90_idx], 4),
        "peakRssMb": peak_rss_mb,
        "loadAvg1mBefore": load_before,
        "loadAvg1mAfter": load_after,
        "loadValid": load_valid,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("clip_set", type=str)
    parser.add_argument("out_json", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-load", type=float, default=2.0)
    parser.add_argument("--start-load", type=float, default=0.8)
    parser.add_argument("--max-wait-seconds", type=int, default=240)
    parser.add_argument("--worker-threads", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_threads is not None:
        result = run_worker(
            args.package_dir,
            args.data_dir,
            args.clip_set,
            args.worker_threads,
            args.limit,
            args.max_load,
            args.start_load,
            args.max_wait_seconds,
        )
        print(json.dumps(result))
        return

    runs = []
    for t in args.threads:
        # Wait for quiet host before spawning each isolated worker process
        wait_for_quiet_host(min(args.max_load, args.start_load), args.max_wait_seconds)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            str(args.package_dir),
            str(args.data_dir),
            args.clip_set,
            str(args.out_json),
            "--worker-threads",
            str(t),
            "--max-load",
            str(args.max_load),
            "--start-load",
            str(args.start_load),
            "--max-wait-seconds",
            str(args.max_wait_seconds),
        ]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        run_data = json.loads(proc.stdout.strip().splitlines()[-1])
        print(
            f"threads={t} rtf={run_data['realTimeFactor']} (rtfx={run_data['rtfx']}x) "
            f"load={run_data['loadAvg1mBefore']}->{run_data['loadAvg1mAfter']} "
            f"rss={run_data['peakRssMb']}MB",
            flush=True,
        )
        runs.append(run_data)

    payload = {
        "measuredOn": time.strftime("%Y-%m-%d"),
        "clipSet": args.clip_set,
        "sherpaOnnx": sherpa_onnx.__version__,
        "sherpaConfigType": "omnilingual_ctc",
        "modelSha256": sha256_file(args.package_dir / "model.int8.onnx"),
        "maxLoadThreshold": args.max_load,
        "rtfDefinition": "decodeSeconds / audioSeconds (lower is faster; rtfx = audioSeconds / decodeSeconds)",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpuCount": os.cpu_count(),
        },
        "runs": runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
