#!/usr/bin/env python3
"""Fresh-process host profiler for streaming Zipformers on a ~30.8 s 16 kHz mono clip.

Runs one model per isolated subprocess so VmRSS / ru_maxrss reflects each model's isolated
memory footprint (cold load, idle RSS post-load, peak RSS, and 1-thread streaming RTF).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from candidates import (
    ALL_MODELS,
    BASELINE_ZIPFORMER_EN_LIVE,
    CANDIDATES,
    CandidateSpec,
    disk_bytes_for_candidate,
    download_candidate,
)

RATE = 16000
ONLINE_FEED_MS = 100
ONLINE_TAIL_PADDING_MS = 800
TARGET_CLIP_SECONDS = 30.8


def _proc_status_mb(field: str) -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith(field):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        return None
    return None


def current_rss_mb() -> float:
    return _proc_status_mb("VmRSS:") or 0.0


def peak_rss_mb() -> float:
    hwm = _proc_status_mb("VmHWM:")
    if hwm is not None:
        return hwm
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def ensure_profile_wav(wav_path: Path, cache_dir: Path) -> Path:
    """Create a deterministic ~30.8 s 16 kHz mono WAV from FLEURS en_us test clips if absent."""
    if wav_path.exists():
        return wav_path
    # Import pyarrow lazily so parent and --single processes stay lean (~40 MB RSS before load).
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        "google/fleurs",
        "en_us/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=cache_dir / "hf",
    )
    table_rows = pq.read_table(parquet_path, columns=["audio"]).to_pylist()
    chunks: list[np.ndarray] = []
    total_samples = 0
    target_samples = int(TARGET_CLIP_SECONDS * RATE)
    for row in table_rows:
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert sr == RATE
        mx = max(float(np.abs(audio).max()), 1e-6)
        audio = (audio * (0.5 / mx)).astype(np.float32)
        chunks.append(audio)
        total_samples += len(audio)
        if total_samples >= target_samples:
            break
    combined = np.concatenate(chunks)[:target_samples]
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), combined, RATE)
    return wav_path


def profile_single(
    spec: CandidateSpec, model_dir: Path, wav_path: Path, threads: int, repeats: int
) -> dict[str, object]:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == RATE, f"Expected {RATE} Hz, got {sr}"
    audio = (audio * (0.5 / max(float(np.abs(audio).max()), 1e-6))).astype(np.float32)
    clip_s = len(audio) / RATE

    rss_before = current_rss_mb()
    t0 = time.perf_counter()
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
    load_s = time.perf_counter() - t0
    rss_after_load = current_rss_mb()

    decode_times = []
    text = ""
    step = RATE * ONLINE_FEED_MS // 1000
    tail = np.zeros(RATE * ONLINE_TAIL_PADDING_MS // 1000, dtype=np.float32)
    for _ in range(repeats):
        ts = time.perf_counter()
        stream = rec.create_stream()
        for i in range(0, len(audio), step):
            stream.accept_waveform(RATE, audio[i : i + step])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        stream.accept_waveform(RATE, tail)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        text = rec.get_result(stream).strip()
        decode_times.append(time.perf_counter() - ts)

    median_decode_s = float(np.median(decode_times))
    disk_bytes = disk_bytes_for_candidate(spec, model_dir)
    return {
        "model": spec.id,
        "role": spec.role,
        "repo": spec.repo,
        "revision": spec.revision,
        "mode": "streaming",
        "threads": threads,
        "sherpaOnnx": sherpa_onnx.__version__,
        "diskBytes": disk_bytes,
        "diskMb": round(disk_bytes / (1024 * 1024), 1),
        "clipSeconds": round(clip_s, 2),
        "loadSeconds": round(load_s, 3),
        "rssBeforeLoadMb": rss_before,
        "rssAfterLoadMb": rss_after_load,
        "peakRssMb": peak_rss_mb(),
        "medianDecodeSeconds": round(median_decode_s, 3),
        "rtf": round(median_decode_s / clip_s, 4),
        "rtfx": round(clip_s / median_decode_s, 2),
        "sampleTranscriptPreview": text[:120],
    }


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
    ensure_profile_wav(wav_path, args.cache_dir)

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
        out = subprocess.check_output(cmd, text=True).strip()
        row = json.loads(out)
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
