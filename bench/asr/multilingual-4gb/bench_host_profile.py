#!/usr/bin/env python3
"""Fresh-process host profiler for cold load time, RSS, and RTF on a 21-30 s clip.

Runs one model + thread count per subprocess so ru_maxrss / VmRSS accurately reflects
each model's isolated memory footprint on the host Linux CPU (provider="cpu").
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

RATE = 16000
ONLINE_FEED_MS = 100
ONLINE_TAIL_PADDING_MS = 800


def current_rss_mb() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    return 0.0


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def load_model(model_kind: str, model_dir: Path, threads: int) -> tuple[object, str]:
    if model_kind == "transcribepsy2":
        joiner = model_dir / "joiner.onnx"
        if not joiner.exists():
            joiner = model_dir / "joiner.int8.onnx"
        return (
            sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                joiner=str(joiner),
                tokens=str(model_dir / "tokens.txt"),
                model_type="nemo_transducer",
                num_threads=threads,
                provider="cpu",
            ),
            "offline",
        )
    if model_kind == "x-asr-zh-en":
        return (
            sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_dir / "encoder-epoch-99-avg-1.int8.onnx"),
                decoder=str(model_dir / "decoder-epoch-99-avg-1.onnx"),
                joiner=str(model_dir / "joiner-epoch-99-avg-1.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                num_threads=threads,
                sample_rate=RATE,
                feature_dim=80,
                provider="cpu",
            ),
            "offline",
        )
    if model_kind == "dolphin-small":
        return (
            sherpa_onnx.OfflineRecognizer.from_dolphin_ctc(
                model=str(model_dir / "model.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                num_threads=threads,
                provider="cpu",
            ),
            "offline",
        )
    if model_kind == "canary-180m":
        return (
            sherpa_onnx.OfflineRecognizer.from_nemo_canary(
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                src_lang="en",
                tgt_lang="en",
                num_threads=threads,
                provider="cpu",
            ),
            "offline",
        )
    if model_kind == "sensevoice-small":
        return (
            sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_dir / "model.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                language="",
                use_itn=True,
                num_threads=threads,
                provider="cpu",
            ),
            "offline",
        )
    if model_kind == "zipformer-en-live":
        return (
            sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                joiner=str(model_dir / "joiner.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                num_threads=threads,
                sample_rate=RATE,
                feature_dim=80,
                enable_endpoint_detection=False,
                provider="cpu",
            ),
            "streaming",
        )
    raise SystemExit(f"Unsupported model: {model_kind}")


def profile_single(
    model_kind: str, model_dir: Path, wav_path: Path, threads: int, repeats: int
) -> dict:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == RATE, f"Expected {RATE} Hz, got {sr}"
    audio = (audio * (0.5 / max(float(np.abs(audio).max()), 1e-6))).astype(np.float32)
    clip_s = len(audio) / RATE

    rss_before = current_rss_mb()
    t0 = time.perf_counter()
    rec, mode = load_model(model_kind, model_dir, threads)
    load_s = time.perf_counter() - t0
    rss_after_load = current_rss_mb()

    decode_times = []
    text = ""
    for _ in range(repeats):
        ts = time.perf_counter()
        if mode == "streaming":
            stream = rec.create_stream()
            step = RATE * ONLINE_FEED_MS // 1000
            for i in range(0, len(audio), step):
                stream.accept_waveform(RATE, audio[i : i + step])
                while rec.is_ready(stream):
                    rec.decode_stream(stream)
            stream.accept_waveform(
                RATE, np.zeros(RATE * ONLINE_TAIL_PADDING_MS // 1000, dtype=np.float32)
            )
            stream.input_finished()
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            text = rec.get_result(stream).strip()
        else:
            stream = rec.create_stream()
            stream.accept_waveform(RATE, audio)
            rec.decode_stream(stream)
            text = stream.result.text.strip()
        decode_times.append(time.perf_counter() - ts)

    median_decode_s = float(np.median(decode_times))
    disk_bytes = sum(
        p.stat().st_size
        for p in model_dir.rglob("*")
        if p.is_file() and p.suffix in (".onnx", ".txt", ".vocab", ".model")
    )
    return {
        "model": model_kind,
        "mode": mode,
        "threads": threads,
        "sherpaOnnx": sherpa_onnx.__version__,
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
    parser.add_argument("--single", action="store_true", help="Run single model in current process")
    parser.add_argument("--model", help="Model kind (with --single)")
    parser.add_argument("--model-dir", type=Path, help="Model dir (with --single)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--wav", type=Path, required=True, help="21-30 s 16 kHz mono WAV clip")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--models-root", type=Path, help="Root folder containing all model subdirs")
    parser.add_argument("--out", type=Path, help="Output JSON path (batch mode)")
    args = parser.parse_args()

    if args.single:
        res = profile_single(args.model, args.model_dir, args.wav, args.threads, args.repeats)
        print(json.dumps(res))
        return

    assert args.models_root and args.out
    plan = [
        ("canary-180m", "canary-180m", [2, 4]),
        ("sensevoice-small", "sensevoice-small", [2, 4]),
        ("zipformer-en-live", "zipformer-en-live", [1]),
        ("transcribepsy2", "transcribepsy2-250m-eu-int8", [2, 4]),
        ("x-asr-zh-en", "x-asr-zh-en", [1, 2, 4]),
        ("dolphin-small", "dolphin-small", [2, 4]),
    ]
    rows = []
    for model_kind, subdir, thread_list in plan:
        mdir = args.models_root / subdir
        if not mdir.exists():
            print(f"SKIP {model_kind}: {mdir} not found", file=sys.stderr)
            continue
        for t in thread_list:
            cmd = [
                sys.executable,
                __file__,
                "--single",
                "--model",
                model_kind,
                "--model-dir",
                str(mdir),
                "--threads",
                str(t),
                "--wav",
                str(args.wav),
                "--repeats",
                str(args.repeats),
            ]
            out = subprocess.check_output(cmd, text=True).strip()
            row = json.loads(out)
            rows.append(row)
            print(
                f"{model_kind} ({t}T): load={row['loadSeconds']}s, "
                f"rssAfterLoad={row['rssAfterLoadMb']}MB, peakRss={row['peakRssMb']}MB, "
                f"rtf={row['rtf']} ({row['rtfx']}x)",
                flush=True,
            )

    payload = {
        "host": os.uname().machine + " / " + os.uname().sysname,
        "cpuCount": os.cpu_count(),
        "sherpaOnnx": sherpa_onnx.__version__,
        "note": "Host Linux x86_64 RSS and RTF (ratios carry over; physical 4 GB Android PSS requires android_4gb_bench.sh).",
        "profiles": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
