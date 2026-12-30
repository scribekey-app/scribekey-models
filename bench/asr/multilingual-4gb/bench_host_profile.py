#!/usr/bin/env python3
"""Fresh-process host profiler for cold load time, RSS, and RTF on a 21-30 s clip.

Runs one model + thread count per subprocess so ru_maxrss / VmRSS accurately reflects
each model's isolated memory footprint on the host Linux CPU (provider="cpu").
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import sherpa_onnx

ASR_ROOT = Path(__file__).resolve().parents[1]
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common.audio import RATE
from _common.runner import profile_host_single, run_host_profile_subprocess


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
    disk_bytes = sum(
        p.stat().st_size
        for p in model_dir.rglob("*")
        if p.is_file() and p.suffix in (".onnx", ".txt", ".vocab", ".model")
    )
    mode_holder: list[str] = []

    def _load() -> tuple[object, str]:
        rec, mode = load_model(model_kind, model_dir, threads)
        mode_holder.append(mode)
        return rec, mode

    row = profile_host_single(
        _load,
        wav_path,
        repeats,
        base_fields={
            "model": model_kind,
            "mode": "",
            "threads": threads,
            "sherpaOnnx": sherpa_onnx.__version__,
        },
        disk_bytes=disk_bytes,
        include_disk_bytes=False,
        prefer_vmhwm=False,
    )
    row["mode"] = mode_holder[0]
    return row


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
            row = run_host_profile_subprocess(cmd)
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
