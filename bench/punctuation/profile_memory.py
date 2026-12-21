"""Measure isolated host RSS/PSS memory delta and 30 s latency beside omnilingual-asr-300m.

Spawns one fresh Python process per configuration on 2 CPU threads so allocator arenas and
shared libraries (notably standalone ``libonnxruntime.so`` + ``tokenizers`` vs ``sherpa-onnx``'s
bundled ONNX Runtime) are measured cleanly without cross-run contamination.

Writes the ``memoryProfile`` block into ``bench/punctuation/results/summary.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results" / "summary.json"
CACHE = Path(os.environ.get("BENCH_CACHE", "/tmp/scribekey-punct-bench"))
THREADS = 2

CONFIGS = (
    "baseline-asr-only",
    "asr-plus-ort-runtime-only",
    "asr-plus-horizon-mmbert-small-int8",
    "asr-plus-sherpa-ct-transformer-zh-en-int8",
    "asr-plus-sherpa-online-punct-en-int8",
)


def _proc_mem_mb() -> dict[str, float]:
    """Read Linux RSS, peak RSS (VmHWM), and PSS (/proc/self/smaps_rollup) in MiB."""
    out: dict[str, float] = {}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                out["rssMb"] = round(int(line.split()[1]) / 1024, 1)
            elif line.startswith("VmHWM:"):
                out["peakRssMb"] = round(int(line.split()[1]) / 1024, 1)
    smaps = Path("/proc/self/smaps_rollup")
    if smaps.exists():
        for line in smaps.read_text(encoding="utf-8").splitlines():
            if line.startswith("Pss:"):
                out["pssMb"] = round(int(line.split()[1]) / 1024, 1)
            elif line.startswith("Private_Dirty:"):
                out["privateDirtyMb"] = round(int(line.split()[1]) / 1024, 1)
    return out


def _load_30s_audio_and_text() -> tuple[np.ndarray, str]:
    wav_path = CACHE / "longest_en_clip.wav"
    if wav_path.exists():
        audio, rate = sf.read(wav_path, dtype="float32")
    else:
        rate = 16000
        audio = np.zeros(rate * 30, dtype=np.float32)
    target_len = rate * 30
    if len(audio) < target_len:
        reps = (target_len // max(len(audio), 1)) + 1
        audio = np.tile(audio, reps)[:target_len]
    else:
        audio = audio[:target_len]

    # Build a realistic ~30 s English raw CTC hypothesis from the generated slice.
    en_slice = CACHE / "slices" / "en.jsonl"
    if en_slice.exists():
        rows = [
            json.loads(line) for line in en_slice.read_text(encoding="utf-8").splitlines() if line
        ]
        buf: list[str] = []
        dur = 0.0
        for r in rows:
            buf.append(r["rawHyp"].strip())
            dur += float(r["durationSec"])
            if dur >= 30.0:
                break
        text_30s = " ".join(buf)
    else:
        text_30s = (
            "however due to the slow communication channels styles in the west could lag behind "
            "by twenty five to thirty years all nouns alongside the word sie for you always begin "
            "with a capital letter even in the middle of a sentence "
        ) * 3
    return audio.astype(np.float32), text_30s.strip()


def _run_worker(config: str, threads: int) -> dict[str, Any]:
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(
        "fleurs_measure", ROOT / "bench/asr/fleurs/measure.py"
    )
    assert spec and spec.loader
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)

    from models import load_candidate

    audio_30s, text_30s = _load_30s_audio_and_text()
    mem_start = _proc_mem_mb()

    # Load omnilingual-asr-300m on 2 threads and decode a 30 s audio clip.
    model = measure.entry("omnilingual-asr-300m")
    model_dir = measure.fetch_model(model)
    t0 = time.perf_counter()
    rec = measure.offline(model, model_dir, "en")
    asr_load_ms = round((time.perf_counter() - t0) * 1000, 1)
    t1 = time.perf_counter()
    _ = measure.transcribe_offline(rec, model, audio_30s)
    asr_decode_30s_ms = round((time.perf_counter() - t1) * 1000, 1)
    mem_after_asr = _proc_mem_mb()

    punct_load_ms = 0.0
    punct_30s_ms = 0.0
    if config == "baseline-asr-only":
        pass
    elif config == "asr-plus-ort-runtime-only":
        # Measure the baseline overhead of importing standalone onnxruntime + tokenizers
        # alongside sherpa-onnx (which ships its own bundled libonnxruntime).
        t2 = time.perf_counter()
        import onnxruntime as _ort  # noqa: F401
        import tokenizers as _tok  # noqa: F401

        punct_load_ms = round((time.perf_counter() - t2) * 1000, 1)
    else:
        punct_id = config.removeprefix("asr-plus-")
        t2 = time.perf_counter()
        runner = load_candidate(punct_id, num_threads=threads)
        punct_load_ms = round((time.perf_counter() - t2) * 1000, 1)
        # Warmup + timed 30 s utterance.
        _ = runner(text_30s)
        t3 = time.perf_counter()
        _ = runner(text_30s)
        punct_30s_ms = round((time.perf_counter() - t3) * 1000, 1)

    mem_final = _proc_mem_mb()
    return {
        "config": config,
        "threads": threads,
        "text30sWords": len(text_30s.split()),
        "asrLoadMs": asr_load_ms,
        "asrDecode30sMs": asr_decode_30s_ms,
        "punctLoadMs": punct_load_ms,
        "punct30sMs": punct_30s_ms,
        "memStart": mem_start,
        "memAfterAsr": mem_after_asr,
        "memFinal": mem_final,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default="", help="Internal: run one isolated config.")
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(_run_worker(args.worker, args.threads)))
        return

    profiles: dict[str, Any] = {}
    for cfg in CONFIGS:
        out = subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                cfg,
                "--threads",
                str(args.threads),
            ],
            text=True,
        )
        # Take the last JSON line in case sherpa-onnx prints log lines before it.
        data = json.loads([line for line in out.splitlines() if line.strip().startswith("{")][-1])
        profiles[cfg] = data
        print(
            f"{cfg:42s} PSS={data['memFinal'].get('pssMb')}MB "
            f"PeakRSS={data['memFinal'].get('peakRssMb')}MB "
            f"punctLoad={data['punctLoadMs']}ms punct30s={data['punct30sMs']}ms",
            flush=True,
        )

    base_pss = profiles["baseline-asr-only"]["memFinal"].get("pssMb", 0.0)
    base_rss = profiles["baseline-asr-only"]["memFinal"].get("peakRssMb", 0.0)
    for cfg, data in profiles.items():
        data["pssDeltaVsBaselineMb"] = round(data["memFinal"].get("pssMb", 0.0) - base_pss, 1)
        data["peakRssDeltaVsBaselineMb"] = round(
            data["memFinal"].get("peakRssMb", 0.0) - base_rss, 1
        )

    if RESULTS_PATH.exists():
        summary = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        summary = {}
    summary["memoryProfile"] = {
        "note": (
            "Measured in isolated Linux x86_64 host processes (2 CPU threads) beside "
            "omnilingual-asr-300m decoding a 30 s clip. Physical 4 GB and 6 GB Android device "
            "PSS/latency profiling is run separately via bench/punctuation/profile_android.sh."
        ),
        "configs": profiles,
    }
    RESULTS_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Updated {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
