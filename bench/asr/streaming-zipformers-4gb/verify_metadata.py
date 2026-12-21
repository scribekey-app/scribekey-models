#!/usr/bin/env python3
"""Verify online streaming ONNX metadata and OnlineRecognizer.from_transducer loading.

Runs each candidate's OnlineRecognizer instantiation in an isolated subprocess so any C++
abort() on non-streaming checkpoints (such as X-ASR-zh-en in PR #120) is captured cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import onnx
import sherpa_onnx
from candidates import (
    ALL_MODELS,
    CANDIDATES,
    CandidateSpec,
    disk_bytes_for_candidate,
    download_candidate,
)

RATE = 16000


def inspect_onnx_encoder(encoder_path: Path) -> dict[str, object]:
    model = onnx.load(str(encoder_path), load_external_data=False)
    meta = {prop.key: prop.value for prop in model.metadata_props}
    input_names = [inp.name for inp in model.graph.input]
    output_names = [out.name for out in model.graph.output]
    cache_inputs = [n for n in input_names if "cached" in n or "state" in n]
    cache_outputs = [n for n in output_names if "cached" in n or "state" in n]
    return {
        "metadata": meta,
        "hasEncoderDims": "encoder_dims" in meta,
        "inputCount": len(input_names),
        "outputCount": len(output_names),
        "cacheInputCount": len(cache_inputs),
        "cacheOutputCount": len(cache_outputs),
        "sampleCacheInputs": cache_inputs[:6],
        "hasCacheTensors": len(cache_inputs) > 0 and len(cache_outputs) > 0,
    }


def probe_online_recognizer(spec: CandidateSpec, model_dir: Path) -> dict[str, object]:
    t0 = time.perf_counter()
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(model_dir / spec.encoder),
        decoder=str(model_dir / spec.decoder),
        joiner=str(model_dir / spec.joiner),
        tokens=str(model_dir / spec.tokens),
        num_threads=1,
        sample_rate=RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        enable_endpoint_detection=False,
        provider="cpu",
    )
    load_s = round(time.perf_counter() - t0, 3)
    stream = rec.create_stream()
    stream.accept_waveform(RATE, [0.0] * (RATE // 2))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    _ = rec.get_result(stream)
    return {"ok": True, "loadSeconds": load_s}


def verify_one(spec: CandidateSpec, cache_dir: Path) -> dict[str, object]:
    model_dir = download_candidate(spec, cache_dir)
    disk_bytes = disk_bytes_for_candidate(spec, model_dir)
    onnx_info = inspect_onnx_encoder(model_dir / spec.encoder)

    cmd = [
        sys.executable,
        __file__,
        "--probe-single",
        spec.id,
        "--cache-dir",
        str(cache_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        probe_res = json.loads(proc.stdout.strip().splitlines()[-1])
        recognizer_ok = bool(probe_res.get("ok"))
        load_s = probe_res.get("loadSeconds")
        error_msg = None
    else:
        recognizer_ok = False
        load_s = None
        error_msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-600:]

    passed = bool(onnx_info["hasEncoderDims"] and onnx_info["hasCacheTensors"] and recognizer_ok)
    return {
        "id": spec.id,
        "role": spec.role,
        "repo": spec.repo,
        "revision": spec.revision,
        "license": spec.license_id,
        "languages": list(spec.languages),
        "files": {
            "encoder": spec.encoder,
            "decoder": spec.decoder,
            "joiner": spec.joiner,
            "tokens": spec.tokens,
        },
        "diskBytes": disk_bytes,
        "diskMb": round(disk_bytes / (1024 * 1024), 1),
        "onnx": onnx_info,
        "onlineRecognizerOk": recognizer_ok,
        "probeLoadSeconds": load_s,
        "probeError": error_msg,
        "streamingGate": "PASS" if passed else "FAIL",
        "notes": spec.notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-single", help="Internal: probe OnlineRecognizer for one model ID")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[c.id for c in CANDIDATES],
        help="Candidate IDs to verify",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("BENCH_CACHE", "/tmp/bench-cache")),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "results" / "metadata_check.json",
    )
    args = parser.parse_args()

    if args.probe_single:
        spec = ALL_MODELS[args.probe_single]
        model_dir = download_candidate(spec, args.cache_dir)
        print(json.dumps(probe_online_recognizer(spec, model_dir)))
        return

    results = []
    for mid in args.models:
        spec = ALL_MODELS[mid]
        print(f"Verifying {spec.id} ({spec.repo}@{spec.revision[:12]})...", flush=True)
        res = verify_one(spec, args.cache_dir)
        results.append(res)
        meta = res["onnx"]["metadata"]
        print(
            f"  -> {res['streamingGate']} | disk={res['diskMb']} MB | "
            f"encoder_dims={meta.get('encoder_dims')} | "
            f"cache_in={res['onnx']['cacheInputCount']} | "
            f"onlineRecognizerOk={res['onlineRecognizerOk']} | "
            f"model_type={meta.get('model_type')}",
            flush=True,
        )

    payload = {
        "measuredOn": datetime.now(UTC).date().isoformat(),
        "sherpaOnnx": sherpa_onnx.__version__,
        "provider": "cpu",
        "featureDim": 80,
        "sampleRate": RATE,
        "threads": 1,
        "decodingMethod": "greedy_search",
        "candidates": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
