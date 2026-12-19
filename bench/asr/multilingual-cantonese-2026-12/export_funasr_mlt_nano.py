#!/usr/bin/env python3
"""Reproduce and verify an AVX2-safe QUInt8 ONNX export of FunAudioLLM/Fun-ASR-MLT-Nano-2512.

Pins FunAudioLLM/Fun-ASR-MLT-Nano-2512@e668123854a5dd7678f1dbca905aa54ab6df475d and uses the
upstream sherpa-onnx PR #2995 export pipeline (Wasser1462/FunASR-nano-onnx) with QUInt8 (u8u8)
per-channel dynamic quantization for both encoder_adaptor and llm so the exported artifacts decode
cleanly on both AVX2-only x86_64 CPUs and ARM64 devices in stock sherpa-onnx 2.0.2.

Usage:
    python3 export_funasr_mlt_nano.py --out-dir /tmp/bench-cache/models/funasr-mlt-nano \
        --exporter-dir /tmp/FunASR-nano-onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

UPSTREAM_REPO = "FunAudioLLM/Fun-ASR-MLT-Nano-2512"
UPSTREAM_REV = "e668123854a5dd7678f1dbca905aa54ab6df475d"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def quantize_encoder_adaptor_u8u8(fp32_path: Path, out_path: Path, scripts_dir: Path) -> None:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    clean_tmp = out_path.with_suffix(".clean.onnx")
    model = onnx.load(str(fp32_path))
    del model.opset_import[:]
    op = model.opset_import.add()
    op.domain = ""
    op.version = 17
    onnx.save(model, str(clean_tmp))

    quantize_dynamic(
        model_input=str(clean_tmp),
        model_output=str(out_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
        per_channel=True,
        reduce_range=False,
    )
    quantized = onnx.load(str(out_path))
    while len(quantized.metadata_props):
        quantized.metadata_props.pop()
    for prop in model.metadata_props:
        dst = quantized.metadata_props.add()
        dst.key = prop.key
        dst.value = prop.value
    onnx.save(quantized, str(out_path))
    clean_tmp.unlink()

    run(
        [
            sys.executable,
            "fix_onnx_models.py",
            "--input",
            str(out_path),
            "--output",
            str(out_path),
        ],
        cwd=scripts_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--src-dir", type=Path, default=Path("/tmp/bench-cache/funasr-mlt-nano-src")
    )
    parser.add_argument("--exporter-dir", type=Path, default=Path("/tmp/FunASR-nano-onnx"))
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    snapshot_download(
        UPSTREAM_REPO,
        revision=UPSTREAM_REV,
        local_dir=str(args.src_dir),
        allow_patterns=["model.pt", "config.yaml", "configuration.json", "Qwen3-0.6B/*"],
    )

    scripts_dir = args.exporter_dir / "scripts"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export encoder_adaptor fp32 -> QUInt8 (u8u8)
    ea_fp32 = args.out_dir / "encoder_adaptor.fp32.onnx"
    ea_u8u8 = args.out_dir / "encoder_adaptor.u8u8.onnx"
    run(
        [
            sys.executable,
            "export_encoder_adaptor_onnx.py",
            "--model-pt",
            str(args.src_dir / "model.pt"),
            "--output-filename",
            str(ea_fp32),
            "--skip-verify-int8",
        ],
        cwd=scripts_dir,
    )
    quantize_encoder_adaptor_u8u8(ea_fp32, ea_u8u8, scripts_dir)
    ea_fp32.unlink(missing_ok=True)
    (args.out_dir / "encoder_adaptor.fp32.int8.onnx").unlink(missing_ok=True)

    # 2. Export embedding int8
    emb_fp32 = args.out_dir / "embedding.onnx"
    emb_int8 = args.out_dir / "embedding.int8.onnx"
    run(
        [
            sys.executable,
            "export_embedding_onnx.py",
            "--llm-config-path",
            str(args.src_dir / "Qwen3-0.6B"),
            "--model-pt",
            str(args.src_dir / "model.pt"),
            "--output-filename",
            str(emb_fp32),
            "--opset-version",
            "17",
        ],
        cwd=scripts_dir,
    )
    run(
        [
            sys.executable,
            "fix_onnx_models.py",
            "--input",
            str(emb_int8),
            "--output",
            str(emb_int8),
        ],
        cwd=scripts_dir,
    )
    emb_fp32.unlink(missing_ok=True)

    # 3. Export unified KV-delta LLM with AVX2-safe QUInt8 (u8u8)
    llm_tmp = args.out_dir / "_llm_u8u8"
    run(
        [
            sys.executable,
            "export_llm_onnx_u8u8.py",
            "--model-pt",
            str(args.src_dir / "model.pt"),
            "--llm-config-path",
            str(args.src_dir / "Qwen3-0.6B"),
            "--output-root",
            str(llm_tmp),
            "--opset-version",
            "17",
            "--seq-len",
            "256",
            "--past-len",
            "256",
            "--int8-mode",
            "u8u8",
        ],
        cwd=scripts_dir,
    )
    shutil.move(
        str(llm_tmp / "llm_int8_compat" / "llm.int8_u8u8.onnx"), str(args.out_dir / "llm.u8u8.onnx")
    )
    shutil.rmtree(llm_tmp, ignore_errors=True)

    # 4. Copy Qwen3-0.6B tokenizer
    tok_dst = args.out_dir / "Qwen3-0.6B"
    if tok_dst.exists():
        shutil.rmtree(tok_dst)
    shutil.copytree(args.src_dir / "Qwen3-0.6B", tok_dst)

    manifest = []
    for rel in (
        "encoder_adaptor.u8u8.onnx",
        "embedding.int8.onnx",
        "llm.u8u8.onnx",
        "Qwen3-0.6B/vocab.json",
        "Qwen3-0.6B/merges.txt",
        "Qwen3-0.6B/tokenizer.json",
    ):
        p = args.out_dir / rel
        manifest.append({"name": rel, "sizeBytes": p.stat().st_size, "sha256": sha256_file(p)})
    print(json.dumps({"upstream": f"{UPSTREAM_REPO}@{UPSTREAM_REV}", "files": manifest}, indent=2))


if __name__ == "__main__":
    main()
