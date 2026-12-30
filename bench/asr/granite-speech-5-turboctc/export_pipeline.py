"""Reproducible ScribeKey export pipeline for IBM Granite Speech 5.0 470M TurboCTC.

Downloads the pinned Apache-2.0 upstream checkpoint from Hugging Face
(`ibm-granite/granite-speech-5.0-470m-turboctc`), exports a dynamic FP32 ONNX graph
(opset 17), dynamically quantizes MatMul/Gemm layers to per-channel QInt8, merges the
log-mel + 0.5-peak rescaling front end via `export_sherpa.py` for stock `sherpa-onnx==2.0.2`
(`omnilingual_asr_ctc`), and writes a staging manifest with verified SHA-256 checksums.

    python export_pipeline.py <work_dir> <package_dir> [--manifest results/export_manifest.json]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import MethodType

os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import onnx
import onnxruntime as ort
import sherpa_onnx
import torch
import torchaudio
import transformers
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoModelForCTC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_sherpa

UPSTREAM_REPO = "ibm-granite/granite-speech-5.0-470m-turboctc"
UPSTREAM_REVISION = "b8e0718e5b6d70b2e079add8a07c7689c95b89f1"
UPSTREAM_LICENSE = "Apache-2.0"
OPSET_VERSION = 17
SAMPLE_FRAMES = 500


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _export_subsampling_forward(
    self: object,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_embeddings: object | None = None,
    **kwargs: object,
) -> torch.Tensor:
    """Replace dynamic-unfriendly residual unfold with equivalent avg_pool1d."""
    residual = hidden_states
    hidden_states = self.feed_forward1(self.norm_feed_forward1(hidden_states))
    hidden_states = residual + 0.5 * hidden_states

    normalized = self.norm_self_att(hidden_states)
    attention_output, _ = self.self_attn(
        hidden_states=normalized,
        attention_mask=attention_mask,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states = hidden_states + attention_output

    convolution_output = self.conv(self.norm_conv(hidden_states), attention_mask=attention_mask)
    pooled = torch.nn.functional.avg_pool1d(
        hidden_states.transpose(1, 2), kernel_size=2, stride=2
    ).transpose(1, 2)
    hidden_states = pooled + convolution_output[:, : pooled.shape[1]]

    feed_forward_output = self.feed_forward2(self.norm_feed_forward2(hidden_states))
    hidden_states = hidden_states + 0.5 * feed_forward_output
    return self.norm_out(hidden_states)


class _EncoderExportWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return self.model(input_features=input_features).logits


def export_fp32_onnx(snapshot_dir: Path, fp32_path: Path) -> float:
    """Load pinned upstream checkpoint, patch subsampling, verify equivalence, export FP32 ONNX."""
    torch.manual_seed(0)
    model = AutoModelForCTC.from_pretrained(
        str(snapshot_dir), dtype=torch.float32, local_files_only=True
    )
    model.eval()

    sample = torch.randn(1, 64, 320, dtype=torch.float32)
    with torch.no_grad():
        ref_logits = model(input_features=sample).logits

    for layer_idx in model.config.encoder_config.subsample_layers:
        layer = model.encoder.layers[layer_idx]
        layer.forward = MethodType(_export_subsampling_forward, layer)

    with torch.no_grad():
        patched_logits = model(input_features=sample).logits
    max_abs_diff = float((ref_logits - patched_logits).abs().max().item())
    if max_abs_diff > 1e-4:
        raise RuntimeError(f"Subsampling patch drift too high: {max_abs_diff}")

    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    export_sample = torch.randn(1, SAMPLE_FRAMES, 320, dtype=torch.float32)
    torch.onnx.export(
        _EncoderExportWrapper(model).eval(),
        (export_sample,),
        str(fp32_path),
        input_names=["input_features"],
        output_names=["logits"],
        dynamic_axes={
            "input_features": {0: "batch_size", 1: "feature_frames"},
            "logits": {0: "batch_size", 1: "logit_frames"},
        },
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        dynamo=False,
    )
    del model
    gc.collect()
    return max_abs_diff


def quantize_int8(fp32_path: Path, int8_path: Path) -> None:
    """Dynamically quantize MatMul and Gemm layers to per-channel QInt8."""
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".granite-int8-", dir=int8_path.parent) as tmp:
        preprocessed = Path(tmp) / "preprocessed.onnx"
        quant_pre_process(
            fp32_path,
            preprocessed,
            skip_optimization=True,
            skip_symbolic_shape=True,
        )
        quantize_dynamic(
            preprocessed,
            int8_path,
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=True,
            reduce_range=False,
            weight_type=QuantType.QInt8,
            use_external_data_format=False,
        )
    gc.collect()


def run_pipeline(
    work_dir: Path, package_dir: Path, manifest_path: Path | None, resume: bool = False
) -> dict:
    """Run the full ScribeKey export pipeline and return the manifest dictionary."""
    work_dir.mkdir(parents=True, exist_ok=True)
    package_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    snapshot_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REVISION,
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
            local_dir=str(work_dir / "upstream"),
        )
    )
    safetensors_path = snapshot_dir / "model.safetensors"
    tokenizer_path = snapshot_dir / "tokenizer.json"
    source_weights_sha256 = sha256_file(safetensors_path)

    ort_dir = work_dir / "ort_model"
    fp32_path = work_dir / "fp32" / "model.onnx"
    int8_encoder_path = ort_dir / "onnx" / "model_int8.onnx"

    if resume and fp32_path.is_file() and fp32_path.stat().st_size > 0:
        print(f"Reusing existing FP32 ONNX: {fp32_path}", flush=True)
        subsampling_max_abs = 0.0
    else:
        print("Exporting FP32 ONNX from pinned upstream checkpoint...", flush=True)
        subsampling_max_abs = export_fp32_onnx(snapshot_dir, fp32_path)
    fp32_sha256 = sha256_file(fp32_path)
    fp32_bytes = fp32_path.stat().st_size
    print(f"FP32 ONNX: {fp32_bytes:,} bytes, max_abs_diff={subsampling_max_abs:.2e}", flush=True)

    print("Quantizing FP32 ONNX to per-channel QInt8...", flush=True)
    quantize_int8(fp32_path, int8_encoder_path)
    # Remove intermediate ~1.9 GB FP32 ONNX once quantized to keep disk tidy.
    fp32_path.unlink()
    shutil.copy2(tokenizer_path, ort_dir / "tokenizer.json")
    int8_encoder_sha256 = sha256_file(int8_encoder_path)
    int8_encoder_bytes = int8_encoder_path.stat().st_size
    print(f"INT8 encoder ONNX: {int8_encoder_bytes:,} bytes", flush=True)

    print("Packaging omnilingual_asr_ctc artifact for sherpa-onnx 2.0.2...", flush=True)
    torch.manual_seed(0)
    export_sherpa.package_for_sherpa(int8_encoder_path, tokenizer_path, package_dir)

    packaged_model = package_dir / "model.int8.onnx"
    packaged_tokens = package_dir / "tokens.txt"
    model_sha256 = sha256_file(packaged_model)
    tokens_sha256 = sha256_file(packaged_tokens)

    # Smoke-test loading the packaged artifact in stock sherpa-onnx 2.0.2.
    rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(packaged_model),
        tokens=str(packaged_tokens),
        num_threads=2,
    )
    del rec

    manifest = {
        "modelId": "granite-speech-5.0-470m-turboctc",
        "sherpaConfigType": "omnilingual_ctc",
        "generatedOn": time.strftime("%Y-%m-%d"),
        "elapsedSeconds": round(time.time() - started, 1),
        "upstream": {
            "repository": UPSTREAM_REPO,
            "revision": UPSTREAM_REVISION,
            "licenseId": UPSTREAM_LICENSE,
            "weightsFile": "model.safetensors",
            "weightsBytes": safetensors_path.stat().st_size,
            "weightsSha256": source_weights_sha256,
        },
        "intermediate": {
            "opset": OPSET_VERSION,
            "subsamplingPatchMaxAbs": subsampling_max_abs,
            "fp32OnnxBytes": fp32_bytes,
            "fp32OnnxSha256": fp32_sha256,
            "int8EncoderOnnxBytes": int8_encoder_bytes,
            "int8EncoderOnnxSha256": int8_encoder_sha256,
        },
        "stagingArtifacts": [
            {
                "name": "model.int8.onnx",
                "sizeBytes": packaged_model.stat().st_size,
                "sha256": model_sha256,
            },
            {
                "name": "tokens.txt",
                "sizeBytes": packaged_tokens.stat().st_size,
                "sha256": tokens_sha256,
            },
        ],
        "toolchain": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "transformers": transformers.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "sherpaOnnx": sherpa_onnx.__version__,
        },
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "work_dir", type=Path, help="Scratch directory for upstream & intermediate files"
    )
    parser.add_argument(
        "package_dir", type=Path, help="Output directory for model.int8.onnx and tokens.txt"
    )
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Optional JSON manifest output path"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse existing FP32 ONNX if already exported"
    )
    args = parser.parse_args()
    run_pipeline(args.work_dir, args.package_dir, args.manifest, resume=args.resume)


if __name__ == "__main__":
    main()
