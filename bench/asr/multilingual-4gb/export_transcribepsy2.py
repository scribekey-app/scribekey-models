#!/usr/bin/env python3
"""Export qvac/TranscribePsy2-250M-EU-sub (.nemo) to sherpa-onnx int8 nemo_transducer ONNX.

Adapted from k2-fsa/sherpa-onnx v2.0.2 scripts/nemo/parakeet-tdt-0.6b-v3/export_onnx.py.
Pinned source: qvac/TranscribePsy2-250M-EU-sub @ c3f5ba66eac916473f9ca74b22cacfc292382200.

Usage:
    python export_transcribepsy2.py \
        --nemo /tmp/bench-cache/nemo/transcribepsy2/TranscribePsy2-250M-EU-sub.nemo \
        --out-dir /tmp/bench-cache/models/transcribepsy2-250m-eu-int8
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

# Compatibility shim for PyTorch >= 2.11 where torch.jit.script was removed.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *args, **kwargs: fn

import nemo.collections.asr as nemo_asr

SOURCE_REPO = "qvac/TranscribePsy2-250M-EU-sub"
SOURCE_REVISION = "c3f5ba66eac916473f9ca74b22cacfc292382200"
NEMO_FILENAME = "TranscribePsy2-250M-EU-sub.nemo"


def add_meta_data(filename: Path, meta_data: dict[str, object]) -> None:
    """Attach sherpa-onnx metadata properties to an ONNX model in-place."""
    model = onnx.load(str(filename))
    while len(model.metadata_props):
        model.metadata_props.pop()
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)
    onnx.save(model, str(filename))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def export(nemo_path: Path, out_dir: Path, keep_fp32: bool = False) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    asr_model = nemo_asr.models.ASRModel.restore_from(
        restore_path=str(nemo_path),
        map_location="cpu",
    )
    asr_model.eval()

    tokens_path = out_dir / "tokens.txt"
    vocab = list(asr_model.joint.vocabulary)
    with tokens_path.open("w", encoding="utf-8") as f:
        for i, token in enumerate(vocab):
            f.write(f"{token} {i}\n")
        f.write(f"<blk> {len(vocab)}\n")

    encoder_fp32 = out_dir / "encoder.onnx"
    decoder_fp32 = out_dir / "decoder.onnx"
    joiner_fp32 = out_dir / "joiner.onnx"

    asr_model.encoder.export(str(encoder_fp32))
    asr_model.decoder.export(str(decoder_fp32))
    asr_model.joint.export(str(joiner_fp32))

    normalize_type = str(asr_model.cfg.preprocessor.normalize)
    if normalize_type == "NA":
        normalize_type = ""

    subsampling_factor = int(getattr(asr_model.cfg.encoder, "subsampling_factor", 8))
    feat_dim = int(getattr(asr_model.cfg.preprocessor, "features", 128))

    meta_data: dict[str, object] = {
        "vocab_size": int(asr_model.decoder.vocab_size),
        "normalize_type": normalize_type,
        "pred_rnn_layers": int(asr_model.decoder.pred_rnn_layers),
        "pred_hidden": int(asr_model.decoder.pred_hidden),
        "subsampling_factor": subsampling_factor,
        "model_type": "EncDecRNNTBPEModel",
        "version": "2",
        "model_author": "qvac",
        # sherpa-onnx 2.0.2 sets is_tdt_ = 1 iff metadata["url"] contains "tdt"
        # (offline-transducer-nemo-model.cc:224).
        "url": f"https://huggingface.co/{SOURCE_REPO}#tdt",
        "comment": "FastConformer TDT int8 export for sherpa-onnx 2.0.2 evaluation",
        "feat_dim": feat_dim,
    }

    for name in ("encoder", "decoder"):
        quantize_dynamic(
            model_input=str(out_dir / f"{name}.onnx"),
            model_output=str(out_dir / f"{name}.int8.onnx"),
            weight_type=QuantType.QUInt8 if name == "encoder" else QuantType.QInt8,
        )

    # Note: dynamically quantizing joiner.onnx (QInt8 or QUInt8) degrades the 5 TDT duration
    # logits at the end of the 8208-dim joiner output, causing subword skipping and repetition
    # (e.g. "dinosaursurs", "slication"). Keeping joiner.onnx in FP32 (+18 MB) matches FP32 output.
    add_meta_data(out_dir / "encoder.int8.onnx", meta_data)

    if not keep_fp32:
        for p in (encoder_fp32, decoder_fp32):
            p.unlink(missing_ok=True)
        for ext in out_dir.glob("*.weights"):
            ext.unlink(missing_ok=True)

    artifacts = {}
    total_bytes = 0
    for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.onnx", "tokens.txt"):
        p = out_dir / fname
        size = p.stat().st_size
        total_bytes += size
        artifacts[fname] = {"sizeBytes": size, "sha256": sha256_file(p)}

    manifest = {
        "sourceRepo": SOURCE_REPO,
        "sourceRevision": SOURCE_REVISION,
        "metaData": meta_data,
        "totalBytes": total_bytes,
        "totalMb": round(total_bytes / (1024 * 1024), 1),
        "files": artifacts,
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nemo", type=Path, required=True, help="Path to .nemo checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for ONNX")
    parser.add_argument(
        "--keep-fp32", action="store_true", help="Keep intermediate FP32 ONNX files"
    )
    args = parser.parse_args()

    manifest = export(args.nemo, args.out_dir, keep_fp32=args.keep_fp32)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
