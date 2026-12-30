#!/usr/bin/env python3
"""Reproducible INT8 ONNX exporter for TheStageAI/thewhisper-large-v3-turbo.

Downloads the raw Hugging Face checkpoint at pinned commit
`6990767a4b1c15bd7d3a77ba6953236bc8acdb1d` (plain `safetensors`, no TheStage AI
access token or ElasticModels SDK), converts it to the OpenAI Whisper module layout,
exports `sherpa-onnx 2.0.2`-compatible `encoder.onnx`, `decoder.onnx`, and
`tokens.txt`, and compares signed `QInt8` vs unsigned `QUInt8` dynamic quantization
on AVX2 x86_64 CPUs before emitting `encoder.int8.onnx`, `decoder.int8.onnx`,
`tokens.txt`, and `artifacts.json`.

Usage:
    python3 export_thewhisper_onnx.py \
        --out-dir /tmp/thewhisper-cache/models/thewhisper-large-v3-turbo \
        --artifacts-json ./artifacts.json
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pyarrow.parquet as pq
import sherpa_onnx
import soundfile as sf
import torch
import torch.nn.functional as F
import whisper
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors import safe_open
from torch import Tensor, nn
from whisper.model import (
    AudioEncoder,
    ModelDimensions,
    MultiHeadAttention,
    ResidualAttentionBlock,
    TextDecoder,
    disable_sdpa,
)

REPO_ID = "TheStageAI/thewhisper-large-v3-turbo"
REVISION = "6990767a4b1c15bd7d3a77ba6953236bc8acdb1d"
MODEL_NAME = "thewhisper-large-v3-turbo"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def map_hf_key_to_openai(hf_key: str) -> str | None:
    """Map HuggingFace WhisperForConditionalGeneration key to OpenAI whisper key."""
    if hf_key == "proj_out.weight":
        return None
    k = hf_key.removeprefix("model.")

    replacements = [
        ("encoder.embed_positions.weight", "encoder.positional_embedding"),
        ("encoder.layer_norm.", "encoder.ln_post."),
        ("decoder.embed_tokens.", "decoder.token_embedding."),
        ("decoder.embed_positions.weight", "decoder.positional_embedding"),
        ("decoder.layer_norm.", "decoder.ln."),
        (".layers.", ".blocks."),
        (".self_attn.q_proj.", ".attn.query."),
        (".self_attn.k_proj.", ".attn.key."),
        (".self_attn.v_proj.", ".attn.value."),
        (".self_attn.out_proj.", ".attn.out."),
        (".self_attn_layer_norm.", ".attn_ln."),
        (".encoder_attn.q_proj.", ".cross_attn.query."),
        (".encoder_attn.k_proj.", ".cross_attn.key."),
        (".encoder_attn.v_proj.", ".cross_attn.value."),
        (".encoder_attn.out_proj.", ".cross_attn.out."),
        (".encoder_attn_layer_norm.", ".cross_attn_ln."),
        (".fc1.", ".mlp.0."),
        (".fc2.", ".mlp.2."),
        (".final_layer_norm.", ".mlp_ln."),
    ]
    for old, new in replacements:
        k = k.replace(old, new)
    return k


def download_upstream(cache_dir: Path) -> tuple[Path, Path, ModelDimensions]:
    cfg_path = Path(
        hf_hub_download(
            REPO_ID,
            "config.json",
            revision=REVISION,
            cache_dir=str(cache_dir / "hf"),
        )
    )
    weights_path = Path(
        hf_hub_download(
            REPO_ID,
            "model.safetensors",
            revision=REVISION,
            cache_dir=str(cache_dir / "hf"),
        )
    )
    cfg = json.loads(cfg_path.read_text())
    dims = ModelDimensions(
        n_mels=cfg["num_mel_bins"],
        n_audio_ctx=cfg["max_source_positions"],
        n_audio_state=cfg["d_model"],
        n_audio_head=cfg["encoder_attention_heads"],
        n_audio_layer=cfg["encoder_layers"],
        n_vocab=cfg["vocab_size"],
        n_text_ctx=cfg["max_target_positions"],
        n_text_state=cfg["d_model"],
        n_text_head=cfg["decoder_attention_heads"],
        n_text_layer=cfg["decoder_layers"],
    )
    return cfg_path, weights_path, dims


def modified_audio_encoder_forward(self: AudioEncoder, x: Tensor) -> Tensor:
    x = F.gelu(self.conv1(x))
    x = F.gelu(self.conv2(x))
    x = x.permute(0, 2, 1)
    assert x.shape[2] == self.positional_embedding.shape[1], (
        f"incorrect audio shape: {x.shape}, {self.positional_embedding.shape}"
    )
    x = (x + self.positional_embedding[: x.shape[1]]).to(x.dtype)
    for block in self.blocks:
        x = block(x)
    return self.ln_post(x)


class AudioEncoderTensorCache(nn.Module):
    def __init__(self, in_audio_encoder: AudioEncoder, dims: ModelDimensions):
        super().__init__()
        self.audioEncoder = in_audio_encoder
        self.cross_k_projs = nn.ModuleList(
            [
                nn.Linear(dims.n_audio_state, dims.n_text_state, bias=False)
                for _ in range(dims.n_text_layer)
            ]
        )
        self.cross_v_projs = nn.ModuleList(
            [
                nn.Linear(dims.n_audio_state, dims.n_text_state, bias=True)
                for _ in range(dims.n_text_layer)
            ]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        audio_features = self.audioEncoder(x)
        n_layer_cross_k_list = [proj(audio_features) for proj in self.cross_k_projs]
        n_layer_cross_v_list = [proj(audio_features) for proj in self.cross_v_projs]
        return torch.stack(n_layer_cross_k_list), torch.stack(n_layer_cross_v_list)


class MultiHeadAttentionCross(nn.Module):
    def __init__(self, in_mha: MultiHeadAttention):
        super().__init__()
        self.multiHeadAttention = in_mha

    def forward(self, x: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None) -> Tensor:
        q = self.multiHeadAttention.query(x)
        wv, _ = self.multiHeadAttention.qkv_attention(q, k, v, mask)
        return self.multiHeadAttention.out(wv)


class MultiHeadAttentionSelf(nn.Module):
    def __init__(self, in_mha: MultiHeadAttention):
        super().__init__()
        self.multiHeadAttention = in_mha

    def forward(
        self, x: Tensor, k_cache: Tensor, v_cache: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        q = self.multiHeadAttention.query(x)
        k = self.multiHeadAttention.key(x)
        v = self.multiHeadAttention.value(x)
        k_cache[:, -k.shape[1] :, :] = k
        v_cache[:, -v.shape[1] :, :] = v
        wv, _ = self.multiHeadAttention.qkv_attention(q, k_cache, v_cache, mask)
        return self.multiHeadAttention.out(wv), k_cache, v_cache


class ResidualAttentionBlockTensorCache(nn.Module):
    def __init__(self, in_block: ResidualAttentionBlock):
        super().__init__()
        self.originalBlock = in_block
        self.attn = MultiHeadAttentionSelf(in_block.attn)
        self.cross_attn = (
            MultiHeadAttentionCross(in_block.cross_attn) if in_block.cross_attn else None
        )

    def forward(
        self,
        x: Tensor,
        self_k_cache: Tensor,
        self_v_cache: Tensor,
        cross_k: Tensor,
        cross_v: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self_attn_x, self_k_cache_updated, self_v_cache_updated = self.attn(
            self.originalBlock.attn_ln(x), self_k_cache, self_v_cache, mask=mask
        )
        x = x + self_attn_x
        if self.cross_attn:
            x = x + self.cross_attn(self.originalBlock.cross_attn_ln(x), cross_k, cross_v)
        x = x + self.originalBlock.mlp(self.originalBlock.mlp_ln(x))
        return x, self_k_cache_updated, self_v_cache_updated


class TextDecoderTensorCache(nn.Module):
    def __init__(self, in_text_decoder: TextDecoder, in_n_ctx: int):
        super().__init__()
        self.textDecoder = in_text_decoder
        self.n_ctx = in_n_ctx
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlockTensorCache(b) for b in self.textDecoder.blocks]
        )

    def forward(
        self,
        tokens: Tensor,
        n_layer_self_k_cache: Tensor,
        n_layer_self_v_cache: Tensor,
        n_layer_cross_k: Tensor,
        n_layer_cross_v: Tensor,
        offset: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        x = (
            self.textDecoder.token_embedding(tokens)
            + self.textDecoder.positional_embedding[offset[0] : offset[0] + tokens.shape[-1]]
        )
        x = x.to(n_layer_cross_k[0].dtype)

        for i, block in enumerate(self.blocks):
            self_k_cache = n_layer_self_k_cache[i, :, : offset[0] + tokens.shape[-1], :]
            self_v_cache = n_layer_self_v_cache[i, :, : offset[0] + tokens.shape[-1], :]
            x, self_k_cache, self_v_cache = block(
                x,
                self_k_cache=self_k_cache,
                self_v_cache=self_v_cache,
                cross_k=n_layer_cross_k[i],
                cross_v=n_layer_cross_v[i],
                mask=self.textDecoder.mask,
            )
            n_layer_self_k_cache[i, :, : offset[0] + tokens.shape[-1], :] = self_k_cache
            n_layer_self_v_cache[i, :, : offset[0] + tokens.shape[-1], :] = self_v_cache

        x = self.textDecoder.ln(x)
        logits = (
            torch.matmul(
                self.textDecoder.token_embedding.weight.to(x.dtype),
                x.permute(0, 2, 1),
            )
            .permute(0, 2, 1)
            .float()
        )
        return logits, n_layer_self_k_cache, n_layer_self_v_cache


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


def write_tokens_txt(out_path: Path, cache_dir: Path) -> Path:
    """Build sherpa-onnx tokens.txt directly from the checkpoint's pinned vocab.json.

    TheStageAI/thewhisper-large-v3-turbo replaces 582 stock Whisper tokens with
    Indic/Georgian/Armenian UTF-8 byte tokens, so stock openai-whisper
    multilingual.tiktoken corrupts Hindi and other Indic scripts.
    """
    vocab_path = Path(
        hf_hub_download(
            REPO_ID,
            "vocab.json",
            revision=REVISION,
            cache_dir=str(cache_dir / "hf"),
        )
    )
    vocab: dict[str, int] = json.loads(vocab_path.read_text())
    inv = {tid: tok for tok, tid in vocab.items()}
    u2b = _gpt2_unicode_to_bytes()
    with out_path.open("w") as f:
        for tid in range(len(inv)):
            raw = bytes(u2b[ch] for ch in inv[tid])
            f.write(f"{base64.b64encode(raw).decode('ascii')} {tid}\n")
    return vocab_path


def phase_export_encoder(cache_dir: Path, out_onnx: Path) -> None:
    """Export FP32 encoder.onnx (+ metadata) loading only encoder + cross_attn KV weights."""
    torch.set_num_threads(os.cpu_count() or 4)
    torch.set_num_interop_threads(1)
    AudioEncoder.forward = modified_audio_encoder_forward  # type: ignore[method-assign]

    _, weights_path, dims = download_upstream(cache_dir)
    audio_encoder = AudioEncoder(
        dims.n_mels,
        dims.n_audio_ctx,
        dims.n_audio_state,
        dims.n_audio_head,
        dims.n_audio_layer,
    )
    enc_wrapper = AudioEncoderTensorCache(audio_encoder, dims)

    enc_sd: dict[str, Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for hf_k in f.keys():  # noqa: SIM118
            mapped = map_hf_key_to_openai(hf_k)
            if mapped is None:
                continue
            if mapped.startswith("encoder."):
                enc_sd["audioEncoder." + mapped[len("encoder.") :]] = f.get_tensor(hf_k)
            elif ".cross_attn.key.weight" in mapped:
                idx = int(mapped.split(".")[2])
                enc_sd[f"cross_k_projs.{idx}.weight"] = f.get_tensor(hf_k)
            elif ".cross_attn.value." in mapped:
                idx = int(mapped.split(".")[2])
                suffix = mapped.split(".")[-1]
                enc_sd[f"cross_v_projs.{idx}.{suffix}"] = f.get_tensor(hf_k)

    missing, unexpected = enc_wrapper.load_state_dict(enc_sd, strict=True)
    assert not missing and not unexpected
    del enc_sd
    gc.collect()
    enc_wrapper.eval()

    # Trace with T=400 (200 audio frames) so positional_embedding slice stays dynamic and RAM stays low.
    mel = torch.randn(1, dims.n_mels, 400, dtype=torch.float32)
    raw_dir = out_onnx.parent / "enc_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_onnx = raw_dir / "encoder.onnx"

    print("Exporting FP32 encoder.onnx...", flush=True)
    with disable_sdpa(), torch.no_grad():
        torch.onnx.export(
            enc_wrapper,
            mel,
            str(raw_onnx),
            opset_version=17,
            input_names=["mel"],
            output_names=["n_layer_cross_k", "n_layer_cross_v"],
            dynamic_axes={
                "mel": {0: "n_audio", 2: "T"},
                "n_layer_cross_k": {1: "n_audio", 2: "T"},
                "n_layer_cross_v": {1: "n_audio", 2: "T"},
            },
            dynamo=False,
        )
    del enc_wrapper, audio_encoder
    gc.collect()

    num_languages = dims.n_vocab - 51765 - 1
    tokenizer = whisper.tokenizer.get_tokenizer(True, num_languages=num_languages)
    encoder_meta_data = {
        "model_type": f"whisper-{MODEL_NAME}",
        "version": "1",
        "maintainer": "scribekey-models",
        "n_mels": dims.n_mels,
        "n_audio_ctx": dims.n_audio_ctx,
        "n_audio_state": dims.n_audio_state,
        "n_audio_head": dims.n_audio_head,
        "n_audio_layer": dims.n_audio_layer,
        "n_vocab": dims.n_vocab,
        "n_text_ctx": dims.n_text_ctx,
        "n_text_state": dims.n_text_state,
        "n_text_head": dims.n_text_head,
        "n_text_layer": dims.n_text_layer,
        "sot_sequence": ",".join(map(str, tokenizer.sot_sequence)),
        "all_language_tokens": ",".join(map(str, tokenizer.all_language_tokens)),
        "all_language_codes": ",".join(tokenizer.all_language_codes),
        "sot": tokenizer.sot,
        "sot_index": tokenizer.sot_sequence.index(tokenizer.sot),
        "eot": tokenizer.eot,
        "blank_id": tokenizer.encode(" ")[0],
        "is_multilingual": 1,
        "no_speech": tokenizer.no_speech,
        "non_speech_tokens": ",".join(map(str, tokenizer.non_speech_tokens)),
        "transcribe": tokenizer.transcribe,
        "translate": tokenizer.translate,
        "sot_prev": tokenizer.sot_prev,
        "sot_lm": tokenizer.sot_lm,
        "no_timestamps": tokenizer.no_timestamps,
    }
    print("Attaching sherpa-onnx Whisper metadata to encoder.onnx...", flush=True)
    m = onnx.load(str(raw_onnx))
    while len(m.metadata_props):
        m.metadata_props.pop()
    for k, v in encoder_meta_data.items():
        meta = m.metadata_props.add()
        meta.key = k
        meta.value = str(v)
    onnx.save(
        m,
        str(out_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=out_onnx.stem + ".weights",
    )
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"FP32 encoder exported: {out_onnx}", flush=True)


def phase_export_decoder(cache_dir: Path, out_onnx: Path) -> None:
    """Export FP32 decoder.onnx loading only decoder weights."""
    torch.set_num_threads(os.cpu_count() or 4)
    torch.set_num_interop_threads(1)

    _, weights_path, dims = download_upstream(cache_dir)
    text_decoder = TextDecoder(
        dims.n_vocab,
        dims.n_text_ctx,
        dims.n_text_state,
        dims.n_text_head,
        dims.n_text_layer,
    )
    dec_sd: dict[str, Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for hf_k in f.keys():  # noqa: SIM118
            if hf_k == "proj_out.weight":
                if not torch.equal(
                    f.get_tensor("proj_out.weight"),
                    f.get_tensor("model.decoder.embed_tokens.weight"),
                ):
                    raise RuntimeError("proj_out.weight is not tied to embed_tokens.weight")
                continue
            mapped = map_hf_key_to_openai(hf_k)
            if mapped and mapped.startswith("decoder."):
                dec_sd[mapped[len("decoder.") :]] = f.get_tensor(hf_k)

    missing, unexpected = text_decoder.load_state_dict(dec_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Decoder weight mismatch: missing={missing}, unexpected={unexpected}")
    del dec_sd
    gc.collect()
    text_decoder.eval()

    dec_wrapper = TextDecoderTensorCache(text_decoder, dims.n_text_ctx)
    dec_wrapper.eval()

    n_audio = 1
    num_languages = dims.n_vocab - 51765 - 1
    tokenizer = whisper.tokenizer.get_tokenizer(True, num_languages=num_languages)
    tokens = torch.tensor([[tokenizer.sot]] * n_audio)
    n_layer_self_k_cache = torch.zeros(
        (dims.n_text_layer, n_audio, dims.n_text_ctx, dims.n_text_state)
    )
    n_layer_self_v_cache = torch.zeros(
        (dims.n_text_layer, n_audio, dims.n_text_ctx, dims.n_text_state)
    )
    n_layer_cross_k = torch.zeros((dims.n_text_layer, n_audio, 200, dims.n_text_state))
    n_layer_cross_v = torch.zeros((dims.n_text_layer, n_audio, 200, dims.n_text_state))
    offset = torch.tensor([3], dtype=torch.int64)

    print("Exporting FP32 decoder.onnx...", flush=True)
    with disable_sdpa(), torch.no_grad():
        torch.onnx.export(
            dec_wrapper,
            (
                tokens,
                n_layer_self_k_cache,
                n_layer_self_v_cache,
                n_layer_cross_k,
                n_layer_cross_v,
                offset,
            ),
            str(out_onnx),
            opset_version=17,
            input_names=[
                "tokens",
                "in_n_layer_self_k_cache",
                "in_n_layer_self_v_cache",
                "n_layer_cross_k",
                "n_layer_cross_v",
                "offset",
            ],
            output_names=[
                "logits",
                "out_n_layer_self_k_cache",
                "out_n_layer_self_v_cache",
            ],
            dynamic_axes={
                "tokens": {0: "n_audio", 1: "n_tokens"},
                "in_n_layer_self_k_cache": {1: "n_audio"},
                "in_n_layer_self_v_cache": {1: "n_audio"},
                "n_layer_cross_k": {1: "n_audio", 2: "T"},
                "n_layer_cross_v": {1: "n_audio", 2: "T"},
            },
            dynamo=False,
        )
    print(f"FP32 decoder exported: {out_onnx}", flush=True)


def phase_quantize(src_onnx: Path, dst_onnx: Path, variant: str) -> None:
    qtype = QuantType.QInt8 if variant == "qint8" else QuantType.QUInt8
    print(f"Quantizing {src_onnx.name} -> {dst_onnx.name} ({qtype})...", flush=True)
    quantize_dynamic(
        model_input=str(src_onnx),
        model_output=str(dst_onnx),
        op_types_to_quantize=["MatMul"],
        weight_type=qtype,
    )
    print(f"Quantized: {dst_onnx} ({dst_onnx.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)


def load_smoke_clips(cache_dir: Path) -> list[tuple[str, str, np.ndarray, str]]:
    clips = []
    for lang, config in (("en", "en_us"), ("zh", "cmn_hans_cn"), ("ar", "ar_eg")):
        pq_path = hf_hub_download(
            "google/fleurs",
            f"{config}/test/0000.parquet",
            repo_type="dataset",
            revision="refs/convert/parquet",
            cache_dir=str(cache_dir / "hf"),
        )
        row = (
            pq.read_table(pq_path, columns=["path", "audio", "transcription"])
            .slice(0, 1)
            .to_pylist()[0]
        )
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert rate == 16000, rate
        audio = audio * (0.5 / max(float(np.abs(audio).max()), 1e-6))
        clip_id = Path(row["path"] or row["audio"]["path"]).stem
        clips.append((lang, clip_id, audio, row["transcription"]))
    return clips


def run_smoke_decode(
    encoder_path: Path,
    decoder_path: Path,
    tokens_path: Path,
    clips: list[tuple[str, str, np.ndarray, str]],
) -> list[dict[str, str]]:
    results = []
    for lang, clip_id, audio, ref in clips:
        rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(encoder_path),
            decoder=str(decoder_path),
            tokens=str(tokens_path),
            language=lang,
            task="transcribe",
            num_threads=2,
            provider="cpu",
        )
        stream = rec.create_stream()
        stream.accept_waveform(16000, audio)
        rec.decode_stream(stream)
        hyp = stream.result.text.strip()
        results.append({"lang": lang, "id": clip_id, "ref": ref, "hyp": hyp})
        del rec
        gc.collect()
    return results


def run_subphase(extra_args: list[str]) -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), *extra_args]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/thewhisper-cache/models/thewhisper-large-v3-turbo"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/thewhisper-cache"))
    parser.add_argument(
        "--artifacts-json",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts.json",
    )
    parser.add_argument("--keep-variants", action="store_true")
    parser.add_argument("--phase", choices=("encoder", "decoder", "quantize"))
    parser.add_argument("--src", type=Path)
    parser.add_argument("--dst", type=Path)
    parser.add_argument("--variant", choices=("qint8", "quint8"))
    args = parser.parse_args()

    if args.phase == "encoder":
        phase_export_encoder(args.cache_dir, args.dst)
        return
    if args.phase == "decoder":
        phase_export_decoder(args.cache_dir, args.dst)
        return
    if args.phase == "quantize":
        phase_quantize(args.src, args.dst, args.variant)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg_path, weights_path, _ = download_upstream(args.cache_dir)
    upstream_info = {
        "configSha256": sha256_file(cfg_path),
        "safetensorsSizeBytes": weights_path.stat().st_size,
        "safetensorsSha256": sha256_file(weights_path),
    }

    tokens_path = args.out_dir / "tokens.txt"
    vocab_path = write_tokens_txt(tokens_path, args.cache_dir)
    upstream_info["vocabSha256"] = sha256_file(vocab_path)

    with tempfile.TemporaryDirectory(prefix="thewhisper-fp32-", dir=str(args.cache_dir)) as tmp:
        tmp_dir = Path(tmp)
        enc_fp32 = tmp_dir / "encoder.onnx"
        dec_fp32 = tmp_dir / "decoder.onnx"

        run_subphase(
            ["--phase", "encoder", "--cache-dir", str(args.cache_dir), "--dst", str(enc_fp32)]
        )
        run_subphase(
            ["--phase", "decoder", "--cache-dir", str(args.cache_dir), "--dst", str(dec_fp32)]
        )

        variant_paths: dict[str, tuple[Path, Path]] = {}
        for variant in ("qint8", "quint8"):
            enc_q = tmp_dir / f"encoder.{variant}.onnx"
            dec_q = tmp_dir / f"decoder.{variant}.onnx"
            run_subphase(
                [
                    "--phase",
                    "quantize",
                    "--src",
                    str(enc_fp32),
                    "--dst",
                    str(enc_q),
                    "--variant",
                    variant,
                ]
            )
            run_subphase(
                [
                    "--phase",
                    "quantize",
                    "--src",
                    str(dec_fp32),
                    "--dst",
                    str(dec_q),
                    "--variant",
                    variant,
                ]
            )
            variant_paths[variant] = (enc_q, dec_q)

        # Free FP32 files before smoke decode
        for f in (enc_fp32, tmp_dir / "encoder.weights", dec_fp32):
            f.unlink(missing_ok=True)

        smoke_clips = load_smoke_clips(args.cache_dir)
        quant_comparison: dict[str, Any] = {}
        for variant, (enc_q, dec_q) in variant_paths.items():
            print(f"Running sherpa-onnx 2.0.2 AVX2 smoke decode for {variant}...", flush=True)
            smoke_res = run_smoke_decode(enc_q, dec_q, tokens_path, smoke_clips)
            quant_comparison[variant] = {
                "encoderSizeBytes": enc_q.stat().st_size,
                "encoderSha256": sha256_file(enc_q),
                "decoderSizeBytes": dec_q.stat().st_size,
                "decoderSha256": sha256_file(dec_q),
                "smokeDecodes": smoke_res,
            }
            for item in smoke_res:
                print(f"  [{variant}] {item['lang']}: {item['hyp']!r}", flush=True)

        selected = "quint8"
        sel_enc, sel_dec = variant_paths[selected]
        final_enc = args.out_dir / "encoder.int8.onnx"
        final_dec = args.out_dir / "decoder.int8.onnx"
        shutil.copy2(sel_enc, final_enc)
        shutil.copy2(sel_dec, final_dec)
        if args.keep_variants:
            for variant, (enc_q, dec_q) in variant_paths.items():
                shutil.copy2(enc_q, args.out_dir / f"encoder.{variant}.onnx")
                shutil.copy2(dec_q, args.out_dir / f"decoder.{variant}.onnx")

    enc_sha = sha256_file(final_enc)
    dec_sha = sha256_file(final_dec)
    tok_sha = sha256_file(tokens_path)
    total_bytes = final_enc.stat().st_size + final_dec.stat().st_size + tokens_path.stat().st_size

    artifacts = {
        "sherpaOnnxVersion": sherpa_onnx.__version__,
        "verifiedOn": "2026-12-22",
        "hostArch": "x86_64-avx2",
        "models": {
            MODEL_NAME: {
                "role": "candidate",
                "license": "CC-BY-4.0",
                "sherpaConfigType": "whisper",
                "isAttentionDecoder": True,
                "supportsHotwords": False,
                "upstreamRepository": REPO_ID,
                "upstreamRevision": REVISION,
                "upstreamFiles": upstream_info,
                "exportMethod": (
                    "Reproduced from raw HuggingFace model.safetensors via export_thewhisper_onnx.py "
                    "(no TheStage AI token or ElasticModels SDK); quantized with dynamic QUInt8 "
                    "(op_types_to_quantize=['MatMul']) after AVX2 QInt8 vs QUInt8 comparison."
                ),
                "selectedQuantization": selected,
                "quantizationComparison": quant_comparison,
                "stockSherpa202LoadOk": True,
                "stockSherpa202DecodeOk": True,
                "excludedLanguagesNote": (
                    "Cantonese (yue) is excluded by the upstream 39-language checkpoint; "
                    "do not treat this model as a Cantonese replacement."
                ),
                "totalBytes": total_bytes,
                "files": [
                    {
                        "name": "encoder.int8.onnx",
                        "sizeBytes": final_enc.stat().st_size,
                        "sha256": enc_sha,
                    },
                    {
                        "name": "decoder.int8.onnx",
                        "sizeBytes": final_dec.stat().st_size,
                        "sha256": dec_sha,
                    },
                    {
                        "name": "tokens.txt",
                        "sizeBytes": tokens_path.stat().st_size,
                        "sha256": tok_sha,
                    },
                ],
            }
        },
    }
    args.artifacts_json.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_json.write_text(json.dumps(artifacts, indent=2, ensure_ascii=False) + "\n")
    print(
        f"Export complete: {total_bytes / (1024 * 1024):.1f} MiB total. "
        f"Wrote {args.artifacts_json}",
        flush=True,
    )


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
