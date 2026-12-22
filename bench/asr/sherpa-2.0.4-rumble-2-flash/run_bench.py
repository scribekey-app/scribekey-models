#!/usr/bin/env python3
"""Isolated sherpa-onnx 2.0.4 CPU benchmark harness for Reson8/Rumble-2-Flash INT8.

Evaluates Reson8/Rumble-2-Flash INT8 (sherpa-onnx-rumble-2-flash-int8-2026-12-04.tar.bz2)
against shipped baselines (sensevoice-small and qwen3-asr-0.6b) inside an isolated
sherpa-onnx==2.0.4 virtual environment, reusing the exact deterministic FLEURS clip IDs
(60 for yue; 25 each for zh, ar, hi, vi, th, id, ja, ko, el, pl), 0.5 peak scaling, and
30 s quietest-cut segmentation from bench/asr/multilingual-cantonese-2026-12/run_bench.py.

Note on x86_64 AVX2 hosts without AVX-512 VNNI:
  The official k2-fsa tarball ships decoder.int8.onnx and encoder.int8.onnx with signed
  QInt8 (u8s8) MatMulInteger weights. On AVX2-only x86_64 CPUs, ORT's 16-bit VPMADDUBSW
  accumulator saturates and collapses Rumble-2-Flash decoding into repetition loops.
  `ensure_lossless_u8u8()` applies the exact lossless algebraic identity
  W_u8 = W_i8 + 128, b_zero_point = 128 so that weights are mathematically bit-identical
  to ARM64 / Apple Silicon / AVX-512 VNNI execution without re-quantization.

Subcommands:
  fleurs    Run FLEURS test splits for a model & language list (--max-clips 0 for full split)
  entities  Run 340-clip synthetic entity set (--hints for 30-term Dictionary hotwords)
  stress    Run 20 silence + 5 dB babble-noise stress clips + <digits> token integrity check
  profile   Measure cold load latency, 2- & 4-thread decode RTF, and VmHWM peak RSS
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

HERE = Path(__file__).resolve().parent
ASR_ROOT = HERE.parent
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))
sys.path.insert(0, str(ASR_ROOT / "entities"))

import cases
from _common.audio import RATE
from _common.runner import (
    add_common_args,
    run_entities,
    run_fleurs,
    run_profile,
    run_stress,
)

SUPPORTED_LANGS = {
    "rumble-2-flash-int8": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"],
    "sensevoice-small": ["yue", "zh", "ja", "ko"],
    "qwen3-asr-0.6b": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"],
}

# Sentences specifically probing <digits> control token integrity (PR #4395) and
# <|endoftext|> stop handling (PR #4295) on sherpa-onnx 2.0.4.
DIGITS_PROBES = [
    (
        "digits-01",
        "The invoice total is $1,428.50 due on December 20, 2026.",
        ["1428", "50", "20", "2026"],
    ),
    (
        "digits-02",
        "Call extension 4092 or dial 555-0193 before 3:45 PM.",
        ["4092", "555", "0193", "3", "45"],
    ),
    (
        "digits-03",
        "Version 2.0.4 reduced peak memory by 34.5 percent across 18 models.",
        ["2", "0", "4", "34", "5", "18"],
    ),
    (
        "digits-04",
        "Flight 817 departs gate 24 at 09:15 with 186 passengers.",
        ["817", "24", "15", "186"],
    ),
    (
        "digits-05",
        "Set the threshold between 0.60 and 0.75 for 600 second windows.",
        ["60", "75", "600"],
    ),
]


def ensure_lossless_u8u8(src_onnx: Path, dst_onnx: Path) -> Path:
    """Convert signed INT8 MatMulInteger weights to lossless UINT8 (W+128, zp=128)."""
    if dst_onnx.exists():
        return dst_onnx
    import onnx
    from onnx import TensorProto, numpy_helper

    model = onnx.load(str(src_onnx))
    init_map = {t.name: t for t in model.graph.initializer}
    converted: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "MatMulInteger" and len(node.input) >= 2:
            b_name = node.input[1]
            if b_name in init_map and init_map[b_name].data_type == TensorProto.INT8:
                if b_name not in converted:
                    arr = numpy_helper.to_array(init_map[b_name])
                    arr_u8 = (arr.astype(np.int16) + 128).astype(np.uint8)
                    init_map[b_name].CopyFrom(numpy_helper.from_array(arr_u8, name=b_name))
                    converted.add(b_name)
                if len(node.input) >= 4 and node.input[3] in init_map:
                    zp_t = init_map[node.input[3]]
                    if zp_t.data_type == TensorProto.INT8:
                        zp_arr = numpy_helper.to_array(zp_t)
                        zp_u8 = (zp_arr.astype(np.int16) + 128).astype(np.uint8)
                        zp_t.CopyFrom(numpy_helper.from_array(zp_u8, name=zp_t.name))
                else:
                    zp_name = b_name + "_u8_zp"
                    if zp_name not in init_map:
                        zp_t = numpy_helper.from_array(np.array(128, dtype=np.uint8), name=zp_name)
                        model.graph.initializer.append(zp_t)
                        init_map[zp_name] = zp_t
                    while len(node.input) < 4:
                        node.input.append("")
                    node.input[3] = zp_name
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return dst_onnx


def build_recognizer(
    model_name: str,
    models_dir: Path,
    language: str = "",
    threads: int = 2,
    hotwords: str = "",
    raw_qint8: bool = False,
) -> sherpa_onnx.OfflineRecognizer:
    del language  # unused for rumble/sensevoice/qwen3
    if model_name == "rumble-2-flash-int8":
        d = models_dir / "sherpa-onnx-rumble-2-flash-int8-2026-12-04"
        if raw_qint8:
            enc = d / "encoder.int8.onnx"
            dec = d / "decoder.int8.onnx"
        else:
            enc = ensure_lossless_u8u8(
                d / "encoder.int8.onnx", models_dir / "rumble_encoder_u8u8.onnx"
            )
            dec = ensure_lossless_u8u8(
                d / "decoder.int8.onnx", models_dir / "rumble_decoder_u8u8.onnx"
            )
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(d / "conv_frontend.onnx"),
            encoder=str(enc),
            decoder=str(dec),
            tokenizer=str(d / "tokenizer"),
            num_threads=threads,
            provider="cpu",
            hotwords=hotwords,
        )
    if model_name == "sensevoice-small":
        d = models_dir / "sensevoice-small"
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(d / "model.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language="",
            use_itn=True,
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "qwen3-asr-0.6b":
        d = models_dir / "qwen3-asr-0.6b"
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(d / "conv_frontend.onnx"),
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            tokenizer=str(d / "tokenizer"),
            num_threads=threads,
            provider="cpu",
            hotwords=hotwords,
        )
    raise SystemExit(f"Unknown model: {model_name}")


def cmd_fleurs(args: argparse.Namespace) -> None:
    run_fleurs(
        args,
        supported_langs=SUPPORTED_LANGS,
        build_recognizer=build_recognizer,
        resolve_max_clips=lambda n, lang: (60 if lang == "yue" else 25) if n < 0 else n,
    )


def cmd_entities(args: argparse.Namespace) -> None:
    run_entities(
        args,
        build_recognizer=build_recognizer,
        dictionary=cases.DICTIONARY,
        hints_supported_models=("rumble-2-flash-int8", "qwen3-asr-0.6b"),
        hints_unsupported_msg=f"{args.model} does not support prompt hotwords in sherpa-onnx 2.0.4",
    )


def _render_digits_probes(models_dir: Path, cache_dir: Path) -> list[dict]:
    """Render 5 numeric probe clips via Piper TTS to verify <digits> token integrity (PR #4395)."""
    from piper_tts import PiperVoice, SynthesisConfig

    probe_dir = cache_dir / "digits_probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    tts_dir = models_dir / "piper-libritts" / "en" / "en_US" / "libritts_r" / "medium"
    voice = None
    items: list[dict] = []
    for cid, text, expected_digits in DIGITS_PROBES:
        wav_path = probe_dir / f"{cid}.wav"
        if not wav_path.exists():
            if voice is None:
                voice = PiperVoice.load(
                    str(tts_dir / "en_US-libritts_r-medium.onnx"),
                    config_path=str(tts_dir / "en_US-libritts_r-medium.onnx.json"),
                )
            chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(speaker_id=0)))
            raw = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
            src_rate = chunks[0].sample_rate
            if src_rate != RATE:
                dst_len = round(len(raw) * RATE / src_rate)
                x = np.interp(
                    np.linspace(0.0, 1.0, dst_len, endpoint=False),
                    np.linspace(0.0, 1.0, len(raw), endpoint=False),
                    raw,
                ).astype(np.float32)
            else:
                x = raw
            peak = max(float(np.abs(x).max()), 1e-6)
            x = np.concatenate(
                [
                    np.zeros(4000, dtype=np.float32),
                    x * (0.5 / peak),
                    np.zeros(4000, dtype=np.float32),
                ]
            )
            sf.write(wav_path, x, RATE)
        audio, _ = sf.read(wav_path, dtype="float32")
        items.append(
            {
                "id": cid,
                "condition": "digits_probe",
                "lang": "en",
                "audio": audio,
                "ref": text,
                "expectedDigits": expected_digits,
            }
        )
    return items


def cmd_stress(args: argparse.Namespace) -> None:
    """20 silence clips + 5 dB babble-noise FLEURS clips + 5 <digits> token integrity probes."""
    run_stress(
        args,
        supported_langs=SUPPORTED_LANGS,
        build_recognizer=build_recognizer,
        extra_clips_fn=_render_digits_probes,
    )


def cmd_profile(args: argparse.Namespace) -> None:
    """Measure cold load latency, 2- & 4-thread decode RTF, and VmHWM peak RSS in subprocesses."""
    run_profile(
        args,
        script_path=Path(__file__),
        build_recognizer=build_recognizer,
        default_models=("rumble-2-flash-int8", "qwen3-asr-0.6b", "sensevoice-small"),
        include_sherpa_version=True,
        allow_single_model=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    common_defaults = {
        "default_models_dir": Path("/tmp/bench-cache-204/models"),
        "default_cache_dir": Path("/tmp/bench-cache-204"),
        "default_out_dir": Path("/tmp/bench-out-204"),
    }

    p_f = sub.add_parser("fleurs")
    add_common_args(p_f, **common_defaults)
    p_f.add_argument("--languages", nargs="*", default=[])
    p_f.add_argument(
        "--max-clips",
        type=int,
        default=-1,
        help="-1 uses PR #125 preset (60 for yue, 25 for others); 0 runs full split.",
    )
    p_f.add_argument("--force", action="store_true")

    p_e = sub.add_parser("entities")
    add_common_args(p_e, **common_defaults)
    p_e.add_argument("--data-dir", type=Path, default=Path("/tmp/bench-cache-204/data"))
    p_e.add_argument("--hints", action="store_true")
    p_e.add_argument("--max-clips", type=int, default=0)

    p_s = sub.add_parser("stress")
    add_common_args(p_s, **common_defaults)

    p_p = sub.add_parser("profile")
    add_common_args(p_p, **common_defaults)
    p_p.add_argument("--worker", action="store_true")
    p_p.add_argument("--force", action="store_true")

    args = parser.parse_args()
    if args.cmd == "fleurs":
        cmd_fleurs(args)
    elif args.cmd == "entities":
        cmd_entities(args)
    elif args.cmd == "stress":
        cmd_stress(args)
    elif args.cmd == "profile":
        cmd_profile(args)


if __name__ == "__main__":
    main()
