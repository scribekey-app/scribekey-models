#!/usr/bin/env python3
"""Unified sherpa-onnx 2.0.2 multilingual & Cantonese CPU benchmark harness.

Evaluates three Apache-2.0 candidates native to sherpa-onnx 2.0.2 against sensevoice-small and
qwen3-asr-0.6b on CPU (provider="cpu", ScribeKey 0.5 peak scaling, 30s quietest-cut segmentation):
  - funasr-mlt-nano-2512 (reproduced QUInt8 export from FunAudioLLM/Fun-ASR-MLT-Nano-2512@e668123854a5)
  - firered-asr2-ctc     (csukuangfj2/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25@423be1acfdc5)
  - cohere-nano-v1       (Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8@9bff1a1247b6, v1 contract
                          compatible with stock sherpa-onnx 2.0.2; official v2 export fails on decode)
  - cohere-nano-official (csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8@e8087fbfca76)
  - sensevoice-small     (catalogue baseline)
  - qwen3-asr-0.6b       (catalogue experimental baseline)

Subcommands:
  fleurs       Run FLEURS test splits for a model & language list (--max-clips 0 for full split)
  entities     Run 340-clip synthetic entity set (--hints for 30-term Dictionary hotwords)
  stress       Run silence (3s/5s/10s/15s/20s) + 5 dB babble-noise hallucination stress set
  truncation   Run dedicated >15s long-utterance truncation check on FLEURS el, pl, ar
  profile      Measure cold load latency, 2- & 4-thread decode RTF, and peak RSS (subprocess)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import sherpa_onnx

HERE = Path(__file__).resolve().parent
ASR_ROOT = HERE.parent
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))
sys.path.insert(0, str(ASR_ROOT / "entities"))

import cases
from _common.audio import PEAK_LEVEL, RATE, decode_offline
from _common.fleurs import load_fleurs_test
from _common.runner import (
    add_common_args,
    run_entities,
    run_fleurs,
    run_profile,
    run_stress,
)

# FunASR-MLT-Nano language names expected by sherpa-onnx offline-recognizer-funasr-nano-impl.cc
FUNASR_LANG_MAP = {
    "yue": "粤语",
    "zh": "中文",
    "ar": "阿拉伯语",
    "hi": "印地语",
    "vi": "越南语",
    "th": "泰语",
    "id": "印尼语",
    "ja": "日语",
    "ko": "韩语",
    "en": "英文",
}

SUPPORTED_LANGS = {
    "funasr-mlt-nano-2512": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko"],
    "firered-asr2-ctc": ["yue", "zh"],
    "cohere-nano-v1": ["ar", "zh", "ja", "ko", "vi", "el", "pl"],
    "cohere-nano-official": ["ar", "zh", "ja", "ko", "vi", "el", "pl"],
    "sensevoice-small": ["yue", "zh", "ja", "ko"],
    "qwen3-asr-0.6b": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"],
}


def build_recognizer(
    model_name: str,
    models_dir: Path,
    language: str = "",
    threads: int = 2,
    hotwords: str = "",
) -> sherpa_onnx.OfflineRecognizer:
    if model_name == "funasr-mlt-nano-2512":
        d = models_dir / "funasr-mlt-nano"
        return sherpa_onnx.OfflineRecognizer.from_funasr_nano(
            encoder_adaptor=str(d / "encoder_adaptor.u8u8.onnx"),
            llm=str(d / "llm.u8u8.onnx"),
            embedding=str(d / "embedding.int8.onnx"),
            tokenizer=str(d / "Qwen3-0.6B"),
            num_threads=threads,
            provider="cpu",
            language=FUNASR_LANG_MAP.get(language, ""),
            itn=True,
            hotwords=hotwords,
        )
    if model_name == "firered-asr2-ctc":
        d = models_dir / "firered"
        return sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(
            model=str(d / "model.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "cohere-nano-v1":
        d = models_dir / "cohere-sporer"
        return sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=str(d / "encoder.onnx"),
            decoder=str(d / "decoder.onnx"),
            tokens=str(d / "tokens.txt"),
            language=language or "en",
            use_punct=True,
            use_itn=True,
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "cohere-nano-official":
        d = models_dir / "cohere"
        return sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=str(d / "cohere-encoder.int8.onnx"),
            decoder=str(d / "cohere-decoder.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language=language or "en",
            use_punct=True,
            use_itn=True,
            num_threads=threads,
            provider="cpu",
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
    run_fleurs(args, supported_langs=SUPPORTED_LANGS, build_recognizer=build_recognizer)


def cmd_entities(args: argparse.Namespace) -> None:
    run_entities(
        args,
        build_recognizer=build_recognizer,
        dictionary=cases.DICTIONARY,
        hints_supported_models=("funasr-mlt-nano-2512", "qwen3-asr-0.6b"),
        hints_unsupported_msg=f"{args.model} does not support prompt hotwords in sherpa-onnx 2.0.2",
    )


def cmd_stress(args: argparse.Namespace) -> None:
    """Silence (pure zeros + -60 dB floor) and 5 dB babble-noise hallucination stress set."""
    run_stress(
        args,
        supported_langs=SUPPORTED_LANGS,
        build_recognizer=build_recognizer,
        lang_specific_models=("cohere-nano-v1", "cohere-nano-official", "funasr-mlt-nano-2512"),
        silence_lang_override=lambda model, lang: "" if model == "funasr-mlt-nano-2512" else lang,
    )


def cmd_truncation(args: argparse.Namespace) -> None:
    """Dedicated >15s long-utterance truncation check on FLEURS el, pl, and ar for Cohere Nano."""
    out_dir = args.out_dir / "truncation"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in ("el", "pl", "ar"):
        out_path = out_dir / f"{args.model}.{lang}.gt15s.jsonl"
        all_rows = load_fleurs_test(lang, args.cache_dir, max_clips=0, peak_level=PEAK_LEVEL)
        long_rows = [(cid, a, ref) for cid, a, ref in all_rows if len(a) / RATE > 15.0]
        if out_path.exists() and sum(1 for _ in out_path.open()) == len(long_rows):
            print(
                f"truncation {args.model} {lang}: already complete ({len(long_rows)} clips)",
                flush=True,
            )
            continue
        rec = build_recognizer(args.model, args.models_dir, language=lang, threads=args.threads)
        if long_rows:
            _ = decode_offline(rec, long_rows[0][1])
        with out_path.open("w") as f:
            for cid, audio, ref in long_rows:
                secs = len(audio) / RATE
                t0 = time.perf_counter()
                hyp = decode_offline(rec, audio)
                dt = time.perf_counter() - t0
                f.write(
                    json.dumps(
                        {
                            "id": cid,
                            "lang": lang,
                            "seconds": round(secs, 4),
                            "ref": ref,
                            "hyp": hyp,
                            "decodeSeconds": round(dt, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(
            f"truncation {args.model} {lang}: {len(long_rows)} clips >15s (out of {len(all_rows)})",
            flush=True,
        )


def cmd_profile(args: argparse.Namespace) -> None:
    """Measure cold load latency, 2- & 4-thread decode RTF, and peak RSS in isolated subprocesses."""
    run_profile(
        args,
        script_path=Path(__file__),
        build_recognizer=build_recognizer,
        default_models=(
            "funasr-mlt-nano-2512",
            "firered-asr2-ctc",
            "cohere-nano-v1",
            "sensevoice-small",
            "qwen3-asr-0.6b",
        ),
        include_sherpa_version=False,
        allow_single_model=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    common_defaults = {
        "default_models_dir": Path("/tmp/bench-cache/models"),
        "default_cache_dir": Path("/tmp/bench-cache"),
        "default_out_dir": Path("/tmp/bench-out"),
    }

    p_f = sub.add_parser("fleurs")
    add_common_args(p_f, **common_defaults)
    p_f.add_argument("--languages", nargs="*", default=[])
    p_f.add_argument("--max-clips", type=int, default=0)
    p_f.add_argument("--force", action="store_true")

    p_e = sub.add_parser("entities")
    add_common_args(p_e, **common_defaults)
    p_e.add_argument("--data-dir", type=Path, default=Path("/tmp/bench-cache/data"))
    p_e.add_argument("--hints", action="store_true")
    p_e.add_argument("--max-clips", type=int, default=0)

    p_s = sub.add_parser("stress")
    add_common_args(p_s, **common_defaults)

    p_t = sub.add_parser("truncation")
    add_common_args(p_t, **common_defaults)

    p_p = sub.add_parser("profile")
    add_common_args(p_p, **common_defaults)
    p_p.add_argument("--worker", action="store_true")

    args = parser.parse_args()
    if args.cmd == "fleurs":
        cmd_fleurs(args)
    elif args.cmd == "entities":
        cmd_entities(args)
    elif args.cmd == "stress":
        cmd_stress(args)
    elif args.cmd == "truncation":
        cmd_truncation(args)
    elif args.cmd == "profile":
        cmd_profile(args)


if __name__ == "__main__":
    main()
