#!/usr/bin/env python3
"""Render the 50-clip synthetic meeting hotwords set to 16 kHz mono WAV + JSONL manifest.

Modeled on ``bench/asr/entities/render.py``: writes ``<out>/clips/<id>.wav`` (16 kHz mono, 0.5
peak, 0.25 s silence padding) and ``<out>/meeting_hotwords.jsonl``.

Supports macOS ``say`` (default on macOS) or Piper TTS (``--tts piper --piper-model <onnx>``) for
Linux reproducibility.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases

RATE = 16000
PAD_SAMPLES = 4000
PEAK_LEVEL = 0.5


def _normalize_and_pad(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    x = samples.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sample_rate != RATE:
        dst_len = round(len(x) * RATE / sample_rate)
        x = np.interp(
            np.linspace(0.0, 1.0, dst_len, endpoint=False),
            np.linspace(0.0, 1.0, len(x), endpoint=False),
            x,
        ).astype(np.float32)
    peak = max(float(np.abs(x).max()), 1e-6)
    return np.concatenate(
        [
            np.zeros(PAD_SAMPLES, dtype=np.float32),
            x * (PEAK_LEVEL / peak),
            np.zeros(PAD_SAMPLES, dtype=np.float32),
        ]
    )


def _render_say(voice: str, text: str, wav_path: Path) -> float:
    subprocess.run(
        ["say", "-v", voice, "-o", str(wav_path), f"--data-format=LEI16@{RATE}", text],
        check=True,
    )
    x, sr = sf.read(wav_path, dtype="float32")
    padded = _normalize_and_pad(x, sr)
    sf.write(wav_path, padded, RATE)
    return len(padded) / RATE


def _render_piper(voice_obj: object, speaker_id: int, text: str, wav_path: Path) -> float:
    from piper_tts import SynthesisConfig

    chunks = list(voice_obj.synthesize(text, syn_config=SynthesisConfig(speaker_id=speaker_id)))
    raw = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    padded = _normalize_and_pad(raw, chunks[0].sample_rate)
    sf.write(wav_path, padded, RATE)
    return len(padded) / RATE


def main() -> None:
    default_tts = "say" if platform.system() == "Darwin" else "piper"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="Output directory for WAVs and JSONL")
    parser.add_argument("--tts", choices=("say", "piper"), default=default_tts)
    parser.add_argument(
        "--piper-model",
        type=Path,
        default=None,
        help="Path to Piper .onnx voice model (required when --tts piper)",
    )
    args = parser.parse_args()

    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    piper_voice = None
    if args.tts == "piper":
        if args.piper_model is None:
            raise SystemExit("--piper-model is required when --tts piper")
        from piper_tts import PiperVoice

        piper_voice = PiperVoice.load(
            str(args.piper_model),
            config_path=f"{args.piper_model}.json",
        )

    clips = cases.all_clips()
    manifest_path = args.out_dir / "meeting_hotwords.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for idx, clip in enumerate(clips):
            wav_path = clips_dir / f"{clip['id']}.wav"
            if args.tts == "say":
                seconds = _render_say(clip["voice"], clip["spoken"], wav_path)
            else:
                seconds = _render_piper(piper_voice, idx % 5, clip["spoken"], wav_path)
            row = {
                **clip,
                "wav": str(wav_path),
                "seconds": round(seconds, 4),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Rendered {len(clips)} clips to {manifest_path}")


if __name__ == "__main__":
    main()
