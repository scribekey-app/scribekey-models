#!/usr/bin/env python3
"""Render the 340-clip synthetic entity set locally on Linux using Piper LibriTTS-R medium.

Uses the exact 68 sentences and 117-term Dictionary from bench/asr/entities/cases.py rendered across
5 distinct English voices (LibriTTS-R speaker IDs 0, 100, 200, 300, 400), resampled to 16 kHz mono,
peak-normalized to 0.5, with 250 ms leading and trailing silence (matching bench/asr/entities/render.py).

Usage:
    python3 render_entities_local.py <tts_model_dir> <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "entities"))
import cases

RATE = 16000
VOICES = [
    ("libritts-0", 0),
    ("libritts-100", 100),
    ("libritts-200", 200),
    ("libritts-300", 300),
    ("libritts-400", 400),
]


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio.astype(np.float32)
    dst_len = round(len(audio) * dst_rate / src_rate)
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def main() -> None:
    from piper_tts import PiperVoice, SynthesisConfig

    tts_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    (out_dir / "entities").mkdir(parents=True, exist_ok=True)

    voice = PiperVoice.load(
        str(tts_dir / "en_US-libritts_r-medium.onnx"),
        config_path=str(tts_dir / "en_US-libritts_r-medium.onnx.json"),
    )

    jsonl_path = out_dir / "entities.jsonl"
    with jsonl_path.open("w") as f:
        for voice_name, sid in VOICES:
            for i, s in enumerate(cases.SENTENCES):
                wav_path = out_dir / "entities" / f"{voice_name}-{i:02d}.wav"
                chunks = list(
                    voice.synthesize(cases.spoken(s), syn_config=SynthesisConfig(speaker_id=sid))
                )
                raw = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
                src_rate = chunks[0].sample_rate
                x = resample_linear(raw, src_rate, RATE)
                peak = max(float(np.abs(x).max()), 1e-6)
                x = np.concatenate(
                    [
                        np.zeros(4000, dtype=np.float32),
                        x * (0.5 / peak),
                        np.zeros(4000, dtype=np.float32),
                    ]
                )
                sf.write(wav_path, x, RATE)
                f.write(
                    json.dumps(
                        {
                            "id": f"{voice_name}-{i:02d}",
                            "voice": voice_name,
                            "sentence": i,
                            "wav": str(wav_path),
                            "ref": cases.reference(s),
                            "terms": cases.terms(s),
                            "seconds": round(len(x) / RATE, 4),
                        }
                    )
                    + "\n"
                )
    print(f"Rendered {len(VOICES) * len(cases.SENTENCES)} entity clips to {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
