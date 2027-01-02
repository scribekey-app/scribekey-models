"""Add two sets to <data_dir>: make_sets.py <data_dir>

nonspeech: 24 six-second clips of silence, white, pink and brown noise, mains hum and clicks.
noisy: the entity set under five-voice babble (LibriSpeech test-other) at 10 dB.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
rng = np.random.default_rng(7)


def rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def save(data: Path, clip_set: str, clips: list[tuple[dict, np.ndarray]]) -> None:
    (data / clip_set).mkdir(exist_ok=True)
    with open(data / f"{clip_set}.jsonl", "w") as f:
        for row, audio in clips:
            wav = data / clip_set / f"{row['id']}.wav"
            sf.write(wav, audio.astype("float32"), RATE, subtype="PCM_16")
            f.write(json.dumps({**row, "wav": str(wav)}) + "\n")


def nonspeech() -> list[tuple[dict, np.ndarray]]:
    n = RATE * 6
    t = np.arange(n) / RATE

    def noise(power: float) -> np.ndarray:
        spectrum = np.fft.rfft(rng.standard_normal(n))
        x = np.fft.irfft(spectrum / np.arange(1, len(spectrum) + 1.0) ** power, n)
        return x / np.abs(x).max()

    def hum() -> np.ndarray:
        return 0.05 * np.sin(100 * np.pi * t) + 0.02 * np.sin(300 * np.pi * t) + 0.005 * noise(0)

    kinds = {
        "silence": lambda: np.zeros(n),
        "white": lambda: 0.02 * noise(0),
        "pink": lambda: 0.05 * noise(0.5),
        "brown": lambda: 0.1 * noise(1),
        "hum": hum,
        "clicks": lambda: 0.01 * noise(0.5) + np.where(rng.random(n) < 2e-4, 0.4, 0),
    }
    return [
        ({"id": f"{kind}{i}", "ref": "", "terms": [], "seconds": 6}, make())
        for kind, make in kinds.items()
        for i in range(4)
    ]


def noisy(data: Path) -> list[tuple[dict, np.ndarray]]:
    voices = [sf.read(r["wav"], dtype="float32")[0] for r in rows(data / "libri_other.jsonl")]
    out = []
    for row in rows(data / "entities.jsonl"):
        x, _ = sf.read(row["wav"], dtype="float32")
        babble = np.zeros(len(x))
        for j in rng.choice(len(voices), 5, replace=False):
            babble += np.resize(voices[j] / np.sqrt((voices[j] ** 2).mean()), len(x))
        y = x + babble * np.sqrt((x**2).mean() / (babble**2).mean() / 10)
        out.append((row, 0.5 * y / np.abs(y).max()))
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    save(folder, "nonspeech", nonspeech())
    save(folder, "noisy", noisy(folder))
