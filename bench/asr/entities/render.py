"""Render the entity set with macOS `say`: <out>/entities/<voice>-<nn>.wav (16 kHz mono, 0.5 peak) and <out>/entities.jsonl."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import cases

out = Path(sys.argv[1])
(out / "entities").mkdir(parents=True, exist_ok=True)
with open(out / "entities.jsonl", "w") as f:
    for voice in cases.VOICES:
        for i, s in enumerate(cases.SENTENCES):
            w = out / "entities" / f"{voice}-{i:02d}.wav"
            subprocess.run(
                ["say", "-v", voice, "-o", str(w), "--data-format=LEI16@16000", cases.spoken(s)],
                check=True,
            )
            x, sr = sf.read(w, dtype="float32")
            assert sr == 16000
            x = np.concatenate(
                [
                    np.zeros(4000, np.float32),
                    x * (0.5 / max(float(np.abs(x).max()), 1e-6)),
                    np.zeros(4000, np.float32),
                ]
            )
            sf.write(w, x, sr)
            f.write(
                json.dumps(
                    {
                        "id": f"{voice}-{i:02d}",
                        "voice": voice,
                        "sentence": i,
                        "wav": str(w),
                        "ref": cases.reference(s),
                        "terms": cases.terms(s),
                        "seconds": len(x) / sr,
                    }
                )
                + "\n"
            )
print("ok")
