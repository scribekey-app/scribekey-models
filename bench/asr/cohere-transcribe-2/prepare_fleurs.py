"""FLEURS en_us test -> data/fleurs_en/*.wav (peak 0.5, as measure.py) + fleurs_en.jsonl with transcription and raw_transcription."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

out = Path(sys.argv[1])
(out / "fleurs_en").mkdir(parents=True, exist_ok=True)
p = hf_hub_download(
    "google/fleurs", "en_us/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"
)
rows = []
for r in pq.read_table(
    p, columns=["id", "path", "audio", "transcription", "raw_transcription"]
).to_pylist():
    x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == 16000
    x = x * (0.5 / max(float(np.abs(x).max()), 1e-6))
    stem = Path(r["path"] or r["audio"]["path"]).stem
    w = out / "fleurs_en" / f"{stem}.wav"
    sf.write(w, x, sr)
    rows.append(
        {
            "id": stem,
            "wav": str(w),
            "ref": r["transcription"],
            "raw": r["raw_transcription"],
            "seconds": len(x) / sr,
        }
    )
with open(out / "fleurs_en.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), sum(r["seconds"] for r in rows))
