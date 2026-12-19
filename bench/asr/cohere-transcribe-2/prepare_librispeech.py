"""LibriSpeech test-other: 150 clips at an even stride through the first parquet shard (as bench/asr/extract.py), peak 0.5."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

out = Path(sys.argv[1])
(out / "libri_other").mkdir(parents=True, exist_ok=True)
files = sorted(
    f
    for f in HfApi().list_repo_files(
        "openslr/librispeech_asr", repo_type="dataset", revision="refs/convert/parquet"
    )
    if f.startswith("other/test/")
)
p = hf_hub_download(
    "openslr/librispeech_asr", files[0], repo_type="dataset", revision="refs/convert/parquet"
)
pf = pq.ParquetFile(p)
n = 150
stride = max(1, pf.metadata.num_rows // n)
rows = []
seen = 0
for b in pf.iter_batches(batch_size=64, columns=["id", "audio", "text"]):
    for r in b.to_pylist():
        if seen % stride == 0 and len(rows) < n:
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            assert sr == 16000
            x = x * (0.5 / max(float(np.abs(x).max()), 1e-6))
            w = out / "libri_other" / f"{r['id']}.wav"
            sf.write(w, x, sr)
            rows.append({"id": r["id"], "wav": str(w), "ref": r["text"], "seconds": len(x) / sr})
        seen += 1
with open(out / "libri_other.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(files[0], len(rows), sum(r["seconds"] for r in rows))
