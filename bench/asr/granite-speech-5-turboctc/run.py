"""Granite Speech 5.0 470M TurboCTC (community int8 ONNX) over one clip set, 2 CPU threads.

    run.py <set> <data_dir> <out_dir> <model_dir>

Model: qwertz92/granite-speech-5.0-470m-turboctc-multilingual-onnx@208430c2. The front end is the
one documented in litert-community/granite-speech-5.0-470m-turboctc. CTC greedy decode.
"""

import json
import sys
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine

clip_set, data, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
transcribe = engine.load(Path(sys.argv[4]))
rows = [json.loads(line) for line in (data / f"{clip_set}.jsonl").open()]
transcribe(sf.read(rows[-1]["wav"], dtype="float32")[0])  # warm-up
out.mkdir(parents=True, exist_ok=True)
with (out / f"granite-int8.{clip_set}.jsonl").open("w") as f:
    for row in rows:
        audio = sf.read(row["wav"], dtype="float32")[0]
        t = time.perf_counter()
        hyp = transcribe(audio)
        dt = time.perf_counter() - t
        f.write(
            json.dumps({"id": row["id"], "hyp": hyp, "decodeSeconds": round(dt, 4), "hints": []})
            + "\n"
        )
