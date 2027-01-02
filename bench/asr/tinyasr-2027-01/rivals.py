"""Transcribe clip sets with a catalogue model, set up by fleurs/measure.py as the app sets it up.

rivals.py <model-id> <data_dir> <out_dir> <set> [<set> ...]
"""

import json
import sys
import time
from pathlib import Path

import soundfile as sf

ASR_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ASR_ROOT), str(ASR_ROOT / "fleurs")]

import measure
from _common.audio import PEAK_LEVEL, scale_audio


def main():
    model_id, data, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    model = measure.entry(model_id)
    folder = measure.fetch_model(model)
    live = model["transcriptionMode"] == "CACHE_AWARE_ONLINE"
    rec = measure.online(model, folder) if live else measure.offline(model, folder, "en")
    for clip_set in sys.argv[4:]:
        with (
            open(data / f"{clip_set}.jsonl") as f,
            open(out / f"{model_id}.{clip_set}.jsonl", "w") as o,
        ):
            for row in map(json.loads, f):
                audio = scale_audio(sf.read(row["wav"], dtype="float32")[0], PEAK_LEVEL)
                t = time.perf_counter()
                if live:
                    hyp = measure.transcribe_online(rec, audio)
                else:
                    hyp = measure.transcribe_offline(rec, model, audio)
                dt = round(time.perf_counter() - t, 4)
                o.write(json.dumps({"id": row["id"], "hyp": hyp, "decodeSeconds": dt}) + "\n")


if __name__ == "__main__":
    main()
