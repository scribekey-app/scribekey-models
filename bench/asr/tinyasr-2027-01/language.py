"""FLEURS error in one language: language.py <bench> <model.tzf> <silero.onnx> <language> [<pack's code>]

The clips, normaliser and metric are bench/asr/fleurs's, so the number compares with the catalogue's grades.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf

ASR_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ASR_ROOT), str(ASR_ROOT / "fleurs")]

import measure
from _common.audio import RATE


def main():
    binary, model, vad, language = sys.argv[1:5]
    code = sys.argv[5] if len(sys.argv) > 5 else language
    rows = measure.fleurs_test(language)
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/clips.tsv", "w") as f:
            for i, (_, audio, _) in enumerate(rows):
                sf.write(f"{tmp}/{i}.wav", audio, RATE, subtype="PCM_16")
                f.write(f"{i}\t{tmp}/{i}.wav\t\n")
        run = subprocess.run(
            [binary, model, vad, "file", "2", "0", f"{tmp}/clips.tsv", code],
            capture_output=True,
            text=True,
            check=True,
        )
    hyps = []
    for line in run.stdout.splitlines():
        words = [w for piece in json.loads(line)["events"] for w in piece]
        hyps.append("".join(("" if w.get("join") else " ") + w["text"] for w in words).strip())
    error, clips = measure.score(language, [r[2] for r in rows], hyps)
    print(json.dumps({"language": language, "errorPercent": error, "clips": clips}))


if __name__ == "__main__":
    main()
