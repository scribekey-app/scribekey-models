"""The sherpa-onnx route: sherpa_cli.py <sherpa-onnx-offline> <model_dir> <data_dir> <out_dir> <set> [...]

No stable sherpa-onnx release reads TinyASR yet (support merged 28 and 29 Dec 2026), so this drives a nightly's command
line. It decodes one clip at a time: batch padding changes this model's output.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common.audio import PEAK_LEVEL, RATE, scale_audio

GROUP = 40


def main():
    binary, model, data, out = sys.argv[1], *map(Path, sys.argv[2:5])
    args = [f"--{part}={model}/{part}.int8.onnx" for part in ("encoder", "decoder", "joiner")]
    args += [f"--tokens={model}/tokens.txt", "--num-threads=2"]
    for clip_set in sys.argv[5:]:
        with open(data / f"{clip_set}.jsonl") as f:
            rows = [json.loads(line) for line in f]
        with (
            tempfile.TemporaryDirectory() as tmp,
            open(out / f"tiny-sherpa.{clip_set}.jsonl", "w") as o,
        ):
            for start in range(0, len(rows), GROUP):
                group, wavs = rows[start : start + GROUP], []
                for row in group:
                    audio = scale_audio(sf.read(row["wav"], dtype="float32")[0], PEAK_LEVEL)
                    wavs.append(f"{tmp}/{row['id']}.wav")
                    sf.write(wavs[-1], audio, RATE, subtype="PCM_16")
                p = subprocess.run(
                    [binary, *args, *wavs], capture_output=True, text=True, check=True
                )
                texts = [
                    json.loads(line)["text"].strip()
                    for line in (p.stdout + "\n" + p.stderr).splitlines()
                    if line.startswith('{"lang"')
                ]
                seconds = float(re.search(r"Elapsed seconds: ([\d.]+)", p.stdout + p.stderr)[1])
                for row, text in zip(group, texts, strict=True):
                    o.write(
                        json.dumps(
                            {"id": row["id"], "hyp": text, "decodeSeconds": seconds / len(group)}
                        )
                        + "\n"
                    )


if __name__ == "__main__":
    main()
