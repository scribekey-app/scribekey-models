"""Write a clip list for bench.c: clips.py <data_dir> <set> <out.tsv> [--hints | --unrelated]

--hints adds the 30-term Dictionary list bench/asr/cohere-transcribe-2 gives every engine (the clip's own
terms plus seeded fillers). --unrelated adds 30 terms to speech that holds none of them. Both go in the
context's title slot, space-separated, which the library weighs highest.
"""

import json
import random
import sys
from pathlib import Path

ASR_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ASR_ROOT), str(ASR_ROOT / "entities")]

import cases
from _common.scoring import HINTS_COUNT, hint_list


def main():
    data, clip_set, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    with open(data / f"{clip_set}.jsonl") as f, open(out, "w") as o:
        for row in map(json.loads, f):
            terms = []
            if "--hints" in sys.argv:
                terms = hint_list(row, cases.DICTIONARY)
            elif "--unrelated" in sys.argv:
                terms = random.Random(row["id"]).sample(list(cases.DICTIONARY), HINTS_COUNT)
            o.write(f"{row['id']}\t{row['wav']}\t{' '.join(terms)}\n")


if __name__ == "__main__":
    main()
