"""Granite on FLEURS test splits, loaded, segmented and scored as bench/asr/fleurs does.

fleurs.py <model_dir> <results.json> <language>...
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine
import measure

transcribe = engine.load(Path(sys.argv[1]))
dest = Path(sys.argv[2])
result = json.loads(dest.read_text()) if dest.exists() else {}
for language in sys.argv[3:]:
    rows = measure.fleurs_test(language)
    hyps = [transcribe(audio) for _, audio, _ in rows]
    error, clips = measure.score(language, [r for _, _, r in rows], hyps)
    result[language] = {
        "metric": "cer" if language in measure.CER else "wer",
        "errorPercent": error,
        "clips": clips,
    }
    print(language, result[language], flush=True)
    dest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
