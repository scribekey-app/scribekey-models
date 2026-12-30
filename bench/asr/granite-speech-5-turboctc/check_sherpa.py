"""Decode one clip set with the sherpa-onnx packaging and compare with the ONNX Runtime run.

check_sherpa.py <package_dir> <set> <data_dir> <ort_out_dir>
"""

import json
import sys
from pathlib import Path

import sherpa_onnx
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fleurs"))
import measure

package, clip_set, data, ort_out = (
    Path(sys.argv[1]),
    sys.argv[2],
    Path(sys.argv[3]),
    Path(sys.argv[4]),
)
rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
    model=str(package / "model.int8.onnx"),
    tokens=str(package / "tokens.txt"),
    num_threads=measure.THREADS,
)
rows = [json.loads(line) for line in (data / f"{clip_set}.jsonl").open()]
ort = {
    r["id"]: r["hyp"] for r in map(json.loads, (ort_out / f"granite-int8.{clip_set}.jsonl").open())
}
hyps = []
for row in rows:
    audio = sf.read(row["wav"], dtype="float32")[0]
    texts = []
    for part in measure.segments(audio, measure.MAX_SEGMENT_SECONDS):
        stream = rec.create_stream()
        stream.accept_waveform(16000, part)
        rec.decode_stream(stream)
        texts.append(stream.result.text.strip())
    hyps.append(" ".join(t for t in texts if t))
refs = [r["ref"] for r in rows]
print("identical", sum(h == ort[r["id"]] for h, r in zip(hyps, rows, strict=True)), "of", len(rows))
print(
    "wer sherpa",
    measure.score("en", refs, hyps)[0],
    "ort",
    measure.score("en", refs, [ort[r["id"]] for r in rows])[0],
)
for h, r in [(h, r) for h, r in zip(hyps, rows, strict=True) if h != ort[r["id"]]][:3]:
    print("ort:   ", ort[r["id"]], "\nsherpa:", h)
