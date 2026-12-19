#!/usr/bin/env bash
# End-to-end reproduction script for the 4 GB Android sherpa-onnx 2.0.2 multilingual benchmark suite.
#
# Defaults to 100 evenly strided FLEURS test clips per language (matching bench/asr/README.md).
# Set MAX_CLIPS=0 to run full FLEURS test splits.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="${BENCH_CACHE:-/tmp/bench-cache}"
MAX_CLIPS="${MAX_CLIPS:-100}"
OUT="$SCRIPT_DIR/results"

mkdir -p "$CACHE/models" "$OUT"

echo "1) Ensure TranscribePsy2-250M-EU-sub int8 ONNX export exists (run export_transcribepsy2.py in NeMo env)"
if [[ ! -f "$CACHE/models/transcribepsy2-250m-eu-int8/encoder.int8.onnx" ]]; then
  echo "Run export_transcribepsy2.py first to create $CACHE/models/transcribepsy2-250m-eu-int8" >&2
  exit 1
fi

echo "2) Run host profiler across baselines and candidates (21-30 s clip)"
python3 "$SCRIPT_DIR/bench_host_profile.py" \
  --models-root "$CACHE/models" \
  --wav "$CACHE/profile_22s.wav" \
  --repeats 3 \
  --out "$OUT/host_profile.json"

echo "3) Run FLEURS quiet-audio & bilingual suite for X-ASR-zh-en and zipformer-en-live (1 thread)"
python3 "$SCRIPT_DIR/bench_fleurs.py" \
  --model x-asr-zh-en --model-dir "$CACHE/models/x-asr-zh-en" \
  --languages en --peaks raw 0.5 0.9 --threads 1 --max-clips "$MAX_CLIPS" \
  --out "$OUT/fleurs_x_asr_en.json"
python3 "$SCRIPT_DIR/bench_fleurs.py" \
  --model x-asr-zh-en --model-dir "$CACHE/models/x-asr-zh-en" \
  --languages zh --peaks raw 0.5 0.9 --threads 1 --max-clips "$MAX_CLIPS" \
  --out "$OUT/fleurs_x_asr_zh.json"
python3 "$SCRIPT_DIR/bench_fleurs.py" \
  --model zipformer-en-live --model-dir "$CACHE/models/zipformer-en-live" \
  --languages en --peaks raw 0.5 0.9 --threads 1 --max-clips "$MAX_CLIPS" \
  --out "$OUT/fleurs_zipformer_en_live_quiet.json"

echo "4) Run FLEURS European suite for TranscribePsy2-250M-EU-sub"
python3 "$SCRIPT_DIR/bench_fleurs.py" \
  --model transcribepsy2 --model-dir "$CACHE/models/transcribepsy2-250m-eu-int8" \
  --languages en es de fr nl it pl pt --peaks 0.5 --threads 4 --max-clips "$MAX_CLIPS" \
  --out "$OUT/fleurs_transcribepsy2_all.json"

echo "5) Run FLEURS Eastern suite for Dolphin-Small"
python3 "$SCRIPT_DIR/bench_fleurs.py" \
  --model dolphin-small --model-dir "$CACHE/models/dolphin-small" \
  --languages zh yue en ja ko ar hi vi th id --peaks 0.5 --threads 4 --max-clips "$MAX_CLIPS" \
  --out "$OUT/fleurs_dolphin_all.json"

echo "6) Run SenseVoice zh punctuation baseline"
python3 "$SCRIPT_DIR/bench_fleurs.py" \
  --model sensevoice-small --model-dir "$CACHE/models/sensevoice-small" \
  --languages zh --peaks 0.5 --threads 4 --max-clips "$MAX_CLIPS" \
  --out "$OUT/fleurs_sensevoice_zh_punct.json"

echo "7) Build consolidated summary.json and scorecard.md"
python3 "$SCRIPT_DIR/scorecard.py"
