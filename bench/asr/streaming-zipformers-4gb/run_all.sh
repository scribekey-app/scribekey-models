#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/tmp/bench-venv/bin/python}"
CACHE="${BENCH_CACHE:-/tmp/bench-cache}"
MAX_CLIPS="${MAX_CLIPS:-100}"

"$PYTHON" "$DIR/verify_metadata.py" --cache-dir "$CACHE" --out "$DIR/results/metadata_check.json"

for model in \
  zipformer-bilingual-zh-en-2023-02-20 \
  zipformer-zh-14M-2023-02-23 \
  zipformer-multi-zh-hans-2023-12-12 \
  zipformer-zh-int8-2025-06-30 \
  zipformer-korean-2024-06-16 \
  zipformer-fr-2023-04-14; do
  "$PYTHON" "$DIR/bench_fleurs.py" \
    --model "$model" \
    --peaks raw 0.5 0.9 \
    --threads 1 \
    --max-clips "$MAX_CLIPS" \
    --cache-dir "$CACHE" \
    --out "$DIR/results/${model}.json"
done

"$PYTHON" "$DIR/bench_host_profile.py" \
  --threads 1 \
  --repeats 3 \
  --cache-dir "$CACHE" \
  --out "$DIR/results/host_profile.json"

"$PYTHON" "$DIR/scorecard.py" --results-dir "$DIR/results"
