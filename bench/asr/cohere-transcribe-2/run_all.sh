#!/bin/zsh
# Every run this bench reports, one at a time so the speed figures do not share the CPU.
# Peak memory is /usr/bin/time -l's maximum resident set size, in <out>/<run>.time.
set -u
HERE=${0:A:h}
B=${BENCH_ROOT:-/Volumes/MacDev/scribekey-bench/cohere}
OUT=${1:-$B/out}
PY=$B/.venv/bin/python
export BENCH_CACHE=${BENCH_CACHE:-/Volumes/MacDev/scribekey-bench/fleurs-cache} HF_HOME=${HF_HOME:-/Volumes/MacDev/scribekey-bench/hf} TMPDIR=$B/tmp
mkdir -p $OUT $TMPDIR
run() {  # run <system> <set> [--hints]
  local tag=$1${3:+ +hints}.$2
  tag=${tag// /}
  [[ -s $OUT/$tag.jsonl && -s $OUT/$tag.time ]] && return
  echo "$(date +%T) $tag"
  /usr/bin/time -l $PY $HERE/run.py $1 $2 $B/data $OUT $@[3,-1] > $OUT/$tag.log 2> $OUT/$tag.time || echo "FAILED $tag"
  if [[ $1 == rumble-q* ]]; then grep -E "maximum resident|real" $TMPDIR/$1.server.log > $OUT/$tag.server.time; fi
}
for set in fleurs_en libri_other entities; do
  for sys in parakeet-unified nano-sherpa-int8 rumble-sherpa-int8; do run $sys $set; done
done
# llama.cpp on 2 CPU threads runs near real time, so the GGUF files get every fourth FLEURS clip.
for sys in rumble-q8 rumble-q5; do run $sys fleurs_en_sub; done
for sys in parakeet-unified rumble-sherpa-int8 qwen3-asr; do run $sys entities --hints; done
run qwen3-asr entities
for set in entities fleurs_en libri_other; do run nano-hf $set; done
run nano-hf entities --hints
for set in entities fleurs_en libri_other; do run t2-hf $set; done
run t2-hf entities --hints
echo "$(date +%T) DONE"
