# Ephemeral Calendar Hotwords — 50-Clip Synthetic Meeting Benchmark

Evaluates per-recording ephemeral calendar hotwords (non-owner attendee names and sanitized
meeting title project terms) merged ahead of the static dictionary inside ScribeKey's
`MAX_SPEECH_HOTWORDS = 100` budget at `HOTWORDS_SCORE = 1.5`.

## Dataset

- **50 clips** across 10 synthetic meetings (`cases.py`: 5 clips per meeting).
- Each meeting defines **5 to 15** ephemeral terms (attendee names + project/title terms), mixing
  spoken and unspoken names across its clips, including 10 negative-control clips with zero meeting
  terms spoken to measure unsaid-attendee false insertions.
- Static dictionary baseline: 75 permanent dictionary entries, keeping total hotwords at or below
  100 (`MAX_SPEECH_HOTWORDS`).

## Acceptance Gates

1. Positive entity recall delta (`ephemeral > baseline`) on both `parakeet-0.6b-v3` (offline
   `modified_beam_search`) and `nemotron-en-0.6b` (live streaming `modified_beam_search`).
2. Unsaid-attendee false insertion rate `< 1.0%` across all 50 clips at `HOTWORDS_SCORE = 1.5`.
3. Live streaming RTF stays within existing real-time targets (`RTF < 1.0`, `RTFx > 1.0x`)
   with both the static dictionary and meeting terms. The runner uses the app's 800 ms live tail.

The runner also accepts the other catalogued live transducers that support beam search.
Use each model’s matched BPE vocabulary. `--mode`, `--clip-offset`, and
`--clip-limit` let a shared host release the inference lock between batches.
Join the JSONL batches in clip order for each mode before scoring. The score
requires all 50 clips in both modes.

## Result, 23 Dec 2026

Recall is with the static dictionary alone, then with the meeting's terms added. No clip gained a name nobody said.

| Model | Recall | Unsaid insertions |
| --- | --- | --- |
| `parakeet-0.6b-v3` | 33.33% to 43.06% | 0 |
| `zipformer-en-live` | 22.22% to 36.11% | 0 |
| `nemotron-en-0.6b` | 34.72% to 54.17% | 0 |

`nemotron-en-0.6b` missed gate 3 (RTF 1.81, then 1.46). The Mac was also running emulators, app builds and
a mutation test at a load average between 20 and 40, and the run with more terms was the faster one, so the
number says how busy the host was. On a quiet host the same model runs at RTF 0.834 greedy and 0.879 with
100 hints ([streaming benchmark](../../hotwords/streaming_hotwords_baseline.md)). Speed on a phone is not
measured here.

## Reproduce

```bash
# 1. Render the 50 clips (macOS `say`, or Linux `--tts piper --piper-model <path.onnx>`)
python -I bench/asr/meeting_hotwords/render.py /tmp/meeting-hotwords-data

# 2. Run offline Parakeet v3 and live Nemotron English at HOTWORDS_SCORE=1.5
python -I bench/asr/meeting_hotwords/run_bench.py \
  --model parakeet-0.6b-v3 \
  --model-dir /path/to/parakeet-0.6b-v3 \
  --bpe-vocab /path/to/parakeet-0.6b-v3.bpe.vocab \
  --manifest /tmp/meeting-hotwords-data/meeting_hotwords.jsonl \
  --out-dir /tmp/meeting-hotwords-results

python -I bench/asr/meeting_hotwords/run_bench.py \
  --model nemotron-en-0.6b \
  --model-dir /path/to/nemotron-en-0.6b \
  --bpe-vocab /path/to/parakeet-unified-0.6b.bpe.vocab \
  --manifest /tmp/meeting-hotwords-data/meeting_hotwords.jsonl \
  --out-dir /tmp/meeting-hotwords-results --threads 1

# 3. Score recall delta, unsaid-attendee false insertions (<1%), and RTF
python -I bench/asr/meeting_hotwords/score.py \
  /tmp/meeting-hotwords-results \
  --out-json /tmp/meeting-hotwords-results/summary.json
```
