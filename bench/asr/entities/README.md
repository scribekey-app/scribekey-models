# Paired recognition fidelity

Run this benchmark alongside the existing entity and [streaming hotword baselines](../../hotwords/README.md).
It uses newly authored text and generated audio under the repository license. Version 1 has 56
clips across 10 utterance families. The `reed` family is assigned to development. All voices,
noise variants and lexical neighbours of a family share the same split. The report shows
development and evaluation separately as well as overall and by synthetic speaker and condition.

eSpeak NG renders English US and UK voices and uses its Polish voice for a native-language
pronunciation of Marek. The Cairns case approximates an en-AU place-name pronunciation with a
phonetic respelling. Its speaker labels identify the underlying US and UK voices. All speech
is synthetic. The interruption is a gap and a brief noise burst between spoken parts. The
room condition adds seeded, low-pass noise. The chunk-crossing clips start the long opening
word after 160 ms so speech crosses the 320 ms and 560 ms feed boundaries. The manifest records
the synthesizer, source type, split, annotations, exact PCM frame count and audio digest.

## Full host qualification replay

Use eSpeak NG **1.52.0** with matching voice data. The bounded result below used Ubuntu
`espeak-ng-data 1.52.0+dfsg-5build1`. Voice data revisions and distro patches can change PCM.
The matrix stages roughly 3 GB of model files and loads one model at a time. Install the
bench-only dependencies in the active virtual environment.

```bash
(
set -eu
mkdir -p "$HOME/.cache"
run_dir="$(mktemp -d "$HOME/.cache/recognition-v1.XXXXXX")"
export UV_PROJECT_ENVIRONMENT="$run_dir/venv"
uv sync --locked --extra dev
uv pip install --python "$run_dir/venv/bin/python" sherpa-onnx==2.0.2 numpy==2.2.6
git show d7973c5c714e1758d16090a6b555e271b327c6fb:catalog/speech.yaml > "$run_dir/speech.yaml"
"$run_dir/venv/bin/python" bench/asr/entities/recognition_fixtures.py "$run_dir/clips"
for model in parakeet-unified-0.6b parakeet-unified-0.6b-streaming-560ms \
             nemotron-en-0.6b nemotron-3.5-0.6b-560ms zipformer-en-live \
             nemotron-en-0.6b-offline nemotron-3.5-0.6b-offline
do
  nice -n 12 "$run_dir/venv/bin/python" bench/hotwords/replay_recognition.py "$model" \
    "$run_dir/clips/manifest.json" "$HOME/.cache/scribekey-recognition-models" \
    "$run_dir/$model.run.json" --catalog "$run_dir/speech.yaml" --download
  "$run_dir/venv/bin/python" bench/asr/entities/score_recognition.py "$run_dir/clips/manifest.json" \
    "$run_dir/$model.run.json" > "$run_dir/$model.summary.json"
done
printf 'Reports in %s\n' "$run_dir"
)
```

Omit `--download` with staged bundles for an entirely offline replay. The four transducer files
are verified against the pinned catalogue sizes and hashes. The runner verifies the BPE
vocabulary against the model's tokens. It uses one CPU thread, one stream per clip, no VAD or
endpoint detection, and no app cleanup. The offline transducer receives the complete waveform.
Streaming feeds 320 ms for Zipformer or 560 ms for NeMo, appends 800 ms of silence, then flushes.
English is the expected language. The runner leaves language selection to the recognizer.

Each supported model runs greedy and modified beam search with hints off, then reuses the beam
recognizer with the fixed list of five hints at bias 1.5 and four active paths. Zipformer receives
uppercase hints. Only beam-off versus beam-on enters the paired summary. The retired streaming
Parakeet Unified export runs greedy only because the [Sherpa 2.0.2 buffered
recognizer](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.2/sherpa-onnx/csrc/online-recognizer-transducer-nemo-parakeet-unified-impl.h#L139-L149)
requires it. Both offline Nemotron routes are listed as unsupported because the catalogue has
no pinned offline exports for them.

## Reading the report

- WER uses case-insensitive words and preserves split and joined forms. It retains number
  spellings and does not apply inverse text normalization. Digit metrics compare the extracted
  digits from numerals and individual spoken digit words, including digits attached to letters.
  The order-only metric is eligible when counts match.
- Entity recall requires a contiguous match. The ordinary-word and split/join checks look for
  the annotated neighbour in the aligned region. `correction_retained` checks the annotated
  suffix using the same word tokenizer as WER. Lost ending flags a truncated prefix or deletion
  of the last reference word.
- Reports with `scorer_revision: 2` also include `correction_reading_retained`. It matches the
  full annotated suffix as ordered, whitespace-delimited tokens, ignoring case and terminal
  periods, question marks and exclamation marks. Standalone English digit words from zero to nine
  match their single-character ASCII numerals. It keeps punctuation inside the suffix, including
  signs and decimal points, and rejects a suffix immediately preceded by `not`, `don't`, or
  `never`. Both correction metrics use one trial per successfully decoded correction clip and
  appear in the per-arm, split and paired summaries.
- Decode errors count against attempted clips and are excluded from text metrics. Empty speech
  and non-speech with text are reported separately. The scorer refuses missing or duplicate
  rows and missing or changed audio. Measured empty results and explicit decode-error rows
  satisfy completeness. Unsupported arms produce no rows.
- Word times use BPE word boundaries. Starts must be finite, monotone and within the original
  audio. Known durations must be finite, nonnegative and fit within the original audio,
  including when the decoder received tail padding. The report counts unknown duration
  separately and records unavailable starts or malformed vectors. Streaming exports here
  expose token starts without durations.
- The paired summary uses only clips eligible in both beam arms for each metric. A win is
  higher recall or correction retention, or a lower error rate. Intervals are descriptive
  95% percentile bootstrap intervals over utterance families (1,000 draws, fixed seed). They
  are omitted for fewer than two eligible families. These small correlated groups cannot
  establish population accuracy or accent coverage.
- Latencies cover per-clip recognizer calls excluding model loading and WAV reads. The streaming
  report includes active chunk decode latency. Peak RSS is the process high-water mark across
  all arms for that model. The report identifies the engine, export, route and host.

```bash
.venv/bin/pytest -q tests/test_paired_recognition.py
```

For a bounded check, add `--groups vale correction chunk quiet digits boundary` to replay.
The scorer requires every clip in every selected group for each supported arm.

Rescoring the saved synthetic offline Parakeet Unified run after its original evaluation
produced 2/6 exact and 6/6 reading-equivalent corrections in each arm (greedy, beam off and beam
on). The four changed readings end in `set it to 5` where the annotation reads `set it to five`.
The arms share the same six evaluation clips. The original evaluation used the exact metric.

## Bounded Zipformer host result

Linux x86_64, Intel i5-13500, Sherpa ONNX and core 2.0.2. The pinned Zipformer revision was
`9a65b6ea94c311ca770c2bf895b30f456a22d703`. Six evaluation groups contributed 34 clips and
86.14 seconds of audio. Three arms completed all 102 attempts. Two independent renders produced
the same manifest SHA-256, `a8ad67db55b7d1ba05d812465655ea12446167fe18b57f5f8342591856dc8f5c`.

| Metric | Greedy | Beam off | Beam on |
|---|---:|---:|---:|
| Word errors / reference words | 127/176 | 127/176 | 129/176 |
| Entity recall | 0/4 | 0/4 | 0/4 |
| Ordinary-word substitutions to hint | 0/4 | 0/4 | 0/4 |
| Split or join swaps | 1/8 | 1/8 | 2/8 |
| Digit sequence errors | 12/12 | 12/12 | 12/12 |
| Digit multiplicity errors | 12/12 | 12/12 | 12/12 |
| Final correction retained | 0/6 | 0/6 | 0/6 |
| Lost ending | 3/32 | 0/32 | 0/32 |
| Empty speech result | 3/32 | 0/32 | 0/32 |
| Decode errors | 0/34 | 0/34 | 0/34 |
| Non-speech with text | 0/2 | 1/2 | 1/2 |
| Word starts outside valid bounds or order | 11/123 | 13/137 | 13/135 |
| Words with unknown duration | 123/123 | 137/137 | 135/135 |
| Per-clip recognizer latency p50 / p95 (ms) | 640 / 1,583 | 1,301 / 3,186 | 707 / 3,135 |
| Active chunk decode p95 (ms) | 246 | 664 | 486 |

Peak process RSS was 511 MiB. Both beam arms exceeded the 320 ms chunk budget on this shared
host under load. Digit order conditional on matching multiplicity had zero eligible clips.
The overall paired WER had 0 wins, 1 loss and 31 ties. The pooled delta was +1.14 percentage
points (descriptive 95% interval 0.00 to +3.33 points across five speech families).
The loss was a split/join swap in the UK synthetic voice under room noise.

| Voice | Condition | Word errors off | Word errors on | Wins / losses / ties |
|---|---|---:|---:|---:|
| UK | Chunk crossing | 2/3 | 2/3 | 0 / 0 / 1 |
| UK | Clean | 25/38 | 25/38 | 0 / 0 / 7 |
| UK | Interruption | 5/9 | 5/9 | 0 / 0 / 1 |
| UK | Room | 24/38 | 26/38 | 0 / 1 / 6 |
| US | Chunk crossing | 3/3 | 3/3 | 0 / 0 / 1 |
| US | Clean | 32/38 | 32/38 | 0 / 0 / 7 |
| US | Interruption | 6/9 | 6/9 | 0 / 0 / 1 |
| US | Room | 30/38 | 30/38 | 0 / 0 / 7 |

Still unmeasured here are both pinned Parakeet Unified routes, both pinned streaming Nemotron
versions, the remaining 22 Zipformer clips, and device behavior. Recorded speakers, including
native en-AU speakers, remain outside this synthetic smoke run.
