# Streaming & Offline Hotwords Benchmarks

## Streaming `OnlineRecognizer` Hotwords Benchmark (`streaming_hotwords_bench.py`)

Evaluates the live streaming transducer models in `catalog/speech.yaml` before the
`FeatureId.LiveSpeechHotwords` review deadline (`2027-02-28`):

- `nemotron-3.5-0.6b-560ms` (560 ms chunks, 128-dim features, NeMo transducer)
- `nemotron-en-0.6b` (560 ms chunks, 128-dim features, NeMo transducer)
- `zipformer-en-live` (320 ms chunks, 80-dim features, Zipformer transducer, uppercased hotwords)
- `parakeet-unified-0.6b-streaming-560ms` (retired preview, 560 ms chunks, 128-dim features,
  vocabulary shared with offline Parakeet Unified, greedy only in sherpa-onnx 2.0.2)

Each model is run with `sherpa_onnx.OnlineRecognizer` on **1 CPU thread** (`LIVE_SHERPA_NUM_THREADS = 1`)
with `enable_endpoint_detection=False` and `800 ms` tail silence padding, mirroring
`RuntimeSherpaOnnxProviderFactory.kt` and `SpeechHotwords.kt`.

### What it measures

- **Entity set (340 clips)**: 68 sentences × 5 Piper LibriTTS-R voices (`0, 100, 200, 300, 400`)
  and 117 Dictionary terms from `bench/asr/entities/cases.py` (290 entity-bearing clips + 50
  control clips with no target term).
- **Silence set (40 clips, >= 3 s each)**: 10 digital-zero clips and 30 synthetic noise clips
  (3 s, 4 s, 5 s, 6 s, 8 s), spanning about −70 to −40 dBFS RMS.
- **Sweep**: `greedy_search` (baseline, 0 hotwords) and `modified_beam_search` at `0`, `20`, and
  `100` hotwords (`MAX_SPEECH_HOTWORDS = 100`, `hotwords_score = 1.5`).
- **Pre-flight checks**: exits non-zero if any required model artifact is missing or if
  `assets/bpe-vocab/<model_id>/bpe.vocab` does not match `<model_dir>/tokens.txt`.
- **Guardrails**: flags any model/condition where:
  1. `p95` active chunk decode time reaches the model's chunk duration (`560 ms` / `320 ms`),
  2. a silence clip emits a listed hotword or more silence clips emit text than with greedy,
  3. a hinted run gains less than 5 recall points or adds more than 0.5 control WER points, or
  4. repeated spoken hotword clips exceed the model's `greedy_search` baseline.

> **Important:** Host CPU latency is a relative screening signal for comparing decoding methods and
> hotword list sizes, not a substitute for Android 4 GB and 6 GB phone budgets.

### Quick start

Run the full sweep across all four live models (downloads pinned catalog artifacts and Piper TTS
into `/tmp/scribekey-hotwords-bench/` on first run):

```bash
uv run --python 3.12 \
  --with sherpa-onnx==2.0.2 --with piper-tts --with numpy --with soundfile \
  --with jiwer --with whisper-normalizer --with pyyaml --with huggingface_hub \
  python -I bench/hotwords/streaming_hotwords_bench.py \
  --compare-baseline bench/hotwords/streaming_hotwords_baseline.json
```

Verify `bpe.vocab` alignment against local model files without running inference:

```bash
python3 -I bench/hotwords/streaming_hotwords_bench.py \
  --models-dir /path/to/models --no-download --verify-only
```

### Decoder tuning

`--blank-penalty`, `--max-active-paths`, and `--hotwords-score` apply to beam
search. Use a separate `--out-dir` for each setting. To release a shared
machine's inference lock between runs, invoke one `--models` value and one
`--conditions` pair per job, then rebuild the combined summary with `--report-only`.
The combined report compares each beam setting to the greedy run. Use
`--entity-offset 340` for a silence-only screen. For smaller batches, use
`--entity-offset` with `--max-entity-clips` or `--silence-offset` with
`--max-silence-clips` and join raw rows for the same configuration before scoring.

### Saved baseline

- `streaming_hotwords_baseline.json`: machine-readable baseline summary for each model and requested
  sweep point, including unsupported configurations and measurement provenance.
- `streaming_hotwords_baseline.md`: human-readable Markdown pass/fail table.

## Paired recognition fidelity

The [recognition evaluation](../asr/entities/README.md) uses a separate synthetic corpus
and pairs beam search with hints off and on for the same clips.

## Legacy offline check (`hotword_test.py`)

`hotword_test.py` and `results.txt` are the original 5-sentence offline `parakeet-0.6b-v3` smoke
check retained for reference.
