# Streaming & Offline Hotwords Benchmarks

## Streaming `OnlineRecognizer` Hotwords Benchmark (`streaming_hotwords_bench.py`)

Evaluates all three shipped live streaming transducer models in `catalog/speech.yaml` before the
`FeatureId.LiveSpeechHotwords` review deadline (`2027-02-28`):

- `nemotron-3.5-0.6b-560ms` (560 ms chunks, 128-dim features, NeMo transducer)
- `nemotron-en-0.6b` (560 ms chunks, 128-dim features, NeMo transducer)
- `zipformer-en-live` (320 ms chunks, 80-dim features, Zipformer transducer, uppercased hotwords)

Each model is run with `sherpa_onnx.OnlineRecognizer` on **1 CPU thread** (`LIVE_SHERPA_NUM_THREADS = 1`)
with `enable_endpoint_detection=False` and `800 ms` tail silence padding, mirroring
`RuntimeSherpaOnnxProviderFactory.kt` and `SpeechHotwords.kt`.

### What it measures

- **Entity set (340 clips)**: 68 sentences × 5 Piper LibriTTS-R voices (`0, 100, 200, 300, 400`)
  and 117 Dictionary terms from `bench/asr/entities/cases.py` (290 entity-bearing clips + 50
  control clips with no target term).
- **Silence set (20 clips, >= 3 s each)**: 10 digital-zero silence clips and 10 low-level room-tone
  clips (3 s, 4 s, 5 s, 6 s, 8 s) to detect phantom hotword insertions when nobody speaks.
- **Sweep**: `greedy_search` (baseline, 0 hotwords) and `modified_beam_search` at `0`, `20`, and
  `100` hotwords (`MAX_SPEECH_HOTWORDS = 100`, `hotwords_score = 1.5`).
- **Pre-flight checks**: exits non-zero if any required model artifact is missing or if
  `assets/bpe-vocab/<model_id>/bpe.vocab` does not match `<model_dir>/tokens.txt`.
- **Guardrails**: flags any model/condition where:
  1. `p95` active chunk decode time exceeds the model's chunk duration (`560 ms` / `320 ms`),
  2. any silence/room-tone clip emits a listed hotword, or
  3. repeated spoken hotword clips exceed the model's `greedy_search` baseline.

> **Important:** Host CPU latency is a relative screening signal for comparing decoding methods and
> hotword list sizes, not a substitute for Android 4 GB and 6 GB phone budgets.

### Quick start

Run the full sweep across all three live models (downloads pinned catalog artifacts and Piper TTS
into `/tmp/scribekey-hotwords-bench/` on first run):

```bash
uv run --python 3.12 \
  --with sherpa-onnx==2.0.2 --with piper-tts --with numpy --with soundfile \
  --with jiwer --with whisper-normalizer --with pyyaml --with huggingface_hub \
  bench/hotwords/streaming_hotwords_bench.py \
  --compare-baseline bench/hotwords/streaming_hotwords_baseline.json
```

Verify `bpe.vocab` alignment against local model files without running inference:

```bash
python3 bench/hotwords/streaming_hotwords_bench.py \
  --models-dir /path/to/models --no-download --verify-only
```

### Saved baseline

- `streaming_hotwords_baseline.json`: machine-readable baseline summary across all 3 models × 4
  sweep points (340 entity clips + 20 silence clips each).
- `streaming_hotwords_baseline.md`: human-readable Markdown pass/fail table.

## Legacy offline check (`hotword_test.py`)

`hotword_test.py` and `results.txt` are the original 5-sentence offline `parakeet-0.6b-v3` smoke
check retained for reference.
