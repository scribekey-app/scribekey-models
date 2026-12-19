# Multilingual punctuation benchmark on Omnilingual CTC transcripts

Offline evaluation harness measuring Apache-2.0 multilingual and `zh+en` punctuation/truecasing
models on noisy `omnilingual-asr-300m` CTC hypotheses across 9 scripts (`en`, `es`, `de`, `zh`,
`ja`, `hi`, `ar`, `el`, `ru`).

This harness is an offline screen for mobile feasibility before any catalogue, runtime, or app
wiring change. Production apps (`SherpaPunctuation.kt`, `SherpaSpeech.swift`), `catalog/`,
`generated/`, and shipped `2026.12.1` release channels stay unchanged.

Results and pass-gate verdict: [`results/report.md`](results/report.md) and
[`results/summary.json`](results/summary.json).

## Systems

| Model ID | Artefact | Size | Licence | Runtime | Languages |
| --- | --- | --- | --- | --- | --- |
| `baseline-unpunctuated` | Raw `omnilingual-asr-300m` CTC output | 0 MB | Apache-2.0 | `sherpa-onnx 2.0.2` | All 9 |
| `horizon-mmbert-small-int8` | `Horizon-Labs/multilingual-punctuation-truecase-small@7659418d` `onnx/model_quantized.onnx` | 268.43 MB | Apache-2.0 | Direct `onnxruntime` + `tokenizers` (2 threads) | All 9 (88 total) |
| `sherpa-ct-transformer-zh-en-int8` | `k2-fsa/sherpa-onnx` `sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2` | 64.72 MB archive (68.3 MB ONNX) | Apache-2.0 | `sherpa-onnx 2.0.2` `OfflinePunctuation` (2 threads) | `en`, `zh` |
| `sherpa-online-punct-en-int8` | `k2-fsa/sherpa-onnx` `sherpa-onnx-online-punct-en-2024-08-06.tar.bz2` | 7.49 MB archive (7.7 MB ONNX+vocab) | Apache-2.0 | `sherpa-onnx 2.0.2` `OnlinePunctuation` (2 threads) | `en` |

`1-800-BAD-CODE/xlm-roberta_punctuation_fullstop_truecase` (1.11 GB FP32, no official INT8 ONNX
export) and `fullstop-punctuation-multilang-large` (2.24 GB FP32, 4 languages) are excluded as
infeasible for mobile RAM budgets and below `horizon-mmbert-small-int8` on published accuracy.

## Reproduce

```bash
uv venv --python 3.12 /tmp/punct-venv
uv pip install --python /tmp/punct-venv/bin/python -r bench/punctuation/requirements.txt

# 1. Generate 50-clip even-stride noisy CTC slices across all 9 scripts (450 clips total).
#    Pass --clips-per-lang 0 to run the entire FLEURS test split.
/tmp/punct-venv/bin/python bench/punctuation/generate_slice.py --clips-per-lang 50

# 2. Evaluate punctuation F1, truecasing accuracy, word-alteration rate, and 30 s latency (2 threads).
/tmp/punct-venv/bin/python bench/punctuation/evaluate.py --threads 2

# 3. Profile isolated host PSS/RSS deltas beside omnilingual-asr-300m (2 threads).
/tmp/punct-venv/bin/python bench/punctuation/profile_memory.py --threads 2

# 4. On a connected 4 GB or 6 GB Android phone, record on-device PSS via ADB:
./bench/punctuation/profile_android.sh pixel-4gb app.scribekey
```

Raw FLEURS slices and downloaded model binaries are stored under `$BENCH_CACHE` (default
`/tmp/scribekey-punct-bench`) and are not committed.

## Methodology

- **Noisy CTC slice**: `generate_slice.py` reuses `bench/asr/fleurs/measure.py` (exact catalogue
  SHA-256 export of `omnilingual-asr-300m`, 0.5 peak audio normalisation, 30 s offline segmenting,
  `sherpa-onnx 2.0.2`). Each raw hypothesis is paired with FLEURS `raw_transcription` (punctuated
  and cased reference) and `transcription` (normalised WER/CER reference).
- **Alignment on noisy ASR outputs**: `metrics.py` aligns normalized word tokens (or character
  units for `zh` and `ja`) between the punctuated hypothesis and `raw_transcription` via
  `difflib.SequenceMatcher`, scoring punctuation F1 and truecasing only on matched spans so ASR
  substitutions/deletions do not corrupt punctuation metrics.
- **Script-specific marks**: Canonical classes (`. , ? : -`) map script-native marks (`。，？：——`
  for CJK, `।` for Devanagari, `، ؟` for Arabic, `;` for Greek questions), while
  `nativeScriptMarkRate` separately verifies that models render native marks rather than ASCII
  fallbacks.
- **Word-alteration rate**: Compares the punctuation-stripped, case-folded character stream of the
  *raw* CTC hypothesis against the *punctuated* output. ScribeKey's fidelity gate requires **0.0%**
  word alteration.
- **Host vs Android numbers**: Host x86_64 Linux 2-thread latency and PSS deltas rank candidates
  and reveal runtime overhead (such as duplicate `libonnxruntime` loading). They do not replace
  physical 4 GB and 6 GB Android phone profiling via `profile_android.sh`.
