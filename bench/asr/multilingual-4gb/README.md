# 4 GB Android Multilingual Speech Benchmark Suite (sherpa-onnx 2.0.2), 2026-12-19

Evaluation of three compact Apache-2.0 multilingual speech candidates on `sherpa-onnx 2.0.2` (CPU-only, `provider="cpu"`) against ScribeKey's three shipped 4 GB Android production baselines (`canary-180m`, `sensevoice-small`, `zipformer-en-live`).

**Scope:** Benchmark design, export verification, FLEURS accuracy/quiet-audio/punctuation evaluation, host memory/latency profiling, license audit, and Android 4 GB test harness only. No catalog entries, guardrails, or app code were modified.

## Executive Scorecard

| Candidate | Mode / Runtime | Disk | Accuracy Gate | Quiet-Audio Gate | License Gate | Host Peak RSS (30.8 s clip) | 4 GB Android PSS / Speed Gate | Overall Verdict |
| --- | --- | ---: | --- | --- | --- | ---: | --- | --- |
| **TranscribePsy2-250M-EU-sub** (`c3f5ba66`) | Offline `nemo_transducer` (INT8 enc/dec + FP32 joiner) | 286.8 MB | **PASS** (EU4 avg 6.10% vs Canary 7.18%; new EU max 11.72% < 12%) | N/A (offline) | **HOLD** (Apache-2.0 vs Tether research/education blog wording) | 1,098.2 MB (vs Canary 765.1 MB) | **PENDING** (4 GB device required; **High PSS Risk**) | **HOLD** |
| **X-ASR-zh-en** (`ce812cc0`) | **Offline** `zipformer2` (NOT streaming) | 167.7 MB | **PASS** (`en@0.5` 7.47% vs 9.63%; `zh@0.5` 9.62% vs 8.05%) | **PASS** (`en@raw` 7.21%, `zh@raw` 9.99%, 0% drop-out vs Zipformer 58.76% / 45% drop-out) | **PASS** (Apache-2.0) | 745.9 MB (vs Zipformer-live 287.0 MB) | **FAIL** live streaming (offline-only export); PSS **PENDING** | **FAIL** (Live) / **CONDITIONAL** (Offline) |
| **Dolphin-Small** (`c8b66895`) | Offline `dolphin_ctc` (needs Android JNI wrapper) | 238.6 MB | **FAIL** (`yue` 21.80% beats SV by 15.93 pp, but `zh` +5.13 pp & `ja` +3.95 pp > +3 pp; `en` 99.96% WER) | N/A (offline) | **PASS** (Apache-2.0) | 813.2 MB (vs SenseVoice 527.1 MB) | **PENDING** (4 GB device required; needs JNI wrapper) | **FAIL** |

### Key Technical Findings

1. **`TranscribePsy2-250M-EU-sub` TDT export requires two non-obvious fixes for `sherpa-onnx 2.0.2`:**
   - **TDT detection metadata:** `sherpa-onnx 2.0.2` (`offline-transducer-nemo-model.cc:224`) enables TDT decoding (`is_tdt_ = 1`) *only* if `encoder.int8.onnx` metadata `url` contains the substring `"tdt"`. Without `#tdt`, `InitJoiner` aborts with `vocab_size: 8203 != output_size: 8208`.
   - **FP32 joiner required:** Dynamically quantizing `joiner.onnx` (either `QInt8` or `QUInt8`) corrupts the 5 TDT duration logits at the end of the 8,208-dim joiner output, producing subword skipping and repetition (e.g., `"dinosaursurs"`, `"slication"`). Keeping `joiner.onnx` in FP32 (+18 MB, 286.8 MB total) produces transcripts identical to full FP32.
   - **High 4 GB memory risk:** Host peak RSS on a 30.8 s clip reached **1,098.2 MB** (+333 MB above `canary-180m`'s 765.1 MB and 2.08x `sensevoice-small`'s 527.1 MB). On-device 4 GB Android PSS testing is mandatory before considering it for Standard-tier devices (`MemoryTier.kt:L3-L26`).
2. **`csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03@ce812cc05d85` is NOT a streaming export:**
   - Its encoder ONNX metadata explicitly declares `comment: non-streaming zipformer2` with inputs `['x', 'x_lens']` (no streaming cache tensors).
   - Loading it in `sherpa_onnx.OnlineRecognizer.from_transducer` aborts with `online-zipformer2-transducer-model.cc:InitEncoder:116 'encoder_dims' does not exist in the metadata`.
   - It **fails** the live streaming gate as packaged. However, in offline mode (`OfflineRecognizer.from_transducer`) it completely eliminates the quiet-audio drop-out bug (`7.21%` raw FLEURS `en_us` WER, `0%` empty clips, `97–100%` punctuated clips vs `zipformer-en-live`'s `58.76%` WER and `45%` empty clips). A true streaming export from `Gilgamesh-J/X-ASR` would be worth re-evaluating if published.
3. **`Dolphin-Small` improves Cantonese dramatically but fails general CJK/English parity and punctuation:**
   - Beats `sensevoice-small` on Cantonese (`yue`) by **15.93 pp** (`21.80%` vs `37.73%` CER), passing the >= 15 pp Cantonese improvement gate.
   - Regresses on Mandarin (`zh`: `13.18%` vs `8.05%`, **+5.13 pp**) and Japanese (`ja`: `11.73%` vs `7.78%`, **+3.95 pp**), failing the <= +3.0 pp gate.
   - Does **not** support English (`99.96%` WER, 70% empty clips).
   - Outputs almost no punctuation on CJK/Southeast Asian languages (`0%` on `yue`/`vi`/`th`, `1–5%` on `ja`/`ko`/`hi`, `13%` on `zh` vs `100%` for `sensevoice-small` on `zh`), though Arabic (`ar`) reached `93%` punctuated clips.

---

## Methodology

Matches `bench/asr/fleurs/measure.py` (Handy / `transcribe.cpp` FLEURS recipe):
- **Runtime:** `sherpa-onnx==2.0.2`, `provider="cpu"`, greedy decoding.
- **Data:** `google/fleurs` test split (parquet conversion), `transcription` reference, 100 evenly strided clips per language (matching `bench/asr/README.md` and `bench/asr/zipformer/README.md`; scripts default to `--max-clips 0` for full splits).
- **Normalization & Metrics:** Whisper `EnglishTextNormalizer` for `en`, `BasicTextNormalizer` otherwise; `jiwer` CER for `zh, yue, ja, ko, th` and WER for all other languages.
- **Decoding:** Offline models use 30 s max segments cut at the quietest 50 ms window; streaming models (`zipformer-en-live`) feed 100 ms chunks with 800 ms tail silence and no endpointing.
- **Baselines:** Shipped 4 GB catalog accuracy baselines come from `bench/asr/fleurs/results/{canary-180m,sensevoice-small,zipformer-en-live}.json` (full FLEURS test splits on `sherpa-onnx 2.0.2`), supplemented by 100-clip quiet-audio (`zipformer-en-live`) and punctuation (`sensevoice-small` `zh`) runs on the exact same clip stride.

---

## 1. TranscribePsy2-250M-EU-sub vs `canary-180m` (European Offline)

Export: `qvac/TranscribePsy2-250M-EU-sub@c3f5ba66eac916473f9ca74b22cacfc292382200` exported via `export_transcribepsy2.py` (`encoder.int8.onnx` QUInt8 255.4 MB + `decoder.int8.onnx` QInt8 8.2 MB + `joiner.onnx` FP32 23.2 MB + `tokens.txt` 92 KB = **286.8 MB**).

| Language | Metric | `canary-180m` (Catalog) | `TranscribePsy2-250M-EU-sub` | Delta (pp) | Punctuated Clips | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `en` | WER | 5.66% | **6.09%** | +0.43 | 100.0% | Shared EU4 |
| `es` | WER | 6.50% | **4.73%** | -1.77 | 100.0% | Shared EU4 |
| `de` | WER | 7.99% | **5.49%** | -2.50 | 100.0% | Shared EU4 |
| `fr` | WER | 8.55% | **8.08%** | -0.47 | 100.0% | Shared EU4 |
| **EU4 Avg** | **WER** | **7.18%** | **6.10%** | **-1.08** | **100.0%** | **PASS** (<= +1.5 pp) |
| `nl` (new) | WER | — | **6.88%** | — | 100.0% | **PASS** (< 12%) |
| `it` (new) | WER | — | **3.81%** | — | 100.0% | **PASS** (< 12%) |
| `pl` (new) | WER | — | **11.72%** | — | 99.0% | **PASS** (< 12%) |
| `pt` (new) | WER | — | **5.76%** | — | 99.0% | **PASS** (< 12%) |

---

## 2. X-ASR-zh-en Quiet-Audio & Bilingual Evaluation vs `zipformer-en-live` & `sensevoice-small`

Export: `csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03@ce812cc05d858539a68dd42e86f4fd7a9ce1acf0` (**167.7 MB**). Run at 1 CPU thread (`OfflineRecognizer.from_transducer` because `OnlineRecognizer` aborts on missing `encoder_dims` metadata).

| Model | Mode (1T) | Language | Scaling | Metric | Error % | Empty Clips | Punctuated Clips | Host RTF |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `zipformer-en-live` (baseline) | Streaming | `en` | `raw` (unnormalized) | WER | **58.76%** | **45 / 100** | 0.0% | 0.177 |
| `zipformer-en-live` (baseline) | Streaming | `en` | `peak 0.5` | WER | 9.88% (full: 9.63%) | 0 / 100 | 0.0% | 0.148 |
| `zipformer-en-live` (baseline) | Streaming | `en` | `peak 0.9` | WER | 9.12% | 0 / 100 | 0.0% | 0.147 |
| `X-ASR-zh-en` (candidate) | **Offline** | `en` | `raw` (unnormalized) | WER | **7.21%** | **0 / 100** | 97.0% | 0.125 |
| `X-ASR-zh-en` (candidate) | **Offline** | `en` | `peak 0.5` | WER | **7.47%** | 0 / 100 | 100.0% | 0.086 |
| `X-ASR-zh-en` (candidate) | **Offline** | `en` | `peak 0.9` | WER | **7.47%** | 0 / 100 | 100.0% | 0.086 |
| `X-ASR-zh-en` (candidate) | **Offline** | `zh` | `raw` (unnormalized) | CER | **9.99%** | **0 / 100** | 99.0% | 0.119 |
| `X-ASR-zh-en` (candidate) | **Offline** | `zh` | `peak 0.5` | CER | **9.62%** | 0 / 100 | 99.0% | 0.089 |
| `X-ASR-zh-en` (candidate) | **Offline** | `zh` | `peak 0.9` | CER | **9.68%** | 0 / 100 | 99.0% | 0.088 |

- **Quiet-audio & accuracy gate:** **PASS** (`en@0.5` 7.47% vs 9.63% [-2.16 pp]; `zh@0.5` 9.62% vs `sensevoice-small` 8.05% [+1.57 pp <= +2.0 pp]; raw quiet error 7.21% / 9.99% << 25%, 0 drop-outs).
- **Live streaming gate:** **FAIL** (export is non-streaming `zipformer2`, cannot run 100 ms streaming chunks in `OnlineRecognizer`).

---

## 3. Dolphin-Small vs `sensevoice-small` (Eastern Languages & Punctuation Gap)

Export: `csukuangfj/sherpa-onnx-dolphin-small-ctc-multi-lang-int8-2025-04-02@c8b6689509acfcd744c04e5e169164f9ac4cae32` (**238.6 MB**).

| Language | Metric | `sensevoice-small` (Catalog) | `Dolphin-Small` | Delta (pp) | Punctuated Clips | Punct / 100 chars | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `yue` | CER | 37.73% | **21.80%** | **-15.93** | 0.0% | 0.00 | **PASS** (beats by >= 15 pp) |
| `zh` | CER | 8.05% (100-clip: 8.46%, 100% punct) | **13.18%** | **+5.13** | 13.0% | 0.27 | **FAIL** (> +3.0 pp) |
| `ja` | CER | 7.78% | **11.73%** | **+3.95** | 1.0% | 0.02 | **FAIL** (> +3.0 pp) |
| `ko` | CER | 8.51% | **10.36%** | +1.85 | 5.0% | 0.07 | PASS (<= +3.0 pp) |
| `en` | WER | 7.50% | **99.96%** | +92.46 | 24.0% (70 empty) | 3.74 | Unsupported |
| `ar` (Eastern) | WER | — | **32.43%** | — | 93.0% | 1.15 | Measured |
| `hi` (Eastern) | WER | — | **27.47%** | — | 3.0% | 0.03 | Measured |
| `vi` (Eastern) | WER | — | **22.10%** | — | 0.0% | 0.00 | Measured |
| `th` (Eastern) | CER | — | **13.11%** | — | 0.0% | 0.00 | Measured |
| `id` (Eastern) | WER | — | **17.37%** | — | 21.0% | 0.24 | Measured |

---

## 4. Host Memory & Speed Profile (30.78 s Clip) and 4 GB Android Gate Status

Measured in isolated fresh processes (`bench_host_profile.py`) on Linux x86_64 (4-core Intel Xeon 2.30 GHz, `sherpa-onnx 2.0.2`, `provider="cpu"`, 3 repeats). Each RSS includes ~60–70 MB Python/runtime overhead.

| Model | Role | Threads | Disk | Cold Load | Idle RSS (post-load) | Peak RSS (30.8 s) | Host RTF | Host RTFx |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zipformer-en-live` | Baseline (Live) | 1 | 180.1 MB | 2.30 s | 280.0 MB | **287.0 MB** | 0.138 | 7.23x |
| `sensevoice-small` | Baseline (Offline) | 2 / 4 | 228.5 MB | 1.87 s | 391.0 MB | **527.1 MB** | 0.091 / 0.056 | 11.0x / 17.8x |
| `canary-180m` | Baseline (Offline) | 2 / 4 | 197.6 MB | 1.96 s | 335.9 MB | **765.1 MB** | 0.471 / 0.282 | 2.12x / 3.55x |
| `TranscribePsy2-250M-EU-sub` | Candidate (Offline) | 2 / 4 | 286.8 MB | 3.00–5.13 s | 468.1 MB | **1,098.2 MB** | 0.150 / 0.086 | 6.65x / 11.7x |
| `X-ASR-zh-en` | Candidate (Offline) | 1 / 2 / 4 | 167.7 MB | 4.02–4.51 s | 313.8 MB | **745.9 MB** | 0.122 / 0.073 / 0.055 | 8.18x / 13.8x / 18.1x |
| `Dolphin-Small` | Candidate (Offline) | 2 / 4 | 238.6 MB | **1.11 s** | 395.6 MB | **813.2 MB** | 0.153 / 0.091 | 6.52x / 11.1x |

### Physical 4 GB Android Device Status: PENDING
No physical 4 GB Android device (`MemoryTier.Standard`, 3–5 GB advertised RAM) is attached to this Linux sandbox (`adb devices` empty). On-device peak PSS (< 500 MB gate vs the 600 MB budget where `parakeet-110m` failed at 766–830 MB PSS in `MeasuredMemoryFloors.kt:L7-L15`), cold load time (<= 4.0 s), and ARM CPU RTF (<= 0.35 offline / < 0.70 streaming) remain **PENDING** until `./android_4gb_bench.sh` is executed on a 4 GB phone (e.g., Galaxy S8 `SM-G950F`, following `scribekey/docs/research/2026-10-09-galaxy-s8-low-end-audit.md`).

Host RSS ratios indicate:
- `TranscribePsy2-250M-EU-sub` (1,098 MB host RSS, +43% over `canary-180m`) is **high risk** to exceed 500 MB PSS on 4 GB Android without chunking/arena tuning.
- `Dolphin-Small` (813 MB host RSS, +54% over `sensevoice-small`) is **moderate-to-high risk**.
- `X-ASR-zh-en` (746 MB host RSS as offline full-clip decode vs 287 MB for streaming `zipformer-en-live`) reflects full-utterance encoder activation memory.

---

## 5. License Clearance & Excluded Candidates

| Model | Source & Revision | Declared License | Verdict | Details |
| --- | --- | --- | --- | --- |
| `TranscribePsy2-250M-EU-sub` | `qvac/TranscribePsy2-250M-EU-sub@c3f5ba66eac9` | Apache-2.0 | **HOLD (Legal review required)** | HF model card & README state Tether Data, S.A. de C.V. licenses the weights under Apache-2.0 (derived from `nvidia/parakeet-tdt-0.6b-v3` CC-BY-4.0; relabeled with Nemotron-3.5 OpenMDW-1.1 and Whisper CC-BY-4.0). However, the Tether release blog (`huggingface.co/blog/qvac/transcribepsy2`) states *"These models are intended to support researchers and for educational purposes."* Requires legal confirmation that Apache-2.0 governs commercial redistribution in ScribeKey before promotion. |
| `X-ASR-zh-en` | `csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03@ce812cc05d85` (upstream `Gilgamesh-J/X-ASR`) | Apache-2.0 | **PASS** | Upstream repository ships a standard Apache-2.0 `LICENSE` file with no non-commercial restrictions. (Note: the HF export repo omits the HF `license:` YAML tag, so catalog provenance should link the upstream `LICENSE`.) |
| `Dolphin-Small` | `csukuangfj/sherpa-onnx-dolphin-small-ctc-multi-lang-int8-2025-04-02@c8b6689509ac` (upstream `DataoceanAI/Dolphin`) | Apache-2.0 | **PASS** | Both upstream `DataoceanAI/Dolphin` and the sherpa-onnx export repo declare standard Apache-2.0. |
| Moonshine v2 non-English (`csukuangfj2/sherpa-onnx-moonshine-*-quantized-2026-02-27`) | `moonshine-ai/moonshine` `LICENSE` | Moonshine Community License | **EXCLUDED** | Upstream `LICENSE` restricts non-English Moonshine v2 models to non-commercial use. MIT Moonshine Streaming models lack runtime support in `sherpa-onnx 2.0.2`. |
| Multilingual Streaming Zipformer (`csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10`) | `csukuangfj/...` | None (no SPDX) | **EXCLUDED** | Upstream lacks an SPDX license; commercial redistribution rights cannot be verified. |

---

## 6. Guardrail & Android Integration Notes (Documentation Only)

### Guardrail condition for punctuated `zipformer_transducer`
`src/scribekey_models/guardrails.py:L110-L119` currently hardcodes external English punctuation files (`punct-model.int8.onnx` and `punct-bpe.vocab`) in `REQUIRED_FILES_BY_RUNTIME["zipformer_transducer"]`. If a future streaming `zipformer_transducer` model with built-in punctuation (`supportsPunctuation: true`) passes all gates:
- Split `zipformer_transducer` required files into base transducer files (`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`) plus conditional external punctuation files required **only when** `not model.get("supportsPunctuation", False)` (and mirror the check in `SherpaPunctuation.kt` so the app skips English post-punctuation when the model self-punctuates).

### Guardrail note for `nemo_transducer` FP32 joiner
`src/scribekey_models/guardrails.py:L90-L95` currently requires `joiner.int8.onnx` for `nemo_transducer`. Because `TranscribePsy2-250M-EU-sub` TDT corrupts duration logits when `joiner.onnx` is dynamically quantized, promoting it would require allowing `joiner.onnx` (FP32) as an alternative to `joiner.int8.onnx` in `nemo_transducer` validation and `SherpaOfflineRecognizerConfig.kt`.

### Prototype Android JNI wrapper for `dolphin` (on-device testing only)
`sherpa-onnx 2.0.2` already compiles `SherpaOnnxOfflineDolphinModelConfig` in `sherpa-onnx/c-api/c-api.h`, whereas `SherpaOnnxModelConfig.kt:L39-L50` only wires `nemo_transducer` and `zipformer_transducer`. For on-device 4 GB PSS testing of `Dolphin-Small`, a test-only prototype wrapper needs:
1. `OfflineDolphinModelConfig(model = "$modelDir/model.int8.onnx")` passed into `OfflineModelConfig(dolphin = ..., tokens = "$modelDir/tokens.txt", numThreads = threads, provider = "cpu")`.
2. `OfflineRecognizer` creation using that `OfflineModelConfig` inside `SherpaThreadBenchmarkTest` (no production catalog or UI wiring required).

---

## Reproduce

```bash
uv venv --python 3.12 /tmp/bench-venv
uv pip install --python /tmp/bench-venv/bin/python -r bench/asr/multilingual-4gb/requirements.txt

# 1. Export TranscribePsy2-250M-EU-sub (requires NeMo + CPU PyTorch + onnx + onnxruntime)
python bench/asr/multilingual-4gb/export_transcribepsy2.py \
  --nemo /tmp/bench-cache/nemo/transcribepsy2/TranscribePsy2-250M-EU-sub.nemo \
  --out-dir /tmp/bench-cache/models/transcribepsy2-250m-eu-int8

# 2. Run FLEURS + host profiler + scorecard (set MAX_CLIPS=0 for full FLEURS test splits)
MAX_CLIPS=100 bench/asr/multilingual-4gb/run_all.sh

# 3. Run on a physical 4 GB Android phone over adb
DEVICE_SERIAL=<serial> WAV=/tmp/bench-cache/profile_22s.wav \
  bench/asr/multilingual-4gb/android_4gb_bench.sh ./android-4gb-results
```
