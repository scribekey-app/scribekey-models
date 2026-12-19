# Multilingual Punctuation Benchmark on Omnilingual CTC Transcripts

- **Date**: 2026-12-19
- **ASR baseline**: `omnilingual-asr-300m` (`csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12@6fc542a3`, `sherpa-onnx 2.0.2`, offline 30 s segmenting, 0.5 peak scaling)
- **Dataset**: Deterministic 50-clip even-stride FLEURS test slice per language across 9 scripts (450 clips, 5,112 s total audio, spanning 11.4%–38.7% mean clip WER/CER)
- **Host environment**: Linux x86_64, 4 vCPU, **2 CPU threads** for all punctuation and co-resident memory measurements

## Executive verdict & Pass Gates

| Candidate | Scripts | Mean Punct F1 | Mean Truecase Acc (cased) | Word-Alteration Rate | Host 30 s Latency (p50 / p95) | Host Load Time | Co-resident PSS Delta vs ASR | 4 GB Gate (<=250 MB) | 6 GB Gate (<=450 MB) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline-unpunctuated` | All 9 | 0.000 | 86.55% | 0.00% (0/450) | 0.0 / 0.0 ms | 0 ms | 0.0 MB (985.2 MB base) | — | — | Baseline |
| `horizon-mmbert-small-int8` | All 9 (88 total) | **0.789** | **98.49%** | **0.00%** (0/450) | 96.4 / 162.5 ms | 4,571 ms | **+435.4 MB** (1,420.6 MB total) | **FAIL** | **PASS (tight)** | **CONDITIONAL_6GB_ONLY** |
| `sherpa-ct-transformer-zh-en-int8` | `en`, `zh` only | **0.795** | 89.95% (`en` only) | **0.00%** (0/100) | 39.1 / 77.6 ms | 420 ms | **+79.3 MB** (1,064.5 MB total) | **PASS** | **PASS** | **NO_GO (English fullwidth + no truecasing; zh-only viable)** |
| `sherpa-online-punct-en-int8` | `en` only | 0.580 | 96.69% | **0.00%** (0/50) | 17.2 / 19.8 ms | 56 ms | **+5.7 MB** (990.9 MB total) | **PASS** | **PASS** | **NO_GO for multilingual (en baseline only)** |

### Defined Go / No-Go Pass Gates

Before promoting any punctuator to Android app wiring or catalogue inclusion, a candidate must pass:

1. **Zero word-alteration rate (`0.00%`)**: Must never insert, delete, or rewrite spoken words compared to the raw CTC hypothesis. All three candidates passed at `0.00%` across all evaluated utterances.
2. **Quality floor**: Mean punctuation F1 >= `0.55` across target languages and mean truecasing accuracy >= `85%` (with clear uplift over lowercase baseline on cased scripts).
3. **Latency budget (30 s utterance, 2 CPU threads)**: <= `1,500 ms` on host CPU and <= `2,000 ms` on target Android phone CPU. All candidates pass host latency easily (`17–162 ms`).
4. **RAM headroom (co-resident beside `omnilingual-asr-300m`, which has a 4,096 MB catalog RAM floor and 985.2 MB host PSS)**:
   - **4 GB phone gate**: Peak PSS delta <= `250 MB` co-resident.
   - **6 GB phone gate**: Peak PSS delta <= `450 MB` co-resident.
5. **Shipped-entry safety**: Never add punctuation files to an already shipped speech entry (`SherpaPunctuation.kt:L16-L18` warns that adding files breaks readiness checks on existing installs). Any future integration must either load a standalone punctuator asset or ship a new model entry.

### Key Decision Findings

1. **`horizon-mmbert-small-int8` is the only candidate that solves multilingual punctuation + truecasing**, achieving **0.742–0.872 Punct F1** and **97.6%–99.1% Truecase Accuracy** across all 9 scripts with **0.00% word alteration** and fast per-utterance inference (`75–161 ms` for 30 s utterances).
2. **However, `horizon-mmbert-small-int8` is too heavy to hold co-resident on 4 GB phones**: It adds **+435.4 MB PSS** (+461.5 MB Peak RSS) beside `omnilingual-asr-300m` (total **1,420.6 MB PSS**) and takes **4.57 s** to initialize on 2 host CPU threads. It **fails the 4 GB RAM gate** and sits right under the 450 MB ceiling for **6 GB+ phones only** (`CONDITIONAL_6GB_ONLY`).
3. **Duplicate runtime overhead (`libonnxruntime.so` + tokenizer)**: Importing standalone `onnxruntime` + `tokenizers` alongside `sherpa-onnx 2.0.2` (which bundles its own ONNX Runtime) adds **+20.8 MB PSS** before loading any weights. On Android, wiring `horizon-mmbert-small-int8` outside `sherpa-onnx` would either require shipping a second `libonnxruntime.so` + Rust/Kotlin WordPiece/BPE tokenizer or adding ModernBERT token-classification support upstream in `sherpa-onnx`.
4. **`sherpa-ct-transformer-zh-en-int8` has an unexpected English rendering defect**: Although it fits 4 GB phones cleanly (**+79.3 MB PSS**, native `sherpa-onnx 2.0.2`, `0.840` canonical `en` Punct F1, `0.750` `zh` Punct F1), **it emits fullwidth Chinese marks (`，`, `。`) with no trailing space on English text and performs no truecasing** (`however，due to the slow communication channels，styles in the west...。`). It is unsuitable for English without post-processing + a separate truecaser, and it covers only `zh` + `en`.
5. **Physical Android profiling is still required before any 6 GB promotion**: Host Linux x86_64 PSS and latency rank candidates reliably, but physical 4 GB and 6 GB Android ARM64 devices were not attached in this sandbox. Next step before any app change is running `./bench/punctuation/profile_android.sh` on a 4 GB and a 6 GB phone to confirm ARM64 `dumpsys meminfo` PSS delta and cold-start load time.

---

## 1. Noisy FLEURS CTC Slice (9 Scripts)

Generated with `bench/punctuation/generate_slice.py --clips-per-lang 50` using `omnilingual-asr-300m` (`sherpa-onnx 2.0.2`):

| Lang | Script | Clips | Audio (s) | Mean Clip Duration (s) | Metric | Slice Mean Error (%) | Full FLEURS Ref Error (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | Latin | 50 | 454.1 | 9.08 | WER | 19.06 | 19.06 |
| `es` | Latin | 50 | 619.4 | 12.39 | WER | 11.42 | 11.24 |
| `de` | Latin | 50 | 684.0 | 13.68 | WER | 18.08 | 17.22 |
| `zh` | Han (CJK) | 50 | 540.3 | 10.81 | CER | 16.95 | 20.53 |
| `ja` | Kana/Kanji | 50 | 635.2 | 12.70 | CER | 22.02 | 22.10 |
| `hi` | Devanagari | 50 | 552.4 | 11.05 | WER | 16.70 | 20.40 |
| `ar` | Arabic | 50 | 520.3 | 10.41 | WER | 24.62 | 23.26 |
| `el` | Greek | 50 | 482.3 | 9.65 | WER | 38.72 | 39.07 |
| `ru` | Cyrillic | 50 | 622.6 | 12.45 | WER | 27.08 | 28.23 |

---

## 2. Per-Language Quality & Latency Results (Host CPU, 2 Threads)

### `horizon-mmbert-small-int8` (All 9 Scripts)

| Lang | Punct P | Punct R | Punct F1 | Truecase Acc (vs Base) | Truecase F1 | Word Alt | Native Mark Rate | 30 s Latency p50 / p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | 0.841 | 0.707 | **0.768** | **97.64%** (89.01%) | 0.897 | 0.00% | — | 93.3 / 127.1 |
| `es` | 0.880 | 0.740 | **0.804** | **98.89%** (92.43%) | 0.926 | 0.00% | — | 88.0 / 145.8 |
| `de` | 0.874 | 0.829 | **0.851** | **99.08%** (68.94%) | 0.985 | 0.00% | — | 78.4 / 124.9 |
| `zh` | 0.773 | 0.714 | **0.742** | n/a | n/a | 0.00% | 100.0% (128/128) | 81.1 / 97.6 |
| `ja` | 0.895 | 0.729 | **0.803** | n/a | n/a | 0.00% | 100.0% (111/111) | 74.7 / 104.1 |
| `hi` | 0.862 | 0.658 | **0.746** | n/a | n/a | 0.00% | 98.1% (51/52) | 124.5 / 168.0 |
| `ar` | 0.862 | 0.694 | **0.769** | n/a | n/a | 0.00% | 100.0% (19/19) | 105.5 / 132.9 |
| `el` | 0.846 | 0.660 | **0.742** | **97.79%** (91.76%) | 0.874 | 0.00% | n/a (0 `?` pred) | 160.7 / 250.9 |
| `ru` | 0.929 | 0.821 | **0.872** | **99.06%** (90.60%) | 0.949 | 0.00% | — | 95.1 / 120.6 |

### English & Chinese Head-to-Head Comparison

| Lang | Model | Punct F1 | Truecase Acc | Word Alt | 30 s Latency p50 (ms) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `en` | `baseline-unpunctuated` | 0.000 | 89.01% | 0.00% | 0.0 | Raw lowercase CTC output |
| `en` | `sherpa-online-punct-en-int8` | 0.580 | 96.69% | 0.00% | 17.2 | Shipped with `zipformer-en-live` |
| `en` | `horizon-mmbert-small-int8` | 0.768 | **97.64%** | 0.00% | 93.3 | Clean ASCII punctuation + strong truecasing |
| `en` | `sherpa-ct-transformer-zh-en-int8` | **0.840** | 89.95% | 0.00% | 31.6 | Emits fullwidth `，`/`。` on English; no truecasing |
| `zh` | `baseline-unpunctuated` | 0.000 | n/a | 0.00% | 0.0 | Raw unpunctuated CJK |
| `zh` | `horizon-mmbert-small-int8` | 0.742 | n/a | 0.00% | 81.1 | 100% native fullwidth `。`/`，` |
| `zh` | `sherpa-ct-transformer-zh-en-int8` | **0.750** | n/a | 0.00% | 59.9 | Native fullwidth `。`/`，`, native `sherpa-onnx` |

---

## 3. Edge Cases: High-WER CTC Outputs & Script-Specific Marks

### High-WER Degradation (`horizon-mmbert-small-int8`)

Splitting each language's 50 clips into `<20%` vs `>=20%` clip error shows that `horizon-mmbert-small-int8` retains strong truecasing and zero word alteration even on noisy transcripts, while English punctuation F1 drops noticeably on high-WER clips:

| Lang | Punct F1 (`<20%` err) | Punct F1 (`>=20%` err) | Truecase Acc (`<20%` / `>=20%`) |
| --- | --- | --- | --- |
| `en` | 0.851 (28 clips) | 0.628 (22 clips) | 97.6% / 97.7% |
| `de` | 0.855 (32 clips) | 0.839 (18 clips) | 99.2% / 98.8% |
| `ja` | 0.821 (24 clips) | 0.786 (26 clips) | n/a |
| `ar` | 0.812 (20 clips) | 0.721 (30 clips) | n/a |
| `el` | 0.769 (5 clips) | 0.737 (45 clips) | 100.0% / 97.5% |
| `ru` | 0.857 (15 clips) | 0.883 (35 clips) | 98.4% / 99.4% |

### Script-Specific Punctuation Observations

- **CJK (`zh`, `ja`)**: `horizon-mmbert-small-int8` rendered 100% native fullwidth marks (`。`, `，`, `？`, `：`) without requiring word segmentation.
- **Devanagari (`hi`)**: `horizon-mmbert-small-int8` rendered `।` (danda) on 51/52 sentence endings (`98.1%`); the single ASCII `.` followed an inline Latin token. Note that FLEURS Hindi `raw_transcription` itself mixes ASCII `.` and `।`.
- **Arabic (`ar`)**: `horizon-mmbert-small-int8` rendered 100% native `،` and `؟` (`19/19`).
- **English on CT-Transformer (`sherpa-ct-transformer-zh-en-int8`)**: Emits fullwidth Chinese punctuation (`however，due to the slow communication channels，styles in the west could lag behind by to years。`), which breaks English formatting unless post-processed.

---

## 4. Memory (PSS / Peak RSS) & 30 s Latency Profile

Measured in isolated fresh Linux x86_64 processes (`bench/punctuation/profile_memory.py --threads 2`) beside `omnilingual-asr-300m` decoding a 30 s audio clip:

| Configuration | Final PSS (MB) | PSS Delta vs ASR (MB) | Peak RSS (MB) | Peak RSS Delta (MB) | Punct Load (ms) | 30 s Punct Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline-asr-only` (`omnilingual-asr-300m`) | 985.2 | 0.0 | 994.0 | 0.0 | 0.0 | 0.0 |
| `asr-plus-ort-runtime-only` (standalone ORT + `tokenizers`) | 1,006.0 | **+20.8** | 1,014.1 | +20.1 | 59.6 | 0.0 |
| `asr-plus-horizon-mmbert-small-int8` | 1,420.6 | **+435.4** | 1,455.5 | **+461.5** | 4,570.7 | 87.2 |
| `asr-plus-sherpa-ct-transformer-zh-en-int8` | 1,064.5 | **+79.3** | 1,133.2 | +139.2 | 420.2 | 25.7 |
| `asr-plus-sherpa-online-punct-en-int8` | 990.9 | **+5.7** | 999.5 | +5.5 | 55.9 | 17.9 |

### Android 4 GB vs 6 GB Headroom & Pending Device Measurements

- **4 GB phones**: `omnilingual-asr-300m` already sits at the 4,096 MB catalog RAM floor (`~985 MB` host PSS). Holding `horizon-mmbert-small-int8` co-resident (`+435.4 MB` PSS, `~1.42 GB` combined native PSS) exceeds the 250 MB 4 GB delta gate and risks LMKD kills under Android's background/foreground memory pressure. Unloading ASR before loading the punctuator would save RAM but pay the `~4.6 s` host (`~8–15 s` low-end ARM64) cold-load penalty on every utterance.
- **6 GB+ phones**: `horizon-mmbert-small-int8` passes the 450 MB co-resident delta gate on host (`+435.4 MB`, narrow margin) and delivers strong quality across all 9 scripts.
- **Pending physical device check**: No physical Android device was connected in this sandbox (`adb devices` empty). Before any production wiring or 6 GB tier decision, run `./bench/punctuation/profile_android.sh` on a 4 GB and a 6 GB ARM64 phone to verify actual Android `TOTAL PSS` and 30 s ARM64 latency.
