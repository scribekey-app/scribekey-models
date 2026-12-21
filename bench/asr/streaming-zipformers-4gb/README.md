# Apache-2.0 Streaming Zipformers 4 GB Android Benchmark (sherpa-onnx 2.0.2), 2026-12-20

Evaluation of six official Apache-2.0 `k2-fsa` online streaming Zipformer transducer exports on `sherpa-onnx==2.0.2` (CPU-only, `provider="cpu"`, 1 thread, greedy decoding, 80-dim features) against ScribeKey's shipped streaming baselines (`zipformer-en-live` for 4 GB Android and `nemotron-3.5-0.6b-560ms` for 6 GB Android).

**Scope:** Discriminating benchmark only — streaming metadata verification, FLEURS accuracy and quiet-audio (`raw`, `peak 0.5`, `peak 0.9`) evaluation, punctuation and empty-clip auditing, isolated host memory/speed profiling, conditional guardrail specification, and physical 4 GB Android measurement harness. No catalog YAML files, `guardrails.py`, or app runtime code were modified.

---

## Executive Scorecard & Go / No-Go Recommendations

| Candidate | Lang | Metric | Stream Meta | Disk | Raw Err (Empty) | Peak 0.5 Err (Empty) | Peak 0.9 Err (Empty) | Punct @0.5 | Nemotron 3.5 | Delta vs Nem @0.5 | Host Load | Host Peak RSS | Host 1T RTF | 4 GB Android Gate | Verdict |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `zipformer-en-live` *(baseline)* | `en` | WER | PASS | 179.9 MB | 58.76% (**45/100**) | 9.88% *(full: 9.63%)* (0/100) | 9.12% (0/100) | 0.0% *(ext en punct)* | 8.19% | +1.69 pp | 2.20 s | 297.7 MB | 0.135 | Shipped (4 GB) | Baseline |
| **`zipformer-multi-zh-hans-2023-12-12`** | `zh` | CER | **PASS** | **69.1 MB** | **13.90%** (**0/100**) | **13.92%** (0/100) | **13.95%** (0/100) | **0.0%** | 23.01% | **-9.09 pp** | 4.63 s *(watch)* | **190.4 MB** | **0.135** | **PENDING** | **CONDITIONAL GO** |
| **`zipformer-zh-int8-2025-06-30`** | `zh` | CER | **PASS** | 159.6 MB | **12.27%** (**0/100**) | **12.30%** (0/100) | **12.30%** (0/100) | **0.0%** | 23.01% | **-10.71 pp** | **6.26 s** *(high risk)* | 304.1 MB | 0.221 *(watch)* | **PENDING** | **CONDITIONAL GO** *(high load/RTF risk)* |
| **`zipformer-fr-2023-04-14`** | `fr` | WER | **PASS** | 122.3 MB | **14.95%** (**0/100**) | **14.55%** (0/100) | **14.73%** (0/100) | **0.0%** *(ALL-CAPS)* | 11.83% | +2.72 pp | **1.72 s** | **228.4 MB** | **0.137** | **PENDING** | **CONDITIONAL GO** |
| `zipformer-zh-14M-2023-02-23` | `zh` | CER | **PASS** | **24.2 MB** | 24.15% (0/100) | 23.89% (0/100) | 23.75% (0/100) | 0.0% | 23.01% | +0.88 pp | **1.06 s** | **117.9 MB** | **0.065** | **PENDING** | **NO-GO** *(superseded by `multi-zh-hans`)* |
| `zipformer-bilingual-zh-en-2023-02-20` | `zh` / `en` | CER / WER | **PASS** | 189.1 MB | `zh` 48.46% (0/100)<br>`en` **70.08% (58/100)** | `zh` 46.18% (0/100)<br>`en` 22.48% (1/100) | `zh` 44.62% (0/100)<br>`en` 21.91% (0/100) | 0.0% / 0.0% | 23.01% / 8.19% | +23.17 pp / +14.29 pp | 2.60 s | 323.4 MB | 0.138 | Not warranted | **NO-GO** *(INT8 stuttering + quiet drop-out)* |
| `zipformer-korean-2024-06-16` | `ko` | CER | **PASS** | 126.3 MB | **60.87% (46/100)** | 27.48% (0/100) | 25.17% (0/100) | **88.0%** *(93.0% @0.9)* | 9.46% | +18.02 pp | 2.43 s | 239.7 MB | 0.140 | Not warranted | **NO-GO** *(quiet drop-out + weak CER)* |

### Summary of Recommendations

1. **Primary Mandarin candidate — `k2-fsa/sherpa-onnx-streaming-zipformer-multi-zh-hans-2023-12-12@ac54a23c9d10` (CONDITIONAL GO):**
   - Beats 6 GB `nemotron-3.5-0.6b-560ms` by **9.09 pp** on Mandarin (`13.92%` vs `23.01%` CER @0.5), is completely immune to quiet-audio drop-out (`13.90%` raw CER, **0 / 100 empty clips**), fits in **69.1 MB** disk and **190.4 MB** host peak RSS (-107 MB below `zipformer-en-live`), and matches `zipformer-en-live`'s 1-thread speed (`0.135` RTF / 7.41x).
   - **Blockers before catalog promotion:** (a) physical 4 GB Android run to verify peak PSS < 500 MB, 1-thread RTF < 0.70, and especially cold load `<= 4.0 s` (host cold load was `4.63 s` due to 97 `zipformer2` cache tensors); (b) update `guardrails.py:L110-L119` so non-English `zipformer_transducer` entries do not bundle English punctuation files; (c) product acceptance of unpunctuated live Mandarin (`0.0%` punctuated clips).
2. **Higher-accuracy Mandarin alternative — `csukuangfj/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30@a65c41b60ff6` (CONDITIONAL GO, higher device risk):**
   - Achieves the best Mandarin accuracy at **`12.27%` raw / `12.30%` @0.5 CER** (**-10.71 pp** vs `nemotron-3.5-0.6b-560ms`, -1.62 pp vs `multi-zh-hans`) with **0 / 100 empty clips** and `304.1 MB` host peak RSS.
   - **Higher risk than `multi-zh-hans`:** host cold load reached **`6.26 s`** (115 cache inputs) and host 1-thread RTF was **`0.221`** (1.63x slower than `zipformer-en-live`), making it significantly more likely to miss the `<= 4.0 s` cold-load and `< 0.70` RTF gates on a 4 GB ARM phone. Also ships FP32 `decoder.onnx` (5.2 MB) rather than `decoder.int8.onnx`.
3. **French candidate — `shaojieli/sherpa-onnx-streaming-zipformer-fr-2023-04-14@3db9565d9633` (CONDITIONAL GO):**
   - Strong French streaming accuracy (`14.95%` raw / `14.55%` @0.5 / `14.73%` @0.9 WER — within **+2.72 pp** of 651 MB `nemotron-3.5-0.6b-560ms`'s `11.83%`), **0 / 100 empty clips**, **122.3 MB** disk, **228.4 MB** host peak RSS (-69 MB below `zipformer-en-live`), **`1.72 s`** cold load (fastest of all full-size models), and `0.137` 1-thread RTF.
   - **Blockers before catalog promotion:** (a) physical 4 GB Android verification (low risk given better host RSS/load/RTF than `zipformer-en-live`); (b) conditional guardrail update in `guardrails.py:L110-L119`; (c) product acceptance of **ALL-CAPS, unpunctuated (`0.0%`)** French live transcripts (or pairing with a future non-English punctuator).
4. **Disqualified candidates (NO-GO):**
   - `zipformer-bilingual-zh-en-2023-02-20`: INT8 export exhibits severe Mandarin character repetition/stuttering (`46.18%` CER, e.g., `树树树荫茵茵`, `新新篇篇章张张`) and worse English quiet-audio drop-out than `zipformer-en-live` (`70.08%` raw WER, **58 / 100 empty clips**; `22.48%` @0.5 WER).
   - `zipformer-korean-2024-06-16`: Only self-punctuating candidate (`88.0%–93.0%` punctuated clips), but suffers the same quiet-audio drop-out bug as `zipformer-en-live` (`60.87%` raw CER, **46 / 100 empty clips**) and weak normalized accuracy (`27.48%` @0.5 CER vs `nemotron-3.5-0.6b-560ms`'s `9.46%`, **+18.02 pp**).
   - `zipformer-zh-14M-2023-02-23`: Ultra-lightweight (`24.2 MB` disk, `117.9 MB` host RSS, `0.065` RTF, 0 empty clips), but `23.89%` CER is +9.97 pp worse than `multi-zh-hans` (which is still only 69.1 MB and 190.4 MB RSS).

---

## 1. Streaming Metadata & `OnlineRecognizer.from_transducer` Verification

All six checkpoints were pinned to exact Hugging Face commit SHAs, inspected via `onnx.load(..., load_external_data=False)` for `encoder_dims` and streaming cache tensors, and instantiated in an isolated subprocess via `sherpa_onnx.OnlineRecognizer.from_transducer(..., sample_rate=16000, feature_dim=80, num_threads=1, decoding_method="greedy_search", enable_endpoint_detection=False, provider="cpu")` (`verify_metadata.py` -> `results/metadata_check.json`).

| Candidate | Repository & Pinned Revision SHA | License | `model_type` | `encoder_dims` | Cache In / Out | Files (INT8 / ONNX) | Disk | `OnlineRecognizer` | Gate |
| --- | --- | --- | --- | --- | ---: | --- | ---: | --- | --- |
| `zipformer-bilingual-zh-en-2023-02-20` | `csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20@98590b7ed6443e77b714204da2757d75e1a642f4` | Apache-2.0 | `zipformer` | `384,384,384,384,384` | 35 / 35 | `*-epoch-99-avg-1.int8.onnx` + `tokens.txt` | 189.1 MB | OK | **PASS** |
| `zipformer-zh-14M-2023-02-23` | `csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23@204ad334e2e683fd295359930cc16fc0432a23ac` | Apache-2.0 | `zipformer` | `160,160,160,160,160` | 35 / 35 | `*-epoch-99-avg-1.int8.onnx` + `tokens.txt` | 24.2 MB | OK | **PASS** |
| `zipformer-multi-zh-hans-2023-12-12` | `k2-fsa/sherpa-onnx-streaming-zipformer-multi-zh-hans-2023-12-12@ac54a23c9d106dfbd178be831329fabe261bac58` | Apache-2.0 | `zipformer2` | `192,256,384,512,384,256` | 97 / 97 | `*-epoch-20-avg-1-chunk-16-left-128.int8.onnx` + `tokens.txt` | 69.1 MB | OK | **PASS** |
| `zipformer-zh-int8-2025-06-30` | `csukuangfj/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30@a65c41b60ff6b0a4da38b0e64eabf038861c2318` | Apache-2.0 | `zipformer2` | `256,384,512,768,512,256` | 115 / 115 | `encoder.int8.onnx`, **`decoder.onnx` (FP32)**, `joiner.int8.onnx`, `tokens.txt` | 159.6 MB | OK | **PASS** |
| `zipformer-korean-2024-06-16` | `k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16@84fd200583460a3adb7f68b8dd6a740359a775ff` | Apache-2.0 | `zipformer` | `384,384,384,384,384` | 35 / 35 | `*-epoch-99-avg-1.int8.onnx` + `tokens.txt` | 126.3 MB | OK | **PASS** |
| `zipformer-fr-2023-04-14` | `shaojieli/sherpa-onnx-streaming-zipformer-fr-2023-04-14@3db9565d9633758d6b87b9a7b3dc09ebfb6b2c73` | Apache-2.0 | `zipformer` | `384,384,384,384,384` | 35 / 35 | `*-epoch-29-avg-9-with-averaged-model.int8.onnx` + `tokens.txt` | 122.3 MB | OK | **PASS** |

- Unlike `X-ASR-zh-en` in PR #120 (which aborted in `OnlineRecognizer.from_transducer` due to missing `encoder_dims` and `comment: non-streaming zipformer2`), all six candidates are genuine streaming Zipformers compatible with ScribeKey's existing `RuntimeSherpaOnnxProviderFactory.kt:L144-L182` and `SherpaSpeech.swift:L163,L215-L246` `zipformer_transducer` wiring (80-dim features, 1 CPU thread, greedy decoding, `enableEndpoint = false`).
- Note on `zipformer-zh-int8-2025-06-30`: its encoder metadata sets `feature: whisper` (handled automatically inside `sherpa-onnx 2.0.2` with `feature_dim=80`) and the repo provides FP32 `decoder.onnx` (5.2 MB) rather than `decoder.int8.onnx` (if promoted, catalog `files[].name: decoder.int8.onnx` can download that URL directly, or `guardrails.py` can permit `decoder.onnx`).

---

## 2. FLEURS Accuracy, Quiet-Audio Stability, and Punctuation Audit

Methodology matches `bench/asr/fleurs/measure.py` and PR #120 (`bench/asr/multilingual-4gb/bench_fleurs.py`):
- **Dataset:** `google/fleurs` test split (`refs/convert/parquet`), 100 evenly strided clips per language (`cmn_hans_cn`, `en_us`, `ko_kr`, `fr_fr`), `transcription` reference.
- **Streaming decode:** `sherpa-onnx==2.0.2`, `provider="cpu"`, 1 CPU thread, greedy decoding, 80-dim features, **100 ms chunks** + **800 ms tail silence**, `enable_endpoint_detection=False`.
- **Gain levels:** `raw` (unnormalized FLEURS audio), `peak 0.5` (matches `measure.py` and phone AGC target), `peak 0.9`.
- **Scoring:** `EnglishTextNormalizer` for `en`, `BasicTextNormalizer` otherwise; `jiwer` CER for `zh`/`ko`, WER for `en`/`fr`.

| Model | Lang | Gain | Metric | Error % | Empty Clips | Punct Clips | Punct / 100 chars | Host 1T RTF |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `zipformer-en-live` *(PR #120 baseline)* | `en` | `raw` | WER | **58.76%** | **45 / 100** | 0.0% | 0.00 | 0.177 |
| `zipformer-en-live` *(PR #120 baseline)* | `en` | `0.5` | WER | 9.88% *(full: 9.63%)* | 0 / 100 | 0.0% | 0.00 | 0.160 |
| `zipformer-en-live` *(PR #120 baseline)* | `en` | `0.9` | WER | 9.12% | 0 / 100 | 0.0% | 0.00 | 0.147 |
| `zipformer-multi-zh-hans-2023-12-12` | `zh` | `raw` | CER | **13.90%** | **0 / 100** | 0.0% | 0.00 | 0.146 |
| `zipformer-multi-zh-hans-2023-12-12` | `zh` | `0.5` | CER | **13.92%** | **0 / 100** | 0.0% | 0.00 | 0.158 |
| `zipformer-multi-zh-hans-2023-12-12` | `zh` | `0.9` | CER | **13.95%** | **0 / 100** | 0.0% | 0.00 | 0.145 |
| `zipformer-zh-int8-2025-06-30` | `zh` | `raw` | CER | **12.27%** | **0 / 100** | 0.0% | 0.00 | 0.244 |
| `zipformer-zh-int8-2025-06-30` | `zh` | `0.5` | CER | **12.30%** | **0 / 100** | 0.0% | 0.00 | 0.235 |
| `zipformer-zh-int8-2025-06-30` | `zh` | `0.9` | CER | **12.30%** | **0 / 100** | 0.0% | 0.00 | 0.233 |
| `zipformer-zh-14M-2023-02-23` | `zh` | `raw` | CER | 24.15% | 0 / 100 | 0.0% | 0.00 | 0.054 |
| `zipformer-zh-14M-2023-02-23` | `zh` | `0.5` | CER | 23.89% | 0 / 100 | 0.0% | 0.00 | 0.050 |
| `zipformer-zh-14M-2023-02-23` | `zh` | `0.9` | CER | 23.75% | 0 / 100 | 0.0% | 0.00 | 0.049 |
| `zipformer-bilingual-zh-en-2023-02-20` | `zh` | `raw` | CER | 48.46% | 0 / 100 | 0.0% | 0.00 | 0.150 |
| `zipformer-bilingual-zh-en-2023-02-20` | `zh` | `0.5` | CER | 46.18% | 0 / 100 | 0.0% | 0.00 | 0.157 |
| `zipformer-bilingual-zh-en-2023-02-20` | `zh` | `0.9` | CER | 44.62% | 0 / 100 | 0.0% | 0.00 | 0.150 |
| `zipformer-bilingual-zh-en-2023-02-20` | `en` | `raw` | WER | **70.08%** | **58 / 100** | 0.0% | 0.00 | 0.148 |
| `zipformer-bilingual-zh-en-2023-02-20` | `en` | `0.5` | WER | 22.48% | 1 / 100 | 0.0% | 0.00 | 0.159 |
| `zipformer-bilingual-zh-en-2023-02-20` | `en` | `0.9` | WER | 21.91% | 0 / 100 | 0.0% | 0.00 | 0.150 |
| `zipformer-korean-2024-06-16` | `ko` | `raw` | CER | **60.87%** | **46 / 100** | 49.0% | 2.78 | 0.168 |
| `zipformer-korean-2024-06-16` | `ko` | `0.5` | CER | 27.48% | 0 / 100 | **88.0%** | 2.41 | 0.150 |
| `zipformer-korean-2024-06-16` | `ko` | `0.9` | CER | 25.17% | 0 / 100 | **93.0%** | 2.41 | 0.151 |
| `zipformer-fr-2023-04-14` | `fr` | `raw` | WER | **14.95%** | **0 / 100** | 0.0% | 0.00 | 0.151 |
| `zipformer-fr-2023-04-14` | `fr` | `0.5` | WER | **14.55%** | **0 / 100** | 0.0% | 0.00 | 0.145 |
| `zipformer-fr-2023-04-14` | `fr` | `0.9` | WER | **14.73%** | **0 / 100** | 0.0% | 0.00 | 0.143 |

### Key Qualitative Findings
- **Quiet-audio immunity separates the winners from the losers:** `multi-zh-hans`, `zh-int8-2025-06-30`, `zh-14M`, and `fr-2023-04-14` all achieve **0 / 100 empty clips** and virtually flat error rates from `raw` to `peak 0.9` (<= 0.40 pp delta). By contrast, `bilingual-zh-en` (`en@raw`: **58 / 100 empty**) and `korean-2024-06-16` (`ko@raw`: **46 / 100 empty**) reproduce `zipformer-en-live`'s quiet-audio collapse (`45 / 100 empty`).
- **Missing punctuation across all three passing candidates:** `multi-zh-hans`, `zh-int8-2025-06-30`, and `fr-2023-04-14` all output **0.0% punctuation** (and `fr-2023-04-14` emits ALL-CAPS French, e.g., `L'ACCIDENT A EU LIEU EN TERRAIN MONTAGNEUX...`). Only `korean-2024-06-16` self-punctuates (`88%–93%`), but fails accuracy and quiet-audio gates.
- **Why `bilingual-zh-en-2023-02-20` failed Mandarin (`46.18%` CER):** Inspecting `results/zipformer-bilingual-zh-en-2023-02-20.json` shows severe INT8 character stuttering/repetition (e.g., `这并不是告别别这是一个篇章张的结束也是新新篇篇章张张的开始` vs `multi-zh-hans`'s clean `这并不是告别这是一个篇章的结束也是新篇章的开始`).

---

## 3. Host Memory & Speed Profile (30.8 s Clip) and Physical 4 GB Android Gate

Measured in isolated fresh subprocesses (`bench_host_profile.py`, Linux x86_64 4-core Intel Xeon 2.30 GHz, `sherpa-onnx 2.0.2`, `provider="cpu"`, 1 thread, 3 repeats, `VmRSS` / `VmHWM` from `/proc/self/status`, ~57 MB Python/runtime baseline RSS).

| Model | Role | Disk | Cold Load (Host) | Idle RSS (post-load) | Peak RSS (30.8 s) | Host 1T RTF | Host 1T RTFx | 4 GB Android Risk |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zipformer-en-live` | Baseline | 179.9 MB | 2.20 s | 290.9 MB | **297.7 MB** | 0.135 | 7.39x | Shipped (4 GB) |
| `zipformer-zh-14M-2023-02-23` | Candidate | 24.2 MB | **1.06 s** | 116.4 MB | **117.9 MB** | **0.065** | **15.46x** | Very low |
| `zipformer-multi-zh-hans-2023-12-12` | Candidate | 69.1 MB | 4.63 s | 183.2 MB | **190.4 MB** | 0.135 | 7.41x | Low PSS / **Watch cold load** |
| `zipformer-fr-2023-04-14` | Candidate | 122.3 MB | **1.72 s** | 226.2 MB | **228.4 MB** | 0.137 | 7.32x | **Low** (beats baseline) |
| `zipformer-korean-2024-06-16` | Candidate | 126.3 MB | 2.43 s | 238.1 MB | **239.7 MB** | 0.140 | 7.14x | Low |
| `zipformer-zh-int8-2025-06-30` | Candidate | 159.6 MB | **6.26 s** | 293.2 MB | **304.1 MB** | **0.221** | **4.53x** | Low PSS / **High load & RTF risk** |
| `zipformer-bilingual-zh-en-2023-02-20` | Candidate | 189.1 MB | 2.60 s | 311.3 MB | **323.4 MB** | 0.138 | 7.25x | Moderate |

### Physical 4 GB Android Device Gate Status: PENDING

No physical 4 GB Android phone (`MemoryTier.Standard`, 3–5 GB RAM) is attached to this Linux sandbox (`adb` unavailable). The three physical device gates — **peak PSS < 500 MB**, **cold load <= 4.0 s**, and **1-thread streaming RTF < 0.70** — remain **PENDING** for the three CONDITIONAL GO candidates (`zipformer-multi-zh-hans-2023-12-12`, `zipformer-zh-int8-2025-06-30`, and `zipformer-fr-2023-04-14`).

**Physical 4 GB Android Measurement Plan (using `android_4gb_bench.sh`):**
1. Connect a 4 GB Standard-tier Android device (e.g., Galaxy S8 `SM-G950F`, following `scribekey/docs/research/2026-10-09-galaxy-s8-low-end-audit.md`) over USB and confirm `adb devices`.
2. Push each CONDITIONAL GO model's 4 files (`encoder.int8.onnx`, `decoder.int8.onnx` [or `decoder.onnx` renamed to `decoder.int8.onnx` for `zh-int8-2025-06-30`], `joiner.int8.onnx`, `tokens.txt`) into ScribeKey's benchmark model directory — **without** `punct-model.int8.onnx` or `punct-bpe.vocab`.
3. Execute `DEVICE_SERIAL=<serial> WAV=/tmp/bench-cache/profile_30_8s.wav bench/asr/streaming-zipformers-4gb/android_4gb_bench.sh ./android-4gb-results` (uses `am instrument -w` on `SherpaThreadBenchmarkTest` + 1 Hz `dumpsys meminfo app.scribekey` PSS sampling; never `connectedAndroidTest` on a personal phone).
4. Record and gate each candidate against:
   - Peak PSS `< 500 MB` (all three CONDITIONAL GO candidates have host peak RSS <= 304 MB vs `zipformer-en-live`'s 297.7 MB, so PSS risk is low).
   - Cold load `<= 4.0 s` (pay special attention to `zipformer2` models `multi-zh-hans` at 4.63 s host and `zh-int8-2025-06-30` at 6.26 s host).
   - 1-thread streaming RTF `< 0.70` (pay special attention to `zh-int8-2025-06-30` at 0.221 host RTF vs `zipformer-en-live`'s 0.135).

---

## 4. Guardrail Specification & Punctuation Safety Verification (Documentation Only)

### Verified App Behavior (`SherpaPunctuation.kt:L43-L48` & `SherpaSpeech.swift:L215`)
- In `scribekey/app/src/main/java/app/scribekey/transcription/SherpaPunctuation.kt:L43-L48`:
  ```kotlin
  internal fun punctuationFiles(modelDir: String, model: LocalModel): Pair<File, File>? {
      if (model.supportsPunctuation) return null
      val onnx = File(modelDir, PUNCTUATION_MODEL_FILE)
      val vocab = File(modelDir, PUNCTUATION_VOCAB_FILE)
      return if (onnx.isFile && vocab.isFile) onnx to vocab else null
  }
  ```
- Android **only** runs the English CNN-BiLSTM post-punctuator when `model.supportsPunctuation == false` **and** both `punct-model.int8.onnx` and `punct-bpe.vocab` exist in `modelDir`. macOS (`SherpaSpeech.swift:L215`) applies the same folder-file check.
- Therefore, omitting `punct-model.int8.onnx` and `punct-bpe.vocab` from a non-English `zipformer_transducer` catalog entry guarantees that English post-punctuation **never** runs on Mandarin, French, or Korean transcripts even when `supportsPunctuation: false`.

### Required Conditional Guardrail Rule (`src/scribekey_models/guardrails.py:L110-L119`)
Currently, `REQUIRED_RUNTIME_FILES["zipformer_transducer"]` unconditionally requires `punct-model.int8.onnx` and `punct-bpe.vocab` for every `zipformer_transducer` model (`guardrails.py:L112-L119` & `L1251-L1258`). Before promoting any non-English or self-punctuating `zipformer_transducer` model to `catalog/speech.yaml`, update `guardrails.py` as follows:

1. **Base required files (`REQUIRED_RUNTIME_FILES["zipformer_transducer"]`):**
   ```python
   "zipformer_transducer": (
       "encoder.int8.onnx",
       "decoder.int8.onnx",
       "joiner.int8.onnx",
       "tokens.txt",
   ),
   ```
2. **Conditional English-punctuation rule (in `validate_catalogs` alongside `L1251-L1258`):**
   - Let `punct_files = set(PUNCTUATION_FILE_SHA256.keys())` (`{"punct-model.int8.onnx", "punct-bpe.vocab"}`).
   - Let `is_english_only = model.get("languageCodes") == ["en"]`.
   - Let `self_punctuates = bool(model.get("supportsPunctuation", False))`.
   - If `runtime == "zipformer_transducer"`:
     - When `is_english_only and not self_punctuates`: **require** both `punct-model.int8.onnx` and `punct-bpe.vocab` (preserves the existing guarantee for `zipformer-en-live`).
     - Otherwise (non-English or self-punctuating): **forbid** `punct-model.int8.onnx` and `punct-bpe.vocab` in `files` so English-only post-punctuation can never be bundled for non-English transcripts or redundant self-punctuating models.

---

## 5. License Clearance & Prior Exclusions

- All six evaluated checkpoints declare standard **Apache-2.0** (`license:apache-2.0` on Hugging Face, official `k2-fsa` / `csukuangfj` / `shaojieli` sherpa-onnx exports).
- Excluded per PR #120 (`bench/asr/multilingual-4gb/README.md:L132-L133`): non-English Moonshine v2 (non-commercial Moonshine Community License), MIT Moonshine Streaming (no `sherpa-onnx 2.0.2` support), and `csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10` (no SPDX license).

---

## Reproduce

```bash
uv venv --python 3.12 /tmp/bench-venv
uv pip install --python /tmp/bench-venv/bin/python -r bench/asr/streaming-zipformers-4gb/requirements.txt

# Run streaming metadata check + 100-clip FLEURS (raw, 0.5, 0.9) + host profiler + scorecard
MAX_CLIPS=100 bench/asr/streaming-zipformers-4gb/run_all.sh

# Run physical 4 GB Android PSS/load/RTF measurement over adb
DEVICE_SERIAL=<serial> WAV=/tmp/bench-cache/profile_30_8s.wav \
  bench/asr/streaming-zipformers-4gb/android_4gb_bench.sh ./android-4gb-results
```
