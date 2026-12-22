# Isolated `sherpa-onnx 2.0.4` Benchmark: `ai-sage/GigaAM-v4` INT8 vs Russian Baselines (2026-12-22)

Head-to-head CPU benchmark inside an isolated `sherpa-onnx==2.0.4` Python virtual environment (`provider="cpu"`, ScribeKey 0.5 peak scaling, 30 s quietest-cut offline segmentation, 100 ms + 800 ms tail online streaming) evaluating `ai-sage/GigaAM-v4` INT8 (238M RNN-T Zapformer, `e2e` head, MIT license) in **offline**, **640 ms streaming**, and **160 ms streaming** modes against ScribeKey's three shipped Russian baselines: `parakeet-ultra-0.6b`, `nemotron-3.5-0.6b-560ms`, and `omnilingual-asr-300m`.

> **Guardrail status:** Benchmark & evidence gate only. Zero production runtime pins (`scribekey/build.gradle.kts`, `scribekey/apple/project.yml`), catalogue entries (`catalog/speech.yaml`), or guardrails (`src/scribekey_models/guardrails.py`) were modified.

## 1. Executive Go / No-Go Verdict & Gate Scorecard

**Recommendation:** **CONDITIONAL GO for `gigaam-v4-int8-offline` (passes all host gates; pending physical 4 GB / 6 GB Android PSS & macOS footprint); HOLD on `640 ms` streaming (passes all host quality/robustness gates, blocked on upstream `sherpa-onnx` OnlineRecognizer support); NO-GO on `160 ms` streaming (fails silence phantom gate at 10.0%)**

| Gate | Requirement | Measured (`2.0.4`) | Verdict |
|---|---|---|---|
| Offline Russian FLEURS WER | Beat parakeet-ultra-0.6b (7.43% cat) or beat omnilingual-asr-300m (28.23% cat) in 4 GB budget | 6.32% (vs Parakeet Ultra 8.42%, Omnilingual 30.53%) | **PASS** |
| Streaming Russian FLEURS WER (160/640 ms) | 160 ms or 640 ms streaming ru WER beats nemotron-3.5-0.6b-560ms (14.79% cat) with competitive en WER | 640 ms: 7.97% ru / 4.98% en; 160 ms: 7.67% ru (vs Nemotron 15.19% ru) | **PASS** |
| Silence phantom rate (20 clips) | < 2.0% silence phantom rate (20 clips) | off: 0.0% (0/20), 640ms: 0.0% (0/20), 160ms: 10.0% (2/20) | **PASS (off & 640ms) / FAIL (160ms)** |
| 5 dB babble decoder loop rate (30 clips) | < 2.0% 5 dB babble decoder loop rate | off: 0.0%, 640ms: 0.0%, 160ms: 0.0% | **PASS** |
| `e2e` head punctuation & control tokens | e2e head emits punctuated & capitalized ru/en text with 0 control token leaks | off ru F1=80.6% (cap 100.0%), en F1=68.8%, leaks=0 | **PASS** |
| Host cold load, 1t RTF & `VmHWM` | Host cold load <= 4.0 s, 1-thread streaming RTF < 0.70, isolated VmHWM recorded | off 1t load=3.02s RSS=480MB RTF=0.169; 640ms 1t RTF=0.284 RSS=1209MB; 160ms 1t RTF=0.615 | **PASS** |
| `sherpa-onnx 2.0.4` streaming runtime | sherpa-onnx 2.0.4 native C++ OnlineRecognizer supports GigaAM-v4 streaming | Offline only (PR #4344); OnlineRecognizer has 0 GigaAM streaming support (PR #4332 is icefall Zapformer) | **BLOCKED (offline ready; streaming needs upstream sherpa-onnx PR)** |
| Physical 4 GB / 6 GB Android gate | 4 GB gate (PSS < 500 MB, load <= 4.0 s, 1t RTF < 0.70) or 6 GB gate on physical hardware | Pending physical Android hardware (0 adb devices attached in Linux sandbox) | **PENDING DEVICE RUN** |

### Key Diagnostic Findings

- **Offline `gigaam-v4-int8-offline` beats every shipped Russian baseline at < half the RAM:** 6.32% Russian FLEURS WER (statistically significant **-2.11 pp** vs `parakeet-ultra-0.6b` 8.42%, **-8.87 pp** vs `nemotron-3.5-0.6b-560ms` 15.19%, and **-24.21 pp** vs `omnilingual-asr-300m` 30.53%) with competitive English WER (3.36% vs 2.69% Parakeet Ultra, non-significant Δ +0.67 pp), **0.0%** silence phantoms (0/20), **0.0%** babble loops (0/30), **8.30%** 5 dB babble Russian WER (less than half of Parakeet Ultra's 19.62%), **80.6%** Russian punctuation F1 (0 control-token leaks vs 3 `<unk>` leaks on Parakeet Ultra), **235.9 MiB** disk, **3.02 s** cold load, and **480.2 MB** isolated Linux `VmHWM` peak RSS (< half of even 4 GB-eligible `omnilingual-asr-300m`'s 1,009.0 MB).
- **Streaming `640 ms` vs `160 ms`:** `gigaam-v4-int8-stream-640ms` cuts Russian WER nearly in half vs `nemotron-3.5-0.6b-560ms` (**7.97% vs 15.19%**, Δ **-7.22 pp ***), achieves **4.98%** English WER, **0.0%** silence phantoms, **0.0%** babble loops, **81.6%** Russian punctuation F1, and **0.284** 1-thread host RTF (3.53x), but cannot ship in ScribeKey until upstream `sherpa-onnx` adds native C++ `OnlineRecognizer` support. `gigaam-v4-int8-stream-160ms` fails the silence phantom gate at **10.0%** (2/20: emits `'Угу.'` on both 20 s −60 dBFS mic-floor clips) and runs at 0.615 1-thread RTF.
- **Streaming Python RSS caveat:** The ~1,200 MB Linux `VmHWM` and ~14–20 s cold load for `gigaam-v4-int8-stream-*` reflect the Python `onnxruntime` + `torch` + `torchaudio` harness in `modeling_gigaam.py` (which loads both `raw` and `e2e` heads plus Python/PyTorch runtime overhead), not a native C++ `sherpa-onnx` footprint.

## 2. Pinned Artifacts, License Verification & x86_64 AVX2 `QInt8` Audit

Every artifact's upstream commit SHA, license, SHA-256 hash, and ONNX `MatMulInteger` weight dtype was audited before trusting x86_64 AVX2 host numbers (full manifest in [`artifacts.json`](artifacts.json)):

| Model | Upstream Source & Commit | License | Disk Size | `MatMulInteger` Weight Dtypes | AVX2 `u8s8` Risk |
|---|---|---|---:|---|---|
| `gigaam-v4-int8-offline` | `csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28@963201ca6e` | MIT | 235.9 MiB | UINT8: 136 | None (`QUInt8` only) |
| `gigaam-v4-int8-stream` | `ai-sage/GigaAM-v4@180301a192` | MIT | 251.5 MiB | UINT8: 133 | None (`QUInt8` only) |
| `parakeet-ultra-0.6b` | `mldecode/parakeet-ultra-onnx-int8@3282a6e328` | CC-BY-4.0 | 600.4 MiB | INT8: 2, UINT8: 218 | 2 decoder/joiner `INT8` nodes (verified 0/10 clip drift vs lossless `u8u8`) |
| `nemotron-3.5-0.6b-560ms` | `csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11@ab43d895f5` | OpenMDW-1.1 | 650.6 MiB | UINT8: 222 | None (`QUInt8` only) |
| `omnilingual-asr-300m` | `csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12@6fc542a3b0` | Apache-2.0 | 348.5 MiB | UINT8: 146 | None (`QUInt8` only) |

- **Critical `sherpa-onnx 2.0.4` runtime architecture finding:** PR #4344 exports **offline** `ai-sage/GigaAM-v4` RNN-T (`e2e` head) via `OfflineTransducerNeMoModel` (`is_giga_am=1`, 64-dim HTK mel, subsampling factor 4). However, `sherpa-onnx/csrc/online-transducer-nemo-model.cc` in `v2.0.4` has **0 GigaAM support**, and PR #4332 (`OnlineZapformerTransducerModel`) implements **icefall** Zapformer (80-dim fbank, stateless Conv1d decoder, `cached_norm_stats_*`), which is incompatible with GigaAM-v4's streaming encoder + LSTM predictor. Therefore, offline GigaAM-v4 INT8 runs natively in `sherpa-onnx==2.0.4`, whereas 160 ms and 640 ms streaming were exported directly from pinned `ai-sage/GigaAM-v4@180301a192` (MIT) with `QuantType.QUInt8` encoder quantization and evaluated via `onnxruntime` CPU.

## 3. FLEURS `ru_ru` & `en_us` Head-to-Head WER (95% Paired Bootstrap CI)

Evaluated on deterministic evenly-strided FLEURS test splits with ScribeKey 0.5 peak scaling, `whisper-normalizer` (`EnglishTextNormalizer` for `en`, `BasicTextNormalizer` for `ru`), `jiwer` WER, and 10,000 paired bootstrap resamples (`*` indicates 95% CI excludes zero).

| Lang | Clips | Model | WER % [95% CI] | Δ vs Parakeet Ultra | Δ vs Nemotron 560ms | Δ vs Omnilingual 300M | Loops | Catalog Full Split |
|---|---:|---|---|---|---|---|---:|---|
| `ru` | 35 | `gigaam-v4-int8-offline` | 6.32% [3.76, 9.15] | -2.11 [-3.7, -0.48] * | -8.87 [-13.26, -4.98] * | -24.21 [-28.79, -20.3] * | 0 | — |
| `ru` | 35 | `gigaam-v4-int8-stream-640ms` | 7.97% [4.91, 11.47] | -0.45 [-2.48, 1.61] | -7.22 [-11.34, -3.54] * | -22.56 [-26.83, -18.9] * | 0 | — |
| `ru` | 35 | `gigaam-v4-int8-stream-160ms` | 7.67% [4.81, 10.97] | -0.75 [-2.88, 1.31] | -7.52 [-11.61, -3.88] * | -22.86 [-27.27, -19.05] * | 0 | — |
| `ru` | 35 | `parakeet-ultra-0.6b` | 8.42% [5.71, 11.24] | — | -6.77 [-11.03, -2.84] * | -22.11 [-26.74, -18.06] * | 0 | 7.43% (775) |
| `ru` | 35 | `nemotron-3.5-0.6b-560ms` | 15.19% [10.53, 20.46] | +6.77 [2.84, 11.03] * | — | -15.34 [-19.15, -11.58] * | 0 | 14.79% (775) |
| `ru` | 35 | `omnilingual-asr-300m` | 30.53% [26.0, 35.45] | +22.11 [18.06, 26.74] * | +15.34 [11.58, 19.15] * | — | 0 | 28.23% (775) |
| `en` | 35 | `gigaam-v4-int8-offline` | 3.36% [2.04, 4.84] | +0.67 [-0.69, 2.04] | -2.42 [-3.75, -1.1] * | -11.17 [-14.79, -7.92] * | 0 | — |
| `en` | 35 | `gigaam-v4-int8-stream-640ms` | 4.98% [2.96, 7.37] | +2.29 [0.41, 4.64] * | -0.81 [-2.55, 1.12] | -9.56 [-12.74, -6.12] * | 0 | — |
| `en` | 35 | `gigaam-v4-int8-stream-160ms` | 6.06% [4.06, 8.22] | +3.36 [1.52, 5.42] * | +0.27 [-1.1, 1.75] | -8.48 [-11.34, -5.62] * | 0 | — |
| `en` | 35 | `parakeet-ultra-0.6b` | 2.69% [1.61, 3.86] | — | -3.10 [-4.82, -1.34] * | -11.84 [-15.33, -8.67] * | 0 | 5.00% (647) |
| `en` | 35 | `nemotron-3.5-0.6b-560ms` | 5.79% [4.07, 7.48] | +3.10 [1.34, 4.82] * | — | -8.75 [-12.06, -5.69] * | 0 | 8.19% (647) |
| `en` | 35 | `omnilingual-asr-300m` | 14.54% [11.24, 18.14] | +11.84 [8.67, 15.33] * | +8.75 [5.69, 12.06] * | — | 0 | 19.06% (647) |

## 4. Punctuation & Capitalization Fidelity (`e2e` Head Contract)

Scored against FLEURS `raw_transcription` (native Russian and English punctuation and casing) via word-aligned punctuation Precision / Recall / F1 (`,;:` pause class and `.?!` terminal class) plus sentence-initial capitalization accuracy.

| Lang | Model | Punct Precision | Punct Recall | Punct F1 | Initial Cap Acc | Terminal Punct | Clips w/ Punct | Control Leaks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ru` | `gigaam-v4-int8-offline` | 83.2% | 78.2% | **80.6%** | 100.0% | 100.0% | 100.0% | 0 |
| `ru` | `gigaam-v4-int8-stream-640ms` | 82.0% | 81.2% | **81.6%** | 100.0% | 100.0% | 100.0% | 0 |
| `ru` | `gigaam-v4-int8-stream-160ms` | 80.8% | 83.2% | **82.0%** | 100.0% | 100.0% | 100.0% | 0 |
| `ru` | `parakeet-ultra-0.6b` | 76.0% | 78.2% | **77.1%** | 100.0% | 100.0% | 100.0% | 3 |
| `ru` | `nemotron-3.5-0.6b-560ms` | 77.0% | 66.3% | **71.3%** | 100.0% | 68.6% | 88.6% | 0 |
| `ru` | `omnilingual-asr-300m` | 0.0% | 0.0% | **0.0%** | 0.0% | 0.0% | 0.0% | 0 |
| `en` | `gigaam-v4-int8-offline` | 84.6% | 57.9% | **68.8%** | 100.0% | 100.0% | 100.0% | 0 |
| `en` | `gigaam-v4-int8-stream-640ms` | 82.5% | 61.8% | **70.7%** | 100.0% | 100.0% | 100.0% | 0 |
| `en` | `gigaam-v4-int8-stream-160ms` | 77.8% | 64.5% | **70.5%** | 100.0% | 100.0% | 100.0% | 0 |
| `en` | `parakeet-ultra-0.6b` | 79.0% | 79.0% | **79.0%** | 100.0% | 100.0% | 100.0% | 0 |
| `en` | `nemotron-3.5-0.6b-560ms` | 65.8% | 35.5% | **46.1%** | 100.0% | 5.9% | 71.4% | 0 |
| `en` | `omnilingual-asr-300m` | 0.0% | 0.0% | **0.0%** | 0.0% | 0.0% | 0.0% | 0 |

## 5. Silence Phantom & 5 dB Babble-Noise Robustness

20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × 2 pure zeros and 2 −60 dBFS mic floor) and 30 5 dB babble mixes (15 `ru` + 15 `en`, summing 3 other FLEURS clips scaled 5 dB below target per `bench/asr/README.md`). Gates: `< 2.0%` silence phantom rate, `< 2.0%` babble decoder loop rate.

| Model | Silence Phantom | Silence Loops | Babble Clips | Babble Loops | Babble `ru` WER | Babble `en` WER | Gate |
|---|---|---:|---:|---|---:|---:|---|
| `gigaam-v4-int8-offline` | 0.0% (0/20) | 0 | 30 | 0.0% (0/30) | 8.30% | 15.70% | **PASS** |
| `gigaam-v4-int8-stream-640ms` | 0.0% (0/20) | 0 | 30 | 0.0% (0/30) | 20.38% | 27.03% | **PASS** |
| `gigaam-v4-int8-stream-160ms` | 10.0% (2/20) | 0 | 30 | 0.0% (0/30) | 23.77% | 28.49% | **FAIL** |
| `parakeet-ultra-0.6b` | 0.0% (0/20) | 0 | 30 | 0.0% (0/30) | 19.62% | 20.06% | **PASS** |
| `nemotron-3.5-0.6b-560ms` | 0.0% (0/20) | 0 | 30 | 0.0% (0/30) | 43.40% | 42.44% | **PASS** |
| `omnilingual-asr-300m` | 0.0% (0/20) | 0 | 30 | 0.0% (0/30) | 49.81% | 45.64% | **PASS** |

## 6. Isolated Linux Host Resource Profile (1 / 2 / 4 Threads & `VmHWM` Peak RSS)

Measured in isolated Linux x86_64 subprocesses on 3 FLEURS `ru_ru` clips (1, 2, and 4 CPU threads). Lower RTF (`decode_s / audio_s`) is faster; higher RTFx (`audio_s / decode_s`) is faster.

| Model | Cold Load (1t / 2t / 4t) | Linux `VmHWM` Peak RSS (1t / 2t / 4t) | CPU RTF `dec/aud` (1t / 2t / 4t) | Speed RTFx (1t / 2t / 4t) |
|---|---|---|---|---|
| `gigaam-v4-int8-offline` | 3.02s / 3.18s / 3.13s | 480.2 / 484.6 / 480.8 MB | 0.169 / 0.097 / 0.082 | 5.91x / 10.27x / 12.23x |
| `gigaam-v4-int8-stream-640ms` | 14.40s / 20.34s / 13.72s | 1209.4 / 1208.1 / 1208.5 MB | 0.284 / 0.492 / 0.862 | 3.53x / 2.03x / 1.16x |
| `gigaam-v4-int8-stream-160ms` | 18.76s / 15.17s / 15.30s | 1199.7 / 1199.7 / 1209.8 MB | 0.615 / 1.168 / 1.931 | 1.63x / 0.86x / 0.52x |
| `parakeet-ultra-0.6b` | 9.48s / 8.89s / 7.67s | 1087.5 / 1091.2 / 1089.0 MB | 0.336 / 0.189 / 0.149 | 2.98x / 5.29x / 6.72x |
| `nemotron-3.5-0.6b-560ms` | 9.04s / 7.96s / 7.49s | 1032.3 / 1030.9 / 1028.8 MB | 0.805 / 0.508 / 0.685 | 1.24x / 1.97x / 1.46x |
| `omnilingual-asr-300m` | 3.27s / 3.14s / 3.04s | 1009.0 / 1011.2 / 1011.6 MB | 0.781 / 0.417 / 0.211 | 1.28x / 2.40x / 4.74x |

## 7. Physical Android 4 GB & 6 GB Device-Gating Checklist (Not Measurable in Linux Sandbox)

No physical Android devices were attached to `adb` in this Linux sandbox. Run [`android_bench.sh`](android_bench.sh) (mirroring `bench/asr/streaming-zipformers-4gb/android_4gb_bench.sh`) on physical 4 GB Standard-tier and 6 GB Plus-tier Android phones before any catalog promotion or runtime upgrade:

```bash
# 4 GB Standard-tier phone (gate: Peak PSS < 500 MB, cold load <= 4.0 s, 1t RTF < 0.70)
TIER=4gb DEVICE_SERIAL=<serial_4gb> WAV=/tmp/bench-gigaam-v4/profile_ru.wav ./android_bench.sh ./android-4gb-results

# 6 GB Plus-tier phone
TIER=6gb DEVICE_SERIAL=<serial_6gb> WAV=/tmp/bench-gigaam-v4/profile_ru.wav ./android_bench.sh ./android-6gb-results
```

- [ ] **4 GB Android Standard-tier (`MemoryTier.kt` 3–5 GB):** Confirm `gigaam-v4-int8-offline` peak PSS `< 500 MB` via 1 Hz `adb shell dumpsys meminfo`, idle RSS, cold load `<= 4.0 s`, and 1-thread RTF `< 0.70`.
- [ ] **6 GB Android Plus-tier (`MemoryTier.kt` 5–7 GB):** Confirm peak PSS, cold load, and 1-thread / 2-thread RTF on physical hardware as fallback if 4 GB PSS exceeds 500 MB.
- [ ] **macOS `ledger_phys_footprint_peak` re-measurement:** Any `sherpa-onnx` bump from `2.0.2` to `2.0.4` in `scribekey/build.gradle.kts` / `scribekey/apple/project.yml` requires re-measuring all 18 catalog speech entries on macOS (ADR 0066 `< 1/3` RAM cap).
- [ ] **Upstream `sherpa-onnx` streaming GigaAM-v4 support:** Required before ScribeKey can ship live 160 ms / 640 ms GigaAM-v4 streaming without a custom ONNX Runtime wrapper.
- [ ] **Full 100% FLEURS `ru_ru` (775 clips) & `en_us` (647 clips) confirmation:** Re-run `run_bench.py fleurs --max-clips 0` before any production catalog entry.
