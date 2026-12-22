# Haas-ja-v1.0 INT8 on `sherpa-onnx 2.0.4` vs Japanese Baselines (2026-12-22)

Head-to-head CPU benchmark inside an isolated `sherpa-onnx==2.0.4` Python 3.12 virtual environment (`provider="cpu"`, 0.5 peak scaling, 30 s quietest-cut segmentation, `whisper-normalizer` BasicTextNormalizer + `jiwer` CER) evaluating Apache-2.0 `third-intelligence/Haas-ja-v1.0` INT8 (`sherpa-onnx-nemo-haas-ja-v1.0-int8`, 629 MB) against ScribeKey's shipped Japanese baselines (`sensevoice-small`, `nemotron-3.5-0.6b-560ms`) and recent hotword-free candidate (`granite-speech-5.0-470m-turboctc`).

> **Guardrail status:** Discriminating benchmark only. Zero production files were modified (`catalog/speech.yaml`, `scribekey/build.gradle.kts`, and runtime code remain untouched). Vendor `asr-ja-bench v1.1` claims (6.12% weighted strict CER) were treated as unverified and scored independently on public datasets.

## 1. Executive Go / No-Go Recommendation & Gate Scorecard

**Decision:** **CONDITIONAL GO for follow-up `sherpa-onnx 2.0.4` upgrade & Android device profiling** — `haas-ja-v1.0-int8` beats `sensevoice-small` (7.78% catalogue / 8.55% paired), `nemotron-3.5-0.6b-560ms`, and `granite-speech-5.0-470m-turboctc` on FLEURS `ja`, conversational Japanese, and 5 dB babble, while adding working `bpe.vocab` hotword biasing (+3.19 pp recall, 0 unsaid FP, 0 native errors). Caveat: 10.0% silence phantoms (2/20: single-char `'g'` on 3 s exact-zero clips only, 0/10 on −60 dBFS mic floor, vs 70.0% on `sensevoice-small`). **Blocked** on physical 6 GB / 8 GB Android PSS & macOS footprint verification before any catalogue or Gradle change.

| Gate | Criterion | Measured Result (`haas-ja-v1.0-int8` on `2.0.4`) | Status |
|---|---|---|---|
| FLEURS `ja` CER vs `sensevoice-small` | < 8.55% paired (and < 7.78% catalogue) | **4.71%** [3.45, 6.14] (Δ -3.83 [-5.12, -2.59] *) | **PASS** |
| Conversational Japanese CER (ReazonSpeech) | < 28.83% (`sensevoice-small`) | **4.74%** [2.78, 7.18] (Δ -24.09 [-32.14, -17.49] *) | **PASS** |
| Dictionary Hotwords (`bpe.vocab` + `modified_beam_search`) | Positive recall gain, 0 native errors, no severe non-entity regression | Recall **80.82%** (+3.19 pp vs greedy), non-entity CER Δ -0.76 pp, 0 unsaid FP, 0 native errors | **PASS** |
| Silence Hallucination Rate (20 clips) | < 2.0% phantoms, 0 loops | **10.0%** (2/20), 0 loops | **FAIL** |
| 5 dB Babble Stress CER (50 clips) | Report CER & degradation vs baselines | **18.04%** (+13.12 pp vs clean), 0 loops | **MEASURED** |
| Host CPU Speed & Linux `VmHWM` | RTF < 0.50 (>= 2.0x RT), comparable RAM to 651 MB streaming baseline | Greedy: **6.58x** (2t) / **9.5x** (4t), VmHWM **1055.9 MB**; Beam+HW: **4.26x** (2t), VmHWM **1053.8 MB** | **PASS** |
| `sherpa-onnx 2.0.4` AAR ABI Coverage | Covers `armeabi-v7a`, `arm64-v8a`, `x86_64` | Verified `arm64-v8a, armeabi-v7a, x86, x86_64` (SHA-256 `1a0408dd0b315e20…`) | **PASS** |
| Physical Android 6 GB & 8 GB Peak PSS / RTF / Cold Load | Within `MemoryTier.kt` limits on real devices | **Not measured** (`adb` / physical Android devices unavailable in Linux sandbox) | **UNVERIFIED (BLOCKER)** |

## 2. FLEURS `ja` Head-to-Head Accuracy (100 Clips, 95% Paired Bootstrap CI)

All four models scored on the exact same 100 evenly-strided `google/fleurs` `ja_jp` test clips (0.5 peak scaling, 30 s quietest-cut segmentation, `BasicTextNormalizer`, `jiwer` CER, 2 CPU threads, 10,000 paired bootstrap resamples).

| Model | Disk | Hotwords | CER % [95% CI] | Haas Δ vs Model [95% CI] | RTF (RTFx) | Loops | Published Full Split (650) |
|---|---|---|---:|---|---:|---:|---|
| `haas-ja-v1.0-int8` | 629 MB | Yes (`bpe.vocab`) | **4.71%** [3.45, 6.14] | — (candidate) | 0.151 (6.61x) | 0 | — (vendor claim: 6.12% asr-ja-bench v1.1) |
| `sensevoice-small` | 229 MB | No | **8.55%** [6.86, 10.36] | -3.83 [-5.12, -2.59] * | 0.075 (13.29x) | 0 | 7.78% (650) |
| `nemotron-3.5-0.6b-560ms` | 651 MB | No (streaming) | **15.70%** [13.54, 18.0] | -10.99 [-12.78, -9.29] * | 0.482 (2.08x) | 0 | 14.53% (650) |
| `granite-speech-5.0-470m-turboctc` | 551 MB | No (CTC) | **6.32%** [4.86, 7.97] | -1.60 [-2.67, -0.69] * | 0.085 (11.81x) | 0 | 4.68% (650, PR #135) |

`*` indicates the 95% paired bootstrap confidence interval excludes zero.

## 3. Public Conversational Japanese Accuracy (`japanese-asr/ja_asr.reazonspeech_test`, 100 Clips)

100 evenly-strided spontaneous/broadcast Japanese clips (>= 1.5 s) from `japanese-asr/ja_asr.reazonspeech_test` (revision `dd08bfb9dfc1`), identical preprocessing and CER normalization.

| Model | Clips | Audio (s) | CER % [95% CI] | Haas Δ vs Model [95% CI] | RTF (RTFx) | Loops |
|---|---:|---:|---:|---|---:|---:|
| `haas-ja-v1.0-int8` | 100 | 617.2 | **4.74%** [2.78, 7.18] | — (candidate) | 0.225 (4.45x) | 0 |
| `sensevoice-small` | 100 | 617.2 | **28.83%** [21.65, 37.73] | -24.09 [-32.14, -17.49] * | 0.091 (11.03x) | 0 |
| `nemotron-3.5-0.6b-560ms` | 100 | 617.2 | **29.14%** [22.84, 36.59] | -24.41 [-31.67, -18.09] * | 0.433 (2.31x) | 0 |
| `granite-speech-5.0-470m-turboctc` | 100 | 617.2 | **10.79%** [7.14, 15.47] | -6.06 [-10.22, -2.67] * | 0.110 (9.07x) | 0 |

## 4. Japanese Dictionary Hotword Biasing (`bpe.vocab` + `modified_beam_search`)

Evaluated on all entity-bearing clips from the FLEURS `ja` + ReazonSpeech `test` sets (katakana compounds >= 3 chars and Latin/alphanumeric technical terms >= 2 chars), passing 30-term `/`-separated hotword strings (`hotwords_score=1.5`, `modeling_unit="bpe"`) matching `SherpaGuard.kt:L22-L26`, `OfflineRecognizerFacade.kt:L49-L54`, `SherpaOfflineRecognizerConfig.kt:L112-L117`, and `SpeechHotwords.kt:L117-L123`.

| Configuration | Clips | Entities | Entity Recall % [95% CI] | Overall CER % [95% CI] | Non-Entity CER % [95% CI] | Unsaid Hint FP | Native Errors | RTF (RTFx) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `haas-greedy` | 99 | 219 | **77.63%** [70.63, 84.28] | 5.15% [3.67, 6.75] | 8.85% [6.49, 11.51] | N/A | 0 | 0.248 (4.03x) |
| `haas-beam-no-hotwords` | 99 | 219 | **78.54%** [71.69, 85.0] | 5.26% [3.74, 6.9] | 8.88% [6.42, 11.6] | N/A | 0 | 0.305 (3.28x) |
| `haas-beam+hotwords` | 99 | 219 | **80.82%** [74.51, 86.7] | 5.06% [3.57, 6.68] | 8.09% [5.86, 10.59] | 0 | 0 | 0.290 (3.45x) |
| `sensevoice-small` | 99 | 219 | **63.47%** [56.13, 70.77] | 11.59% [9.16, 14.49] | 17.08% [13.44, 21.42] | N/A | 0 | 0.077 (12.94x) |
| `nemotron-3.5-0.6b-560ms` | 99 | 219 | **71.23%** [64.78, 77.39] | 17.56% [14.82, 20.65] | 22.91% [19.27, 27.11] | N/A | 0 | 0.470 (2.13x) |
| `granite-speech-5.0-470m-turboctc` | 99 | 219 | **80.37%** [74.35, 86.06] | 7.16% [5.4, 9.07] | 11.28% [8.73, 14.0] | N/A | 0 | 0.087 (11.43x) |

### Paired Hotword Deltas (`haas-ja-v1.0-int8`)

- **`beam+hotwords` vs `greedy`:** Entity recall **+3.19 pp** `[1.08, 5.58]`, overall CER **-0.09 pp** `[-0.36, 0.19]`, non-entity CER **-0.76 pp** `[-1.71, 0.09]`.
- **`beam+hotwords` vs `beam-no-hotwords`:** Entity recall **+2.28 pp** `[0.47, 4.37]`, overall CER **-0.20 pp** `[-0.4, -0.04]`, non-entity CER **-0.79 pp** `[-1.59, -0.13]`.
- **`beam-no-hotwords` vs `greedy` (beam search overhead alone):** Entity recall **+0.91 pp** `[0.0, 2.44]`, overall CER **+0.11 pp** `[-0.06, 0.32]`.

### `bpe.vocab` Parity & Native Hotword Parsing Probes (`SherpaGuard.kt` / `SpeechHotwords.kt`)

- **`vocabularyMatchesTokens(bpe.vocab, tokens.txt)`:** `exactParity=True` (3072 BPE pieces vs 3072 non-blank tokens in `tokens.txt`). Compatible with existing `SpeechHotwords.kt:L61-L73` without modification.
- **Edge-case `create_stream(hotwords)` probes:** 11/12 succeeded without native exception.
  - Failed case `malformed_colon_score` (`スクライブキー :abc`): `ValueError: stof` (Note: `isOfflineHotword` in `OfflineHotwords.kt` filters tokens starting with `:` or `#`, and `OfflineRecognizerFacade.kt:L49-L54` catches `SherpaNativeException` and falls back to `createStream()`).

## 5. Silence Hallucinations & 5 dB Babble Noise Stress Test

Silence set: 20 clips (3 s, 5 s, 10 s, 15 s, 20 s × 2 copies each of pure zeros and −60 dBFS mic floor). Babble set: 50 FLEURS `ja` clips mixed with the sum of 3 other FLEURS `ja` clips scaled to 5 dB below the target (matching `bench/asr/README.md:L11-L12`).

| Model | Silence Phantoms | Silence Rate | Silence Loops | Clean CER (50) | 5 dB Babble CER [95% CI] | Babble Δ | Babble Loops |
|---|---:|---:|---:|---:|---|---:|---:|
| `haas-ja-v1.0-int8` | 2/20 | **10.0%** | 0 | 4.92% | **18.04%** [13.77, 22.73] | +13.12 pp | 0 |
| `sensevoice-small` | 14/20 | **70.0%** | 0 | 9.04% | **24.22%** [19.0, 30.06] | +15.18 pp | 0 |
| `nemotron-3.5-0.6b-560ms` | 0/20 | **0.0%** | 0 | 17.54% | **42.51%** [37.11, 48.37] | +24.97 pp | 0 |
| `granite-speech-5.0-470m-turboctc` | 0/20 | **0.0%** | 0 | 7.23% | **27.80%** [22.25, 33.91] | +20.57 pp | 0 |

**Silence phantom diagnostic:** `haas-ja-v1.0-int8` emitted phantoms only on exact-zero 3 s clips (`silence_zero_3s_1` → `g`, `silence_zero_3s_2` → `g`) and produced **0/10** phantoms on −60 dBFS mic-floor clips (and 0/8 on 5–20 s exact-zero clips), versus `sensevoice-small` which emitted Korean `'그.'` on 14/20 clips across both zeros and mic floor.

## 6. Isolated Linux Resource Profile & `sherpa-onnx 2.0.4` Android AAR Verification

Measured in isolated Linux x86_64 subprocesses (`sherpa-onnx 2.0.4`, 5 pre-extracted FLEURS `ja` WAVs, 2-thread and 4-thread CPU runs). `granite-speech-5.0-470m-turboctc` includes PyTorch/torchaudio front-end RAM in the Python harness.

| Configuration | Cold Load (2t / 4t) | CPU RTF (2t / 4t) | CPU RTFx (2t / 4t) | Linux `VmHWM` Peak RSS (2t / 4t) |
|---|---|---|---|---|
| `haas-ja-v1.0-int8` | 6.06s / 4.19s | 0.152 / 0.105 | **6.58x** / **9.5x** | **1055.9 MB** / **1060.9 MB** |
| `haas-ja-v1.0-int8+hotwords` | 4.03s / 4.09s | 0.234 / 0.243 | **4.26x** / **4.12x** | **1053.8 MB** / **1052.2 MB** |
| `sensevoice-small` | 1.96s / 1.93s | 0.074 / 0.044 | **13.46x** / **22.86x** | **461.2 MB** / **459.2 MB** |
| `nemotron-3.5-0.6b-560ms` | 6.26s / 3.19s | 0.416 / 0.428 | **2.41x** / **2.33x** | **1044.6 MB** / **1057.3 MB** |
| `granite-speech-5.0-470m-turboctc` | 6.53s / 7.56s | 0.086 / 0.053 | **11.62x** / **18.95x** | **1606.7 MB** / **1606.8 MB** |

### `sherpa-onnx 2.0.4` Android AAR Verification

- **URL:** `https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-2.0.4.aar`
- **Size:** `58,117,176` bytes
- **SHA-256:** `1a0408dd0b315e20c2f7a340476c56e5581e923f44e0dc38e9f7750640905efc`
- **JNI ABIs:** `arm64-v8a, armeabi-v7a, x86, x86_64` — covers all ScribeKey `abiFilters` (`arm64-v8a, armeabi-v7a, x86_64` in `scribekey/app/build.gradle.kts:L106`): **PASS**.

## 7. License Provenance & Exact Artifact SHA-256 Digests

Full machine-readable manifest including ONNX metadata (`decoder_state_dim=20480`, `is_tdt=1`, `vocab_size=3072`, `feat_dim=128`) and initializer quantization dtypes is recorded in [`artifacts.json`](artifacts.json).

| Model / Artifact | License | File | Size (bytes) | SHA-256 |
|---|---|---|---:|---|
| `haas-ja-v1.0-int8` (tarball) | Apache-2.0 | `sherpa-onnx-nemo-haas-ja-v1.0-int8.tar.bz2` | 541,464,558 | `a5e4c4a05ea49587b4c3b1b269aad3e247f0f19d966f9df3d6813210a0f2edb1` |
| `haas-ja-v1.0-int8` | Apache-2.0 | `encoder.int8.onnx` | 652,283,116 | `3c9223f05eb8fb24901709c8b56cfe56459fa01f6702c824085ca16fd979e16f` |
| `haas-ja-v1.0-int8` | Apache-2.0 | `decoder.int8.onnx` | 3,999,407 | `908f927904f173b887df5c8b856a0111b813371f92971084ec8bc1eaff996dfa` |
| `haas-ja-v1.0-int8` | Apache-2.0 | `joiner.int8.onnx` | 3,057,993 | `bbd7583a0cad71cc5314d2076057cf7a36de62f9298f708211d9584a6dbbf196` |
| `haas-ja-v1.0-int8` | Apache-2.0 | `bpe.vocab` | 36,881 | `8a2a038302c5d5e255cbd37aeac576270a243afd4ede582505a6601a04e8b16a` |
| `haas-ja-v1.0-int8` | Apache-2.0 | `tokens.txt` | 28,704 | `ec78b13c5d9f156cf0d5fdbd6b5aec5785680f319c92630c11d5d11b14b83a84` |
| `sensevoice-small` | FunASR-Model-License | `model.int8.onnx` | 239,233,841 | `c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51` |
| `sensevoice-small` | FunASR-Model-License | `tokens.txt` | 315,894 | `f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc` |
| `nemotron-3.5-0.6b-560ms` | NVIDIA-Open-Model-License | `encoder.int8.onnx` | 657,601,403 | `012e9321373af99021415e0b0eb3ec827b4be3153be6f30d9b448fe65e896e68` |
| `nemotron-3.5-0.6b-560ms` | NVIDIA-Open-Model-License | `decoder.int8.onnx` | 14,978,075 | `19f9c98fc6d0a2c33a65a43b36fdb2e914c26c0aa9764be3aebc502a1e982fb0` |
| `nemotron-3.5-0.6b-560ms` | NVIDIA-Open-Model-License | `joiner.int8.onnx` | 9,504,438 | `4101c7c679a0bc30483794b27a059e34e79232aa2068d78d51231a22c8b0d7ce` |
| `nemotron-3.5-0.6b-560ms` | NVIDIA-Open-Model-License | `tokens.txt` | 131,440 | `729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a` |
| `granite-speech-5.0-470m-turboctc` | Apache-2.0 | `onnx/model_int8.onnx` | 551,294,349 | `373123d8250a65fe04a4465ab9b2c7b128f3f730831a65a75beee26bef31110f` |
| `granite-speech-5.0-470m-turboctc` | Apache-2.0 | `tokenizer.json` | 1,699,784 | `a1c3ca763ce0690faf0df3456365358547acfdf766122c9e4a69be8e8708042e` |

## 8. Explicit Unverified Items & Missing-Evidence Flags (Before Any Promotion)

- [ ] **Physical Android 6 GB & 8 GB device profiling (`adb` unavailable in sandbox):** Cold-load latency, ARM64 NEON RTF (greedy and `modified_beam_search` + hotwords), and peak Android PSS (`adb shell dumpsys meminfo`) have **not** been measured on physical 6 GB or 8 GB Android devices with the `sherpa-onnx-2.0.4.aar` debug build and `NemoTransducerConfig`. Linux x86_64 `VmHWM` (~1,056 MB, matching `nemotron-3.5-0.6b-560ms` at ~1,045 MB) is a proxy only and does not verify 6 GB Android RAM headroom.
- [ ] **macOS `ledger_phys_footprint_peak` across all 18 speech entries:** Bumping `sherpa-onnx` from `2.0.2` to `2.0.4` requires re-measuring all shipped models on macOS via `scribekey/apple/SpeechRun/sherpa/catalogue.sh` and verifying ADR 0066 (< 1/3 RAM cap) plus `CLUSTER_DISTANCE_THRESHOLD` co-tuning for diarization (see `../sherpa-2.0.4-rumble-2-flash/README.md`).
- [ ] **No streaming mode in `Haas-ja-v1.0`:** `Haas-ja-v1.0` is offline-only (`SEGMENTED`); it cannot replace `nemotron-3.5-0.6b-560ms` for live streaming Japanese dictation (unlike `third-intelligence/Haas-ja-v1.5`, whose streaming/ONNX/GGUF claims remain unverified locally).
- [ ] **Full 650-clip FLEURS `ja` split & real-user mixed JP-EN dictation audio:** This discriminating benchmark evaluated 100 evenly-strided FLEURS `ja` clips and 100 ReazonSpeech `test` clips. Full 650-clip FLEURS `ja` confirmation (`--max-clips 0`) is required before publishing catalogue accuracy grades.
- [ ] **Vendor `asr-ja-bench v1.1` claim (6.12% weighted strict CER):** Remains unverified on the full 5-corpus vendor suite; local scoring used ScribeKey's `BasicTextNormalizer` + `jiwer` CER methodology.

## 9. Reproducing This Benchmark & Local Android Profiling

```bash
uv venv --python 3.12 /tmp/haas-bench-venv
uv pip install --python /tmp/haas-bench-venv/bin/python sherpa-onnx==2.0.4 onnxruntime onnx jiwer whisper-normalizer soundfile numpy pyarrow huggingface_hub pyyaml scipy 'tokenizers<0.23'
uv pip install --python /tmp/haas-bench-venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchaudio

PY=/tmp/haas-bench-venv/bin/python
$PY bench/asr/haas-ja-v1-int8/run_bench.py artifacts
$PY bench/asr/haas-ja-v1-int8/run_bench.py fleurs --model all --max-clips 100
$PY bench/asr/haas-ja-v1-int8/run_bench.py conversational --model all --max-clips 100
$PY bench/asr/haas-ja-v1-int8/run_bench.py hotwords
$PY bench/asr/haas-ja-v1-int8/run_bench.py stress --model all --babble-clips 50
$PY bench/asr/haas-ja-v1-int8/run_bench.py profile
$PY bench/asr/haas-ja-v1-int8/score.py
```

### Local Android Debug Profiling Procedure (6 GB & 8 GB Devices)

1. In a local throwaway branch of `scribekey`, temporarily set `sherpaOnnxVersion = "2.0.4"` and `sherpaOnnxAarSha256 = "1a0408dd0b315e20c2f7a340476c56e5581e923f44e0dc38e9f7750640905efc"` in `build.gradle.kts:L65-L68`.
2. Sideload `sherpa-onnx-nemo-haas-ja-v1.0-int8` via local model import (`nemo_transducer`) with `bpe.vocab` installed as `haas-ja-v1.0-int8.bpe.vocab`.
3. Measure cold-load time, decode RTF (greedy vs `modified_beam_search` + 30 Japanese hotwords), and peak PSS via `adb shell dumpsys meminfo app.scribekey.debug | grep -E 'TOTAL PSS|Native Heap'` on representative 6 GB and 8 GB ARM64 devices before proposing any production Gradle or catalogue bump.
