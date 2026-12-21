# Isolated `sherpa-onnx 2.0.4` Benchmark: `Reson8/Rumble-2-Flash` INT8 & Full-Length Diarization (2026-12-20)

Head-to-head CPU benchmark inside an isolated `sherpa-onnx==2.0.4` Python virtual environment (`provider="cpu"`, ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation) evaluating `Reson8/Rumble-2-Flash` INT8 (`sherpa-onnx-rumble-2-flash-int8-2026-12-04.tar.bz2`, 533.7 MiB) against `sensevoice-small` and `qwen3-asr-0.6b`, alongside a full-length meeting diarization threshold sweep (`0.60`–`0.75`) with `SpeakerMergePolicy(mergeSimilarity = 0.6f)`.

> **Guardrail status:** Benchmark & evidence gate only. Zero production runtime pins (`scribekey/build.gradle.kts`, `scribekey/apple/project.yml`, `scribekey/apple/SpeechRun/sherpa/Package.swift`), catalogue entries (`catalog/speech.yaml`), or guardrails (`src/scribekey_models/guardrails.py`) were modified.

## 1. Executive Go / No-Go Verdict & Gate Scorecard

**Overall `Reson8/Rumble-2-Flash` INT8 Recommendation:** **NO-GO for Rumble-2-Flash promotion (failed ASR quality/hallucination gates)**

| Gate | Requirement | `rumble-2-flash-int8` (`2.0.4`) | Verdict |
|---|---|---|---|
| Cantonese `yue` CER | < 15.0% | 44.44% | **FAIL** |
| Unsaid-hint hallucinations (340 clips, 30 hints) | < 10 | 2 | **PASS** |
| Silence phantom rate (20 clips) | < 2.0% | 50.0% (10/20) | **FAIL** |
| 5 dB babble decoder loops | < 2.0% | 3.3% (1/30) | **FAIL** |
| CPU RTF (2 threads / 4 threads) | >= 2.0x (2t / 4t) | 3.62x / 3.03x | **PASS** |
| `<digits>` token integrity (PR #4395 / PR #4295) | 0 control token leaks (<digits>/<nodigits>/<|...|>) | 0 leaks; 19/22 digit tokens matched | **PASS** |

### Key Diagnostic Findings (`Reson8/Rumble-2-Flash` INT8 on `sherpa-onnx 2.0.4`)

- **Non-EU language-header stops & prefix leaks:** Under `sherpa-onnx 2.0.4`'s default Qwen3-ASR prompt/parser, `rumble-2-flash-int8` frequently emits only the bare header (`'language Korean'`, `'language Thai'`, `'language Indonesian'`, `'language Vietnamese'`) and terminates before emitting transcript text, or leaks the header prefix (`'language Polish. ...'`, `'language English. ...'` on 37/340 `+hints` clips). This drives catastrophic error rates on `th` (97.31%), `id` (92.68%), `ko` (92.30%), `vi` (81.86%), and `hi` (59.23%).
- **Cantonese `yue` CER (44.44%, FAIL `< 15%`):** Emits Simplified Chinese on Traditional `yue_hant_hk` references alongside phonetic substitutions, trailing `qwen3-asr-0.6b` (12.59%) by +31.85 pp.
- **Silence & babble hallucinations (FAIL `< 2%`):** Hallucinates English phrases on 50.0% (10/20) of silence clips (`"I'm not sure."`, `"The first one is the first one."`) and triggers 1 repetition loop (3.3%, 1/30) plus 9 header leaks on 5 dB babble, whereas `qwen3-asr-0.6b` produces 0.0% silence phantoms and 0.0% babble loops.
- **Positive signals verified on `2.0.4`:** `<digits>` control token integrity (PR #4395 / PR #4295) **PASSES** with 0 leaked control tokens and 19/22 numeric digits formatted cleanly (`$1,428.50`, `2.0.4`, `34.5%`, `0.60`, `0.75`) vs 0/22 on `qwen3-asr-0.6b`; unsaid-hint hallucinations drop to **2** (PASS `< 10`); and isolated Linux `VmHWM` peak RSS is **~410–435 MB lower** than `qwen3-asr-0.6b` (1,532.5–1,537.4 MB vs 1,941.0–1,971.7 MB) with CPU RTF 3.62x (2t) / 3.03x (4t) (PASS `>= 2.0x`).

## 2. Pinned Artifacts & Critical x86_64 AVX2 Signed-`QInt8` Finding

- **Tarball:** `sherpa-onnx-rumble-2-flash-int8-2026-12-04.tar.bz2` (559,668,201 B / 533.7 MiB), SHA-256 `c79f486d5a042af4c1ab7b53e481422fa7692a02a5f3bc8985e2c984439d1c41`.
- **Core ONNX files:** `conv_frontend.onnx` (44,147,300 B, `4d705c520fc7cd77…`), `encoder.int8.onnx` (177,181,270 B, `929b6873de1261ef…`), `decoder.int8.onnx` (426,401,381 B, `cce835bdd140e68f…`). Full per-file SHA-256 manifest in [`artifacts.json`](artifacts.json).
- **Architecture & Wrapper Cost:** `Reson8/Rumble-2-Flash` uses the 14-layer `Qwen3-ASR` architecture and maps directly to existing `Qwen3AsrConfig` in `scribekey/app/src/main/java/app/scribekey/transcription/SherpaOfflineRecognizerConfig.kt:L195-L206` (no new recognizer family wrapper needed if promoted).
- **Critical x86_64 AVX2 `u8s8` saturation finding:** The official k2-fsa tarball ships signed `QInt8` (`int8`) weights in `decoder.int8.onnx` (99 `MatMulInteger` nodes) and `encoder.int8.onnx` (110 nodes), unlike `qwen3-asr-0.6b` which ships `QUInt8` (`uint8`) decoder weights. On AVX2-only x86_64 CPUs (without AVX-512 VNNI), stock `decoder.int8.onnx` overflows ORT's 16-bit `VPMADDUBSW` accumulator and collapses every decode into repetition loops (`'gether\nThe first one, the first one...'`). To measure true model accuracy matching ARM64 / Apple Silicon / AVX-512 VNNI arithmetic without re-quantization, `run_bench.py` applies the exact lossless algebraic identity `W_u8 = W_i8 + 128`, `b_zero_point = 128`. Note: if ScribeKey ever runs on Intel x86_64 Macs or AVX2 CI, `QUInt8` weights are mandatory.

## 3. FLEURS Head-to-Head Accuracy on `sherpa-onnx 2.0.4` (95% Paired Bootstrap CI)

Evaluated on the exact PR #125 deterministic evenly-strided clip IDs (60 clips for `yue`; 25 clips per language for `zh, ar, hi, vi, th, id, ja, ko, el, pl`), 0.5 peak scaling, 30 s quietest-cut segmentation, 10,000 paired bootstrap resamples (`rumble-2-flash-int8` and `sensevoice-small` at 2 threads; `qwen3-asr-0.6b` at 4 threads — see Section 6 for controlled isolated 2-thread and 4-thread RTF).

| Lang | Metric | Clips | Model | Error % [95% CI] | Δ vs SenseVoice [95% CI] | Δ vs Qwen3-ASR [95% CI] | Tag Leaks | Loops | RTF | Catalogue Full Split |
|---|---|---|---|---|---|---|---|---|---|---|
| `yue` | CER | 60 | `qwen3-asr-0.6b` | 12.59% [9.22, 16.36] | -27.05 [-30.22, -23.8] * | — | 0 | 0 | 2.93x | 10.04% (819) |
| `yue` | CER | 60 | `rumble-2-flash-int8` | 44.44% [40.32, 48.85] | +4.81 [2.1, 7.49] * | +31.85 [27.77, 36.01] * | 4 | 1 | 2.49x | — |
| `yue` | CER | 60 | `sensevoice-small` | 39.63% [36.44, 42.74] | — | +27.05 [23.8, 30.22] * | 0 | 0 | 9.87x | 37.73% (819) |
| `zh` | CER | 25 | `qwen3-asr-0.6b` | 8.92% [3.55, 14.77] | +1.39 [-0.86, 4.07] | — | 0 | 0 | 3.26x | 7.96% (945) |
| `zh` | CER | 25 | `rumble-2-flash-int8` | 13.21% [7.69, 19.14] | +5.68 [3.17, 8.55] * | +4.29 [2.35, 6.76] * | 0 | 0 | 3.46x | — |
| `zh` | CER | 25 | `sensevoice-small` | 7.53% [3.28, 12.39] | — | -1.39 [-4.07, 0.86] | 0 | 0 | 9.70x | 8.05% (945) |
| `ar` | WER | 25 | `qwen3-asr-0.6b` | 27.54% [20.84, 34.89] | — | — | 0 | 0 | 2.37x | 33.50% (428) |
| `ar` | WER | 25 | `rumble-2-flash-int8` | 32.85% [23.58, 43.04] | — | +5.31 [-0.47, 11.37] | 10 | 0 | 1.95x | — |
| `hi` | WER | 25 | `qwen3-asr-0.6b` | 22.66% [15.46, 29.12] | — | — | 0 | 0 | 1.29x | 24.03% (418) |
| `hi` | WER | 25 | `rumble-2-flash-int8` | 59.23% [43.73, 74.7] | — | +36.57 [21.05, 53.87] * | 19 | 1 | 2.40x | — |
| `vi` | WER | 25 | `qwen3-asr-0.6b` | 12.67% [8.25, 17.94] | — | — | 0 | 0 | 2.73x | 13.44% (857) |
| `vi` | WER | 25 | `rumble-2-flash-int8` | 81.86% [66.04, 94.36] | — | +69.19 [53.36, 82.53] * | 23 | 0 | 4.71x | — |
| `th` | CER | 25 | `qwen3-asr-0.6b` | 12.02% [6.2, 20.62] | — | — | 0 | 0 | 1.46x | 11.61% (1021) |
| `th` | CER | 25 | `rumble-2-flash-int8` | 97.31% [90.41, 101.28] | — | +85.29 [76.33, 92.3] * | 24 | 0 | 4.23x | — |
| `id` | WER | 25 | `qwen3-asr-0.6b` | 14.23% [8.38, 20.04] | — | — | 0 | 0 | 2.60x | 16.05% (687) |
| `id` | WER | 25 | `rumble-2-flash-int8` | 92.68% [81.63, 100.0] | — | +78.46 [64.03, 89.7] * | 24 | 0 | 4.82x | — |
| `ja` | CER | 25 | `qwen3-asr-0.6b` | 8.36% [5.63, 11.33] | +2.89 [0.51, 5.38] * | — | 0 | 0 | 3.00x | 12.08% (650) |
| `ja` | CER | 25 | `rumble-2-flash-int8` | 27.41% [19.09, 37.02] | +21.95 [13.49, 31.98] * | +19.05 [9.87, 29.87] * | 11 | 0 | 1.37x | — |
| `ja` | CER | 25 | `sensevoice-small` | 5.47% [3.8, 7.23] | — | -2.89 [-5.38, -0.51] * | 0 | 0 | 13.61x | 7.78% (650) |
| `ko` | CER | 25 | `qwen3-asr-0.6b` | 3.45% [1.65, 5.61] | -1.50 [-4.66, 0.68] | — | 0 | 0 | 2.80x | 6.98% (382) |
| `ko` | CER | 25 | `rumble-2-flash-int8` | 92.30% [79.77, 99.83] | +87.35 [75.18, 95.87] * | +88.85 [76.59, 96.9] * | 23 | 0 | 5.17x | — |
| `ko` | CER | 25 | `sensevoice-small` | 4.96% [2.23, 8.42] | — | +1.50 [-0.68, 4.66] | 0 | 0 | 13.56x | 8.51% (382) |
| `el` | WER | 25 | `qwen3-asr-0.6b` | 63.50% [56.45, 70.68] | — | — | 0 | 0 | 1.24x | 66.30% (650) |
| `el` | WER | 25 | `rumble-2-flash-int8` | 38.88% [27.15, 51.25] | — | -24.62 [-33.03, -16.49] * | 13 | 0 | 1.15x | — |
| `pl` | WER | 25 | `qwen3-asr-0.6b` | 42.83% [34.55, 52.34] | — | — | 0 | 0 | 2.13x | 42.15% (758) |
| `pl` | WER | 25 | `rumble-2-flash-int8` | 30.51% [19.13, 44.89] | — | -12.32 [-27.26, 4.34] | 24 | 0 | 2.86x | — |

`*` indicates the 95% paired bootstrap confidence interval excludes zero.

## 4. 340-Clip Synthetic Entity Set & Unsaid-Hint Hallucinations

All 340 clips (68 sentences × 5 Piper LibriTTS-R medium voices, 585 term uses) evaluated with and without 30-term prompt hints (`MAX_PROMPT_HOTWORDS`). Gate: `< 10` unsaid-hint hallucinations.

| Run (`sherpa-onnx 2.0.4`) | Clips | WER % [95% CI] | Entity Match % [95% CI] | Unsaid Hints Written | Gate (<10) | Loops | Tag Leaks | RTF |
|---|---|---|---|---|---|---|---|---|
| `qwen3-asr-0.6b+hints` | 340 | 17.72% [13.21, 23.02] | 69.40% [65.1, 73.65] | 227 | **FAIL** | 0 | 0 | 1.39x |
| `qwen3-asr-0.6b` | 340 | 18.72% [16.73, 20.75] | 44.10% [39.44, 48.75] | N/A (no hints) | N/A | 0 | 0 | 2.12x |
| `rumble-2-flash-int8+hints` | 340 | 17.72% [15.52, 20.02] | 55.38% [50.7, 60.0] | 2 | **PASS** | 0 | 37 | 1.75x |
| `rumble-2-flash-int8` | 340 | 17.07% [15.3, 18.84] | 47.69% [43.31, 52.28] | N/A (no hints) | N/A | 0 | 0 | 2.34x |
| `sensevoice-small` | 340 | 24.13% [22.22, 26.01] | 25.81% [22.2, 29.62] | N/A (no hints) | N/A | 0 | 0 | 11.66x |

## 5. Silence, 5 dB Babble-Noise & `<digits>` Token Integrity (PR #4395 / PR #4295)

20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × pure zeros and −60 dBFS mic floor), 5 dB babble-noise FLEURS clips, and 5 numeric `<digits>` integrity probes. Gates: `< 2%` silence phantom, `< 2%` babble loops, `0` `<digits>` / control-token leaks.

| Model (`2.0.4`) | Silence Phantom | Silence Loops | Silence Tag Leaks | Babble Clips | Babble Loops | Babble Tag Leaks | `<digits>` Token Leaks | Digit Match | Gate |
|---|---|---|---|---|---|---|---|---|---|
| `qwen3-asr-0.6b` | 0.0% (0/20) | 0 | 1 | 30 | 0.0% (0/30) | 0 | 0 | 0/22 | **PASS** |
| `rumble-2-flash-int8` | 50.0% (10/20) | 0 | 2 | 30 | 3.3% (1/30) | 9 | 0 | 19/22 | **FAIL** |
| `sensevoice-small` | 70.0% (14/20) | 0 | 0 | 20 | 0.0% (0/20) | 0 | 0 | 22/22 | **FAIL** |

## 6. Isolated Linux Resource Profile (`VmHWM`, Cold Load, 2t/4t CPU RTF)

Measured in isolated Linux x86_64 subprocesses (`sherpa-onnx 2.0.4`, 3 FLEURS `zh` clips). Gate: CPU RTF `>= 2.0x`.

| Model | Disk Size | Cold Load (2t / 4t) | Linux `VmHWM` Peak RSS (2t / 4t) | CPU RTF (2t / 4t) | RTF Gate (>=2.0x) | Known Mac Peak |
|---|---|---|---|---|---|---|
| `rumble-2-flash-int8` | 533.7 MiB tarball (627.7 MiB extracted) | 4.13s / 5.05s | 1532.5 MB / 1537.4 MB | 3.62x / 3.03x | **PASS** | Not yet measured on macOS |
| `qwen3-asr-0.6b` | 942 MiB | 8.16s / 8.37s | 1941.0 MB / 1971.7 MB | 2.39x / 3.64x | **PASS** | 3,300 MB (exceeds 1/3 of 8 GB Mac) |
| `sensevoice-small` | 228 MiB | 2.05s / 2.05s | 426.7 MB / 429.0 MB | 13.17x / 22.67x | **PASS** | 900 MB |

## 7. Full-Length Meeting Diarization Validation (`sherpa-onnx 2.0.4`, `0.60`–`0.75`)

Re-ran `bench/diarization/` on `sherpa-onnx 2.0.4` across `FastClusteringConfig` thresholds `0.60, 0.65, 0.70, 0.75` (plus `0.90` regression check) on full-length multi-window meetings with ScribeKey `SpeakerMergePolicy(minSpeechShare = 0.05, mergeSimilarity = 0.6f)` and 10-minute `WINDOW_SAMPLES = 9_600_000` stitching, compared against the PR #119 `2.0.2` baseline (`14.54%` merged forgiving DER on `nemo-titanet-small` at `0.90`).

**Full-length evaluation set:** `ami_sdm__IS1009a.Array1-01` (839s, 4 spk), `ami_ihm__IS1009a.Mix-Headset` (839s, 4 spk), `voxconverse__cqfmj` (115s, 4 spk), `voxconverse__mxdpo` (196s, 2 spk), `aishell4__L_R003S01C02` (900s, 6 spk)

| Runtime | Embedding | Threshold | Raw Strict DER | Raw Forgiving DER | Raw Spk MAE | Merged Strict DER | Merged Forgiving DER | Merged Spk MAE | Δ Merged Forg vs `v2.0.4 @ 0.90` | vs PR #119 `2.0.2` (`14.54%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `2.0.4` | `nemo-titanet-small` | `0.60` | 67.66% | 56.47% | 18.20 | 32.31% | **21.14%** | 1.40 | -8.84 pp | +6.60 pp vs 45s 2.0.2 ref |
| `2.0.4` | `nemo-titanet-small` | `0.65` | 65.14% | 54.03% | 13.20 | 34.30% | **22.67%** | 1.60 | -7.30 pp | +8.13 pp vs 45s 2.0.2 ref |
| `2.0.4` | `nemo-titanet-small` | `0.70` | 62.01% | 50.27% | 10.40 | 41.48% | **30.65%** | 1.80 | +0.68 pp | +16.11 pp vs 45s 2.0.2 ref |
| `2.0.4` | `nemo-titanet-small` | `0.75` | 58.59% | 46.99% | 8.40 | 38.09% | **26.58%** | 1.60 | -3.39 pp | +12.04 pp vs 45s 2.0.2 ref |
| `2.0.4` | `nemo-titanet-small` | `0.90` | 51.63% | 42.10% | 3.00 | 40.88% | **29.97%** | 2.00 | baseline (0.90) | +15.43 pp vs 45s 2.0.2 ref |
| `2.0.4` | `3dspeaker-campplus-zh-en` | `0.60` | 60.46% | 48.34% | 11.80 | 41.65% | **31.21%** | 2.00 | +11.51 pp | +16.67 pp vs 45s 2.0.2 ref |
| `2.0.4` | `3dspeaker-campplus-zh-en` | `0.65` | 58.80% | 46.62% | 10.20 | 42.83% | **31.41%** | 2.00 | +11.71 pp | +16.87 pp vs 45s 2.0.2 ref |
| `2.0.4` | `3dspeaker-campplus-zh-en` | `0.70` | 53.39% | 42.06% | 7.00 | 36.42% | **25.02%** | 1.80 | +5.32 pp | +10.48 pp vs 45s 2.0.2 ref |
| `2.0.4` | `3dspeaker-campplus-zh-en` | `0.75` | 49.71% | 38.42% | 4.80 | 29.08% | **16.72%** | 1.40 | -2.97 pp | +2.18 pp vs 45s 2.0.2 ref |
| `2.0.4` | `3dspeaker-campplus-zh-en` | `0.90` | 49.38% | 39.61% | 2.60 | 31.46% | **19.70%** | 1.60 | baseline (0.90) | +5.16 pp vs 45s 2.0.2 ref |

**Full-length diarization takeaway (`sherpa-onnx 2.0.4` + `SpeakerMergePolicy(mergeSimilarity = 0.6f)`):**
- **Shipped `nemo-titanet-small`:** Lowering `CLUSTER_DISTANCE_THRESHOLD` from `0.90` to **`0.60`** cuts full-length merged forgiving DER by **-8.84 pp** (**29.97% → 21.14%**) and reduces speaker-count MAE from **2.00 → 1.40** (`0.65` is second-best at **22.67%**, -7.30 pp, MAE 1.60).
- **Candidate `3dspeaker-campplus-zh-en`:** Co-tuning to **`0.75`** achieves the best full-length result overall (**16.72%** merged forgiving DER, **-2.97 pp** vs `0.90` and **-4.42 pp** better than TitaNet @ `0.60`, with **1.40** speaker-count MAE).

## 8. Mandatory Blockers & Missing-Evidence Checklist Before Any Production `2.0.4` Bump

- [ ] **Physical Android peak PSS (6 GB Plus & 8 GB Flagship tiers):** Not measurable on Linux x86_64 (`adb` unavailable). Must confirm Android PSS via `adb shell dumpsys meminfo` within `MemoryTier.kt` limits before cataloguing any `Qwen3-ASR` / `Rumble-2-Flash` model.
- [ ] **macOS `ledger_phys_footprint_peak` across all 18 speech entries:** Bumping `sherpa-onnx` from `2.0.2` to `2.0.4` requires re-measuring all 18 entries in `scribekey-models/catalog/speech.yaml:L6-L9` via 3-pass `scribekey/apple/SpeechRun/sherpa/catalogue.sh` and updating `MAC_SHERPA_ONNX` in `scribekey-models/src/scribekey_models/guardrails.py:L591` (ADR 0066 `< 1/3` RAM cap).
- [ ] **Diarization threshold co-tuning in production:** Bumping `sherpa-onnx` to `2.0.4` requires lowering `CLUSTER_DISTANCE_THRESHOLD` from `0.9f` in `scribekey/app/src/main/java/app/scribekey/transcription/SherpaOfflineSpeakerDiarizer.kt:L41` to the co-tuned `0.60`–`0.75` operating point verified in Section 7 so `SpeakerMergePolicy` (`mergeSimilarity = 0.6f`) does not over-merge speakers.
- [ ] **Full 100% FLEURS splits:** This single-host CPU benchmark used the deterministic PR #125 subsets (60 clips `yue`, 25 clips per language for the other 10 languages). Full-split confirmation (`--max-clips 0`) is required before any catalogue promotion.
- [ ] **Official `CohereLabs/cohere-transcribe-2.0-nano` v2 remains BLOCKED on `v2.0.4`:** Upstream runtime support (PR #4481, PR #4493, PR #4535) landed on `k2-fsa/sherpa-onnx` `master` after the `v2.0.4` tag (2026-12-09). Evaluating official Cohere v2 requires the next tagged upstream release (`> 2.0.4`).
