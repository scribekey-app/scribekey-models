# Unified sherpa-onnx 2.0.2 Multilingual & Cantonese Benchmark (2026-12-19)

Head-to-head CPU benchmark (`provider="cpu"`, `sherpa-onnx 2.0.2`, ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation) comparing three Apache-2.0 candidates against `sensevoice-small` (shipped stable) and `qwen3-asr-0.6b` (shipped experimental). No catalogue entries, app runtime code, or user-facing releases were modified.

## 1. Decision Matrix & Gate Verdicts

| Rank | Candidate / Baseline | Languages (of 11) | Cantonese `yue` CER [95% CI] | Silence Phantom | Babble Loops | Cohere >15s Cutoff | Host RSS (x86_64) | CPU RTF (2t / 4t) | `isAttentionDecoder` | Wrapper Cost (`SherpaOnnxModelConfig.kt`) | Overall Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **Fun-ASR-MLT-Nano-2512** (reproduced QUInt8) | 9 (`yue,zh,ar,hi,vi,th,id,ja,ko`) | 22.06% [17.85, 26.25] | 50.0% (10/20) | 0.0% (0/30) | N/A | 1813 MB | 2.81x / 4.22x | `true` | New `FunAsrNanoConfig` + ScribeKey-hosted QUInt8 mirror (no sherpa bump) | **FAIL hallucination gates** (`yue` CER 22.06% >= 15%; 38 unsaid hints (>=10); 50% silence phantom + 2 loops); requires VAD gating + no-hint mode + Android/Mac RAM check before any promotion |
| **2** | **FireRedASR2-CTC** (`csukuangfj2` int8) | 2 (`yue,zh`) | 40.73% [37.4, 43.93] | 0.0% (0/20) | 0.0% (0/20) | N/A | 1056 MB | 2.01x / 2.83x | `false` | New `FireRedAsrCtcConfig` + `<sil>` strip (no sherpa bump, no loop guard needed) | **FAIL Cantonese CER gate** (40.73% CER: unpunctuated Simplified Chinese on Traditional `yue_hant_hk`; raw `<sil>` leaks on silence; narrow 2-language coverage) |
| **3** | **Cohere Transcribe 2 Nano** (`csukuangfj` official v2) | 7 (`ar,zh,ja,ko,vi,el,pl`, no `yue`) | N/A (unsupported) | N/A (decode crash) | N/A (decode crash) | **FAIL in 2.0.2** (100% empty on official v2; v1 proxy: el: 28.1% (18/64), pl: 3.7% (2/54), ar: 12.7% (8/63)) | 714 MB (v1 proxy) | 7.86x / 12.28x (v1 proxy) | `true` | **Blocked on sherpa-onnx > 2.0.2 bump** + `CohereTranscribeConfig` + no hotwords | **FAIL** (official v2 export crashes on decode in stock 2.0.2; v1 proxy truncates `el`/`pl`/`ar` >15s) |
| *Base* | `sensevoice-small` (shipped stable) | 4 (`yue,zh,ja,ko`) | 39.63% [36.39, 42.76] | 70.0% (14/20) | 0.0% (0/20) | N/A | 419 MB | 13.63x / 23.17x | `false` | Already wired (`SenseVoiceConfig`) | Baseline (37.73% full-split `yue` CER) |
| *Base* | `qwen3-asr-0.6b` (shipped experimental) | 11 (all) | 12.59% [9.21, 16.32] | 0.0% (0/20) | 0.0% (0/30) | N/A | 1813 MB | 2.51x / 3.79x | `true` | Already wired (`Qwen3AsrConfig`) | Baseline (3,300 MB Mac peak, 251 unsaid hints in 2026-12-11) |

## 2. Artifact Verification & Stock `sherpa-onnx 2.0.2` Compatibility

- **`FunAudioLLM/Fun-ASR-MLT-Nano-2512` (`e668123854a5dd7678f1dbca905aa54ab6df475d`)**: Reproduced from upstream PyTorch checkpoint using `export_funasr_mlt_nano.py` (based on `Wasser1462/FunASR-nano-onnx`, PR #2995). Crucial finding: signed `QInt8` dynamic quantization (including the 0-download personal repo `lorneluo/sherpa-onnx-funasr-mlt-nano-int8-2512@b0ac9e090ba6`) triggers ONNX Runtime AVX2 saturation and emits garbage (`'日本。'`) or empty strings on AVX2-only x86_64 CPUs. Quantizing both `encoder_adaptor` and `llm` with **per-channel `QUInt8` (`u8u8`)** produces a verified **963.5 MiB** bundle that loads and decodes cleanly in stock `sherpa-onnx 2.0.2`.
- **`csukuangfj2/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25` (`423be1acfdc5d8aaa5a485fb6263fe4ea8570b06`)**: Verified **740.0 MiB** (`model.int8.onnx` + `tokens.txt`), loads and decodes cleanly in stock `sherpa-onnx 2.0.2`.
- **`csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8` (`e8087fbfca7657daa7b26e19b91f4c4ce4f366ac`)**: Verified **910.5 MiB** checksums, loads without error, **but FAILS on every decode in stock `sherpa-onnx 2.0.2`**, throwing `Got invalid dimensions for input: in_n_layer_self_k_cache for the following indices index: 4 Got: 0 Expected: 128` and returning an empty string. Cause: exported on 2026-12-12 with `scripts/cohere_transcribe/v2/export_onnx.py` (5D KV cache `(4, batch, 4, S, 128)`), which requires a newer `sherpa-onnx` runtime than v2.0.2 (2026-11-19). To still measure Cohere Transcribe 2 Nano's non-English FLEURS accuracy and `>15 s` truncation rate in stock `sherpa-onnx 2.0.2`, we evaluated `Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8@9bff1a1247b6` (same Apache-2.0 weights, v1 tensor contract).

Full pinned commit SHAs and SHA-256 digests are recorded in [`artifacts.json`](artifacts.json).

## 3. FLEURS Head-to-Head Accuracy (95% Paired Bootstrap CI, 10,000 Resamples)

All models were evaluated on the exact same deterministic evenly-strided clip IDs per language (60 clips for `yue`; 25 clips per language for `zh, ar, hi, vi, th, id, ja, ko, el, pl`) with ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation, and 2 CPU threads. Full-split `sherpa-onnx 2.0.2` catalogue numbers from `bench/asr/fleurs/results/` are shown alongside baselines for cross-check.

| Lang | Metric | Clips | Model | Error % [95% CI] | Δ vs SenseVoice [95% CI] | Δ vs Qwen3-ASR [95% CI] | RTF (2t) | Catalogue Full Split |
|---|---|---|---|---|---|---|---|---|
| `yue` | CER | 60 | `firered-asr2-ctc` | 40.73% [37.4, 43.93] | +1.10 [0.05, 2.27] * | +28.15 [24.82, 31.49] * | 2.00x | — |
| `yue` | CER | 60 | `funasr-mlt-nano-2512` | 22.06% [17.85, 26.25] | -17.57 [-21.69, -13.58] * | +9.47 [4.56, 14.2] * | 2.24x | — |
| `yue` | CER | 60 | `qwen3-asr-0.6b` | 12.59% [9.21, 16.32] | -27.05 [-30.28, -23.75] * | — | 1.75x | 10.04% (819) |
| `yue` | CER | 60 | `sensevoice-small` | 39.63% [36.39, 42.76] | — | +27.05 [23.75, 30.28] * | 13.19x | 37.73% (819) |
| `zh` | CER | 25 | `cohere-nano-v1` | 11.01% [5.73, 16.72] | +3.48 [1.22, 6.02] * | +2.09 [-1.21, 5.17] | 7.03x | — |
| `zh` | CER | 25 | `firered-asr2-ctc` | 13.56% [7.88, 19.7] | +6.03 [3.49, 8.79] * | +4.63 [2.77, 6.74] * | 1.97x | — |
| `zh` | CER | 25 | `funasr-mlt-nano-2512` | 9.85% [4.5, 15.73] | +2.32 [0.24, 4.97] * | +0.93 [-0.35, 2.53] | 1.97x | — |
| `zh` | CER | 25 | `qwen3-asr-0.6b` | 8.92% [3.58, 14.84] | +1.39 [-0.83, 4.1] | — | 1.45x | 7.96% (945) |
| `zh` | CER | 25 | `sensevoice-small` | 7.53% [3.33, 12.22] | — | -1.39 [-4.1, 0.83] | 13.58x | 8.05% (945) |
| `ar` | WER | 25 | `cohere-nano-v1` | 14.73% [8.92, 20.98] | — | -12.80 [-18.75, -8.08] * | 6.54x | — |
| `ar` | WER | 25 | `funasr-mlt-nano-2512` | 29.47% [24.21, 34.88] | — | +1.93 [-3.33, 6.84] | 1.92x | — |
| `ar` | WER | 25 | `qwen3-asr-0.6b` | 27.54% [20.63, 34.86] | — | — | 1.70x | 33.50% (428) |
| `hi` | WER | 25 | `funasr-mlt-nano-2512` | 36.57% [24.82, 49.43] | — | +13.91 [1.94, 27.65] * | 0.99x | — |
| `hi` | WER | 25 | `qwen3-asr-0.6b` | 22.66% [15.6, 29.16] | — | — | 0.92x | 24.03% (418) |
| `vi` | WER | 25 | `cohere-nano-v1` | 5.96% [3.7, 8.66] | — | -6.71 [-10.81, -3.29] * | 7.66x | — |
| `vi` | WER | 25 | `funasr-mlt-nano-2512` | 9.19% [6.05, 12.99] | — | -3.48 [-6.68, -0.28] * | 1.80x | — |
| `vi` | WER | 25 | `qwen3-asr-0.6b` | 12.67% [8.31, 18.1] | — | — | 1.46x | 13.44% (857) |
| `th` | CER | 25 | `funasr-mlt-nano-2512` | 8.82% [4.01, 14.92] | — | -3.20 [-6.67, -0.86] * | 1.22x | — |
| `th` | CER | 25 | `qwen3-asr-0.6b` | 12.02% [6.08, 20.81] | — | — | 0.83x | 11.61% (1021) |
| `id` | WER | 25 | `funasr-mlt-nano-2512` | 19.72% [1.82, 40.21] | — | +5.49 [-11.69, 22.92] | 2.28x | — |
| `id` | WER | 25 | `qwen3-asr-0.6b` | 14.23% [8.43, 20.21] | — | — | 1.39x | 16.05% (687) |
| `ja` | CER | 25 | `cohere-nano-v1` | 3.30% [2.23, 4.33] | -2.17 [-3.74, -0.72] * | -5.06 [-7.52, -2.68] * | 7.88x | — |
| `ja` | CER | 25 | `funasr-mlt-nano-2512` | 2.49% [1.5, 3.47] | -2.97 [-4.58, -1.48] * | -5.87 [-8.87, -3.1] * | 2.34x | — |
| `ja` | CER | 25 | `qwen3-asr-0.6b` | 8.36% [5.61, 11.35] | +2.89 [0.45, 5.39] * | — | 1.98x | 12.08% (650) |
| `ja` | CER | 25 | `sensevoice-small` | 5.47% [3.77, 7.16] | — | -2.89 [-5.39, -0.45] * | 13.48x | 7.78% (650) |
| `ko` | CER | 25 | `cohere-nano-v1` | 2.30% [0.76, 4.35] | -2.65 [-5.18, -0.88] * | -1.15 [-2.38, -0.09] * | 8.26x | — |
| `ko` | CER | 25 | `funasr-mlt-nano-2512` | 2.21% [0.79, 3.94] | -2.74 [-5.33, -0.93] * | -1.24 [-2.69, 0.0] | 2.11x | — |
| `ko` | CER | 25 | `qwen3-asr-0.6b` | 3.45% [1.7, 5.72] | -1.50 [-4.6, 0.67] | — | 1.98x | 6.98% (382) |
| `ko` | CER | 25 | `sensevoice-small` | 4.96% [2.15, 8.46] | — | +1.50 [-0.67, 4.6] | 13.38x | 8.51% (382) |
| `el` | WER | 25 | `cohere-nano-v1` | 12.73% [9.51, 16.08] | — | -50.76 [-57.69, -44.29] * | 7.06x | — |
| `el` | WER | 25 | `qwen3-asr-0.6b` | 63.50% [56.59, 70.66] | — | — | 0.97x | 66.30% (650) |
| `pl` | WER | 25 | `cohere-nano-v1` | 9.70% [6.26, 13.37] | — | -33.13 [-41.08, -26.25] * | 7.23x | — |
| `pl` | WER | 25 | `qwen3-asr-0.6b` | 42.83% [34.46, 51.97] | — | — | 1.53x | 42.15% (758) |

`*` indicates the 95% paired bootstrap confidence interval excludes zero.

## 4. 340-Clip Synthetic Entity Set & Unsaid-Hint Hallucinations

Evaluated on all 340 clips (68 sentences × 5 voices from `bench/asr/entities/cases.py`, 585 term uses, rendered locally with Piper LibriTTS-R medium int8 on Linux). Prompt-hint runs pass 30-term lists (`MAX_PROMPT_HOTWORDS`). Gate: `< 10` unsaid-hint hallucinations (vs 251 on `qwen3-asr+hints` in 2026-12-11 `cohere-transcribe-2/results/summary.json`).

| Run | Clips | WER % [95% CI] | Entity Match % [95% CI] | Unsaid Hints Written | Gate (<10) | RTF (2t) |
|---|---|---|---|---|---|---|
| `cohere-nano-v1` | 340 | 16.64% [14.93, 18.37] | 51.79% [47.31, 56.07] | N/A (no hints) | N/A | 6.35x |
| `firered-asr2-ctc` | 340 | 40.31% [38.08, 42.58] | 8.21% [6.03, 10.49] | N/A (no hints) | N/A | 1.92x |
| `funasr-mlt-nano-2512+hints` | 340 | 18.49% [12.19, 27.1] | 66.50% [62.38, 70.49] | 38 | **FAIL** | 0.97x |
| `funasr-mlt-nano-2512` | 340 | 17.95% [16.06, 19.88] | 48.21% [44.09, 52.56] | N/A (no hints) | N/A | 1.82x |
| `qwen3-asr-0.6b+hints` | 340 | 20.03% [15.1, 25.7] | 69.06% [64.76, 73.31] | 278 | **FAIL** | 0.98x |

## 5. Silence & 5 dB Babble-Noise Hallucination Stress Set

20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × pure zeros and −60 dBFS mic floor) plus 5 dB babble-noise FLEURS clips (sum of 3 clips scaled to 5 dB below target, matching `bench/asr/README.md`). Gate: `< 2%` phantom text on silence and `< 2%` decoder looping.

| Model | Silence Phantom Rate | Silence Loops | Silence Tag Leaks | Babble Clips | Babble Loop Rate | Babble Tag Leaks | Gate (<2%) |
|---|---|---|---|---|---|---|---|
| `cohere-nano-v1` | 0.0% (0/20) | 0 | 0 | 20 | 0.0% (0/20) | 0 | **PASS** |
| `firered-asr2-ctc` | 0.0% (0/20) | 0 | 11 | 20 | 0.0% (0/20) | 0 | **PASS** |
| `funasr-mlt-nano-2512` | 50.0% (10/20) | 2 | 3 | 30 | 0.0% (0/30) | 0 | **FAIL** |
| `qwen3-asr-0.6b` | 0.0% (0/20) | 0 | 0 | 30 | 0.0% (0/30) | 0 | **PASS** |
| `sensevoice-small` | 70.0% (14/20) | 0 | 0 | 20 | 0.0% (0/20) | 0 | **FAIL** |

## 6. Cohere Transcribe 2 Nano Long-Utterance (>15 s) Truncation Check

Evaluated on 100% of FLEURS test clips longer than 15 seconds in `el`, `pl`, and `ar` using `cohere-nano-v1` (since official `cohere-nano-official` v2 crashes on every decode in stock `sherpa-onnx 2.0.2`). Gate: **0% premature cutoff**.

| Language | Clips > 15 s | Premature Cutoffs | Truncation Rate | Gate (0%) |
|---|---|---|---|---|
| `el` | 64 | 18 | 28.12% | **FAIL** |
| `pl` | 54 | 2 | 3.70% | **FAIL** |
| `ar` | 63 | 8 | 12.70% | **FAIL** |

## 7. Resource Profile, Memory Tier Fit & Wrapper Cost

Measured in isolated Linux x86_64 subprocesses (`VmHWM` peak RSS, cold load latency, and 2- & 4-thread decode RTF on 3 FLEURS `zh` clips). Gate: CPU RTF `>= 2.0x` on 2–4 threads, Android PSS within 6 GB Plus or 8 GB Flagship tier (`MemoryTier.kt`), Mac peak footprint `< 1/3` physical RAM (ADR 0066).

| Model | Disk Size | Cold Load (2t / 4t) | Host Peak RSS (Linux `VmHWM`) | Measured Mac Peak (`mac-peak-footprints.json`) | CPU RTF (2t / 4t) | RTF Gate (>=2.0x) | `isAttentionDecoder` |
|---|---|---|---|---|---|---|---|
| `funasr-mlt-nano-2512` | 963.5 MiB | 14.81s / 12.02s | 1812.6 MB | Not yet measured on macOS | 2.81x / 4.22x | **PASS** | `true` |
| `firered-asr2-ctc` | 740.0 MiB | 3.98s / 3.12s | 1056.5 MB | Not yet measured on macOS | 2.01x / 2.83x | **PASS** | `false` |
| `cohere-nano-v1` | 493.9 MiB (official v2: 910.5 MiB) | 4.24s / 4.01s | 714.2 MB | Not yet measured on macOS | 7.86x / 12.28x | **PASS** | `true` |
| `sensevoice-small` | 228 MiB | 3.00s / 2.03s | 419.3 MB | 900 MB | 13.63x / 23.17x | **PASS** | `false` |
| `qwen3-asr-0.6b` | 942 MiB | 9.79s / 9.76s | 1813.2 MB | 3,300 MB (exceeds 1/3 of 8 GB Mac) | 2.51x / 3.79x | **PASS** | `true` |

## 8. Not Verified on This Host (Required Before Any Catalogue Promotion)

- **Physical Android peak PSS** (6 GB Plus and 8/12 GB Flagship devices) and **macOS `ledger_phys_footprint_peak`** (ADR 0066 `apple/SpeechRun/sherpa/catalogue.sh`): this benchmark ran on a Linux x86_64 DevBox. Notably, `funasr-mlt-nano-2512` matched `qwen3-asr-0.6b` on Linux `VmHWM` (~1,813 MB vs ~1,813 MB) because both embed a Qwen3-0.6B LLM decoder; macOS peak footprint MUST be measured before offering it on 8 GB Macs (ADR 0066 1/3 RAM cap = 2,730 MB).
- **Full 100% FLEURS splits**: to complete all 5 models × 11 languages within single-host CPU budget, `run_bench.py fleurs` used deterministic even-stride subsets (60 clips for `yue`, 25 clips for the other 10 languages), while `truncation` ran 100% of all `>15 s` clips in `el`, `pl`, and `ar` and `entities` ran all 340 clips. Re-run `run_bench.py fleurs --max-clips 0` on a faster host or CI matrix for 100% full-split confirmation before cataloguing.
- **macOS `say` entity audio**: entity clips were rendered locally on Linux using Piper LibriTTS-R medium int8 (5 voices) instead of macOS `say`.
