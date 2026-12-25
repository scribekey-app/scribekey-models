# Host `sherpa-onnx 2.0.2` INT8 Benchmark: `TheStageAI/thewhisper-large-v3-turbo` (2026-12-22)

Head-to-head CPU benchmark (`provider="cpu"`, stock `sherpa-onnx 2.0.2`, ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation) evaluating our reproduced INT8 ONNX export of `TheStageAI/thewhisper-large-v3-turbo` (pinned commit `6990767a4b1c15bd7d3a77ba6953236bc8acdb1d`, `CC-BY-4.0`) in both explicit language-code and empty auto-detect modes against shipped baselines `parakeet-ultra-0.6b`, `qwen3-asr-0.6b`, and `sensevoice-small`.

> **Guardrail status:** Host-only evaluation. Zero edits were made to `catalog/speech.yaml`, signed remote catalogs, or Android/Apple production app code. Cantonese (`yue`) is **excluded** by the upstream 39-language checkpoint — do not treat this model as a Cantonese replacement.

## 1. Executive Go / No-Go Verdict & Gate Scorecard

**Overall Recommendation:** **NO-GO** (failed host gates: explicit silence phantom 15.0%; auto-detect silence phantom 15.0%; CPU RTF 0.62x (2t) / 1.12x (4t) < 2.0x)

| Gate | Requirement | Explicit Lang Mode | Auto-Detect Mode (`language=""`) | Verdict |
|---|---|---|---|---|
| Non-EU FLEURS Mean (8 langs: `zh,ar,hi,vi,th,id,ja,ko`) | Beat `qwen3-asr-0.6b` (14.82%) | **14.51%** | 14.51% | **PASS** |
| Weak EU FLEURS Mean (6 langs: `hu,lv,el,sl,lt,mt`) | Beat `parakeet-ultra-0.6b` (27.84%) | **20.09%** | 20.09% | **PASS** |
| Silence Phantom Rate (20 clips) | `< 2.0%` (0 loops) | 15.0% (3/20, 3 loops) | 15.0% (3/20, 3 loops) | **FAIL** |
| 5 dB Babble Loop Rate (30 clips) | `< 2.0%` | 0.0% (0/30) | 0.0% (0/30) | **PASS** |
| CPU RTF (2 threads / 4 threads) | `>= 2.0x` | 0.62x / 1.12x | same encoder/decoder | **FAIL** |
| Host Linux `VmHWM` Peak RSS (screening only) | Screen vs `qwen3-asr-0.6b` (1908.2 MB) | 1685.1 MB (2t) / 1686.6 MB (4t) | same | **SCREENING ONLY** |

## 2. Reproducible Export & AVX2 `QInt8` vs `QUInt8` Quantization Comparison

- **Upstream checkpoint:** `TheStageAI/thewhisper-large-v3-turbo` @ `6990767a4b1c15bd7d3a77ba6953236bc8acdb1d` (`CC-BY-4.0`, raw `model.safetensors` = 3,235,581,408 bytes, exported with `export_thewhisper_onnx.py` without a TheStage AI access token or ElasticModels SDK).
- **Selected INT8 bundle:** `QUINT8` dynamic quantization (`op_types_to_quantize=["MatMul"]`), total **988.6 MiB** (`encoder.int8.onnx`, `decoder.int8.onnx`, `tokens.txt`), verified load & decode on stock `sherpa-onnx 2.0.2`.
- **Custom 582-token vocabulary (`vocab.json`):** `TheStageAI/thewhisper-large-v3-turbo` replaces 582 stock Whisper tokens with Indic/Georgian/Armenian UTF-8 byte tokens. `export_thewhisper_onnx.py` builds `tokens.txt` directly from the pinned checkpoint `vocab.json` rather than stock `openai-whisper` `multilingual.tiktoken` to prevent Devanagari/Indic token corruption.
- **Cantonese (`yue`) scope note:** The upstream 39-language checkpoint excludes Cantonese (`yue`). Even though `<|yue|>` exists in the standard Whisper v3 vocabulary, evaluators must not treat this model as a Cantonese replacement.

| Variant | `encoder` Size (MiB) | `decoder` Size (MiB) | `en` Smoke Decode | `zh` Smoke Decode | `ar` Smoke Decode |
|---|---:|---:|---|---|---|
| `qint8` | 643.4 | 344.4 | However, due to the slow communication channels, styles in t | 这并不是告别，这是一个篇章的结束，也是新篇章的开始。 | تشكلت في المحيط الأطلسي اليوم عشر عاصفة مسمية لموسم الأعاصير |
| `quint8` | 643.4 | 344.4 | However, due to the slow communication channels, styles in t | 这并不是告别，这是一个篇章的结束，也是新篇章的开始。 | تشكلت في المحيط الأطلسي ليوم عشر عاصفة مسمية لموسم الأعاصير  |

Full per-file SHA-256 digests are recorded in [`artifacts.json`](artifacts.json).

## 3. FLEURS Head-to-Head Accuracy (95% Paired Bootstrap CI, 10,000 Resamples)

All models were evaluated on the exact same deterministic evenly-strided FLEURS clip IDs per language with ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation, and 4 CPU threads (`provider="cpu"`, `sherpa-onnx 2.0.2`). Catalogue full-split numbers from `bench/asr/fleurs/results/` are shown alongside baselines for cross-check.

| Lang | Group | Metric | Clips | Model | Error % [95% CI] | Δ vs `thewhisper` (explicit) | Δ vs `qwen3-asr` | Δ vs `parakeet-ultra` | Δ vs `sensevoice` | RTF (4t) | Catalogue Full Split |
|---|---|---|---:|---|---|---|---|---|---|---:|---|
| `en` | EN | WER | 10 | `thewhisper-large-v3-turbo` | 6.10% [3.27, 8.77] | — | +0.00 [-2.02, 1.83] | +0.47 [-1.12, 1.86] | -4.23 [-7.51, -1.67] * | 1.29x | — |
| `en` | EN | WER | 10 | `thewhisper-large-v3-turbo-auto` | 6.10% [3.27, 8.77] | +0.00 [0.0, 0.0] | +0.00 [-2.02, 1.83] | +0.47 [-1.12, 1.86] | -4.23 [-7.51, -1.67] * | 1.28x | — |
| `en` | EN | WER | 10 | `qwen3-asr-0.6b` | 6.10% [3.38, 9.32] | +0.00 [-1.83, 2.02] | — | +0.47 [-1.63, 2.45] | -4.23 [-7.37, -1.72] * | 2.94x | 5.47% (647) |
| `en` | EN | WER | 10 | `parakeet-ultra-0.6b` | 5.63% [3.03, 8.48] | -0.47 [-1.86, 1.12] | -0.47 [-2.45, 1.63] | — | -4.69 [-7.73, -1.96] * | 8.00x | 5.00% (647) |
| `en` | EN | WER | 10 | `sensevoice-small` | 10.33% [6.42, 14.45] | +4.23 [1.67, 7.51] * | +4.23 [1.72, 7.37] * | +4.69 [1.96, 7.73] * | — | 19.17x | 7.50% (647) |
| `zh` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo` | 4.47% [1.17, 8.64] | — | +0.28 [-2.09, 2.78] | — | -1.96 [-6.73, 0.78] | 1.26x | — |
| `zh` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo-auto` | 4.47% [1.17, 8.64] | +0.00 [0.0, 0.0] | +0.28 [-2.09, 2.78] | — | -1.96 [-6.73, 0.78] | 1.28x | — |
| `zh` | Non-EU | CER | 10 | `qwen3-asr-0.6b` | 4.19% [0.0, 8.92] | -0.28 [-2.78, 2.09] | — | — | -2.23 [-5.1, 0.0] | 3.40x | 7.96% (945) |
| `zh` | Non-EU | CER | 10 | `sensevoice-small` | 6.42% [1.06, 12.58] | +1.96 [-0.78, 6.73] | +2.23 [0.0, 5.1] | — | — | 19.12x | 8.05% (945) |
| `ar` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo` | 13.51% [6.78, 20.78] | — | -23.78 [-33.92, -14.62] * | — | — | 1.10x | — |
| `ar` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 13.51% [6.78, 20.78] | +0.00 [0.0, 0.0] | -23.78 [-33.92, -14.62] * | — | — | 1.10x | — |
| `ar` | Non-EU | WER | 10 | `qwen3-asr-0.6b` | 37.30% [28.96, 46.2] | +23.78 [14.62, 33.92] * | — | — | — | 2.42x | 33.50% (428) |
| `hi` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo` | 32.80% [24.59, 40.0] | — | +23.20 [16.62, 29.03] * | — | — | 1.04x | — |
| `hi` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 32.80% [24.59, 40.0] | +0.00 [0.0, 0.0] | +23.20 [16.62, 29.03] * | — | — | 1.06x | — |
| `hi` | Non-EU | WER | 10 | `qwen3-asr-0.6b` | 9.60% [5.91, 13.39] | -23.20 [-29.03, -16.62] * | — | — | — | 1.25x | 24.03% (418) |
| `vi` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo` | 4.96% [1.67, 9.39] | — | -7.44 [-10.32, -4.22] * | — | — | 1.27x | — |
| `vi` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 4.96% [1.67, 9.39] | +0.00 [0.0, 0.0] | -7.44 [-10.32, -4.22] * | — | — | 1.24x | — |
| `vi` | Non-EU | WER | 10 | `qwen3-asr-0.6b` | 12.40% [7.87, 16.92] | +7.44 [4.22, 10.32] * | — | — | — | 2.66x | 13.44% (857) |
| `th` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo` | 49.06% [37.23, 61.99] | — | +31.65 [20.34, 41.2] * | — | — | 1.06x | — |
| `th` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo-auto` | 49.06% [37.23, 61.99] | +0.00 [0.0, 0.0] | +31.65 [20.34, 41.2] * | — | — | 0.98x | — |
| `th` | Non-EU | CER | 10 | `qwen3-asr-0.6b` | 17.42% [7.43, 35.74] | -31.65 [-41.2, -20.34] * | — | — | — | 1.48x | 11.61% (1021) |
| `id` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo` | 5.15% [2.5, 7.62] | — | -9.28 [-15.38, -4.98] * | — | — | 1.25x | — |
| `id` | Non-EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 5.15% [2.5, 7.62] | +0.00 [0.0, 0.0] | -9.28 [-15.38, -4.98] * | — | — | 1.33x | — |
| `id` | Non-EU | WER | 10 | `qwen3-asr-0.6b` | 14.43% [8.51, 21.51] | +9.28 [4.98, 15.38] * | — | — | — | 2.36x | 16.05% (687) |
| `ja` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo` | 2.38% [0.75, 4.35] | — | -15.95 [-37.43, -3.42] * | — | -2.86 [-6.62, 0.54] | 1.26x | — |
| `ja` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo-auto` | 2.38% [0.75, 4.35] | +0.00 [0.0, 0.0] | -15.95 [-37.43, -3.42] * | — | -2.86 [-6.62, 0.54] | 1.38x | — |
| `ja` | Non-EU | CER | 10 | `qwen3-asr-0.6b` | 18.33% [5.19, 40.1] | +15.95 [3.42, 37.43] * | — | — | +13.10 [2.08, 34.13] * | 3.08x | 12.08% (650) |
| `ja` | Non-EU | CER | 10 | `sensevoice-small` | 5.24% [2.03, 9.89] | +2.86 [-0.54, 6.62] | -13.10 [-34.13, -2.08] * | — | — | 19.40x | 7.78% (650) |
| `ko` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo` | 3.77% [0.7, 9.17] | — | -1.11 [-3.04, 0.8] | — | -6.43 [-13.06, 0.0] | 1.27x | — |
| `ko` | Non-EU | CER | 10 | `thewhisper-large-v3-turbo-auto` | 3.77% [0.7, 9.17] | +0.00 [0.0, 0.0] | -1.11 [-3.04, 0.8] | — | -6.43 [-13.06, 0.0] | 1.34x | — |
| `ko` | Non-EU | CER | 10 | `qwen3-asr-0.6b` | 4.88% [2.01, 9.63] | +1.11 [-0.8, 3.04] | — | — | -5.32 [-13.09, 1.9] | 2.55x | 6.98% (382) |
| `ko` | Non-EU | CER | 10 | `sensevoice-small` | 10.20% [3.52, 17.75] | +6.43 [0.0, 13.06] | +5.32 [-1.9, 13.09] | — | — | 19.41x | 8.51% (382) |
| `hu` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo` | 6.56% [3.45, 10.0] | — | -67.76 [-82.06, -52.79] * | -15.85 [-24.52, -9.26] * | — | 1.15x | — |
| `hu` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 6.56% [3.45, 10.0] | +0.00 [0.0, 0.0] | -67.76 [-82.06, -52.79] * | -15.85 [-24.52, -9.26] * | — | 1.24x | — |
| `hu` | Weak EU | WER | 10 | `qwen3-asr-0.6b` | 74.32% [60.34, 87.19] | +67.76 [52.79, 82.06] * | — | +51.91 [38.85, 64.09] * | — | 2.06x | 72.67% (905) |
| `hu` | Weak EU | WER | 10 | `parakeet-ultra-0.6b` | 22.40% [15.05, 31.22] | +15.85 [9.26, 24.52] * | -51.91 [-64.09, -38.85] * | — | — | 8.36x | 21.09% (905) |
| `lv` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo` | 20.83% [13.51, 28.73] | — | — | -13.54 [-19.53, -7.26] * | — | 1.17x | — |
| `lv` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 20.83% [13.51, 28.73] | +0.00 [0.0, 0.0] | — | -13.54 [-19.53, -7.26] * | — | 1.21x | — |
| `lv` | Weak EU | WER | 10 | `parakeet-ultra-0.6b` | 34.38% [26.78, 43.78] | +13.54 [7.26, 19.53] * | — | — | — | 8.03x | 25.76% (851) |
| `el` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo` | 27.66% [23.04, 32.56] | — | -32.77 [-41.64, -24.02] * | -6.81 [-17.31, 3.61] | — | 1.09x | — |
| `el` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 27.66% [23.04, 32.56] | +0.00 [0.0, 0.0] | -32.77 [-41.64, -24.02] * | -6.81 [-17.31, 3.61] | — | 1.10x | — |
| `el` | Weak EU | WER | 10 | `qwen3-asr-0.6b` | 60.43% [52.73, 68.03] | +32.77 [24.02, 41.64] * | — | +25.96 [12.17, 37.87] * | — | 1.23x | 66.30% (650) |
| `el` | Weak EU | WER | 10 | `parakeet-ultra-0.6b` | 34.47% [27.43, 42.33] | +6.81 [-3.61, 17.31] | -25.96 [-37.87, -12.17] * | — | — | 8.24x | 37.53% (650) |
| `sl` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo` | 20.35% [15.43, 25.14] | — | — | -0.58 [-7.1, 6.63] | — | 1.03x | — |
| `sl` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 20.35% [15.43, 25.14] | +0.00 [0.0, 0.0] | — | -0.58 [-7.1, 6.63] | — | 1.08x | — |
| `sl` | Weak EU | WER | 10 | `parakeet-ultra-0.6b` | 20.93% [15.61, 26.2] | +0.58 [-6.63, 7.1] | — | — | — | 7.42x | 26.26% (834) |
| `lt` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo` | 24.18% [14.92, 35.81] | — | — | -0.65 [-6.83, 4.86] | — | 1.04x | — |
| `lt` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 24.18% [14.92, 35.81] | +0.00 [0.0, 0.0] | — | -0.65 [-6.83, 4.86] | — | 1.08x | — |
| `lt` | Weak EU | WER | 10 | `parakeet-ultra-0.6b` | 24.84% [15.09, 35.0] | +0.65 [-4.86, 6.83] | — | — | — | 7.77x | 25.41% (986) |
| `mt` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo` | 20.95% [13.69, 29.69] | — | — | -9.09 [-19.76, -0.79] * | — | 1.17x | — |
| `mt` | Weak EU | WER | 10 | `thewhisper-large-v3-turbo-auto` | 20.95% [13.69, 29.69] | +0.00 [0.0, 0.0] | — | -9.09 [-19.76, -0.79] * | — | 1.17x | — |
| `mt` | Weak EU | WER | 10 | `parakeet-ultra-0.6b` | 30.04% [19.11, 42.57] | +9.09 [0.79, 19.76] * | — | — | — | 8.35x | 28.05% (926) |

`*` indicates the 95% paired bootstrap confidence interval excludes zero.

## 4. Explicit Language-Code vs Whisper Auto-Detect (`language=""`) Cost

Because `SherpaOfflineRecognizerConfig.kt` currently wires `WhisperConfig` without passing `spokenLanguage`, we measured the paired accuracy delta of empty auto-detect mode (`language=""`) versus explicit language-code mode on every language.

| Lang | Metric | Explicit Error % | Auto-Detect Error % | Auto − Explicit Δ [95% CI] |
|---|---|---:|---:|---|
| `en` | WER | 6.10% | 6.10% | +0.00 [0.0, 0.0] |
| `zh` | CER | 4.47% | 4.47% | +0.00 [0.0, 0.0] |
| `ar` | WER | 13.51% | 13.51% | +0.00 [0.0, 0.0] |
| `hi` | WER | 32.80% | 32.80% | +0.00 [0.0, 0.0] |
| `vi` | WER | 4.96% | 4.96% | +0.00 [0.0, 0.0] |
| `th` | CER | 49.06% | 49.06% | +0.00 [0.0, 0.0] |
| `id` | WER | 5.15% | 5.15% | +0.00 [0.0, 0.0] |
| `ja` | CER | 2.38% | 2.38% | +0.00 [0.0, 0.0] |
| `ko` | CER | 3.77% | 3.77% | +0.00 [0.0, 0.0] |
| `hu` | WER | 6.56% | 6.56% | +0.00 [0.0, 0.0] |
| `lv` | WER | 20.83% | 20.83% | +0.00 [0.0, 0.0] |
| `el` | WER | 27.66% | 27.66% | +0.00 [0.0, 0.0] |
| `sl` | WER | 20.35% | 20.35% | +0.00 [0.0, 0.0] |
| `lt` | WER | 24.18% | 24.18% | +0.00 [0.0, 0.0] |
| `mt` | WER | 20.95% | 20.95% | +0.00 [0.0, 0.0] |

## 5. Silence & 5 dB Babble-Noise Hallucination Stress Set

20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × pure zeros and −60 dBFS mic floor) plus 5 dB babble-noise FLEURS clips (sum of 3 clips scaled to 5 dB below target). Gates: `< 2%` silence phantom rate (0 silence loops) and `< 2%` 5 dB babble loop rate.

| Model | Silence Phantom Rate | Silence Loops | Silence Tag Leaks | Babble Clips | Babble Loop Rate | Babble Tag Leaks | Gate (<2%) |
|---|---|---|---|---:|---|---|---|
| `thewhisper-large-v3-turbo` | 15.0% (3/20) | 3 | 0 | 30 | 0.0% (0/30) | 0 | **FAIL** |
| `thewhisper-large-v3-turbo-auto` | 15.0% (3/20) | 3 | 0 | 30 | 0.0% (0/30) | 0 | **FAIL** |
| `parakeet-ultra-0.6b` | 0.0% (0/20) | 0 | 0 | 30 | 0.0% (0/30) | 0 | **PASS** |
| `qwen3-asr-0.6b` | 0.0% (0/20) | 0 | 0 | 30 | 0.0% (0/30) | 0 | **PASS** |
| `sensevoice-small` | 70.0% (14/20) | 0 | 0 | 20 | 0.0% (0/20) | 0 | **FAIL** |

Candidate silence phantom/loop examples: `silence-zero-5s-0` → `州州州州州州州州州州州州州州州州州州州州州州州州州州州州州`; `silence-zero-5s-1` → `州州州州州州州州州州州州州州州州州州州州州州州州州州州州州`; `silence-floor-5s-0` → `D that that that that that that that that that t`.

## 6. Resource Profile (Disk, Cold Load, Host Linux `VmHWM`, 2t / 4t CPU RTF)

Measured in isolated Linux x86_64 subprocesses (`sherpa-onnx 2.0.2`, `provider="cpu"`, 3 FLEURS `en` clips). Gate: CPU RTF `>= 2.0x` on 2–4 threads.

| Model | Disk Size | Cold Load (2t / 4t) | Host Peak RSS (Linux `VmHWM`, 2t / 4t) | Known Mac Peak (`catalog/speech.yaml`) | CPU RTF (2t / 4t) | RTF Gate (>=2.0x) |
|---|---|---|---|---|---|---|
| `thewhisper-large-v3-turbo` | 988.6 MiB | 11.63s / 6.34s | 1685.1 MB / 1686.6 MB | Not yet measured on macOS | 0.62x / 1.12x | **FAIL** |
| `parakeet-ultra-0.6b` | 600.4 MiB | 8.36s / 7.91s | 1110.7 MB / 1113.5 MB | 2,100 MB | 5.20x / 6.56x | **PASS** |
| `qwen3-asr-0.6b` | 941.3 MiB | 14.51s / 14.19s | 1908.2 MB / 1903.6 MB | 3,300 MB (exceeds 1/3 of 8 GB Mac) | 1.80x / 2.55x | **PASS** |
| `sensevoice-small` | 228.5 MiB | 3.21s / 3.80s | 428.9 MB / 427.1 MB | 900 MB | 12.16x / 16.71x | **PASS** |

## 7. Screening Caveats & Requirements Before Any Future Promotion

- **Host Linux `VmHWM` is a screening signal only:** Peak RSS measured on this Linux x86_64 host does **not** replace physical Android PSS (`adb shell dumpsys meminfo` within `MemoryTier.kt` tiers) or macOS `ledger_phys_footprint_peak` (ADR 0066 `< 1/3` physical RAM cap via `apple/SpeechRun/sherpa/catalogue.sh`) before any future catalogue promotion.
- **Cantonese (`yue`) exclusion:** `TheStageAI/thewhisper-large-v3-turbo` is a 39-language checkpoint that excludes Cantonese (`yue`). It cannot serve as a Cantonese replacement.
- **Stock `sherpa-onnx 2.0.2` `max_tokens_per_second=6` truncation:** On stock `sherpa-onnx 2.0.2` defaults, high-byte-density scripts (`hi`, `th`, and occasionally `el`, `ar`, `lt`, `mt`) hit the 6 tokens/s greedy-decoder cap before `<|endoftext|>`, truncating the end of clips even with the corrected `vocab.json` `tokens.txt`.
- **Full-split FLEURS confirmation:** To complete all 5 model configurations × 15 languages within single-host CPU budget, `run_bench.py fleurs` used deterministic evenly-strided subsets per language. Re-run with `--max-clips 0` on a larger host before any future catalogue promotion.
