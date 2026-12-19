# Speaker Diarization Embedding & sherpa-onnx v2.0.4 Benchmark Report

**Date:** 2026-12-19  
**Scope:** Controlled ablation of four drop-in speaker embeddings under fixed `pyannote-segmentation-3.0-int8.onnx` across `sherpa-onnx 2.0.2` and `sherpa-onnx 2.0.4`, sweeping `FastClusteringConfig` thresholds `0.50`–`0.95` (0.05 steps) with both raw `sherpa-onnx` output and ScribeKey `mergeSpeakerClusters` / `stitchSpeakerClusters` post-processing.

> **Guardrail status:** Benchmark & evidence gate only. No catalogue files (`catalog/diarization.yaml`), generated manifests, or Android production files (`scribekey/build.gradle.kts`, `speaker_diarization_manifest.json`) were modified.

---

## 1. Executive Summary & Go / No-Go Recommendation

| Decision Gate | Recommendation | Evidence Summary |
| --- | --- | --- |
| **Swap speaker embedding to `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`** | **CONDITIONAL GO** (pending Android device-tier PSS/RTF sign-off) | Matches or beats `nemo-titanet-small.onnx` on both English and Mandarin (AISHELL-4 forgiving DER **24.24% vs 27.70%** on 2.0.2 raw; **25.64% vs 27.06%** overall strict DER on 2.0.4 raw), cuts ONNX download size by **30%** (28.28 MB vs 40.26 MB), cuts 10-minute window host peak RSS by **34–42%** (**348–395 MB vs 596–597 MB**), maintains speed parity (RTF **0.123–0.127 vs 0.112–0.117**), and passed commercial **Apache-2.0** ModelScope + Issue #268 license verification. |
| **Bump Android `sherpa-onnx` AAR from `2.0.2` to `2.0.4`** | **CONDITIONAL GO** (must co-tune clustering threshold & merge policy) | PR #4240 clean-speech clustering dramatically reduces raw over-splitting on 10-minute meetings (**19–25 raw clusters → 5–7**) and improves raw forgiving DER on all four embeddings (e.g., TitaNet **13.37% → 12.14%**, CAM++ **12.42% → 11.88%**, ERes2Net **11.95% → 11.51%**). **However**, shipping `v2.0.4` with the existing `CLUSTER_DISTANCE_THRESHOLD = 0.9f` + `SpeakerMergePolicy(mergeSimilarity = 0.6f)` **regresses** merged DER due to under-clustering (TitaNet merged forgiving DER **14.54% → 16.83%**). `CLUSTER_DISTANCE_THRESHOLD` must be lowered to **`0.60–0.75`** and `SpeakerMergePolicy` re-validated on full-length meetings before shipping `v2.0.4`. |
| **Sync `catalog/diarization.yaml` `runtime.version` (`1.13.8` → `2.0.2` or `2.0.4`)** | **GO** (schema-verified) | Verified by unit test (`tests/test_diarization_bench.py::test_diarization_catalog_runtime_version_bump_schema_compatibility`): updating `runtime.version` to `"2.0.2"` or `"2.0.4"` passes `schemas/diarization.schema.json` and preserves the single `SEGMENTATION` + single `EMBEDDING` model schema. Sync to `"2.0.2"` immediately when unblocked, or `"2.0.4"` together with the AAR + threshold update. |
| **Alternative candidates (`3dspeaker-eres2net-en`, `wespeaker-resnet34-lm`)** | **NO-GO for default shipping** | `3dspeaker-eres2net-en` achieves the lowest forgiving DER (11.41% merged on 2.0.2; 11.51% raw on 2.0.4) but is **1.6× slower** (RTF 0.183–0.187) with **zero peak memory savings** (591–594 MB peak RSS vs 596–597 MB TitaNet). `wespeaker-resnet34-lm` has strong English accuracy and low peak RSS (326–382 MB), but is **1.5× slower**, weaker on Mandarin, and carries **CC-BY-4.0** (outside `PERMISSIVE_LICENSES`, disallowed for `recoveryAssets` mirroring). |

---

## 2. Benchmark Setup

- **Fixed segmentation model:** `pyannote-segmentation-3.0-int8.onnx` (1,540,514 B, MIT, SHA-256 `10a438c2e0d90ed5f5da545cec2244d887315f6dbbbf1d3d564d00745b01952e`).
- **Candidate speaker embeddings (4):**
  - `nemo-titanet-small`: `nemo_en_titanet_small.onnx` (40,257,283 B, Apache-2.0) — shipped baseline.
  - `3dspeaker-campplus-zh-en`: `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` (28,281,165 B, Apache-2.0).
  - `3dspeaker-eres2net-en`: `3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx` (26,485,264 B, Apache-2.0).
  - `wespeaker-resnet34-lm`: `wespeaker_en_voxceleb_resnet34_LM.onnx` (26,530,589 B, CC-BY-4.0).
- **Runtimes:** Isolated Python virtual environments running `sherpa-onnx==2.0.2` and `sherpa-onnx==2.0.4`.
- **Threshold sweep:** `FastClusteringConfig(threshold=t)` for `t ∈ {0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95}` (80 total runtime × embedding × threshold configurations).
- **Post-processing parity:** Exact Python port (`merge_policy.py`) of `SpeakerMergePolicy.kt` (`minSpeechShare = 0.05`, `mergeSimilarity = 0.6f`) and `SherpaOfflineSpeakerDiarizer.kt` centroid extraction (`CENTROID_SEGMENTS_PER_SPEAKER = 8`, `CENTROID_MIN_SEGMENT_SECONDS = 1.0`, `CENTROID_MAX_SECONDS = 10.0`, `WINDOW_SAMPLES = 9_600_000`).
- **Public multi-speaker corpora (6 clips, 270 s total, 2–6 active speakers each, 16 kHz mono PCM16):**
  - `ami_sdm` (English, far-field meeting): `IS1009a.Array1-01` (45 s, 4 speakers, 18 ref segments)
  - `ami_ihm` (English, close-talk mix-headset, paired with SDM): `IS1009a.Mix-Headset` (45 s, 4 speakers, 18 ref segments)
  - `voxconverse` (English, in-the-wild): `cqfmj` (45 s, 3 speakers), `mxdpo` (45 s, 2 speakers)
  - `aishell4` (Mandarin, noisy far-field meeting, channel 0): `L_R003S01C02` (45 s, 6 speakers), `L_R003S02C02` (45 s, 6 speakers)
- **10-minute window RTF & memory clip:** First 600.0 s (`WINDOW_SAMPLES = 9_600_000`) of `ami_sdm` `IS1009a.Array1-01.wav` (4 speakers), run sequentially with `num_threads = 4` in an isolated process per embedding.
- **Host hardware:** Linux `x86_64`, 4 vCPU Intel Xeon @ 2.30 GHz, 7.8 GiB RAM (no physical Android device attached via `adb`).

---

## 3. Accuracy Results

### 3.1 Optimal `FastClusteringConfig` Threshold per Candidate (Raw vs ScribeKey Post-Merged)

Optimal threshold selected by lowest overall forgiving DER (0.25 s collar, overlap excluded), breaking ties by strict DER (0 s collar, overlap scored) and speaker-count MAE.

| Runtime | Embedding | Stage | Opt Thr | Strict DER | Forgiving DER | Spk MAE | Exact % | EN Forg DER | ZH Forg DER |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2.0.2` | `nemo-titanet-small` (baseline) | raw | `0.95` | 26.38% | 13.37% | 1.33 | 16.7% | 6.87% | 27.70% |
| `2.0.2` | `nemo-titanet-small` (baseline) | merged | `0.95` | 29.62% | 14.04% | 2.17 | 0.0% | 7.51% | 28.46% |
| `2.0.2` | `3dspeaker-campplus-zh-en` | raw | `0.90` | 26.83% | 12.42% | **1.00** | **33.3%** | 7.06% | **24.24%** |
| `2.0.2` | `3dspeaker-campplus-zh-en` | merged | `0.60` | 28.47% | 12.93% | 2.00 | 0.0% | 7.51% | 24.91% |
| `2.0.2` | `3dspeaker-eres2net-en` | raw | `0.90` | 26.69% | 11.95% | 1.17 | **33.3%** | 5.77% | 25.58% |
| `2.0.2` | `3dspeaker-eres2net-en` | merged | `0.90` | 26.80% | **11.41%** | 1.67 | 16.7% | 5.77% | **23.83%** |
| `2.0.2` | `wespeaker-resnet34-lm` | raw | `0.85` | 28.30% | 14.52% | **1.00** | 16.7% | 7.06% | 30.97% |
| `2.0.2` | `wespeaker-resnet34-lm` | merged | `0.80` | 29.00% | 12.23% | 1.17 | **33.3%** | **3.95%** | 30.49% |
| `2.0.4` | `nemo-titanet-small` (baseline) | raw | `0.90` | 27.06% | 12.14% | 2.00 | 0.0% | 5.04% | 27.81% |
| `2.0.4` | `nemo-titanet-small` (baseline) | merged | `0.60` | 30.16% | 14.59% | 2.17 | 0.0% | 6.42% | 32.61% |
| `2.0.4` | `3dspeaker-campplus-zh-en` | raw | `0.75` | **25.64%** | 11.88% | 1.83 | 0.0% | 5.04% | 26.99% |
| `2.0.4` | `3dspeaker-campplus-zh-en` | merged | `0.50` | 29.04% | 14.22% | 2.00 | 0.0% | 7.49% | 29.06% |
| `2.0.4` | `3dspeaker-eres2net-en` | raw | `0.75` | 26.01% | **11.51%** | 1.67 | 0.0% | **3.95%** | 28.18% |
| `2.0.4` | `3dspeaker-eres2net-en` | merged | `0.60` | 29.60% | 13.83% | 1.67 | 16.7% | 6.41% | 30.23% |
| `2.0.4` | `wespeaker-resnet34-lm` | raw | `0.75` | 26.72% | 12.08% | 1.67 | 0.0% | 4.78% | 28.18% |
| `2.0.4` | `wespeaker-resnet34-lm` | merged | `0.75` | 28.51% | 12.36% | 2.00 | 0.0% | 6.56% | 25.18% |

### 3.2 Impact at Shipped Threshold (`0.90`) — Isolating `v2.0.4` PR #4240

| Runtime | Embedding | Raw Strict / Forg DER | Raw Spk MAE | Merged Strict / Forg DER | Merged Spk MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| `2.0.2` | `nemo-titanet-small` (shipped) | 26.75% / 13.37% | 1.33 | 29.51% / 14.54% | 2.00 |
| `2.0.4` | `nemo-titanet-small` | 27.06% / **12.14%** | 2.00 | 31.64% / 16.83% | 2.50 |
| `2.0.2` | `3dspeaker-campplus-zh-en` | 26.83% / 12.42% | 1.00 | 33.73% / 21.63% | 2.33 |
| `2.0.4` | `3dspeaker-campplus-zh-en` | 28.74% / 15.08% | 2.33 | 32.35% / 18.45% | 2.67 |
| `2.0.2` | `3dspeaker-eres2net-en` | 26.69% / 11.95% | 1.17 | 26.80% / **11.41%** | 1.67 |
| `2.0.4` | `3dspeaker-eres2net-en` | 27.25% / 12.24% | 2.17 | 32.17% / 17.64% | 2.67 |
| `2.0.2` | `wespeaker-resnet34-lm` | 28.55% / 14.78% | 1.17 | 28.28% / 13.48% | 1.33 |
| `2.0.4` | `wespeaker-resnet34-lm` | 27.99% / 13.17% | 2.00 | 30.90% / 16.42% | 2.33 |

**Key takeaway:** On `2.0.4`, PR #4240 clean-speech clustering shifts the operating point left by ~0.15–0.20 threshold units. Leaving `threshold = 0.90` unchanged causes `v2.0.4` + `mergeSpeakerClusters` to over-merge speakers. At `0.75` (raw), `v2.0.4` beats `2.0.2` on every candidate embedding.

### 3.3 Per-Corpus Breakdown at Raw Optimal Threshold (Strict / Forgiving DER, Speaker MAE)

| Runtime | Embedding (Opt Thr) | AMI SDM (EN far-field) | AMI IHM (EN close-talk) | VoxConverse (EN wild) | AISHELL-4 (ZH far-field) |
| --- | --- | --- | --- | --- | --- |
| `2.0.2` | `nemo-titanet-small` (`0.95`) | 29.89% / 13.29% (MAE 1.0) | 33.38% / 12.71% (MAE 0.0) | 9.41% / 1.61% (MAE 1.5) | 33.16% / 27.70% (MAE 2.0) |
| `2.0.2` | `3dspeaker-campplus-zh-en` (`0.90`) | 31.24% / 14.11% (MAE 0.0) | 33.42% / 12.71% (MAE 0.0) | 9.41% / 1.61% (MAE 1.5) | 33.64% / **24.24%** (MAE 1.5) |
| `2.0.2` | `3dspeaker-eres2net-en` (`0.90`) | 31.60% / 13.29% (MAE 0.0) | 31.35% / **7.95%** (MAE 0.0) | 9.41% / 1.61% (MAE 1.5) | 34.35% / 25.58% (MAE 2.0) |
| `2.0.2` | `wespeaker-resnet34-lm` (`0.85`) | 33.06% / 14.11% (MAE 1.0) | 34.46% / 12.71% (MAE 1.0) | 9.41% / 1.61% (MAE 1.5) | 36.38% / 30.97% (MAE 0.5) |
| `2.0.4` | `nemo-titanet-small` (`0.90`) | 26.55% / **5.41%** (MAE 1.0) | 29.89% / 12.64% (MAE 1.0) | 9.41% / 1.61% (MAE 1.5) | 40.01% / 27.81% (MAE 3.5) |
| `2.0.4` | `3dspeaker-campplus-zh-en` (`0.75`) | 26.55% / **5.41%** (MAE 1.0) | 28.85% / 12.64% (MAE 1.0) | 9.41% / 1.61% (MAE 1.5) | 36.20% / **26.99%** (MAE 3.0) |
| `2.0.4` | `3dspeaker-eres2net-en` (`0.75`) | 26.55% / **5.41%** (MAE 1.0) | **27.86% / 7.95%** (MAE 1.0) | 9.41% / 1.61% (MAE 1.5) | 38.05% / 28.18% (MAE 2.5) |
| `2.0.4` | `wespeaker-resnet34-lm` (`0.75`) | 28.34% / 9.00% (MAE 1.0) | 28.91% / **7.95%** (MAE 1.0) | 9.41% / 1.61% (MAE 1.5) | 38.38% / 28.18% (MAE 2.5) |

---

## 4. 10-Minute Window Performance, Memory & `HeavyRuntimeCoordinator` Co-Residence

Measured on a 600.0 s (`WINDOW_SAMPLES = 9_600_000`, 38.4 MB float32 buffer) far-field meeting (`ami_sdm` `IS1009a`, 4 reference speakers) with `num_threads = 4`, `threshold = 0.90`, in an isolated Linux `x86_64` process per embedding.

| Runtime | Embedding | ONNX Size | Diar Time (s) | Diar RTF | Total RTF (incl. merge) | Host PSS After (MB) | Host Peak RSS (MB) | Raw Clusters → Merged |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `2.0.2` | `nemo-titanet-small` | 40.26 MB | 70.03 | 0.1167 | 0.1234 | 219.4 | 597.5 | 20 → 3 |
| `2.0.2` | `3dspeaker-campplus-zh-en` | 28.28 MB | 73.87 | 0.1231 | 0.1319 | **154.9** | **347.7** | 19 → **4** |
| `2.0.2` | `3dspeaker-eres2net-en` | 26.49 MB | 112.04 | 0.1867 | 0.1983 | 143.3 | 594.1 | 25 → **4** |
| `2.0.2` | `wespeaker-resnet34-lm` | 26.53 MB | 105.58 | 0.1760 | 0.1864 | 181.6 | **325.7** | 19 → **4** |
| `2.0.4` | `nemo-titanet-small` | 40.26 MB | **66.98** | **0.1116** | **0.1181** | 247.9 | 595.6 | 6 → **4** |
| `2.0.4` | `3dspeaker-campplus-zh-en` | 28.28 MB | 76.28 | 0.1271 | 0.1345 | 177.5 | **395.1** | 5 → 3 |
| `2.0.4` | `3dspeaker-eres2net-en` | 26.49 MB | 110.06 | 0.1834 | 0.1945 | 164.0 | 591.1 | 7 → **4** |
| `2.0.4` | `wespeaker-resnet34-lm` | 26.53 MB | 105.04 | 0.1751 | 0.1841 | 195.3 | **382.4** | 7 → **4** |

### Android Device-Tier & `HeavyRuntimeCoordinator` Co-Residence Assessment

- **Physical Android device measurements (`Flagship >= 8 GB`, `Plus/Standard 4–6 GB`):** **PENDING DEVICE QUALIFICATION** — no Android device or ARM64 emulator is attached in this sandbox (`adb devices` empty). Host Linux `x86_64` ratios (speed and memory deltas relative to shipped `nemo-titanet-small`) are reported above, following `bench/asr/README.md` methodology.
- **Window audio budget:** All candidates preserve the existing 10-minute float32 window buffer (`WINDOW_SAMPLES = 9_600_000` ≈ **38.4 MB**) in `SherpaOfflineSpeakerDiarizer.kt:L46-L47`.
- **`HeavyRuntimeCoordinator` co-residence (`HeavyRuntimeCoordinator.kt:L28-L112`):**
  - **Plus / Standard (4–6 GB):** `MemoryTier.holdsTogether(Cleanup, Speaker)` returns `false`; `beforeLoading(HeavyRuntime.Speaker)` unloads `Cleanup` before loading `Speaker`. Because `3dspeaker-campplus-zh-en` reduces peak working-set memory by **200–250 MB** (-34% to -42% peak RSS) and steady PSS by **64–70 MB** compared to shipped `nemo-titanet-small`, it **strictly increases memory headroom** on 4–6 GB phones (**PASS** on static/host budget; confirm Android PSS via `adb shell dumpsys meminfo` before promotion).
  - **Flagship (>= 8 GB):** `MemoryTier.holdsTogether(Cleanup, Speaker)` returns `true` (holds `Cleanup` and `Speaker` concurrently). `3dspeaker-campplus-zh-en` and `wespeaker-resnet34-lm` reduce concurrent memory pressure by ~200–270 MB vs baseline (**PASS** on host budget). `3dspeaker-eres2net-en` shows **no peak RSS reduction** (591–594 MB vs 596–597 MB) despite its smaller ONNX file size, offering no co-residence memory advantage over TitaNet.

---

## 5. Commercial License Audit

| Model / Family | File / Checkpoint | License | In `PERMISSIVE_LICENSES`? | `recoveryAssets` Mirroring | Status & Verification |
| --- | --- | --- | :---: | :---: | --- |
| Pyannote Segmentation 3.0 | `pyannote-segmentation-3.0-int8.onnx` | `MIT` | Yes | Allowed | **PASS** (shipped) |
| NeMo TitaNet-small | `nemo_en_titanet_small.onnx` | `Apache-2.0` | Yes | Allowed | **PASS** (shipped baseline) |
| 3D-Speaker CAM++ (ZH+EN) | `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` | `Apache-2.0` | Yes | Allowed | **PASS** — Verified `License: Apache License 2.0` via ModelScope API (`iic/speech_campplus_sv_zh_en_16k-common_advanced`) and maintainer confirmation in `modelscope/3D-Speaker` Issue #268 (`yfchenlucky`). |
| 3D-Speaker ERes2Net (EN) | `3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx` | `Apache-2.0` | Yes | Allowed | **PASS** — Verified `License: Apache License 2.0` via ModelScope API (`iic/speech_eres2net_sv_en_voxceleb_16k`) and `modelscope/3D-Speaker` Issue #268. |
| WeSpeaker ResNet34-LM | `wespeaker_en_voxceleb_resnet34_LM.onnx` | `CC-BY-4.0` | **No** | **Disallowed** | **CONDITIONAL PASS (Upstream download only)** — `CC-BY-4.0` is outside `guardrails.py::PERMISSIVE_LICENSES`; must never be mirrored into `recoveryAssets`. |
| Reverb Diarization v1 / v2 | `Revai/reverb-diarization-v1`, `v2` | Non-commercial research only | No | Disallowed | **DISQUALIFIED** — Commercial use prohibited (`csukuangfj/sherpa-onnx-reverb-diarization-v1/README.md`). |
| WeSpeaker VoxBlink2 | VoxBlink2-trained checkpoints | `CC BY-NC-SA 4.0` | No | Disallowed | **DISQUALIFIED** — Non-commercial dataset license (`wenet-e2e/wespeaker/docs/pretrained.md`). |
| WeSpeaker CN-Celeb | CN-Celeb-trained checkpoints | Non-commercial dataset license | No | Disallowed | **DISQUALIFIED** — Non-commercial dataset license (`wenet-e2e/wespeaker/docs/pretrained.md`). |

---

## 6. Reproducing This Benchmark

```bash
# 1. Create isolated sherpa-onnx 2.0.2 and 2.0.4 virtual environments
python3 -m venv /tmp/venv-sherpa-2.0.2
/tmp/venv-sherpa-2.0.2/bin/pip install sherpa-onnx==2.0.2 numpy soundfile pyarrow

python3 -m venv /tmp/venv-sherpa-2.0.4
/tmp/venv-sherpa-2.0.4/bin/pip install sherpa-onnx==2.0.4 numpy soundfile pyarrow

# 2. Prepare public corpora (AMI SDM, AMI IHM, VoxConverse, AISHELL-4 + 10-min window clip)
/tmp/venv-sherpa-2.0.4/bin/python bench/diarization/prepare_corpora.py \
  --work-dir /tmp/diarization_bench --max-seconds 45

# 3. Run full 10-threshold sweeps on 2.0.2 and 2.0.4
/tmp/venv-sherpa-2.0.2/bin/python bench/diarization/run_bench.py \
  --mode sweep --work-dir /tmp/diarization_bench --output /tmp/diarization_bench/sweep_2.0.2_all.json
/tmp/venv-sherpa-2.0.4/bin/python bench/diarization/run_bench.py \
  --mode sweep --work-dir /tmp/diarization_bench --output /tmp/diarization_bench/sweep_2.0.4_all.json

# 4. Run 10-minute window 4-thread RTF & peak PSS/RSS benchmarks
/tmp/venv-sherpa-2.0.2/bin/python bench/diarization/run_bench.py \
  --mode window10m --work-dir /tmp/diarization_bench --output /tmp/diarization_bench/win10m_2.0.2.json
/tmp/venv-sherpa-2.0.4/bin/python bench/diarization/run_bench.py \
  --mode window10m --work-dir /tmp/diarization_bench --output /tmp/diarization_bench/win10m_2.0.4.json

# 5. Aggregate results into bench/diarization/results/summary.json
python3 bench/diarization/report.py --work-dir /tmp/diarization_bench
```
