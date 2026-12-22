# Granite Speech 5.0 470M TurboCTC — Qualification Decision Memo

- **Date**: 2026-12-22
- **Candidate**: `granite-speech-5.0-470m-turboctc` (`ibm-granite/granite-speech-5.0-470m-turboctc@b8e0718e5b6d70b2e079add8a07c7689c95b89f1`, Apache-2.0)
- **Runtime target**: Stock `sherpa-onnx==2.0.2` via existing `omnilingual_ctc` wiring (`SherpaOfflineRecognizerConfig.kt:L174-L180` and `SherpaSpeech.swift:L325-L326`, no runtime upgrade)
- **Decision**: **NO-GO / HOLD — Do not promote to production `catalog/speech.yaml` yet.**
  - All host-executable quality, speed, and reproducible ScribeKey export gates **passed** (with one actionable `<|nospeech|>` special-token leak identified on silence/babble).
  - Promotion remains **blocked on physical hardware profiling** (Android 6 GB Plus-tier / 8 GB Flagship-tier `SherpaThreadBenchmarkTest` PSS & RTF, and macOS 3-pass `catalogue.sh` `ledger_phys_footprint_peak`), which cannot be executed in a Linux x86_64 sandbox, plus stripping `<|nospeech|>` tokens before user-facing output.
  - Production `catalog/speech.yaml` is intentionally **unchanged**.

---

## 1. Qualification Scorecard

| Gate | Requirement | Status | Key Result | Evidence Artifact |
|---|---|---|---|---|
| 1 | Clean-host CPU speed (2 & 4 threads, load avg < 2.0) | **PASS** | 2T: **0.1031 RTF** (`9.70x`), load `0.76→1.262`; 4T: **0.0567 RTF** (`17.64x`), load `0.763→1.496`; Peak RSS `1356 MB` | `results/host_speed.json` |
| 2 | Silence & babble hallucination stress test vs `sensevoice-small` & `canary-180m` | **CONDITIONAL PASS** | **0.0% content hallucinations** on silence (0/9) and babble (0/10) vs `sensevoice-small` (66.7%/60.0%) and `canary-180m` (0%/50.0%, 609-word runaway `"T T T..."` loops). **Blocker**: raw `sherpa-onnx` emits literal `<\|nospeech\|>` on 18/19 clips; must be stripped. | `results/hallucination.json` |
| 3 | Public conversational Japanese & JA-EN code-switched speech vs `sensevoice-small` | **PASS** | Conversational JA CER: **10.56%** vs `26.03%` (`-15.47 pp`). JA-EN mixed-script CER: **9.99%** vs `23.23%`, English word recall **71.76%** vs **`0.00%`**. | `results/japanese_eval.json` |
| 4 | Physical Android 6 GB (Plus) & 8 GB (Flagship) `SherpaThreadBenchmarkTest` | **PENDING HARDWARE** | Not runnable in Linux x86_64 DevBox (no physical Android devices attached). Runbook below. | Runbook §4 |
| 5 | macOS 3-pass quiet `apple/SpeechRun/sherpa/catalogue.sh` (`ledger_phys_footprint_peak`) | **PENDING HARDWARE** | Not runnable in Linux x86_64 DevBox (no macOS / `swift` / `xcodebuild`). Runbook below. | Runbook §5 |
| 6 | Reproducible ScribeKey export, locked toolchain, SHA-256 & `check_sherpa.py` parity | **PASS** | Built from pinned Apache-2.0 upstream (`b8e0718e`), `subsamplingPatchMaxAbs=0.0`, `model.int8.onnx` (`552,522,021 B`) + `tokens.txt` (`201,976 B`) verified; LibriSpeech `test-other` **3.12% WER** (`sherpa-onnx 2.0.2`) vs **3.19% WER** (raw ORT), 129/150 identical. | `results/export_manifest.json`, `results/sherpa_parity.json`, `requirements-export.lock` |

---

## 2. Detailed Host Evidence

### 2.1 Clean-Host CPU Decode Speed (`results/host_speed.json`)
Measured on a quiet 4-vCPU x86_64 Linux host (`libri_other`, 35 clips, 281.75 s audio) using ScribeKey's packaged `model.int8.onnx` on stock `sherpa-onnx==2.0.2` (`omnilingual_ctc`), replacing the invalid `16.6–25.7` loaded-host screening values from `results/summary.json`:

| Threads | Total Audio (s) | Decode Time (s) | RTF (`decode/audio`) | RTFx (`audio/decode`) | Clip Median / p90 RTF | Model Load (s) | Peak RSS (MB) | 1m Load Before → After | Load < 2.0 |
|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| 2 | 281.75 | 29.03 | **0.1031** | **9.70×** | 0.1059 / 0.1371 | 3.118 | 1355.7 | 0.760 → 1.262 | Yes |
| 4 | 281.75 | 15.97 | **0.0567** | **17.64×** | 0.0582 / 0.0802 | 3.065 | 1356.0 | 0.763 → 1.496 | Yes |

### 2.2 Silence & Babble Hallucination Stress Test (`results/hallucination.json`)
Deterministic synthetic stress suite (9 silence clips: 1–30s digital zero, `-60 dBFS` noise floor, 60/120 Hz room hum; 10 babble clips: 4–12-voice speech-envelope formant babble and pink ambient noise; zero customer audio):

| Model | Silence Raw Non-Empty | Silence Content Hallucinations | Silence Special-Token Leaks | Babble Raw Non-Empty | Babble Content Hallucinations | Babble Special-Token Leaks | Babble Inserted Words |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Granite TurboCTC** (`omnilingual_ctc`) | 9/9 (100%) | **0/9 (0.0%)** | 8/9 (`<\|nospeech\|>`) | 10/10 (100%) | **0/10 (0.0%)** | 10/10 (`<\|nospeech\|>`) | 10 (all `<\|nospeech\|>`) |
| `sensevoice-small` | 9/9 (100%) | 6/9 (66.7%) (`그.`, `我.`) | 0/9 | 10/10 (100%) | 6/10 (60.0%) (`The.`) | 0/10 | 10 |
| `canary-180m` | 4/9 (44.4%) | 0/9 (0.0%) (`.`) | 0/9 | 9/10 (90.0%) | 5/10 (50.0%) (`T T T...`) | 0/10 | **609** |

**Action item before promotion**: Granite correctly classifies silence and unintelligible babble as `<|nospeech|>` rather than hallucinating words, but stock `sherpa-onnx 2.0.2` emits `<|nospeech|>` literally into `result.text`. Before promotion, either strip `<|nospeech|>` in ScribeKey's transcription post-processing or handle the special token cleanly during packaging/decoding.

### 2.3 Public Conversational Japanese & JA-EN Code-Switched Speech (`results/japanese_eval.json`)
Evaluated on public, ungated `japanese-asr/ja_asr.reazonspeech_test` (zero customer audio), using `sherpa-onnx==2.0.2` with NFKC normalization for embedded Latin/English words:

| Evaluation Set | Model | Clips | Audio (s) | Overall CER | English Terms | English Word Recall | English Span CER |
|---|---|---:|---:|---:|---:|---:|---:|
| Conversational JA (`reazonspeech_test`) | **Granite TurboCTC** | 120 | 658.8 | **10.56%** | 8 | **50.00%** | **50.00%** |
| Conversational JA (`reazonspeech_test`) | `sensevoice-small` | 120 | 658.8 | 26.03% | 8 | 0.00% | 100.00% |
| JA-EN Mixed-Script (`reazonspeech_test`) | **Granite TurboCTC** | 80 | 714.7 | **9.99%** | 85 | **71.76%** | **31.76%** |
| JA-EN Mixed-Script (`reazonspeech_test`) | `sensevoice-small` | 80 | 714.7 | 23.23% | 85 | 0.00% | 100.00% |

This confirms the FLEURS Japanese win (`4.68%` vs `7.78%` CER in `results/fleurs.json`) holds—and widens—on real-world broadcast/conversational Japanese and mixed Japanese-English speech.

### 2.4 Reproducible ScribeKey Export & Parity (`results/export_manifest.json`, `results/sherpa_parity.json`)
Built directly from pinned upstream Apache-2.0 `ibm-granite/granite-speech-5.0-470m-turboctc@b8e0718e5b6d70b2e079add8a07c7689c95b89f1` (no reliance on third-party `qwertz92` weights):

- **Upstream weights (`model.safetensors`)**: `946,311,576` bytes, SHA-256 `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc`
- **Packaged `model.int8.onnx`**: `552,522,021` bytes (526.9 MiB), SHA-256 `85c438fdff67d81fb81bc173d825deb5c21bd64304f2ea084ba79989c47cc814`
- **Packaged `tokens.txt`**: `201,976` bytes, SHA-256 `edbfbcc94c24133b3681b8366bdf18ff900e9c75a59ea7d6faecb42509f435a7`
- **Parity (`check_sherpa.py` on LibriSpeech `test-other`, 150 clips)**: `129 / 150` identical transcripts; `sherpa-onnx 2.0.2` WER **3.12%** vs raw ONNX Runtime **3.19%** (remaining diffs are minor punctuation/capitalization).
- **Locked toolchain**: `requirements-export.lock` (`torch==2.16.0+cpu`, `torchaudio==2.11.1+cpu`, `transformers==5.27.1`, `onnx==1.24.0`, `onnxruntime==1.32.0`, `sherpa-onnx==2.0.2`).

---

## 3. Known Positioning Limitation (CTC Hotwords)
As recorded in `results/summary.json`, CTC models accept **no Dictionary hotword hints** in `sherpa-onnx` (`14.73%` entity WER and `44.96%` entity match vs `10.46%` WER and `66.67%` entity match for `parakeet-unified-0.6b` with Dictionary hints). Granite TurboCTC must therefore **not** replace English or European Flagship defaults (`parakeet-unified-0.6b` / `parakeet-ultra-0.6b`). Its target positioning is:
1. Japanese offline dictation (dramatic improvement over `sensevoice-small` on FLEURS, conversational JA, and JA-EN mixed-script).
2. Candidate Plus-tier European offline model (pending Android 6 GB PSS verification against `MemoryTier.Plus` <= 7,167 MB).

---

## 4. Hardware Runbook — Android `SherpaThreadBenchmarkTest` (Pending)
Run on at least one physical **6 GB Plus-tier** (`<= 7,167 MB`) and one **8 GB Flagship-tier** (`> 7,167 MB`) Android device via the existing `omnilingualConfig` loader (`SherpaOfflineRecognizerConfig.kt:L174-L180`):

1. Stage ScribeKey's `model.int8.onnx` and `tokens.txt` (verified against `results/export_manifest.json` SHA-256 hashes) into the device's app-private directory `files/models/downloaded/granite-speech-5.0-470m-turboctc/` and supply a local staging catalog overlay (without committing changes to production `catalog/speech.yaml`).
2. Push `qualification.wav` and `qualification.txt` into `files/sherpa_benchmarks/inputs/` and execute `SherpaThreadBenchmarkTest#benchmarkInstalledOfflineAndOnlineModelsAtOneTwoAndFourThreads` with `-e benchmark_models granite-speech-5.0-470m-turboctc`.
3. Record cold load time, peak PSS (`dumpsys meminfo app.scribekey` / `Debug.getPss()`), and 1, 2, and 4 thread RTF with zero OOM or native crashes, and confirm Plus-tier headroom on 6 GB devices.

## 5. Hardware Runbook — macOS `catalogue.sh` 3-Pass Peak Footprint (Pending)
Run on a quiet Mac (load average < 8 on 10-core Apple Silicon) with `sherpa-onnx 2.0.2` (`SherpaSpeech.swift:L325-L326`):

1. Place ScribeKey's `model.int8.onnx` and `tokens.txt` under `<work>/models/granite-speech-5.0-470m-turboctc/` using a local staging catalog entry pointing to the verified SHA-256 hashes.
2. Run 3 quiet passes:
   ```bash
   apple/SpeechRun/sherpa/catalogue.sh <work_dir> 3 granite-speech-5.0-470m-turboctc
   ```
3. Record `ledger_phys_footprint_peak` across all 3 quiet passes, round up to the next 100 MB for `mac.peakFootprintMb` (ADR 0066), verify compliance with the 1/3 physical RAM exclusion cap and 1/5 RAM warning threshold, and confirm `SherpaSpeech.swift` decoding parity.
