# 4 GB Android Multilingual Speech Benchmark Scorecard (sherpa-onnx 2.0.2)

| Candidate | Mode / Runtime | Disk | Accuracy Gate | Quiet-Audio Gate | License Gate | Host Peak RSS (30.8 s) | 4 GB Android PSS / Speed Gate | Overall Verdict |
| --- | --- | ---: | --- | --- | --- | ---: | --- | --- |
| **TranscribePsy2-250M-EU-sub** (`c3f5ba66`) | Offline `nemo_transducer` (INT8 enc/dec + FP32 joiner) | 286.8 MB | **PASS** (EU4 avg 6.1% vs Canary 7.18%; new EU max 11.72% < 12%) | N/A (offline) | **HOLD** (Apache-2.0 vs Tether research/education blog wording) | 1,098.2 MB (vs Canary 765.1 MB) | **PENDING** (4 GB device required; High PSS Risk) | **HOLD** |
| **X-ASR-zh-en** (`ce812cc0`) | **Offline** `zipformer2` (NOT streaming) | 167.7 MB | **PASS** (`en@0.5` 7.47% vs 9.63%; `zh@0.5` 9.62% vs 8.05%) | **PASS** (`en@raw` 7.21%, `zh@raw` 9.99%, 0% drop-out vs Zipformer 58.76% / 45% drop-out) | **PASS** (Apache-2.0) | 745.9 MB (vs Zipformer-live 287.0 MB) | **FAIL** streaming (offline-only export); PSS **PENDING** | **FAIL** (Live) / **CONDITIONAL** (Offline) |
| **Dolphin-Small** (`c8b66895`) | Offline `dolphin_ctc` (needs JNI wrapper) | 238.6 MB | **FAIL** (`yue` 21.8% beats SV by 15.93 pp, but `zh` +5.13 pp & `ja` +3.95 pp > +3 pp; `en` 99.96% WER) | N/A (offline) | **PASS** (Apache-2.0) | 813.2 MB (vs SenseVoice 527.1 MB) | **PENDING** (4 GB device required; needs JNI wrapper) | **FAIL** |

> **Note:** Physical 4 GB Android PSS, cold load time, and on-device RTF cannot be measured on this Linux x86_64 sandbox (`adb devices` empty). Host Linux RSS and RTF are reported alongside all three shipped 4 GB baselines (`canary-180m`, `sensevoice-small`, `zipformer-en-live`); run `./android_4gb_bench.sh` on a 4 GB Standard-tier Android phone to close the on-device gates.
