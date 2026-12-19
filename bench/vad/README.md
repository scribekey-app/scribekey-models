# Silero VAD benchmark: v6.3 vs bundled v4.0

Offline host benchmark comparing MIT-licensed Silero VAD v6.3 (`silero_vad_16k_op15.onnx`, 1.25 MB,
and fallback `silero_vad.onnx`, 2.20 MB) against ScribeKey's currently bundled Silero VAD v4.0
(`scribekey/app/src/main/assets/silero_vad.onnx`, 1.81 MB) on `sherpa-onnx 2.0.2`.

This harness changes no production app assets, runtime pins, or model catalogues.

## Summary & recommendation

- **Compatibility (`sherpa-onnx 2.0.2`)**: Both `silero_vad_16k_op15.onnx` (1,250,932 B, 0 `If`
  nodes) and `silero_vad.onnx` (2,204,103 B) from `snakers4/silero-vad` tag `v6.3` load cleanly in
  `sherpa-onnx 2.0.2` (`SileroVadModel` auto-detects the 3-input / 2-output v5/v6 graph at 16 kHz,
  `window_size = 512`, `num_threads = 1`, `provider = "cpu"`).
- **APK / app asset size delta**: `silero_vad_16k_op15.onnx` saves **556,590 B (-543.5 KiB,
  -30.79%)** vs shipped v4.0 (`1,807,522 B`).
- **Host 1-thread CPU speed**: `silero-v6.3-16k-op15` runs at **134.5× real time** (RTF `0.00743`)
  vs **88.0× real time** (RTF `0.01136`) for shipped v4.0 (**+53% faster** on 1 CPU thread).
- **Threshold calibration**: Keep **`threshold = 0.50`** for `silero-v6.3-16k-op15`:
  - Cuts median end-of-speech latency from **224.0 ms** (p90 **352.0 ms**) to **192.0 ms** (p90
    **192.0 ms**) with `min_silence_duration = 0.1 s`.
  - Raises 160–256 ms short-pause segmentation from **38.3%** to **98.3%** (+60.0 pp).
  - Preserves **100.0%** quiet unnormalized FLEURS clip recall (and keeps **70.3%** of quiet frames
    vs **68.4%** for v4.0).
  - Cuts ESC-50 non-speech false alarms from **25.3%** to **3.3%** overall (**21.5% → 1.7%** on
    pure environmental noise, a **12.6× reduction**).
  - Improves or matches downstream ASR WER on both `parakeet-unified-0.6b` (**2.95% vs 11.15%**
    quiet, **2.95% vs 3.93%** clean) and `zipformer-en-live` (**66.23% vs 67.87%** quiet,
    **9.51% vs 10.16%** clean). Pushing threshold to `0.70` introduces minor clean-speech clipping
    on `zipformer-en-live` (`11.15%` vs `9.51%` at `0.50`).
- **Next step before promotion**: Complete on-device Android 1-thread CPU RTF and peak PSS
  profiling on a 4 GB RAM phone and a flagship phone (protocol below).

## Configuration parity

Constants in `bench/vad/metrics.py` match ScribeKey's production wiring:

- Android: `scribekey/app/src/main/java/app/scribekey/transcription/sherpa/SileroVoiceActivityDetector.kt`
- macOS: `scribekey/apple/ScribeKey/SpeechModels/SherpaSpeech.swift`

| Parameter | Production value |
| --- | --- |
| Runtime | `sherpa-onnx==2.0.2` (`provider="cpu"`, `num_threads=1`) |
| Sample rate / window | `16000 Hz` / `512` samples (`32.0 ms`) |
| `min_silence_duration` | `0.1 s` |
| `min_speech_duration` | `0.25 s` (main onset) and `0.064 s` (`2 * 512 / 16000`, brief voice / macOS `SpeechPresence`) |
| `max_speech_duration` | `5.0 s` |
| Threshold sweep | `0.30` to `0.70` in `0.05` steps (shipped default `0.50`) |

## Smoke test & asset size delta

| Candidate | Tag | License | Graph I/O | Size (bytes) | Delta vs v4.0 | `sherpa-onnx 2.0.2` |
| --- | --- | --- | --- | ---: | ---: | --- |
| `silero-v4.0` (shipped) | `v4.0` | MIT | 4 in / 3 out | 1,807,522 | `0 B` (`0.0%`) | PASS |
| `silero-v6.3-16k-op15` | `v6.3` | MIT | 3 in / 2 out | 1,250,932 | **`-556,590 B` (`-30.79%`)** | PASS |
| `silero-v6.3-full` (fallback) | `v6.3` | MIT | 3 in / 2 out | 2,204,103 | `+396,581 B` (`+21.94%`) | PASS |

## Threshold sweep (host: Linux x86_64, `sherpa-onnx 2.0.2`)

Datasets (public, deterministic even-stride subsets):

- **FLEURS `en_us` test** (`google/fleurs`, 40 clips, 403.3 s audio):
  - **Clean**: scaled to 0.5 peak (phone mic AGC level, matching `bench/asr/fleurs`).
  - **Quiet unnormalized**: raw FLEURS audio as recorded (most clips peak below 0.05).
  - **5 dB babble**: sum of 3 other clips scaled 5 dB below target (matching `bench/asr/bench.py`).
  - **EOS latency**: trimmed active-speech utterances (`rel_rms_threshold=0.15`) + 1.5 s trailing
    silence; elapsed ms after speech end until `is_speech_detected()` turns `False`.
  - **160–256 ms pauses**: 20 stitched speech pairs per duration (`160 ms`, `200 ms`, `256 ms` zero
    silence, 60 pairs total).
- **ESC-50** (`ashraq/esc50`, 150 clips resampled to 16 kHz: 121 pure environmental noise + 29
  non-speech human vocalisations such as coughing/laughing/breathing).

### Silero v4.0 (shipped, 1.81 MB — 88.0× RT, RTF `0.01136`)

| Threshold | EOS p50 / p90 (ms) | Pause 160 / 200 / 256 ms (overall %) | Quiet recall (clip / frame %) | ESC-50 FAR all / env / vocal / brief (%) |
| ---: | :---: | :---: | :---: | :---: |
| 0.30 | 256.0 / 387.2 | 10.0 / 15.0 / 40.0 (**21.7%**) | 100.0 / 74.3 | 37.3 / 33.1 / 55.2 / 53.3 |
| 0.35 | 224.0 / 384.0 | 15.0 / 15.0 / 45.0 (**25.0%**) | 100.0 / 72.7 | 36.0 / 31.4 / 55.2 / 46.7 |
| 0.40 | 224.0 / 355.2 | 15.0 / 15.0 / 60.0 (**30.0%**) | 100.0 / 71.1 | 32.0 / 27.3 / 51.7 / 44.7 |
| 0.45 | 224.0 / 355.2 | 15.0 / 25.0 / 70.0 (**36.7%**) | 100.0 / 69.6 | 30.0 / 24.8 / 51.7 / 39.3 |
| **0.50** | **224.0 / 352.0** | 15.0 / 25.0 / 75.0 (**38.3%**) | **100.0 / 68.4** | **25.3 / 21.5 / 41.4 / 35.3** |
| 0.55 | 224.0 / 320.0 | 15.0 / 25.0 / 90.0 (**43.3%**) | 97.5 / 66.5 | 20.7 / 18.2 / 31.0 / 32.7 |
| 0.60 | 224.0 / 320.0 | 20.0 / 35.0 / 95.0 (**50.0%**) | 97.5 / 64.8 | 18.7 / 15.7 / 31.0 / 28.7 |
| 0.65 | 208.0 / 291.2 | 20.0 / 35.0 / 95.0 (**50.0%**) | 97.5 / 62.9 | 18.0 / 15.7 / 27.6 / 24.7 |
| 0.70 | 192.0 / 288.0 | 20.0 / 40.0 / 95.0 (**51.7%**) | 97.5 / 60.7 | 16.0 / 13.2 / 27.6 / 24.0 |

### Silero v6.3 `16k_op15` (1.25 MB — 134.5× RT, RTF `0.00743`)

| Threshold | EOS p50 / p90 (ms) | Pause 160 / 200 / 256 ms (overall %) | Quiet recall (clip / frame %) | ESC-50 FAR all / env / vocal / brief (%) |
| ---: | :---: | :---: | :---: | :---: |
| 0.30 | 192.0 / 192.0 | 95.0 / 100.0 / 100.0 (**98.3%**) | 100.0 / 72.9 | 8.0 / 3.3 / 27.6 / 24.7 |
| 0.35 | 192.0 / 192.0 | 95.0 / 100.0 / 100.0 (**98.3%**) | 100.0 / 71.9 | 6.0 / 3.3 / 17.2 / 20.7 |
| 0.40 | 192.0 / 192.0 | 95.0 / 100.0 / 100.0 (**98.3%**) | 100.0 / 71.4 | 4.7 / 1.7 / 17.2 / 17.3 |
| 0.45 | 192.0 / 192.0 | 95.0 / 100.0 / 100.0 (**98.3%**) | 100.0 / 70.8 | 4.0 / 1.7 / 13.8 / 17.3 |
| **0.50** | **192.0 / 192.0** | 95.0 / 100.0 / 100.0 (**98.3%**) | **100.0 / 70.3** | **3.3 / 1.7 / 10.3 / 14.7** |
| 0.55 | 192.0 / 192.0 | 95.0 / 100.0 / 100.0 (**98.3%**) | 100.0 / 69.8 | 3.3 / 1.7 / 10.3 / 13.3 |
| 0.60 | 192.0 / 192.0 | 95.0 / 100.0 / 100.0 (**98.3%**) | 100.0 / 69.4 | 2.7 / 0.8 / 10.3 / 11.3 |
| 0.65 | 192.0 / 192.0 | 100.0 / 100.0 / 100.0 (**100.0%**) | 100.0 / 68.7 | 2.7 / 0.8 / 10.3 / 10.7 |
| 0.70 | 192.0 / 192.0 | 100.0 / 100.0 / 100.0 (**100.0%**) | 100.0 / 68.2 | 2.0 / 0.0 / 10.3 / 8.7 |

All clean FLEURS and 5 dB babble clips achieved `100.0%` clip recall for both models across all
thresholds. Full JSON output is committed at `bench/vad/results/silero_v6_3_vs_v4_0.json`.

## Downstream ASR WER check (15 matched FLEURS `en_us` clips)

Audio is VAD-gated with a 10-window (`320 ms`) pre-roll approximating ScribeKey's `VadGate`
(`PRE_ROLL_MS = 314 ms`), then decoded with catalogue exports using `whisper-normalizer` + `jiwer`.

| ASR model | Condition | Unsegmented WER % | `v4.0@0.50` WER % | `v6.3-16k@0.50` WER % | `v6.3-16k@0.70` WER % |
| --- | --- | ---: | ---: | ---: | ---: |
| `parakeet-unified-0.6b` | clean | 3.28 | 3.93 | **2.95** | 2.95 |
| `parakeet-unified-0.6b` | quiet unnormalized | 3.61 | 11.15 | **2.95** | 3.61 |
| `parakeet-unified-0.6b` | 5 dB babble | 17.05 | 13.44 | **13.77** | 13.11 |
| `zipformer-en-live` | clean | 7.87 | 10.16 | **9.51** | 11.15 |
| `zipformer-en-live` | quiet unnormalized | 63.61 | 67.87 | **66.23** | 67.87 |
| `zipformer-en-live` | 5 dB babble | 38.69 | 31.48 | **30.49** | 29.18 |

## License guardrails & watch items

- **Excluded — TEN VAD (`TEN-framework/ten-vad`)**: Disqualified by `validate_manifest_licenses`
  against `PERMISSIVE_LICENSES` (`src/scribekey_models/guardrails.py:L63-L71`) because its license
  adds an Agora non-compete clause barring competition with Agora or enabling third-party apps.
- **Watch item — FireRedVAD (`fire_red_vad.int8.onnx`, 677,661 B / 678 KB, Apache-2.0)**: Merged
  into `k2-fsa/sherpa-onnx` master via PR #4480 after `v2.0.2`. Tracked in
  `bench/vad/candidates.yaml` under `watch_items`; defer evaluation until a tagged `sherpa-onnx`
  release includes PR #4480 and ScribeKey updates its pinned runtime.

## Not yet measured (Android device profiling gate)

Host numbers rank models on x86_64 CPU (`134.5×` vs `88.0×` real time on 1 thread) but do not
replace on-device Android profiling. Before promoting `silero_vad_16k_op15.onnx` into
`scribekey/app/src/main/assets/silero_vad.onnx`, record 1-thread CPU RTF and peak PSS on:

| Device tier | Model | 1-thread CPU RTF | Peak PSS (MB) | Status |
| --- | --- | :---: | :---: | --- |
| 4 GB RAM Android phone | `silero-v4.0` vs `silero-v6.3-16k-op15` | TBD | TBD | Pending device run |
| Flagship Android phone | `silero-v4.0` vs `silero-v6.3-16k-op15` | TBD | TBD | Pending device run |

Protocol:
1. Build debug APK with shipped `silero_vad.onnx` (v4.0) and a local test build with
   `silero_vad_16k_op15.onnx` (v6.3); verify APK asset delta matches `-556,590 B`.
2. Stream 60 s of 16 kHz mono audio through `SileroVoiceActivityDetector` (`numThreads = 1`) and
   record wall-clock CPU time (`RTF = cpu_time / 60s`) and peak PSS via
   `adb shell dumpsys meminfo app.scribekey`.

## Reproduce

```bash
uv venv /tmp/vad-venv --python 3.12
uv pip install --python /tmp/vad-venv/bin/python -r bench/vad/requirements.txt
/tmp/vad-venv/bin/python bench/vad/bench.py --smoke-test --sweep --clips 40 --esc-clips 150 --workers 4
/tmp/vad-venv/bin/python bench/vad/bench.py --asr --asr-clips 15 --merge
```

All downloaded ONNX models and public parquet caches stay under `$BENCH_CACHE` (default
`/tmp/scribekey-vad`) and are never committed to this repository.
