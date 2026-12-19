#!/usr/bin/env bash
# Measure peak PSS, idle RSS, cold load time, and RTF on a physical 4 GB Android device
# (Standard tier: 3-5 GB advertised RAM, MemoryTier.kt:L3-L26) using sherpa-onnx 2.0.2.
#
# Methodology mirrors scribekey/docs/research/2026-10-09-galaxy-s8-low-end-audit.md:
# - Never run connectedAndroidTest on a personal phone; use `am instrument -w`.
# - Sample `dumpsys meminfo app.scribekey` every 1 s during a 21-30 s decode to capture peak PSS.
# - Use 1 CPU thread for streaming models and 2-4 CPU threads for offline models.
# - Gate: Peak PSS < 500 MB (below the 600 MB budget where parakeet-110m failed at 766-830 MB).
# - Gate: Offline RTF <= 0.35 (load <= 4.0 s); Streaming RTF < 0.70 on 1 thread (100 ms chunks).
#
# Prerequisites:
# 1. Connect a 4 GB Android phone (e.g., Galaxy S8 SM-G950F) over USB with `adb devices` showing it.
# 2. Install debug + androidTest APKs of ScribeKey pinned to sherpa-onnx 2.0.2.
# 3. For Dolphin-Small, apply the prototype OfflineDolphinModelConfig JNI wrapper described in
#    bench/asr/multilingual-4gb/README.md (nemo_transducer and zipformer_transducer already load in
#    SherpaOnnxModelConfig.kt:L39-L50).
#
# Usage:
#   DEVICE_SERIAL=<serial> WAV=/path/to/profile_22s.wav ./android_4gb_bench.sh <out_dir>

set -euo pipefail

OUT_DIR="${1:-./android-4gb-results}"
DEVICE_SERIAL="${DEVICE_SERIAL:-}"
WAV="${WAV:-}"
PKG="${PKG:-app.scribekey}"

ADB=(adb)
if [[ -n "$DEVICE_SERIAL" ]]; then
  ADB=(adb -s "$DEVICE_SERIAL")
fi

if ! "${ADB[@]}" get-state >/dev/null 2>&1; then
  echo "ERROR: No Android device detected via adb. Connect a 4 GB Standard-tier device and set DEVICE_SERIAL." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "=== Device metadata ===" | tee "$OUT_DIR/device.txt"
"${ADB[@]}" shell getprop ro.product.model | tee -a "$OUT_DIR/device.txt"
"${ADB[@]}" shell getprop ro.build.version.sdk | tee -a "$OUT_DIR/device.txt"
"${ADB[@]}" shell grep -E 'MemTotal|MemAvailable|SwapTotal' /proc/meminfo | tee -a "$OUT_DIR/device.txt"

if [[ -n "$WAV" && -f "$WAV" ]]; then
  "${ADB[@]}" push "$WAV" /data/local/tmp/qualification.wav
  "${ADB[@]}" shell run-as "$PKG" mkdir -p files/sherpa_benchmarks/inputs
  "${ADB[@]}" shell run-as "$PKG" cp /data/local/tmp/qualification.wav files/sherpa_benchmarks/inputs/qualification.wav
fi

echo "=== Recording idle RSS/PSS ==="
"${ADB[@]}" shell dumpsys meminfo "$PKG" | grep -E 'TOTAL PSS|TOTAL RSS|TOTAL' | tee "$OUT_DIR/idle_meminfo.txt" || true

echo "=== Starting 1 Hz PSS sampler ==="
PSS_LOG="$OUT_DIR/pss_samples.log"
: > "$PSS_LOG"
(
  while true; do
    ts="$(date '+%Y-%m-%dT%H:%M:%S')"
    pss="$("${ADB[@]}" shell dumpsys meminfo "$PKG" 2>/dev/null | awk '/TOTAL PSS:/ {print $3; exit} /TOTAL / {print $2; exit}')"
    if [[ -n "$pss" ]]; then
      echo "$ts pss_kb=$pss" >> "$PSS_LOG"
    fi
    sleep 1
  done
) &
SAMPLER_PID=$!
trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT

echo "=== Running SherpaThreadBenchmarkTest (1, 2, 4 threads) ==="
"${ADB[@]}" shell am instrument -w \
  -e class 'app.scribekey.transcription.SherpaThreadBenchmarkTest#benchmarkInstalledOfflineAndOnlineModelsAtOneTwoAndFourThreads' \
  "${PKG}.test/androidx.test.runner.AndroidJUnitRunner" | tee "$OUT_DIR/instrument.log"

kill "$SAMPLER_PID" 2>/dev/null || true
trap - EXIT

echo "=== Peak PSS summary ==="
awk -F'pss_kb=' 'NF>1 { if ($2+0 > max) max=$2+0 } END { printf "Peak PSS: %.1f MB (%d KB)\n", max/1024, max }' "$PSS_LOG" | tee "$OUT_DIR/peak_pss.txt"
