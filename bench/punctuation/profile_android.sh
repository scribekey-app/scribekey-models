#!/usr/bin/env bash
# Record Android PSS delta and 30 s utterance latency for candidate punctuators beside
# omnilingual-asr-300m on a connected 4 GB or 6 GB Android device via ADB.
#
# Usage:
#   ./bench/punctuation/profile_android.sh <device-label> [package-name]
# Example:
#   ./bench/punctuation/profile_android.sh pixel-4gb app.scribekey
#
# Prerequisites:
#   - Physical 4 GB or 6 GB Android phone connected over USB with `adb devices` authorized.
#   - Baseline run: omnilingual-asr-300m loaded, 30 s utterance decoded, no punctuator.
#   - Candidate run: omnilingual-asr-300m + candidate punctuator (2 CPU threads) on the same 30 s clip.

set -euo pipefail

DEVICE_LABEL="${1:-android-device}"
PACKAGE="${2:-app.scribekey}"

if ! command -v adb >/dev/null 2>&1; then
  echo "error: adb not found in PATH" >&2
  exit 1
fi

SERIAL="$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')"
if [[ -z "${SERIAL}" ]]; then
  echo "error: no authorized Android device attached (run 'adb devices')" >&2
  exit 1
fi

MEM_TOTAL_KB="$(adb -s "${SERIAL}" shell awk '/MemTotal/ {print $2}' /proc/meminfo | tr -d '\r')"
MEM_TOTAL_GB="$(awk -v kb="${MEM_TOTAL_KB}" 'BEGIN {printf "%.1f", kb / 1048576}')"
MODEL="$(adb -s "${SERIAL}" shell getprop ro.product.model | tr -d '\r')"
ABI="$(adb -s "${SERIAL}" shell getprop ro.product.cpu.abi | tr -d '\r')"

echo "Device: ${DEVICE_LABEL} (${MODEL}, ${ABI}, ${MEM_TOTAL_GB} GB RAM, serial=${SERIAL})"
echo "Sampling dumpsys meminfo for ${PACKAGE} (Ctrl-C to stop)..."
echo "timestamp,total_pss_kb,native_heap_pss_kb,dalvik_pss_kb"

while true; do
  TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  INFO="$(adb -s "${SERIAL}" shell dumpsys meminfo "${PACKAGE}" 2>/dev/null || true)"
  TOTAL_PSS="$(echo "${INFO}" | awk '/TOTAL PSS:/ {print $3; exit}')"
  NATIVE_PSS="$(echo "${INFO}" | awk '/Native Heap/ {print $3; exit}')"
  DALVIK_PSS="$(echo "${INFO}" | awk '/Dalvik Heap/ {print $3; exit}')"
  if [[ -n "${TOTAL_PSS}" ]]; then
    echo "${TS},${TOTAL_PSS},${NATIVE_PSS:-0},${DALVIK_PSS:-0}"
  fi
  sleep 1
done
