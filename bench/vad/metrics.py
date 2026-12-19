"""Pure-Python/NumPy VAD benchmark configuration, guardrails, audio prep, and metrics.

Settings mirror ScribeKey's production Silero VAD wiring:
- Android: scribekey/app/src/main/java/app/scribekey/transcription/sherpa/SileroVoiceActivityDetector.kt
- macOS:   scribekey/apple/ScribeKey/SpeechModels/SherpaSpeech.swift
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from statistics import mean, median
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

try:
    from scribekey_models.guardrails import PERMISSIVE_LICENSES
except ImportError:
    # Mirror of src/scribekey_models/guardrails.py:PERMISSIVE_LICENSES when running
    # bench/vad standalone without scribekey-models' cryptography dependency.
    PERMISSIVE_LICENSES = {
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "ISC",
        "CC0-1.0",
        "Unlicense",
    }

# Exact production constants from SileroVoiceActivityDetector.kt & SherpaSpeech.swift.
SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 512
WINDOW_MS = WINDOW_SAMPLES / SAMPLE_RATE_HZ * 1000.0  # 32.0 ms
NUM_THREADS = 1
PROVIDER = "cpu"
DEFAULT_THRESHOLD = 0.50
MIN_SILENCE_SECONDS = 0.1
MIN_SPEECH_SECONDS = 0.25  # VAD_ONSET_LATENCY_MS (250 ms) / 1000
BRIEF_VOICE_SECONDS = 2 * WINDOW_SAMPLES / SAMPLE_RATE_HZ  # 0.064 s (two 32 ms windows)
MAX_SPEECH_SECONDS = 5.0

# Threshold sweep range specified for v6.3 calibration (0.30..0.70 step 0.05).
SWEEP_THRESHOLDS: tuple[float, ...] = tuple(round(0.30 + 0.05 * i, 2) for i in range(9))

# Controlled inter-utterance pauses to measure short-pause segmentation (160..256 ms).
PAUSE_DURATIONS_MS: tuple[int, ...] = (160, 200, 256)

# ESC-50 categories that contain non-speech human vocalisations (tracked separately from
# pure environmental noise so dictation false-alarm rates are transparent).
ESC50_HUMAN_VOCAL_CATEGORIES = frozenset(
    {
        "crying_baby",
        "sneezing",
        "clapping",
        "breathing",
        "coughing",
        "laughing",
        "snoring",
    }
)


@dataclass(frozen=True)
class LicenseCheckResult:
    candidate_id: str
    license_id: str
    allowed: bool
    reason: str


def check_candidate_license(candidate: dict[str, Any]) -> LicenseCheckResult:
    """Verify a VAD candidate's license against ScribeKey's PERMISSIVE_LICENSES guardrail."""
    cid = str(candidate.get("id", "unknown"))
    lic = str(candidate.get("license", "")).strip()
    if lic in PERMISSIVE_LICENSES:
        return LicenseCheckResult(cid, lic, True, "Permissive license allowed")
    return LicenseCheckResult(
        cid,
        lic,
        False,
        f"License '{lic}' is not in PERMISSIVE_LICENSES ({', '.join(sorted(PERMISSIVE_LICENSES))})",
    )


def validate_manifest_licenses(manifest: dict[str, Any]) -> list[str]:
    """Ensure every active candidate is permissive and excluded entries fail the guardrail."""
    errors: list[str] = []
    for cand in manifest.get("candidates", []):
        res = check_candidate_license(cand)
        if not res.allowed:
            errors.append(f"Active candidate '{res.candidate_id}' rejected: {res.reason}")
    for watch in manifest.get("watch_items", []):
        res = check_candidate_license(watch)
        if not res.allowed:
            errors.append(f"Watch item '{res.candidate_id}' rejected: {res.reason}")
    return errors


def apk_size_delta(candidate_bytes: int, baseline_bytes: int) -> dict[str, float | int]:
    """Compute exact byte, KiB, MB, and percent size delta vs shipped v4.0 asset."""
    delta_bytes = candidate_bytes - baseline_bytes
    pct = (delta_bytes / baseline_bytes * 100.0) if baseline_bytes > 0 else 0.0
    return {
        "baseline_bytes": baseline_bytes,
        "candidate_bytes": candidate_bytes,
        "delta_bytes": delta_bytes,
        "delta_kib": round(delta_bytes / 1024.0, 2),
        "delta_mb": round(delta_bytes / 1_000_000.0, 3),
        "delta_percent": round(pct, 2),
    }


def scale_to_peak(audio: np.ndarray, peak: float = 0.5) -> np.ndarray:
    """Scale waveform to a target peak amplitude (matches bench/asr/fleurs/measure.py)."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    if max_abs <= 0.0:
        return arr.copy()
    return (arr * (peak / max_abs)).astype(np.float32)


def mix_babble(
    target: np.ndarray,
    interferers: Sequence[np.ndarray],
    snr_db: float = 5.0,
) -> np.ndarray:
    """Add sum of interferer clips scaled to ``snr_db`` below ``target`` (matches bench/asr/bench.py)."""
    import numpy as np

    x = np.asarray(target, dtype=np.float32)
    if not interferers or x.size == 0:
        return x.copy()
    babble = np.zeros_like(x)
    for clip in interferers:
        y = np.asarray(clip, dtype=np.float32)
        if y.size == 0:
            continue
        babble += np.resize(y, x.size)
    sig_power = float(np.mean(x**2))
    noise_power = float(np.mean(babble**2))
    if sig_power <= 0.0 or noise_power <= 0.0:
        return x.copy()
    gain = float(np.sqrt(sig_power / (noise_power + 1e-9) / (10.0 ** (snr_db / 10.0))))
    return (x + gain * babble).astype(np.float32)


def resample_to_16k(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """Resample mono float32 waveform to 16 kHz."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    try:
        from scipy.signal import resample_poly

        divisor = gcd(orig_sr, target_sr)
        up = target_sr // divisor
        down = orig_sr // divisor
        return resample_poly(arr, up, down).astype(np.float32)
    except ImportError:
        new_len = max(1, round(arr.size * target_sr / orig_sr))
        old_idx = np.linspace(0.0, arr.size - 1, num=arr.size, dtype=np.float64)
        new_idx = np.linspace(0.0, arr.size - 1, num=new_len, dtype=np.float64)
        return np.interp(new_idx, old_idx, arr).astype(np.float32)


def trim_silence_edges(
    audio: np.ndarray,
    frame_samples: int = WINDOW_SAMPLES,
    rel_rms_threshold: float = 0.15,
) -> np.ndarray:
    """Trim leading and trailing low-energy frames so speech-end ground truth is tight."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size < frame_samples:
        return arr
    n_frames = arr.size // frame_samples
    frames = arr[: n_frames * frame_samples].reshape(n_frames, frame_samples)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms <= 0.0:
        return arr
    active = np.flatnonzero(rms >= peak_rms * rel_rms_threshold)
    if active.size == 0:
        return arr
    start = int(active[0]) * frame_samples
    end = int(active[-1] + 1) * frame_samples
    return arr[start:end]


def stitch_with_pause(
    first: np.ndarray,
    second: np.ndarray,
    pause_ms: int,
    sample_rate: int = SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, int, int]:
    """Concatenate two speech clips with an exact zero-silence pause between them.

    Returns ``(stitched_audio, pause_start_window, pause_end_window)``.
    """
    import numpy as np

    # Align first clip to window boundary so pause boundaries land on exact windows.
    n_first = (len(first) // WINDOW_SAMPLES) * WINDOW_SAMPLES
    n_second = (len(second) // WINDOW_SAMPLES) * WINDOW_SAMPLES
    pause_samples = round(pause_ms / 1000.0 * sample_rate)
    pause_samples = round(pause_samples / WINDOW_SAMPLES) * WINDOW_SAMPLES
    pause = np.zeros(pause_samples, dtype=np.float32)
    stitched = np.concatenate([first[:n_first], pause, second[:n_second]])
    pause_start_win = n_first // WINDOW_SAMPLES
    pause_end_win = (n_first + pause_samples) // WINDOW_SAMPLES
    return stitched, pause_start_win, pause_end_win


def compute_eos_latency_ms(
    speech_flags: Sequence[bool],
    speech_end_window: int,
    window_ms: float = WINDOW_MS,
) -> float | None:
    """Compute end-of-speech latency (ms) after ``speech_end_window``.

    Given per-window ``vad.is_speech_detected()`` booleans on an utterance followed by
    trailing silence, returns the elapsed ms from ``speech_end_window`` until the first
    window where ``is_speech_detected()`` transitions to ``False``. Returns ``None`` if
    speech was never detected before ``speech_end_window`` or never dropped afterwards.
    """
    if speech_end_window <= 0 or speech_end_window > len(speech_flags):
        return None
    if not any(speech_flags[:speech_end_window]):
        return None
    # If already False at the end of speech, latency is 0 ms.
    if not speech_flags[speech_end_window - 1]:
        return 0.0
    for idx in range(speech_end_window, len(speech_flags)):
        if not speech_flags[idx]:
            return round((idx - speech_end_window + 1) * window_ms, 2)
    return None


def pause_was_segmented(
    speech_flags: Sequence[bool],
    pause_start_window: int,
    pause_end_window: int,
    lookahead_windows: int = 8,
) -> bool | None:
    """Return True if VAD was active before the pause, dropped during/shortly after it, and resumed.

    Returns ``None`` if speech was not detected in both halves (so un-detected clips do not
    masquerade as successful pause segmentation).
    """
    if pause_start_window <= 0 or pause_end_window >= len(speech_flags):
        return None
    before = any(speech_flags[:pause_start_window])
    after = any(speech_flags[pause_end_window:])
    if not (before and after):
        return None
    # Check whether speech_detected went False during the pause (or within lookahead windows
    # after pause_start_window, up to pause_end_window + lookahead_windows).
    search_end = min(len(speech_flags), pause_end_window + lookahead_windows)
    return any(not flag for flag in speech_flags[pause_start_window:search_end])


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float | int | None]:
    """Compute count, mean, median (p50), and p90 of end-of-speech latencies."""
    if not latencies_ms:
        return {"count": 0, "mean_ms": None, "median_ms": None, "p90_ms": None}
    vals = sorted(float(v) for v in latencies_ms)
    pos = 0.9 * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    p90 = vals[lo] * (1.0 - frac) + vals[hi] * frac
    return {
        "count": len(vals),
        "mean_ms": round(mean(vals), 1),
        "median_ms": round(median(vals), 1),
        "p90_ms": round(p90, 1),
    }


def vad_gate_audio(
    audio: np.ndarray,
    speech_flags: Sequence[bool],
    pre_roll_windows: int = 10,
    window_samples: int = WINDOW_SAMPLES,
) -> np.ndarray:
    """Extract VAD-gated speech audio approximating VadGate pre-roll + speech windows.

    In ScribeKey's VadGate (PRE_ROLL_MS = 250 + 64 = 314 ms ~= 10 windows), audio is
    buffered for pre-roll and forwarded to ASR while VAD reports speech.
    """
    import numpy as np

    n_win = min(len(speech_flags), len(audio) // window_samples)
    if n_win == 0:
        return np.zeros(0, dtype=np.float32)
    keep = np.zeros(n_win, dtype=bool)
    for idx in range(n_win):
        if speech_flags[idx]:
            start = max(0, idx - pre_roll_windows)
            keep[start : idx + 1] = True
    if not np.any(keep):
        return np.zeros(0, dtype=np.float32)
    chunks = [
        audio[i * window_samples : (i + 1) * window_samples]
        for i in range(n_win)
        if keep[i]
    ]
    return np.concatenate(chunks).astype(np.float32)
