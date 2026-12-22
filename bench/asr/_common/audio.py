"""Shared audio constants, segmentation, scaling, WAV loading, and decoding helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# App constants matching SherpaOnnxTranscriptionProvider.kt and
# SherpaOnnxOnlineTranscriptionProvider.kt.
RATE = 16000
PEAK_LEVEL = 0.5
MAX_SEGMENT_SECONDS = 30
QUIET_SEARCH_SECONDS = 3
QUIET_FRAMES_PER_SECOND = 20
ONLINE_FEED_MS = 100
ONLINE_TAIL_PADDING_MS = 800


def quietest_cut(audio: Any) -> int:
    """Return the sample index of the quietest 50 ms frame in the final search window."""
    frame = RATE // QUIET_FRAMES_PER_SECOND
    frames = min(RATE * QUIET_SEARCH_SECONDS, len(audio) // 2) // frame
    if frames == 0:
        return len(audio)
    start = len(audio) - frames * frame
    try:
        import numpy as np

        energy = [
            float(np.sum(audio[start + i * frame : start + (i + 1) * frame] ** 2))
            for i in range(frames)
        ]
        min_idx = int(np.argmin(energy))
    except ImportError:
        energy = [
            float(sum(x * x for x in audio[start + i * frame : start + (i + 1) * frame]))
            for i in range(frames)
        ]
        min_idx = min(range(frames), key=energy.__getitem__)
    return start + min_idx * frame + frame // 2


def segments(audio: Any, ceiling_seconds: int = MAX_SEGMENT_SECONDS) -> list[Any]:
    """Split audio at the quietest point before each segment ceiling."""
    ceiling, out = RATE * ceiling_seconds, []
    while len(audio) > ceiling:
        cut = quietest_cut(audio[:ceiling])
        out.append(audio[:cut])
        audio = audio[cut:]
    return out + [audio]


def scale_audio(audio: Any, peak: str | float) -> Any:
    """Scale float32 audio to a target peak level, or pass through unchanged for 'raw'."""
    if peak == "raw":
        return audio
    target = float(peak)
    try:
        import numpy as np

        mx = max(float(np.abs(audio).max()), 1e-6)
        return (audio * (target / mx)).astype(np.float32)
    except ImportError:
        mx = max(max((abs(float(x)) for x in audio), default=0.0), 1e-6)
        factor = target / mx
        return [float(x) * factor for x in audio]


def decode_offline(
    rec: Any,
    audio: Any,
    ceiling_seconds: int = MAX_SEGMENT_SECONDS,
    stream_hotwords: list[str] | None = None,
) -> str:
    """Decode audio with an offline sherpa-onnx recognizer using quietest-cut segmentation."""
    texts = []
    for part in segments(audio, ceiling_seconds):
        stream = rec.create_stream()
        if stream_hotwords:
            stream.set_option("hotwords", ",".join(t.replace(",", " ") for t in stream_hotwords))
        stream.accept_waveform(RATE, part)
        rec.decode_stream(stream)
        texts.append(stream.result.text.strip())
    return " ".join(t for t in texts if t)


def decode_streaming(rec: Any, audio: Any) -> str:
    """Decode audio with an online sherpa-onnx recognizer using 100 ms feeds and 800 ms tail."""
    stream = rec.create_stream()
    step = RATE * ONLINE_FEED_MS // 1000
    for i in range(0, len(audio), step):
        stream.accept_waveform(RATE, audio[i : i + step])
        while rec.is_ready(stream):
            rec.decode_stream(stream)
    tail_samples = RATE * ONLINE_TAIL_PADDING_MS // 1000
    try:
        import numpy as np

        tail: Any = np.zeros(tail_samples, dtype=np.float32)
    except ImportError:
        tail = [0.0] * tail_samples
    stream.accept_waveform(RATE, tail)
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    return rec.get_result(stream).strip()


def load_wav_16k(path: str | Path, *, mono: bool = False) -> Any:
    """Load a 16 kHz float32 WAV file, asserting 16 kHz sample rate."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == RATE, f"Expected {RATE} Hz, got {sr}"
    if mono and getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    return audio
