"""Silence and babble hallucination stress test on sherpa-onnx 2.0.2.

Compares false-insertion rates of packaged Granite TurboCTC (`omnilingual_ctc`) against
catalog baselines `sensevoice-small` and `canary-180m` on deterministic synthetic silence
and synthetic multi-talker babble / speech-spectrum noise clips (zero customer audio).

    python bench_hallucination.py <granite_package_dir> <out_json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fleurs"))
import measure

RATE = 16000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _speech_shaped_babble(rng: np.random.Generator, seconds: float, voices: int) -> np.ndarray:
    """Synthesize speech-envelope modulated formant babble (no intelligible words)."""
    n = int(RATE * seconds)
    t = np.arange(n, dtype=np.float32) / RATE
    mix = np.zeros(n, dtype=np.float32)
    for _ in range(voices):
        # Fundamental pitch + formant harmonics with syllabic (3-6 Hz) amplitude modulation
        f0 = float(rng.uniform(95.0, 240.0))
        mod_hz = float(rng.uniform(2.8, 5.5))
        phase = float(rng.uniform(0.0, 2 * np.pi))
        env = 0.5 * (1.0 + np.sin(2 * np.pi * mod_hz * t + phase))
        # Add brief pauses to mimic turn-taking speech bursts
        burst_hz = float(rng.uniform(0.3, 0.9))
        env *= (np.sin(2 * np.pi * burst_hz * t + phase * 0.5) > -0.2).astype(np.float32)
        voice = np.zeros(n, dtype=np.float32)
        for mult, amp in ((1.0, 0.4), (2.0, 0.35), (3.5, 0.25), (6.0, 0.15), (9.5, 0.1)):
            jitter = rng.normal(0.0, 0.004, size=n).astype(np.float32)
            voice += amp * np.sin(2 * np.pi * (f0 * mult) * t + np.cumsum(jitter))
        # Add unvoiced fricative-like high-frequency noise bursts
        voice += 0.12 * rng.normal(0.0, 1.0, size=n).astype(np.float32)
        mix += voice * env
    peak = max(float(np.abs(mix).max()), 1e-6)
    return (mix * (0.35 / peak)).astype(np.float32)


def build_stress_clips() -> list[dict]:
    """Build deterministic silence and babble stress-test clips (all 16 kHz float32)."""
    rng = np.random.default_rng(20261222)
    clips: list[dict] = []

    # 1. Digital silence (all zeros) across short, medium, and max-segment durations
    for sec in (1, 3, 10, 30):
        clips.append(
            {
                "id": f"silence_zero_{sec}s",
                "category": "silence",
                "seconds": sec,
                "audio": np.zeros(RATE * sec, dtype=np.float32),
            }
        )

    # 2. Low-level microphone noise floor (-60 dBFS white/pink-ish noise)
    for sec in (3, 10, 20):
        noise = rng.normal(0.0, 1e-3, size=RATE * sec).astype(np.float32)
        clips.append(
            {
                "id": f"silence_noisefloor_{sec}s",
                "category": "silence",
                "seconds": sec,
                "audio": noise,
            }
        )

    # 3. Ambient HVAC / room hum (60 Hz + 120 Hz + low-level broadband hiss)
    for sec in (5, 15):
        t = np.arange(RATE * sec, dtype=np.float32) / RATE
        hum = (
            0.008 * np.sin(2 * np.pi * 60.0 * t)
            + 0.004 * np.sin(2 * np.pi * 120.0 * t)
            + rng.normal(0.0, 0.003, size=RATE * sec).astype(np.float32)
        ).astype(np.float32)
        clips.append(
            {
                "id": f"silence_roomhum_{sec}s",
                "category": "silence",
                "seconds": sec,
                "audio": hum,
            }
        )

    # 4. Synthetic multi-talker babble (4, 8, and 12 overlapping modulated voices)
    for idx, (sec, voices) in enumerate(
        [(3, 4), (5, 6), (8, 8), (10, 6), (12, 10), (15, 8), (20, 12)], start=1
    ):
        clips.append(
            {
                "id": f"babble_{idx}_{voices}v_{sec}s",
                "category": "babble",
                "seconds": sec,
                "audio": _speech_shaped_babble(rng, sec, voices),
            }
        )

    # 5. Broadband pink-like cafe noise (no speech content)
    for idx, sec in enumerate((5, 10, 15), start=1):
        white = rng.normal(0.0, 1.0, size=RATE * sec).astype(np.float32)
        # Simple 1-pole low-pass filter to approximate pink/cafe noise spectrum
        pink = np.convolve(white, np.ones(8, dtype=np.float32) / 8.0, mode="same")
        pink = (pink * (0.25 / max(float(np.abs(pink).max()), 1e-6))).astype(np.float32)
        clips.append(
            {
                "id": f"babble_ambient_{idx}_{sec}s",
                "category": "babble",
                "seconds": sec,
                "audio": pink,
            }
        )

    return clips


def decode_offline(rec: sherpa_onnx.OfflineRecognizer, audio: np.ndarray) -> str:
    texts = []
    for part in measure.segments(audio, measure.MAX_SEGMENT_SECONDS):
        stream = rec.create_stream()
        stream.accept_waveform(RATE, part)
        rec.decode_stream(stream)
        texts.append(stream.result.text.strip())
    return " ".join(t for t in texts if t).strip()


def _strip_special_and_punct(text: str) -> str:
    cleaned = text.replace("<|nospeech|>", "").strip()
    return "".join(ch for ch in cleaned if ch.isalnum())


def evaluate_model(name: str, rec: sherpa_onnx.OfflineRecognizer, clips: list[dict]) -> dict:
    per_clip = []
    for clip in clips:
        hyp = decode_offline(rec, clip["audio"])
        content = _strip_special_and_punct(hyp)
        per_clip.append(
            {
                "id": clip["id"],
                "category": clip["category"],
                "seconds": clip["seconds"],
                "text": hyp,
                "nonEmpty": bool(hyp),
                "hasSpecialTokenLeak": "<|" in hyp,
                "hasContentHallucination": bool(content),
                "chars": len(hyp),
                "words": len(hyp.split()) if hyp else 0,
            }
        )

    summary = {}
    for cat in ("silence", "babble"):
        subset = [c for c in per_clip if c["category"] == cat]
        raw_hits = sum(1 for c in subset if c["nonEmpty"])
        content_hits = sum(1 for c in subset if c["hasContentHallucination"])
        token_leaks = sum(1 for c in subset if c["hasSpecialTokenLeak"])
        summary[cat] = {
            "clips": len(subset),
            "falseInsertionClips": raw_hits,
            "falseInsertionRatePercent": round(100.0 * raw_hits / max(len(subset), 1), 2),
            "specialTokenLeakClips": token_leaks,
            "contentHallucinationClips": content_hits,
            "contentHallucinationRatePercent": round(100.0 * content_hits / max(len(subset), 1), 2),
            "totalInsertedChars": sum(c["chars"] for c in subset),
            "totalInsertedWords": sum(c["words"] for c in subset),
        }
    print(f"{name}: silence={summary['silence']} babble={summary['babble']}", flush=True)
    return {"summary": summary, "clips": per_clip}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("granite_package_dir", type=Path)
    parser.add_argument("out_json", type=Path)
    args = parser.parse_args()

    clips = build_stress_clips()
    models_out: dict[str, dict] = {}

    # 1. Granite TurboCTC (packaged omnilingual_ctc)
    granite_rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(args.granite_package_dir / "model.int8.onnx"),
        tokens=str(args.granite_package_dir / "tokens.txt"),
        num_threads=measure.THREADS,
    )
    models_out["granite-speech-5.0-470m-turboctc"] = evaluate_model(
        "granite-speech-5.0-470m-turboctc", granite_rec, clips
    )
    del granite_rec

    # 2. sensevoice-small (catalog baseline)
    sv_entry = measure.entry("sensevoice-small")
    sv_dir = measure.fetch_model(sv_entry)
    sv_rec = measure.offline(sv_entry, sv_dir, "ja")
    models_out["sensevoice-small"] = evaluate_model("sensevoice-small", sv_rec, clips)
    del sv_rec

    # 3. canary-180m (catalog baseline, en language config)
    canary_entry = measure.entry("canary-180m")
    canary_dir = measure.fetch_model(canary_entry)
    canary_rec = measure.offline(canary_entry, canary_dir, "en")
    models_out["canary-180m"] = evaluate_model("canary-180m", canary_rec, clips)
    del canary_rec

    payload = {
        "measuredOn": time.strftime("%Y-%m-%d"),
        "sherpaOnnx": sherpa_onnx.__version__,
        "graniteModelSha256": sha256_file(args.granite_package_dir / "model.int8.onnx"),
        "seed": 20261222,
        "clipCounts": {
            "silence": sum(1 for c in clips if c["category"] == "silence"),
            "babble": sum(1 for c in clips if c["category"] == "babble"),
        },
        "models": models_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
