from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from scribekey_models.guardrails import PERMISSIVE_LICENSES

ROOT = Path(__file__).resolve().parents[1]
VAD_DIR = ROOT / "bench/vad"


def _load_metrics():
    spec = importlib.util.spec_from_file_location("vad_metrics", VAD_DIR / "metrics.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


metrics = _load_metrics()


def test_permissive_licenses_match_guardrails() -> None:
    assert metrics.PERMISSIVE_LICENSES == PERMISSIVE_LICENSES


def test_production_vad_constants_match_scribekey() -> None:
    assert metrics.SAMPLE_RATE_HZ == 16_000
    assert metrics.WINDOW_SAMPLES == 512
    assert metrics.WINDOW_MS == pytest.approx(32.0)
    assert metrics.NUM_THREADS == 1
    assert metrics.PROVIDER == "cpu"
    assert metrics.DEFAULT_THRESHOLD == pytest.approx(0.50)
    assert metrics.MIN_SILENCE_SECONDS == pytest.approx(0.1)
    assert metrics.MIN_SPEECH_SECONDS == pytest.approx(0.25)
    assert metrics.BRIEF_VOICE_SECONDS == pytest.approx(2 * 512 / 16_000)


def test_sweep_thresholds_cover_0_30_to_0_70_step_0_05() -> None:
    assert metrics.SWEEP_THRESHOLDS == (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def test_candidates_manifest_enforces_permissive_licenses_and_excludes_ten_vad() -> None:
    manifest = yaml.safe_load((VAD_DIR / "candidates.yaml").read_text(encoding="utf-8"))
    assert metrics.validate_manifest_licenses(manifest) == []

    candidate_ids = {c["id"] for c in manifest["candidates"]}
    assert {"silero-v4.0", "silero-v6.3-16k-op15", "silero-v6.3-full"} <= candidate_ids
    assert "ten-vad" not in candidate_ids

    excluded = {e["id"]: e for e in manifest["excluded"]}
    assert "ten-vad" in excluded
    ten_check = metrics.check_candidate_license(excluded["ten-vad"])
    assert not ten_check.allowed

    watch = {w["id"]: w for w in manifest["watch_items"]}
    assert "firered-vad" in watch
    assert watch["firered-vad"]["license"] == "Apache-2.0"
    assert metrics.check_candidate_license(watch["firered-vad"]).allowed


def test_validate_manifest_licenses_rejects_non_permissive_candidate() -> None:
    bad_manifest = {
        "candidates": [
            {"id": "ten-vad", "license": "Apache-2.0-with-Agora-non-compete"},
        ],
        "watch_items": [],
    }
    errors = metrics.validate_manifest_licenses(bad_manifest)
    assert len(errors) == 1
    assert "ten-vad" in errors[0]


def test_apk_size_delta_for_v6_3_16k_op15() -> None:
    delta = metrics.apk_size_delta(1_250_932, 1_807_522)
    assert delta["delta_bytes"] == -556_590
    assert delta["delta_percent"] == pytest.approx(-30.79, abs=0.02)


def test_eos_latency_computation() -> None:
    # Speech active through window 9 (end_win=10), drops at window 13 -> 4 windows = 128 ms.
    flags = [True] * 13 + [False] * 10
    assert metrics.compute_eos_latency_ms(flags, speech_end_window=10) == pytest.approx(128.0)

    # Already False at end of speech -> 0.0 ms.
    flags_early = [True] * 8 + [False] * 10
    assert metrics.compute_eos_latency_ms(flags_early, speech_end_window=10) == pytest.approx(0.0)

    # Never detected speech -> None.
    assert metrics.compute_eos_latency_ms([False] * 20, speech_end_window=10) is None


def test_pause_segmentation_logic() -> None:
    # Active before [0..10), drops during pause [10..16), active after [16..26).
    flags = [True] * 10 + [True, False, False, False, False, False] + [True] * 10
    assert metrics.pause_was_segmented(flags, 10, 16) is True

    # Never drops during pause or lookahead.
    flags_missed = [True] * 30
    assert metrics.pause_was_segmented(flags_missed, 10, 16) is False

    # No speech detected in second half -> None (excluded from denominator).
    flags_no_after = [True] * 10 + [False] * 20
    assert metrics.pause_was_segmented(flags_no_after, 10, 16) is None


def test_babble_mixing_achieves_target_snr() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    target = rng.standard_normal(16_000).astype(np.float32) * 0.2
    interferers = [rng.standard_normal(16_000).astype(np.float32) * 0.5 for _ in range(3)]
    mixed = metrics.mix_babble(target, interferers, snr_db=5.0)
    noise_added = mixed - target
    measured_snr = 10.0 * np.log10(np.mean(target**2) / np.mean(noise_added**2))
    assert measured_snr == pytest.approx(5.0, abs=0.05)


def test_vad_gate_audio_applies_pre_roll() -> None:
    np = pytest.importorskip("numpy")
    audio = np.arange(10 * metrics.WINDOW_SAMPLES, dtype=np.float32)
    flags = [False, False, False, False, True, True, False, False, False, False]
    gated = metrics.vad_gate_audio(audio, flags, pre_roll_windows=2)
    # Windows 2, 3 (pre-roll) + 4, 5 (speech) = 4 windows.
    assert len(gated) == 4 * metrics.WINDOW_SAMPLES
    assert gated[0] == float(2 * metrics.WINDOW_SAMPLES)
