from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MEASURE_PATH = REPO_ROOT / "bench/ast/fleurs/measure.py"


def _load_measure():
    spec = importlib.util.spec_from_file_location("ast_fleurs_measure", MEASURE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


measure = _load_measure()


def test_parse_pair_accepts_distinct_codes_and_rejects_invalid() -> None:
    assert measure.parse_pair("en->de") == ("en", "de")
    assert measure.parse_pair(" ES -> EN ") == ("es", "en")

    for bad in ("en-de", "en->en", "->en", "en->", ""):
        with pytest.raises(ValueError):
            measure.parse_pair(bad)


def test_select_evenly_spaced_is_deterministic_and_preserves_endpoints() -> None:
    items = list(range(100))
    selected = measure.select_evenly_spaced(items, 5)
    assert selected == [0, 25, 50, 74, 99]
    assert measure.select_evenly_spaced(items, None) == items
    assert measure.select_evenly_spaced(items, 200) == items
    assert measure.select_evenly_spaced(items, 1) == [0]
    assert measure.select_evenly_spaced(items, 0) == []


def test_build_multi_segment_groups_crosses_30s_canary_boundary() -> None:
    clips = [{"id": i, "durationSeconds": 12.0} for i in range(10)]
    groups = measure.build_multi_segment_groups(
        clips, min_duration_seconds=35.0, gap_seconds=0.5, max_groups=2
    )
    assert len(groups) == 2
    for group in groups:
        total = sum(c["durationSeconds"] for c in group) + 0.5 * (len(group) - 1)
        assert total >= 35.0
        assert len(group) == 3


def test_evaluate_thresholds_enforces_quality_latency_and_chunked_floors() -> None:
    passing = {
        "bleu": 24.5,
        "chrfPp": 53.2,
        "comet": 78.4,
        "realTimeFactor": 0.22,
        "chunked30s": {"bleu": 21.0, "chrfPp": 52.0, "comet": 64.1},
    }
    assert measure.evaluate_thresholds(passing) is True

    for key, bad_val in (
        ("bleu", 17.9),
        ("chrfPp", 44.9),
        ("comet", 69.9),
        ("realTimeFactor", 0.51),
    ):
        broken = {**passing, key: bad_val}
        assert measure.evaluate_thresholds(broken) is False

    assert (
        measure.evaluate_thresholds(
            {**passing, "chunked30s": {"bleu": 14.9, "chrfPp": 52.0, "comet": 64.1}}
        )
        is False
    )
    assert (
        measure.evaluate_thresholds(
            {**passing, "chunked30s": {"bleu": 21.0, "chrfPp": 44.9, "comet": 64.1}}
        )
        is False
    )
    assert (
        measure.evaluate_thresholds(
            {**passing, "chunked30s": {"bleu": 21.0, "chrfPp": 52.0, "comet": 59.9}}
        )
        is False
    )
