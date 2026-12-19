"""Unit tests for the diarization benchmark harness and Requirement 8 schema check."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import jsonschema
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "bench" / "diarization"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from merge_policy import (
    WINDOW_SAMPLES,
    DetectedSpeakerSegment,
    SpeakerMergePolicy,
    cosine,
    joined_up_to,
    mean_of_unit_vectors,
    merge_speaker_clusters,
    speaker_windows,
    stitch_speaker_clusters,
)
from metrics import Segment, aggregate_scores, compute_der


def test_cosine_and_unit_mean() -> None:
    a = [3.0, 4.0]
    b = [6.0, 8.0]
    assert cosine(a, b) == pytest.approx(1.0, abs=1e-6)
    assert cosine(a, [-4.0, 3.0]) == pytest.approx(0.0, abs=1e-6)

    mean = mean_of_unit_vectors([a, b])
    assert cosine(mean, a) == pytest.approx(1.0, abs=1e-6)


def test_merge_speaker_clusters_folds_small_and_similar_clusters() -> None:
    segments = [
        DetectedSpeakerSegment(speaker_id=10, start_seconds=0.0, end_seconds=20.0),
        DetectedSpeakerSegment(speaker_id=11, start_seconds=20.0, end_seconds=35.0),
        DetectedSpeakerSegment(speaker_id=12, start_seconds=35.0, end_seconds=50.0),
        DetectedSpeakerSegment(speaker_id=13, start_seconds=50.0, end_seconds=51.0),  # < 5% share
    ]
    centroids = {
        10: [1.0, 0.0],
        11: [0.95, 0.31],  # cosine ~0.95 >= 0.6 -> joins 10
        12: [0.0, 1.0],
        13: [0.1, 0.99],  # small -> folds into 12
    }
    merged = merge_speaker_clusters(segments, centroids, SpeakerMergePolicy())
    assert [s.speaker_id for s in merged] == [0, 0, 1, 1]


def test_stitch_speaker_clusters_joins_across_windows() -> None:
    # Window 0: speaker 0 (long), Window 1: speaker 10000 (small in window 1, same voice as 0)
    segments = [
        DetectedSpeakerSegment(speaker_id=0, start_seconds=0.0, end_seconds=50.0),
        DetectedSpeakerSegment(speaker_id=1, start_seconds=50.0, end_seconds=100.0),
        DetectedSpeakerSegment(speaker_id=10000, start_seconds=600.0, end_seconds=602.0),
    ]
    centroids = {
        0: [1.0, 0.0],
        1: [0.0, 1.0],
        10000: [0.98, 0.19],
    }
    stitched = stitch_speaker_clusters(segments, centroids, SpeakerMergePolicy())
    assert [s.speaker_id for s in stitched] == [0, 1, 0]


def test_speaker_windows_matches_ten_minute_budget() -> None:
    assert WINDOW_SAMPLES == 10 * 60 * 16_000
    assert speaker_windows(0) == [(0, 0)]
    assert speaker_windows(WINDOW_SAMPLES) == [(0, WINDOW_SAMPLES)]
    assert speaker_windows(WINDOW_SAMPLES + 100) == [
        (0, WINDOW_SAMPLES),
        (WINDOW_SAMPLES, WINDOW_SAMPLES + 100),
    ]
    joined = joined_up_to(
        [
            DetectedSpeakerSegment(0, 0.0, 6.0),
            DetectedSpeakerSegment(0, 10.0, 15.0),
            DetectedSpeakerSegment(0, 20.0, 25.0),
        ],
        max_seconds=10.0,
    )
    assert len(joined) == 2


def test_der_exact_and_permuted_speakers() -> None:
    ref = [Segment(0.0, 5.0, "A"), Segment(5.0, 10.0, "B")]
    hyp = [Segment(0.0, 5.0, "spk1"), Segment(5.0, 10.0, "spk0")]
    strict = compute_der(ref, hyp, collar=0.0, skip_overlap=False)
    assert strict.der == pytest.approx(0.0)
    assert strict.speaker_count_error == 0
    assert strict.exact_speaker_count is True


def test_der_collar_and_overlap_exclusion() -> None:
    # 2 seconds of overlap from t=4..6, plus 0.2s boundary jitter at t=10.2
    ref = [Segment(0.0, 6.0, "A"), Segment(4.0, 10.0, "B")]
    hyp = [Segment(0.0, 5.0, "0"), Segment(5.0, 10.2, "1")]

    strict = compute_der(ref, hyp, collar=0.0, skip_overlap=False)
    # Scored ref duration = 6 + 6 = 12s; missed = 2s (overlap), fa = 0.2s -> DER = 2.2/12
    assert strict.scored_reference_duration == pytest.approx(12.0)
    assert strict.missed_speech == pytest.approx(2.0)
    assert strict.false_alarm == pytest.approx(0.2)
    assert strict.der == pytest.approx(2.2 / 12.0)

    forgiving = compute_der(ref, hyp, collar=0.25, skip_overlap=True)
    # Overlap [4, 6] excluded and boundary collars [9.75, 10.25] absorb the 0.2s FA
    assert forgiving.der == pytest.approx(0.0)
    assert forgiving.false_alarm == pytest.approx(0.0)

    agg = aggregate_scores([strict, forgiving])
    assert agg["n_recordings"] == 2
    assert agg["speaker_count_mae"] == pytest.approx(0.0)
    assert agg["exact_speaker_count_rate"] == pytest.approx(1.0)


def test_diarization_catalog_runtime_version_bump_schema_compatibility() -> None:
    """Requirement 8: verify updating runtime.version to 2.0.2 or 2.0.4 preserves schema."""
    catalog_path = REPO_ROOT / "catalog" / "diarization.yaml"
    schema_path = REPO_ROOT / "schemas" / "diarization.schema.json"
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert catalog["runtime"]["name"] == "sherpa-onnx"
    assert catalog["runtime"]["version"] == "1.13.8"

    roles = [m["role"] for m in catalog["models"]]
    assert roles == ["SEGMENTATION", "EMBEDDING"]

    for target_version in ("2.0.2", "2.0.4"):
        mutated = copy.deepcopy(catalog)
        mutated["runtime"]["version"] = target_version
        jsonschema.validate(instance=mutated, schema=schema)
        assert [m["role"] for m in mutated["models"]] == ["SEGMENTATION", "EMBEDDING"]
