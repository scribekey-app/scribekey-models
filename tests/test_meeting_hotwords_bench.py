"""Tests for the 50-clip synthetic meeting hotwords benchmark harness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent.parent / "bench" / "asr" / "meeting_hotwords"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dataset_has_50_clips_and_bounded_meeting_terms() -> None:
    cases = _load_module("meeting_hotwords_cases", BENCH_DIR / "cases.py")
    clips = cases.all_clips()
    assert len(clips) == 50
    assert cases.HOTWORDS_SCORE == 1.5
    assert cases.MAX_SPEECH_HOTWORDS == 100

    for meeting in cases.MEETINGS:
        ephemeral = meeting.ephemeral_terms
        assert 5 <= len(ephemeral) <= 15, f"{meeting.meeting_id} has {len(ephemeral)} terms"
        merged = cases.merge_hotwords(ephemeral, cases.STATIC_DICTIONARY)
        assert len(merged) <= cases.MAX_SPEECH_HOTWORDS
        # Ephemeral terms lead the static dictionary
        assert merged[: len(ephemeral)] == ephemeral

    # Ensure mix of clips with spoken terms and negative-control clips with zero spoken terms
    spoken_clips = [c for c in clips if c["spokenTerms"]]
    negative_clips = [c for c in clips if not c["spokenTerms"]]
    assert len(spoken_clips) == 40
    assert len(negative_clips) == 10
    assert all(len(c["unspokenTerms"]) > 0 for c in clips)


def test_scorer_reports_recall_delta_unsaid_gate_and_rtf() -> None:
    score = _load_module("meeting_hotwords_score", BENCH_DIR / "score.py")
    baseline = [
        {
            "id": "c1",
            "ref": "Saoirse reviewed LidarMesh.",
            "hyp": "Sears reviewed lidar mesh.",
            "spokenTerms": ["Saoirse", "LidarMesh"],
            "unspokenTerms": ["Niamh", "Tadhg"],
            "seconds": 4.0,
            "decodeSeconds": 0.4,
        },
        {
            "id": "c2",
            "ref": "Wrap up early today.",
            "hyp": "Wrap up early today.",
            "spokenTerms": [],
            "unspokenTerms": ["Saoirse", "Niamh"],
            "seconds": 2.0,
            "decodeSeconds": 0.2,
        },
    ]
    ephemeral = [
        {
            **baseline[0],
            "hyp": "Saoirse reviewed LidarMesh.",
            "decodeSeconds": 0.5,
        },
        {
            **baseline[1],
            "hyp": "Wrap up early today.",
            "decodeSeconds": 0.25,
        },
    ]
    result = score.compare_model(baseline, ephemeral)
    assert result["baseline"]["entityRecallPercent"] == 50.0
    assert result["ephemeral"]["entityRecallPercent"] == 100.0
    assert result["entityRecallDeltaPercent"] == 50.0
    assert result["ephemeral"]["unspokenInsertions"] == 0
    assert result["ephemeral"]["unsaidGatePassed"] is True
    assert result["ephemeral"]["rtf"] == 0.125
    assert result["passed"] is True

    # Verify unsaid-attendee false insertion fails the <1% gate
    hallucinated = [
        ephemeral[0],
        {**ephemeral[1], "hyp": "Wrap up early today Niamh."},
    ]
    failed = score.compare_model(baseline, hallucinated)
    assert failed["ephemeral"]["unspokenInsertions"] == 1
    assert failed["ephemeral"]["unsaidGatePassed"] is False
    assert failed["passed"] is False

    slow = [{**row, "decodeSeconds": row["seconds"]} for row in ephemeral]
    slow_result = score.compare_model(baseline, slow, is_live=True)
    assert slow_result["realtimeGatePassed"] is False
    assert slow_result["passed"] is False
