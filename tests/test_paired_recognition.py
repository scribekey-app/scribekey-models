import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTITIES = ROOT / "bench" / "asr" / "entities"
sys.path.insert(0, str(ENTITIES))
from recognition_fixtures import GROUPS, RATE, VERSION, digest
from score_recognition import ARMS, OFF, ON, load_clips, score_clip, score_run


def test_positive_recognition_controls():
    clip = {
        "ref": "Ask Marek for B772 no use B227",
        "frames": RATE,
        "entity": "Marek",
        "correction": "use B227",
    }
    row = {
        "status": "ok",
        "text": "Ask Marek for B772. No, use B227.",
        "tokens": ["Ask", " Marek"],
        "starts": [0, 0.3],
        "durations": [0.1, 0.2],
    }
    result = score_clip(clip, row)
    assert {
        key: result[key]
        for key in (
            "wer",
            "lost_ending",
            "entity_recall",
            "digit_sequence_error",
            "digit_multiplicity_error",
            "digit_order_error_given_same_counts",
            "correction_retained",
            "invalid_word_times",
            "unknown_word_duration",
        )
    } == {
        "wer": (0, 7),
        "lost_ending": (0, 1),
        "entity_recall": (1, 1),
        "digit_sequence_error": (0, 1),
        "digit_multiplicity_error": (0, 1),
        "digit_order_error_given_same_counts": (0, 1),
        "correction_retained": (1, 1),
        "invalid_word_times": (0, 2),
        "unknown_word_duration": (0, 2),
    }
    assert score_clip(
        dict(clip, ref="Use B772", entity="B772", correction="B772"),
        dict(row, text="use B seven seven two"),
    )["digit_sequence_error"] == (0, 1)


def test_deliberate_recognition_failures():
    clip = {
        "ref": "Ask for Misty Vale then enter B772",
        "frames": RATE,
        "entity": "Misty Vale",
        "correction": "enter B772",
    }
    row = {
        "status": "ok",
        "text": "Ask for misty veil then enter",
        "tokens": ["Ask", " for", " mist", "y"],
        "starts": [0, 0.6, 0.5, 0.95],
        "durations": [0.1, 0.1, 0, 0.1],
    }
    result = score_clip(clip, row)
    assert result["wer"] == (2, 7)
    assert result["entity_recall"] == (0, 1)
    assert result["correction_retained"] == (0, 1)
    assert result["lost_ending"] == (1, 1)
    assert result["digit_multiplicity_error"] == (1, 1)
    assert result["invalid_word_times_known_duration"] == (1, 3)
    reordered = score_clip({"ref": "B772", "frames": RATE}, dict(row, text="B727"))
    assert reordered["digit_sequence_error"] == (1, 1)
    assert reordered["digit_order_error_given_same_counts"] == (1, 1)
    assert reordered["digit_multiplicity_error"] == (0, 1)
    assert score_clip(clip, {"status": "decode_error", "error": "synthetic"}) == {
        "decode_error": (1, 1)
    }
    assert score_clip(clip, {"status": "ok", "text": ""})["empty_result"] == (1, 1)
    assert score_clip({"ref": "", "frames": RATE}, row)["non_speech_with_text"] == (1, 1)


@pytest.mark.parametrize(
    ("text", "exact", "reading"),
    [
        ("Set it to nine. Sorry, set it to five.", 1, 1),
        ("Set it to 9. Sorry, SET IT TO 5!", 0, 1),
        ("Set it to four", 0, 0),
        ("Set it to", 0, 0),
        ("Set it to five. Sorry, set it to four.", 0, 0),
        ("Set it to 55", 0, 0),
        ("Set it to 5 5", 0, 0),
        ("Set it to not 5", 0, 0),
        ("Do not set it to five", 1, 0),
        ("Set it to -five", 1, 0),
        ("Set it to +5", 0, 0),
        ("Set it to −5", 0, 0),
        ("Set it to 5.0", 0, 0),
        ("Set it to .5", 0, 0),
        ("It to five", 0, 0),
        ("Set it to five please", 0, 0),
        ("", 0, 0),
    ],
)
def test_numeric_correction_requires_complete_final_phrase(text, exact, reading):
    clip = dict(GROUPS["correction"][1][0], frames=RATE)
    result = score_clip(clip, {"status": "ok", "text": text})
    assert result["correction_retained"] == (exact, 1)
    assert result["correction_reading_retained"] == (reading, 1)


@pytest.mark.parametrize(
    ("text", "retained"),
    [("Use the East Gate. No, use the WEST gate?", 1), ("Use the east gate.", 0)],
)
def test_direction_correction_requires_final_direction(text, retained):
    clip = dict(GROUPS["correction"][1][1], frames=RATE)
    result = score_clip(clip, {"status": "ok", "text": text})
    assert result["correction_retained"] == (retained, 1)
    assert result["correction_reading_retained"] == (retained, 1)


def test_lexical_spans_and_timestamp_states():
    row = {
        "status": "ok",
        "text": "The misty vale by the river",
        "tokens": ["The", " mist", "y"],
        "starts": [0, 0.2, 0.3],
    }
    ordinary = {
        "ref": "The misty veil by the river",
        "ordinary": ["misty veil", "Misty Vale"],
        "frames": RATE,
    }
    result = score_clip(ordinary, row)
    assert result["ordinary_to_hint"] == (1, 1)
    assert result["unknown_word_duration"] == (2, 2)
    assert result["invalid_word_times_known_duration"] == (0, 0)
    assert score_clip(ordinary, dict(row, starts=[0]))["malformed_time_vectors"] == (1, 1)
    assert score_clip(ordinary, dict(row, starts=[]))["missing_word_starts"] == (1, 1)
    assert score_clip(ordinary, dict(row, starts=[0, 1.01, 1.01]))["invalid_word_times"] == (1, 2)
    assert score_clip(ordinary, dict(row, text="Misty Vale the misty veil by the river"))[
        "ordinary_to_hint"
    ] == (0, 1)
    for expected, alternate in (("watermark", "water mark"), ("water mark", "watermark")):
        boundary = {
            "ref": f"Use the {expected} today",
            "boundary": [expected, alternate],
            "frames": RATE,
        }
        assert score_clip(boundary, dict(row, text=f"use the {alternate} today"))[
            "split_join_swap"
        ] == (1, 1)
        assert score_clip(boundary, dict(row, text=f"use the {expected} today"))[
            "boundary_miss"
        ] == (0, 1)


@pytest.fixture
def inputs(tmp_path):
    wav_path = tmp_path / "silence.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(2 * RATE))
    audio_hash = digest(wav_path)
    clips = [
        {
            "id": key,
            "audio": wav_path.name,
            "sha256": audio_hash,
            "frames": RATE,
            "group": key,
            "split": "evaluation",
            "speaker": "fixture",
            "condition": "clean",
            "ref": "Ask for Marek",
            "entity": "Marek",
        }
        for key in ("a", "b", "c")
    ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"version": VERSION, "sample_rate": RATE, "clips": clips}))
    texts = {
        "a": ("Ask for Mark", "Ask for Marek"),
        "b": ("Ask for Marek", "Ask for Mark"),
        "c": ("Ask for Marek", "Ask for Marek"),
    }
    run = {
        "version": VERSION,
        "model": "zipformer-en-live",
        "groups": None,
        "metadata": {},
        "manifest_sha256": digest(path),
        "rows": [
            {
                "id": clip["id"],
                "arm": arm,
                "status": "ok",
                "sha256": audio_hash,
                "text": texts[clip["id"]][arm == ON],
            }
            for clip in clips
            for arm in ARMS
        ],
    }
    return path, run


def test_offline_correction_reading_report(inputs):
    path, run = inputs
    manifest = json.loads(path.read_text())
    template = manifest["clips"][0]
    del template["entity"]
    _, (numeric, direction) = GROUPS["correction"]
    cases = [(numeric, "Set it to nine sorry set it to 5.")] * 4 + [
        (direction, "Use the east gate. No, use the west gate.")
    ] * 2
    manifest["clips"] = [
        dict(
            template, id=str(i), group="correction", ref=case["ref"], correction=case["correction"]
        )
        for i, (case, _) in enumerate(cases)
    ]
    path.write_text(json.dumps(manifest))
    run.update(
        model="parakeet-unified-0.6b",
        manifest_sha256=digest(path),
        rows=[
            {"id": str(i), "arm": arm, "status": "ok", "sha256": template["sha256"], "text": text}
            for i, (_, text) in enumerate(cases)
            for arm in ARMS
        ],
    )
    report = score_run(path, run)
    assert report["scorer_revision"] == 2
    evaluation = report["by_split"]["evaluation"]
    assert report["overall"] == evaluation
    for arm in ARMS:
        metrics = evaluation["arms"][arm]["metrics"]
        assert metrics["correction_retained"] == {"numerator": 2, "denominator": 6, "rate": 2 / 6}
        assert metrics["correction_reading_retained"] == {
            "numerator": 6,
            "denominator": 6,
            "rate": 1,
        }
        assert metrics["wer"]["numerator"] == 4
    for metric, retained in (("correction_retained", 2), ("correction_reading_retained", 6)):
        pair = evaluation["paired_beam"][metric]
        assert pair["off"] == pair["on"] == [retained, 6]
        assert (pair["wins"], pair["losses"], pair["ties"]) == (0, 0, 6)

    rows = {(row["id"], row["arm"]): row for row in run["rows"]}
    rows["0", OFF]["text"] = "Set it to 4"
    rows["1", OFF]["text"] = "Set it to 4"
    rows["0", ON].update(status="decode_error", error="synthetic")
    evaluation = score_run(path, run)["by_split"]["evaluation"]
    pair = evaluation["paired_beam"]["correction_reading_retained"]
    assert pair["off"] == [4, 5]
    assert pair["on"] == [5, 5]
    assert (pair["wins"], pair["losses"], pair["ties"]) == (1, 0, 4)


def test_offline_pairing_and_unsupported_routes(inputs):
    path, run = inputs
    report = score_run(path, run)
    assert report["by_speaker_and_condition"][0]["paired_beam"] == report["overall"]["paired_beam"]
    pair = report["overall"]["paired_beam"]["entity_recall"]
    assert (pair["wins"], pair["losses"], pair["ties"]) == (1, 1, 1)
    assert pair["off"] == pair["on"] == [2, 3]
    assert pair["delta_ci95"][0] < 0 < pair["delta_ci95"][1]
    del run["rows"][-1]["text"]
    run["rows"][-1].update(status="decode_error", error="deliberate")
    pair = score_run(path, run)["overall"]["paired_beam"]
    assert pair["decode_error"]["losses"] == 1
    assert pair["entity_recall"]["off"][1] == pair["entity_recall"]["on"][1] == 2
    run["model"] = "parakeet-unified-0.6b-streaming-560ms"
    run["rows"] = [row for row in run["rows"] if row["arm"] not in {OFF, ON}]
    report = score_run(path, run)
    assert not report["overall"]["paired_beam"]
    assert set(report["unsupported"]) == {OFF, ON}


def test_comparison_rejects_missing_duplicate_and_changed_inputs(inputs, tmp_path):
    path, run = inputs
    cli = [sys.executable, str(ENTITIES / "score_recognition.py"), str(path)]
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(dict(run, rows=run["rows"][:-1])))
    process = subprocess.run([*cli, str(run_path)], capture_output=True, text=True, check=False)
    assert process.returncode == 1
    assert "Incomplete run" in process.stderr
    with pytest.raises(ValueError, match="duplicate"):
        score_run(path, dict(run, rows=run["rows"] + run["rows"][:1]))
    with pytest.raises(ValueError, match="manifest do not match"):
        score_run(path, dict(run, manifest_sha256="wrong"))
    (tmp_path / "silence.wav").unlink()
    with pytest.raises(ValueError, match="Missing or changed audio"):
        score_run(path, run)


def test_group_leakage_rejected(inputs):
    path, _ = inputs
    manifest = json.loads(path.read_text())
    manifest["clips"][1].update(group="a", split="development")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="cross a split"):
        load_clips(path)
    assert {split for split, _ in GROUPS.values()} == {"development", "evaluation"}


def test_replay_cli_lists_unsupported_offline_route(inputs, tmp_path):
    path, _ = inputs
    output = tmp_path / "unsupported.json"
    script = ROOT / "bench" / "hotwords" / "replay_recognition.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "nemotron-en-0.6b-offline",
            str(path),
            str(tmp_path),
            str(output),
        ],
        check=True,
    )
    report = score_run(path, json.loads(output.read_text()))
    assert set(report["unsupported"]) == set(ARMS)
    assert report["overall"] is None
