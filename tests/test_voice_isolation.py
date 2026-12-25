from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest

from scribekey_models import catalog
from scribekey_models.guardrails import validate_voice_isolation_catalog

DATA = catalog.load_voice_isolation_catalog_data()
COPY = "https://huggingface.co/scribekey/sherpa-onnx-voxlock-int8/resolve"


def _messages(data: dict[str, Any]) -> str:
    return "\n".join(issue.message for issue in validate_voice_isolation_catalog(data))


def _hosted(first: str = "a" * 40, second: str = "a" * 40) -> dict[str, Any]:
    data = deepcopy(DATA)
    for model, commit in zip(data["models"], (first, second), strict=True):
        model["downloadUrl"] = f"{COPY}/{commit}/{model['fileName']}"
    return data


def test_the_committed_catalogue_is_valid_and_generated() -> None:
    assert _messages(DATA) == ""
    path = catalog.GENERATED_DIR / "voice_isolation_manifest.json"
    generated = json.loads(path.read_text("utf-8"))
    assert generated == catalog.generate_voice_isolation_manifest()
    assert sum(model["sizeBytes"] for model in generated["models"]) == 79_084_924


def test_the_manifest_credits_the_author_and_says_what_the_model_is() -> None:
    manifest = catalog.generate_voice_isolation_manifest()
    for credited in ("Arbaz Siddiqui", "Ke Zhang", "WeSpeaker"):
        assert credited in manifest["attribution"]
    assert manifest["info"]["languages"] == "English"


def test_both_files_may_come_from_one_commit_of_the_scribekey_copy() -> None:
    assert _messages(_hosted()) == ""


def test_the_files_may_not_come_from_different_commits() -> None:
    assert "one commit" in _messages(_hosted(second="b" * 40))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"downloadUrl": None}, "one commit"),
        ({"downloadUrl": f"{COPY}/main/enroll.onnx"}, "pinned commit"),
        ({"downloadUrl": f"{COPY}/{'a' * 40}/chunk_int8.onnx"}, "must download enroll.onnx"),
        (
            {
                "downloadUrl": "https://github.com/arbazsiddiqui/voxlock/releases/download/"
                "sherpa-onnx-models/voxlock_enroll.onnx"
            },
            "ScribeKey's copy",
        ),
        ({"role": "CHUNK"}, "exactly one model"),
        ({"fileName": "../enroll.onnx"}, "unsafe install path"),
        ({"fileName": "enroll.so"}, "unsafe install path"),
        ({"sha256": DATA["models"][1]["sha256"]}, "different files"),
        ({"licenseId": "GPL-3.0"}, "not permissive"),
    ],
)
def test_rejects_a_bad_file(changes: dict[str, object], message: str) -> None:
    data = _hosted()
    data["models"][0].update(changes)
    assert message in _messages(data)


def test_validate_checks_the_voice_isolation_catalogue(monkeypatch: pytest.MonkeyPatch) -> None:
    load = catalog._load_yaml
    bad = _hosted(second="b" * 40)
    monkeypatch.setattr(
        catalog,
        "_load_yaml",
        lambda path: bad if path.name == "voice_isolation.yaml" else load(path),
    )
    assert any("one commit" in issue.message for issue in catalog.validate())


def test_no_release_or_channel_carries_the_manifest() -> None:
    for path in (catalog.GENERATED_DIR / "channels").glob("*.json"):
        assert "voice_isolation" not in path.read_text("utf-8")
    assert not list((catalog.GENERATED_DIR / "releases").glob("*/voice_isolation*"))
