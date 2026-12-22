from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest

from scribekey_models import catalog
from scribekey_models.guardrails import ROOT, validate_photo_text_catalog

DATA = catalog.load_photo_text_catalog_data()
UPSTREAM = DATA["models"][0]["downloadUrl"]
MIRROR = f"https://huggingface.co/scribekey/photo-text/resolve/{'a' * 40}/ppocrv6-tiny-det.onnx"


def _messages(data: dict[str, Any]) -> str:
    return "\n".join(issue.message for issue in validate_photo_text_catalog(data, ROOT))


def _with(**changes: object) -> dict[str, Any]:
    data = deepcopy(DATA)
    data["models"][0].update(changes)
    return data


def test_the_committed_catalogue_is_valid_and_generated() -> None:
    assert _messages(DATA) == ""
    generated = json.loads((catalog.GENERATED_DIR / "photo_text_manifest.json").read_text("utf-8"))
    assert generated == catalog.generate_photo_text_manifest()
    assert sum(model["sizeBytes"] for model in generated["models"]) == 13_031_298


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"role": "RECOGNITION"}, "exactly one model"),
        ({"fileName": "ppocrv6-tiny-rec.onnx"}, "different file names"),
        ({"fileName": "../det.onnx"}, "unsafe install path"),
        ({"sourceRevision": "b" * 40}, "no download from"),
        ({"downloadUrl": MIRROR}, "no download from"),
        ({"fileName": "det.so"}, "not an .onnx file"),
        ({"sha256": DATA["models"][1]["sha256"]}, "different files"),
        ({"licenseId": "GPL-3.0"}, "not permissive"),
        ({"downloadUrls": [MIRROR.replace("a" * 40, "main")]}, "mutable ref 'main'"),
    ],
)
def test_rejects_a_model_that_is_not_pinned(changes: dict[str, object], message: str) -> None:
    assert message in _messages(_with(**changes))


def test_a_mirror_can_come_first_while_upstream_stays_listed() -> None:
    assert _messages(_with(downloadUrl=MIRROR, downloadUrls=[UPSTREAM])) == ""


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sha256", "0" * 64, "does not match its sha256"),
        ("entries", 6903, "declared entries"),
        ("path", "assets/photo-text/none/dictionary.txt", "is missing"),
    ],
)
def test_rejects_a_dictionary_that_differs(field: str, value: object, message: str) -> None:
    data = deepcopy(DATA)
    data["dictionary"][field] = value
    assert message in _messages(data)


def test_a_new_recogniser_needs_its_own_dictionary() -> None:
    data = deepcopy(DATA)
    recogniser = next(model for model in data["models"] if model["role"] == "RECOGNITION")
    old, new = recogniser["sourceRevision"], "b" * 40
    recogniser["sourceRevision"] = new
    recogniser["downloadUrl"] = recogniser["downloadUrl"].replace(old, new)
    assert "was not taken from" in _messages(data)


def test_validate_checks_the_photo_text_catalogue(monkeypatch: pytest.MonkeyPatch) -> None:
    load = catalog._load_yaml
    bad = _with(fileName="../det.onnx")
    monkeypatch.setattr(
        catalog, "_load_yaml", lambda path: bad if path.name == "photo_text.yaml" else load(path)
    )
    assert any("unsafe install path" in issue.message for issue in catalog.validate())


def test_no_release_or_channel_carries_the_manifest() -> None:
    for path in (catalog.GENERATED_DIR / "channels").glob("*.json"):
        assert "photo_text" not in path.read_text("utf-8")
    assert not list((catalog.GENERATED_DIR / "releases").glob("*/photo_text*"))
