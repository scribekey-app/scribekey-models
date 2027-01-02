from __future__ import annotations

import pytest
import yaml

from scribekey_models.guardrails import NO_OWN_COPY_YET, ROOT, validate_speech_own_copies
from scribekey_models.mirror import LICENCES, copy_repository, model_card, with_own_copy

UPSTREAM = f"https://huggingface.co/someone/export/resolve/{'a' * 40}/model.onnx"
OURS = f"https://huggingface.co/scribekey/export/resolve/{'b' * 40}/model.onnx"


def _model(**overrides: object) -> dict:
    return {
        "id": "speech",
        "provenance": {
            "sourceModel": "maker/original",
            "exportRepository": "someone/export",
            "exportRevision": "a" * 40,
            "licenseId": "CC-BY-4.0",
        },
        "files": [{"name": "model.onnx", "downloadUrl": UPSTREAM}],
        **overrides,
    }


def _messages(model: dict, not_yet: frozenset[str] = frozenset()) -> str:
    return "\n".join(i.message for i in validate_speech_own_copies({"models": [model]}, not_yet))


COPIED = {"files": [{"name": "model.onnx", "downloadUrl": UPSTREAM, "downloadUrls": [OURS]}]}


def test_a_model_people_can_choose_needs_a_copy_and_the_message_names_the_command() -> None:
    assert "scribekey-models mirror copy speech" in _messages(_model())
    assert _messages(_model(**COPIED)) == ""


@pytest.mark.parametrize("flag", ["experimental", "retired", "deprecated"])
def test_a_model_people_cannot_newly_choose_needs_none(flag: str) -> None:
    assert _messages(_model(**{flag: True})) == ""


def test_a_known_gap_is_allowed_until_it_is_closed() -> None:
    assert _messages(_model(), frozenset({"speech"})) == ""
    assert "take it out of NO_OWN_COPY_YET" in _messages(_model(**COPIED), frozenset({"speech"}))


def test_known_gaps_are_models_in_the_catalogue() -> None:
    speech = yaml.safe_load((ROOT / "catalog" / "speech.yaml").read_text(encoding="utf-8"))
    assert {model["id"] for model in speech["models"]} >= NO_OWN_COPY_YET


def test_the_copy_is_listed_under_its_download_and_nothing_else_moves() -> None:
    before = (
        f"      - name: model.onnx # kept\n        downloadUrl: {UPSTREAM}\n        sizeBytes: 1\n"
    )
    after = with_own_copy(before, _model(), copy_repository(_model()), "b" * 40)
    line = f"        downloadUrls:\n          - {OURS}\n"
    assert after == before.replace("        sizeBytes", line + "        sizeBytes")
    with pytest.raises(ValueError, match="by hand"):
        with_own_copy("", _model(), copy_repository(_model()), "b" * 40)


def test_a_copy_credits_both_authors_and_refuses_a_licence_nobody_has_read() -> None:
    card = model_card(_model())
    assert "someone/export" in card and "maker/original" in card and "a" * 40 in card
    assert "NVIDIA" in model_card(_model(), "work by NVIDIA")
    unread = _model(provenance={**_model()["provenance"], "licenseId": "Unknown"})
    with pytest.raises(ValueError, match="No licence 'Unknown'"):
        model_card(unread)


def test_every_licence_has_its_full_text() -> None:
    for licence in LICENCES.values():
        assert len((ROOT / licence.text).read_text(encoding="utf-8")) > 2000
