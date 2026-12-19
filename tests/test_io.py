from __future__ import annotations

from pathlib import Path

import pytest

from scribekey_models._io import load_json, load_yaml, render_json


def test_load_yaml_returns_mapping(tmp_path: Path) -> None:
    path = tmp_path / "sample.yaml"
    path.write_text("name: café\ncount: 2\n", encoding="utf-8")

    assert load_yaml(path) == {"name": "café", "count": 2}


@pytest.mark.parametrize("content", ["- a\n- b\n", "just a string\n", "null\n"])
def test_load_yaml_rejects_non_mapping(tmp_path: Path, content: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(TypeError, match=f"Expected mapping at {path}"):
        load_yaml(path)


def test_load_json_returns_object(tmp_path: Path) -> None:
    path = tmp_path / "sample.json"
    path.write_text('{"name": "café", "count": 2}\n', encoding="utf-8")

    assert load_json(path) == {"name": "café", "count": 2}


@pytest.mark.parametrize("content", ["[1, 2]", '"text"', "null", "42"])
def test_load_json_rejects_non_object(tmp_path: Path, content: str) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(TypeError, match=f"Expected JSON object at {path}"):
        load_json(path)


def test_render_json_formats_utf8_with_two_space_indent_and_trailing_newline() -> None:
    rendered = render_json({"label": "café → 100%", "nested": {"ok": True}})

    assert rendered == (
        '{\n  "label": "café → 100%",\n  "nested": {\n    "ok": true\n  }\n}\n'
    )
