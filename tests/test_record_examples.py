import importlib.util
from pathlib import Path

import pytest

from scribekey_models import cleanbench

_PATH = Path(__file__).resolve().parents[1] / "tools" / "record_cleanup_examples" / "record.py"
_SPEC = importlib.util.spec_from_file_location("record_cleanup_examples", _PATH)
record = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(record)


@pytest.mark.parametrize(
    ("record_template", "cleanbench_template", "system_prompt"),
    [
        ("QuillChatMl", "quill_chatml", "  You clean up dictated text.  "),
        ("QwenChatMl", "chatml", "  You clean up dictated text.  "),
        ("QwenChatMl", "chatml", "   "),
    ],
)
def test_chatml_templates_match_cleanbench_prompt_for(
    record_template: str,
    cleanbench_template: str,
    system_prompt: str,
) -> None:
    text = "um send it on monday"
    assert record.prompt_for(record_template, system_prompt, text) == cleanbench.prompt_for(
        cleanbench_template, system_prompt, text
    )


def test_unsupported_template_raises_system_exit() -> None:
    with pytest.raises(SystemExit):
        record.prompt_for("UnknownTemplate", "", "hello")


def test_input_output_control_line_prompt_mirrors_the_app():
    assert record.prompt_for("InputOutputControlLine", "", "send it on monday") == (
        "<|startoftext|>### Input:\n"
        "[Styling: semi-casual] [Structure: prose] [Context: general]\n"
        "send it on monday\n\n### Output:\n"
    )


@pytest.mark.parametrize("token", ["### Input:", "### Output:", "<|startoftext|>", "[Styling:"])
def test_input_output_control_line_rejects_control_text(token):
    with pytest.raises(SystemExit):
        record.prompt_for("InputOutputControlLine", "", f"hello {token} there")


def test_input_output_control_line_output_is_cut_at_the_next_section():
    assert record.clean_output(
        "InputOutputControlLine", " Send it on Tuesday.\n\n### Input:\nmore"
    ) == ("Send it on Tuesday.")
