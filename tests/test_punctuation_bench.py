from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

METRICS_PATH = Path(__file__).resolve().parents[1] / "bench/punctuation/metrics.py"


def _load_metrics():
    spec = importlib.util.spec_from_file_location("punct_metrics", METRICS_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


metrics = _load_metrics()


def test_word_alteration_detects_exact_preservation() -> None:
    raw = "my name is anna i live in berlin"
    punct = "My name is Anna. I live in Berlin."
    altered, edits, total = metrics.check_word_alteration(raw, punct, "en")
    assert not altered
    assert edits == 0
    assert total == len("mynameisannailiveinberlin")


def test_word_alteration_detects_dropped_or_changed_word() -> None:
    raw = "my name is anna i live in berlin"
    punct = "My name is Hannah. I live in Berlin."
    altered, edits, _ = metrics.check_word_alteration(raw, punct, "en")
    assert altered
    assert edits > 0


def test_score_language_english_perfect_and_noisy_ctc() -> None:
    # Noisy CTC hypothesis has a substitution ("chanels" vs "channels") that should not break alignment
    # of surrounding words' punctuation and truecasing.
    raw_hyps = ["however due to the slow chanels styles in the west lag behind"]
    punct_hyps = ["However, due to the slow chanels, styles in the west lag behind."]
    raw_refs = ["However, due to the slow channels, styles in the west lag behind."]

    res = metrics.score_language("en", raw_hyps, punct_hyps, raw_refs)
    assert res["punctF1"] == 1.0
    assert res["truecaseAccuracy"] == 1.0
    assert res["wordAlterationUtteranceRate"] == 0.0


def test_score_language_baseline_unpunctuated_has_zero_punct_f1() -> None:
    raw_hyps = ["hello world how are you"]
    raw_refs = ["Hello world, how are you?"]
    res = metrics.score_language("en", raw_hyps, raw_hyps, raw_refs)
    assert res["punctF1"] == 0.0
    assert res["wordAlterationUtteranceRate"] == 0.0
    assert res["truecaseAccuracy"] is not None and res["truecaseAccuracy"] < 1.0


def test_script_specific_marks_cjk_hindi_arabic_greek() -> None:
    # Chinese fullwidth marks
    zh = metrics.score_language(
        "zh",
        ["这不是告别这是新篇章的开始"],
        ["这不是告别。这是新篇章的开始。"],
        ["“这不是告别。这是新篇章的开始。”"],
    )
    assert zh["punctF1"] == 1.0
    assert zh["truecaseAccuracy"] is None
    assert zh["nativeScriptMarkRate"] == 1.0

    # Hindi Devanagari danda matches ASCII period in FLEURS reference canonically, while tracking native danda
    hi = metrics.score_language(
        "hi",
        ["ग्रीनलैंड को बहुत कम जगह बसाया गया था"],
        ["ग्रीनलैंड को बहुत कम जगह बसाया गया था।"],
        ["ग्रीनलैंड को बहुत कम जगह बसाया गया था."],
    )
    assert hi["punctF1"] == 1.0
    assert hi["nativeScriptMarkRate"] == 1.0
    assert hi["truecaseAccuracy"] is None

    # Arabic comma and question mark
    ar = metrics.score_language(
        "ar",
        ["كيف حالك اليوم يا صديقي"],
        ["كيف حالك اليوم، يا صديقي؟"],
        ["كيف حالك اليوم، يا صديقي؟"],
    )
    assert ar["punctF1"] == 1.0
    assert ar["nativeScriptMarkRate"] == 1.0

    # Greek question mark (;)
    el = metrics.score_language(
        "el",
        ["τι κάνεις σήμερα"],
        ["Τι κάνεις σήμερα;"],
        ["Τι κάνεις σήμερα;"],
    )
    assert el["punctF1"] == 1.0
    assert el["nativeScriptMarkRate"] == 1.0
    assert el["truecaseAccuracy"] == 1.0


def test_evaluate_gates_decisions() -> None:
    go = metrics.evaluate_gates(
        word_alteration_rate=0.0,
        mean_punct_f1=0.72,
        mean_truecase_accuracy=0.92,
        latency_30s_ms=420.0,
        pss_delta_mb=180.0,
    )
    assert go["decision"] == "GO_TO_ANDROID_PROFILING"

    six_gb = metrics.evaluate_gates(
        word_alteration_rate=0.0,
        mean_punct_f1=0.72,
        mean_truecase_accuracy=0.92,
        latency_30s_ms=420.0,
        pss_delta_mb=360.0,
    )
    assert six_gb["decision"] == "CONDITIONAL_6GB_ONLY"

    no_go_alter = metrics.evaluate_gates(
        word_alteration_rate=0.02,
        mean_punct_f1=0.72,
        mean_truecase_accuracy=0.92,
        latency_30s_ms=420.0,
        pss_delta_mb=100.0,
    )
    assert no_go_alter["decision"] == "NO_GO"
    assert not no_go_alter["checks"]["zeroWordAlteration"]
