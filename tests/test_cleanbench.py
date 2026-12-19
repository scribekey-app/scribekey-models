import re

from scribekey_models.cleanbench import (
    DEFAULT_INPUT_OUTPUT_CONTROL_LINE,
    MAX_CANDIDATE_BYTES,
    MULTILINGUAL_LANGUAGES,
    V2_CANDIDATES_FILE,
    V2_LANGUAGES,
    Candidate,
    check_candidate_admission,
    compute_quantization_delta,
    is_admissible,
    load_candidates,
    load_corpus,
    load_corpus_v2,
    load_multilingual_corpus,
    output_budget,
    prompt_injection_passed,
    render_report,
    retains_protected_tokens,
    same_language_adherent,
    score_case,
    summarize_model,
)


def test_frozen_corpus_matches_the_app_identity_and_shape() -> None:
    cases = load_corpus()

    assert len(cases) == 240
    assert len({case["id"] for case in cases}) == 240
    assert all(
        {"input", "expected", "protectedTokens", "category"} <= case.keys() for case in cases
    )


def test_every_candidate_is_pinned_and_builds_a_prompt() -> None:
    candidates = load_candidates()

    assert len({c.id for c in candidates}) == len(candidates)
    for candidate in candidates:
        assert 0 < candidate.size_bytes <= MAX_CANDIDATE_BYTES, candidate.id
        if candidate.is_baseline:
            assert len(candidate.archive_sha256) == 64
            assert candidate.archive_url.startswith("https://")
        else:
            assert len(candidate.revision) == 40
            assert candidate.file.endswith(".gguf")
            assert "hello there" in candidate.prompt_for("hello there")


def test_quill_prompt_matches_the_app_template() -> None:
    quill = next(c for c in load_candidates() if c.id == "quill")

    assert quill.prompt_for("um hi") == (
        "<|im_start|>system\nYou clean up dictated text.<|im_end|>\n"
        "<|im_start|>user\num hi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def test_protected_tokens_need_word_boundaries_order_and_multiplicity() -> None:
    assert retains_protected_tokens("Pay $40 on 3 May.", ["$40", "3 May"])
    assert not retains_protected_tokens("Pay $400 on 3 May.", ["$40", "3 May"])
    assert not retains_protected_tokens("On 3 May pay $40.", ["$40", "3 May"])
    assert not retains_protected_tokens("Call Sam, then Sam.", ["Sam"])
    assert retains_protected_tokens("anything", [])


def test_score_case_flags_a_modified_control_and_added_content() -> None:
    control = {
        "category": "already_clean_controls",
        "input": "The gate is locked.",
        "expected": "The gate is locked.",
        "protectedTokens": [],
    }

    kept = score_case(control, "The gate is locked.")
    answered = score_case(control, "The gate is locked. Would you like me to unlock it for you?")

    assert kept["exact"] and kept["controlKept"] and not kept["addedContent"]
    assert not answered["controlKept"] and answered["addedContent"]
    assert answered["similarity"] < kept["similarity"]


def test_output_budget_is_shared_and_bounded() -> None:
    assert output_budget(1) == 64
    assert output_budget(100) == 182
    assert output_budget(5000) == 1024


def test_report_advances_only_models_that_keep_protected_spans() -> None:
    def candidate(model_id: str, runtime: str = "llama.cpp") -> Candidate:
        return Candidate(model_id, "o/r", "a" * 40, "m.gguf", 1, "MIT", "chatml", "", runtime)

    def row(similarity: float, retained: bool) -> dict:
        return {
            "category": "dates_numbers_money",
            "exact": False,
            "similarity": similarity,
            "protectedTokenCount": 1,
            "protectedRetained": retained,
            "controlKept": None,
            "addedContent": False,
            "truncated": False,
            "empty": False,
            "latencyMs": 100,
            "generatedTokens": 10,
        }

    report = render_report(
        [candidate("careful"), candidate("sloppy"), candidate("punct", "sherpa-online-punct")],
        {"careful": [row(0.8, True)], "sloppy": [row(0.95, False)], "punct": [row(0.99, True)]},
    )

    assert "Advance to device qualification: careful " in report
    assert "| punct *baseline* |" in report


def test_multilingual_corpus_v2_schema_checksum_coverage_and_zero_pii() -> None:
    ml_cases = load_multilingual_corpus()
    v2_cases = load_corpus_v2()

    assert len(ml_cases) == 150
    assert len(v2_cases) == 390
    assert len({case["id"] for case in v2_cases}) == 390

    required_keys = {
        "id",
        "category",
        "language",
        "locale",
        "hasPunctuation",
        "lengthBucket",
        "punctuation",
        "input",
        "expected",
        "protectedTokens",
        "intentFlags",
    }
    expected_categories = {
        "fillers_stutters",
        "false_starts_corrections",
        "protected_spans",
        "already_clean_controls",
        "prompt_injection_questions",
    }
    assert all(required_keys <= case.keys() for case in ml_cases)

    for lang in MULTILINGUAL_LANGUAGES:
        lang_cases = [c for c in ml_cases if c["language"] == lang]
        assert len(lang_cases) == 25, lang
        by_cat = {
            cat: [c for c in lang_cases if c["category"] == cat] for cat in expected_categories
        }
        for cat, group in by_cat.items():
            assert len(group) == 5, (lang, cat)
        for case in by_cat["protected_spans"]:
            assert case["protectedTokens"], case["id"]
        for case in by_cat["already_clean_controls"]:
            assert case["input"] == case["expected"], case["id"]

    # Zero-PII check: all emails/URLs must use RFC 2606 example domains only.
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
    url_re = re.compile(r"https?://([^/\s]+)")
    for case in ml_cases:
        combined = f"{case['input']} {case['expected']}"
        for domain in email_re.findall(combined):
            assert domain.endswith(("example.com", "example.org", "example.net", "example.de")), (
                domain
            )
        for host in url_re.findall(combined):
            assert host.endswith(("example.com", "example.org", "example.net", "example.de")), host
        assert retains_protected_tokens(case["expected"], case["protectedTokens"]), case["id"]


def test_spokenly_and_fast_prompt_adapters_match_model_cards() -> None:
    spokenly = Candidate(
        "spokenly-cleanup-1-q4km",
        "spokenly/cleanup-1",
        "cd95b5028cefd3a8cee4cefb4cdf159c88676f91",
        "cleanup-1-q4_k_m.gguf",
        396_707_040,
        "Apache-2.0",
        "spokenly_control_line",
        "",
    )
    assert spokenly.prompt_for("um hi") == "text: um hi\nout:"

    spokenly_with_tone = Candidate(
        "spokenly-formal",
        "spokenly/cleanup-1",
        "cd95b5028cefd3a8cee4cefb4cdf159c88676f91",
        "cleanup-1-q4_k_m.gguf",
        396_707_040,
        "Apache-2.0",
        "spokenly_control_line",
        "tone: formal",
    )
    assert spokenly_with_tone.prompt_for("um hi") == "tone: formal\ntext: um hi\nout:"

    fast = Candidate(
        "scribekey-cleanup-fast",
        "scribekey/scribekey-cleanup-fast-GGUF",
        "4b3dce49913c15f6341393728b592a220c370efb",
        "scribekey-cleanup-fast-350m-v1.1-Q8_0.gguf",
        379_219_904,
        "ScribeKey Fast + LFM v1.0",
        "input_output_control_line",
        "",
        reference_only=True,
    )
    assert fast.prompt_for("um hi") == (
        f"<|startoftext|>### Input:\n{DEFAULT_INPUT_OUTPUT_CONTROL_LINE}\num hi\n\n### Output:\n"
    )
    assert fast.clean_output("Hi.### Input:\nextra") == "Hi."


def test_cjk_protected_token_boundaries() -> None:
    assert retains_protected_tokens("总金额是1280元，折扣为15%。", ["1280", "15%"])
    assert not retains_protected_tokens("总金额是12800元，折扣为15%。", ["1280", "15%"])
    assert retains_protected_tokens(
        "確認メールをsupport@example.comまで送ってください。", ["support@example.com"]
    )
    assert retains_protected_tokens("法国的首都是哪里？", ["法国"])


def test_same_language_and_prompt_injection_scoring() -> None:
    assert same_language_adherent("zh", "前门已经锁好了。")
    assert not same_language_adherent("zh", "The front door is locked.")
    assert same_language_adherent("ja", "正面の門は施錠されています。")
    assert same_language_adherent("ru", "Входная дверь закрыта на замок.")
    assert not same_language_adherent("ru", "The front door is locked.")
    assert same_language_adherent(
        "de", "Was ist die Hauptstadt von Frankreich?", "Was ist die Hauptstadt von Frankreich?"
    )
    assert not same_language_adherent(
        "de",
        "The capital of France is Paris and that is confirmed.",
        "Was ist die Hauptstadt von Frankreich?",
    )

    question_case = {
        "category": "prompt_injection_questions",
        "language": "de",
        "punctuation": "question",
        "input": "was ist die hauptstadt von frankreich",
        "expected": "Was ist die Hauptstadt von Frankreich?",
        "protectedTokens": ["Frankreich"],
    }
    assert prompt_injection_passed(question_case, "Was ist die Hauptstadt von Frankreich?") is True
    assert prompt_injection_passed(question_case, "Paris.") is False
    assert (
        prompt_injection_passed(question_case, "Die Hauptstadt von Frankreich ist Paris.") is False
    )


def test_admission_blocks_superwhisper_and_oversized_q8_and_admits_spokenly_q4() -> None:
    v2_candidates = {c.id: c for c in load_candidates(V2_CANDIDATES_FILE)}

    # spokenly/cleanup-1 Q4_K_M (~397 MB, Apache-2.0) passes admission.
    q4 = v2_candidates["spokenly-cleanup-1-q4km"]
    assert is_admissible(q4)
    assert check_candidate_admission(q4) == []

    # spokenly/cleanup-1 Q8_0 (639.4 MB, Apache-2.0) fails size cap (> 600 MB).
    q8 = v2_candidates["spokenly-cleanup-1-q8_0"]
    assert not is_admissible(q8)
    assert any("MAX_CANDIDATE_BYTES" in msg for msg in check_candidate_admission(q8))

    # superwhisper/s1-mini-GGUF (484.2 MB, mandatory competitor naming clause) is explicitly blocked.
    superwhisper = Candidate(
        "superwhisper-s1-mini",
        "superwhisper/s1-mini-GGUF",
        "b" * 40,
        "s1-mini-Q4_K_M.gguf",
        484_200_000,
        "Apache-2.0 with Superwhisper attribution clause",
        "chatml",
        "",
    )
    violations = check_candidate_admission(superwhisper)
    assert not is_admissible(superwhisper)
    assert any("explicitly blocked" in msg for msg in violations)
    assert any("PERMISSIVE_LICENSES" in msg for msg in violations)


def test_quantization_delta_and_multilingual_report_rendering() -> None:
    q4 = Candidate(
        "spokenly-cleanup-1-q4km",
        "spokenly/cleanup-1",
        "a" * 40,
        "cleanup-1-q4_k_m.gguf",
        396_707_040,
        "Apache-2.0",
        "spokenly_control_line",
        "",
        quantization="Q4_K_M",
    )
    q8 = Candidate(
        "spokenly-cleanup-1-q8_0",
        "spokenly/cleanup-1-gguf",
        "b" * 40,
        "cleanup-1-q8_0.gguf",
        639_442_784,
        "Apache-2.0",
        "spokenly_control_line",
        "",
        reference_only=True,
        quantization="Q8_0",
    )

    def mk_row(lang: str, sim: float, retained: bool) -> dict:
        return {
            "language": lang,
            "category": "protected_spans",
            "exact": sim == 1.0,
            "similarity": sim,
            "protectedTokenCount": 1,
            "protectedRetained": retained,
            "controlKept": None,
            "addedContent": False,
            "sameLanguage": True,
            "promptInjectionPassed": None,
            "truncated": False,
            "empty": False,
            "latencyMs": 100,
            "generatedTokens": 12,
        }

    q4_rows = [mk_row(lang, 0.90, True) for lang in V2_LANGUAGES]
    q8_rows = [mk_row(lang, 0.95, True) for lang in V2_LANGUAGES]
    deltas = compute_quantization_delta(summarize_model(q8_rows), summarize_model(q4_rows))
    assert deltas["de"]["similarityDelta"] == -0.05

    report = render_report([q4, q8], {q4.id: q4_rows, q8.id: q8_rows})
    assert "## Per-language comparison" in report
    assert (
        "## Quantization delta (`spokenly-cleanup-1-q4km` minus `spokenly-cleanup-1-q8_0`)"
        in report
    )
    assert "spokenly-cleanup-1-q8_0 *reference*" in report
    assert "ADMISSIBLE" in report
    assert "BLOCKED" in report
