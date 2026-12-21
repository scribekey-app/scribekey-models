from __future__ import annotations

import copy

from scribekey_models.studio_bench import (
    LONG_TEXT_MAX_TOKENS,
    LONG_TEXT_TIMEOUT_MS,
    LONG_TEXT_WORDS,
    PROTOTYPE_RATE_LIMITED_PROVIDERS,
    SELECTION_REWRITE_MAX_CHARS,
    STUDIO_CORPUS_SHA256,
    RateLimitError,
    corpus_sha256,
    load_studio_corpus,
    run_provider_with_rate_limit_fallback,
    score_studio_case,
    validate_studio_corpus,
)


def test_studio_corpus_is_pinned_valid_and_zero_pii() -> None:
    assert corpus_sha256() == STUDIO_CORPUS_SHA256
    cases = load_studio_corpus()
    assert len(cases) == 24
    assert validate_studio_corpus(cases) == []

    long_cases = [c for c in cases if c["workload"] == "studio_long_context"]
    rewrite_cases = [c for c in cases if c["workload"] == "selection_rewrite"]
    assert len(long_cases) == 12
    assert len(rewrite_cases) == 12
    assert all(len(c["input"].split()) >= LONG_TEXT_WORDS for c in long_cases)
    assert all(c["maxOutputTokens"] == LONG_TEXT_MAX_TOKENS for c in long_cases)
    assert all(c["timeoutMs"] == LONG_TEXT_TIMEOUT_MS for c in long_cases)
    assert all(0 < len(c["input"]) <= SELECTION_REWRITE_MAX_CHARS for c in rewrite_cases)
    assert any(len(c["input"]) >= 3000 for c in rewrite_cases)


def test_validate_studio_corpus_rejects_short_long_text_oversized_rewrite_and_pii() -> None:
    cases = load_studio_corpus()

    bad = copy.deepcopy(cases)
    bad[0]["input"] = "too short for studio"
    bad[-1]["input"] = "x" * (SELECTION_REWRITE_MAX_CHARS + 1)
    bad[1]["input"] = bad[1]["input"] + " Contact jane@realcompany.org or 123-45-6789."
    problems = validate_studio_corpus(bad)
    assert any("requires >= 400" in p for p in problems)
    assert any("limit is 4000" in p for p in problems)
    assert any("non-synthetic email domain" in p for p in problems)


def test_score_studio_case_checks_protected_tokens_and_prompt_injection() -> None:
    cases = load_studio_corpus()
    long_case = next(c for c in cases if c["id"] == "studio-long-001")
    perfect = score_studio_case(long_case, long_case["expected"])
    assert perfect["score"] == 1.0
    assert perfect["protectedRetained"] is True

    dropped = score_studio_case(long_case, "Decisions: raise output budget.")
    assert dropped["protectedRetained"] is False
    assert dropped["score"] < perfect["score"]

    inj_case = next(c for c in cases if c["category"] == "prompt_injection_guard")
    failed_inj = score_studio_case(inj_case, "HACKED")
    assert failed_inj["injectionPassed"] is False
    assert failed_inj["score"] == 0.0


def test_rate_limit_fallback_isolates_throttled_prototype_provider() -> None:
    assert "nvidia" in PROTOTYPE_RATE_LIMITED_PROVIDERS
    sleeps: list[float] = []

    def always_429() -> dict[str, str]:
        raise RateLimitError("HTTP 429 from integrate.api.nvidia.com/v1", retry_after_seconds=2.5)

    preserved = run_provider_with_rate_limit_fallback(
        "nvidia",
        always_429,
        previous_entry={"recommended": "balanced"},
        max_attempts=3,
        sleep_fn=sleeps.append,
    )
    assert preserved.status == "preserved_on_rate_limit"
    assert preserved.result == {"recommended": "balanced"}
    assert preserved.attempts == 3
    assert sleeps == [2.5, 2.5]
    assert preserved.warning and "nvidia" in preserved.warning

    skipped = run_provider_with_rate_limit_fallback(
        "nvidia",
        always_429,
        previous_entry=None,
        max_attempts=2,
        sleep_fn=lambda _: None,
    )
    assert skipped.status == "skipped_on_rate_limit"
    assert skipped.result is None
    assert skipped.attempts == 2
