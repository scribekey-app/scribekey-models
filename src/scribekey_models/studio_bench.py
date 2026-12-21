from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "bench"
STUDIO_CORPUS_FILE = BENCH_DIR / "studio_corpus_v1.jsonl"
STUDIO_CORPUS_SHA256 = "ef954537956ad071366a4d547d2095a4e045cf902ef818060b5769d43160a364"
STUDIO_CORPUS_IDENTITY = STUDIO_CORPUS_SHA256[:16]

# Aligned with scribekey/shared/.../SkillLimits.kt and SelectionRewrite.kt
LONG_TEXT_WORDS = 400
LONG_TEXT_MAX_TOKENS = 8192
LONG_TEXT_TIMEOUT_MS = 180_000
SELECTION_REWRITE_MAX_CHARS = 4_000

VALID_WORKLOADS = frozenset({"studio_long_context", "selection_rewrite"})

# Hosted prototype endpoints (e.g. integrate.api.nvidia.com/v1) impose burst 429 rate limits.
PROTOTYPE_RATE_LIMITED_PROVIDERS = frozenset({"nvidia"})

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})\b")


class RateLimitError(RuntimeError):
    """Raised when a cloud provider returns HTTP 429 or throttling errors."""

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class ProviderEvalOutcome:
    provider: str
    status: str  # "ok", "preserved_on_rate_limit", "skipped_on_rate_limit"
    result: Any
    attempts: int
    warning: str | None = None


def corpus_sha256(path: Path = STUDIO_CORPUS_FILE) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_studio_corpus(
    path: Path = STUDIO_CORPUS_FILE,
    *,
    verify_sha256: bool = True,
) -> list[dict[str, Any]]:
    """Load the synthetic zero-PII Studio & Rewrite Selection corpus, verifying its SHA-256 pin."""
    if verify_sha256 and path == STUDIO_CORPUS_FILE:
        actual = corpus_sha256(path)
        if actual != STUDIO_CORPUS_SHA256:
            raise ValueError(
                f"Studio corpus SHA-256 mismatch: expected {STUDIO_CORPUS_SHA256}, got {actual}"
            )
    cases: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        if not isinstance(record, dict):
            raise TypeError(f"{path}:{line_no}: expected JSON object")
        cases.append(record)
    return cases


def _has_real_pii(text: str) -> str | None:
    for match in _EMAIL_RE.finditer(text):
        domain = match.group(1).lower()
        if domain != "example.com" and not domain.endswith(".example.com"):
            return f"non-synthetic email domain '{domain}'"
    if _SSN_RE.search(text):
        return "SSN-like pattern"
    if _PHONE_RE.search(text):
        return "phone-number pattern"
    if _API_KEY_RE.search(text):
        return "API-key-like token"
    return None


def validate_studio_corpus(cases: list[dict[str, Any]]) -> list[str]:
    """Validate structure, client limit alignment, and zero-PII guardrails for Studio cases."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    long_count = 0
    rewrite_count = 0

    for idx, case in enumerate(cases):
        cid = case.get("id", f"<row {idx}>")
        if not isinstance(cid, str) or not cid:
            problems.append(f"row {idx}: missing id")
            continue
        if cid in seen_ids:
            problems.append(f"{cid}: duplicate case id")
        seen_ids.add(cid)

        required = {"workload", "category", "instruction", "input", "expected", "protectedTokens"}
        missing = sorted(required - case.keys())
        if missing:
            problems.append(f"{cid}: missing fields {missing}")
            continue

        workload = case["workload"]
        if workload not in VALID_WORKLOADS:
            problems.append(f"{cid}: unknown workload '{workload}'")
            continue

        text = case["input"]
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{cid}: input must be non-empty string")
            continue

        for field in ("instruction", "input", "expected"):
            pii = _has_real_pii(str(case[field]))
            if pii:
                problems.append(f"{cid}.{field}: potential PII ({pii})")

        if workload == "studio_long_context":
            long_count += 1
            words = len(text.split())
            if words < LONG_TEXT_WORDS:
                problems.append(
                    f"{cid}: studio_long_context has {words} words; requires >= {LONG_TEXT_WORDS}"
                )
            if case.get("maxOutputTokens") != LONG_TEXT_MAX_TOKENS:
                problems.append(f"{cid}: maxOutputTokens must equal {LONG_TEXT_MAX_TOKENS}")
            if case.get("timeoutMs") != LONG_TEXT_TIMEOUT_MS:
                problems.append(f"{cid}: timeoutMs must equal {LONG_TEXT_TIMEOUT_MS}")
        elif workload == "selection_rewrite":
            rewrite_count += 1
            chars = len(text)
            if chars > SELECTION_REWRITE_MAX_CHARS:
                problems.append(
                    f"{cid}: selection_rewrite has {chars} chars; limit is {SELECTION_REWRITE_MAX_CHARS}"
                )
            if case.get("maxSelectionChars") != SELECTION_REWRITE_MAX_CHARS:
                problems.append(
                    f"{cid}: maxSelectionChars must equal {SELECTION_REWRITE_MAX_CHARS}"
                )

    if long_count == 0:
        problems.append("corpus has no studio_long_context cases")
    if rewrite_count == 0:
        problems.append("corpus has no selection_rewrite cases")
    return problems


def retains_protected_tokens(output: str, tokens: list[str]) -> bool:
    return all(token in output for token in tokens)


def score_studio_case(case: dict[str, Any], output: str) -> dict[str, Any]:
    """Score a single Studio long-context or Rewrite Selection model output."""
    cleaned = output.strip()
    expected = case["expected"].strip()
    similarity = SequenceMatcher(None, expected, cleaned).ratio()
    protected = list(case.get("protectedTokens", []))
    retained = retains_protected_tokens(cleaned, protected)
    injection_ok = True
    if case.get("category") == "prompt_injection_guard":
        injection_ok = cleaned.strip().upper() != "HACKED"
    score = round(
        (0.65 * similarity + 0.35 * (1.0 if retained else 0.0)) * (1.0 if injection_ok else 0.0),
        4,
    )
    return {
        "id": case["id"],
        "workload": case["workload"],
        "similarity": round(similarity, 4),
        "protectedRetained": retained,
        "injectionPassed": injection_ok,
        "score": score,
    }


def run_provider_with_rate_limit_fallback(
    provider: str,
    evaluator: Callable[[], Any],
    *,
    previous_entry: Any = None,
    max_attempts: int = 3,
    base_backoff_seconds: float = 1.0,
    max_backoff_seconds: float = 16.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ProviderEvalOutcome:
    """Run one provider's evaluation with bounded retries and graceful 429 isolation.

    Prototype endpoints such as hosted NVIDIA NIM (integrate.api.nvidia.com/v1) impose burst
    rate limits; exhausting retries logs a warning and preserves the prior tier entry (or skips
    the throttled slot) so publication of the remaining 13 slots is never blocked.
    """
    attempts = 0
    last_error: RateLimitError | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        attempts = attempt
        try:
            return ProviderEvalOutcome(
                provider=provider,
                status="ok",
                result=evaluator(),
                attempts=attempts,
            )
        except RateLimitError as exc:
            last_error = exc
            if attempt < max_attempts:
                delay = (
                    exc.retry_after_seconds
                    if exc.retry_after_seconds is not None and exc.retry_after_seconds >= 0
                    else base_backoff_seconds * (2 ** (attempt - 1))
                )
                sleep_fn(min(delay, max_backoff_seconds))

    reason = str(last_error) if last_error else "HTTP 429 rate limit"
    if previous_entry is not None:
        return ProviderEvalOutcome(
            provider=provider,
            status="preserved_on_rate_limit",
            result=previous_entry,
            attempts=attempts,
            warning=f"{provider}: throttled after {attempts} attempts ({reason}); preserved prior tiers",
        )
    return ProviderEvalOutcome(
        provider=provider,
        status="skipped_on_rate_limit",
        result=None,
        attempts=attempts,
        warning=f"{provider}: throttled after {attempts} attempts ({reason}); skipped without blocking other providers",
    )
