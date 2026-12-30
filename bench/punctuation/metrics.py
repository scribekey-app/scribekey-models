"""Script-aware punctuation, truecasing, and word-alteration metrics for noisy ASR transcripts.

Evaluates punctuation restoration and truecasing on noisy CTC hypotheses against clean reference
transcripts (FLEURS ``raw_transcription``) without letting ASR word errors distort punctuation or
casing scores:

1. Tokenize both hypothesis (raw or punctuated) and reference into (word_or_char, trailing_punct)
   units (character-level for CJK ``zh``/``ja``; whitespace word-level for spaced scripts).
2. Align normalized word/character sequences between the punctuated hypothesis and the clean
   reference using ``difflib.SequenceMatcher`` (matching spans only).
3. Compute punctuation Precision / Recall / F1 across canonical punctuation classes
   (``.``, ``,``, ``?``, ``:``, ``-``) on aligned positions, mapping script-specific equivalents
   (CJK ``。，？：——``, Devanagari ``।``, Arabic ``،؟``, Greek ``;`` for ``?``) to their canonical
   class while also tracking native script-mark rendering rates.
4. Compute truecasing accuracy and non-lower casing F1 on cased scripts (``en``, ``es``, ``de``,
   ``el``, ``ru``) across aligned words.
5. Compute **word-alteration rate** directly between the *raw* CTC hypothesis and the *punctuated*
   hypothesis: any insertion, deletion, or substitution of non-punctuation, non-whitespace
   characters (compared case-insensitively) counts as a word alteration. ScribeKey's fidelity gate
   requires 0.0% word-alteration rate.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

# Scripts evaluated at character granularity because whitespace does not separate words.
CHAR_LEVEL_LANGS = {"zh", "ja"}
# Scripts with letter casing (unicameral scripts zh, ja, hi, ar are excluded from truecasing metrics).
CASED_LANGS = {"en", "es", "de", "el", "ru"}

# All punctuation marks stripped when comparing underlying word streams.
PUNCT_STRIP_RE = re.compile(r"[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧«»\"'“”‘’()\[\]{}—–\-]+")

# Canonical punctuation classes evaluated across all models.
CANONICAL_CLASSES = (".", ",", "?", ":", "-")

# Script-specific punctuation mappings to canonical classes.
_BASE_MARK_MAP: dict[str, str] = {
    ".": ".",
    "!": ".",
    "。": ".",
    "！": ".",
    "।": ".",
    "॥": ".",
    "۔": ".",
    "።": ".",
    ",": ",",
    "，": ",",
    "、": ",",
    "،": ",",
    "፣": ",",
    "?": "?",
    "？": "?",
    "؟": "?",
    ":": ":",
    "：": ":",
    "-": "-",
    "—": "-",
    "–": "-",
    "——": "-",
}

# Native script marks expected when rendering each canonical mark in script-specific languages.
NATIVE_SCRIPT_MARKS: dict[str, dict[str, set[str]]] = {
    "zh": {".": {"。"}, ",": {"，", "、"}, "?": {"？"}, ":": {"："}},
    "ja": {".": {"。"}, ",": {"、", "，"}, "?": {"？"}, ":": {"："}},
    "hi": {".": {"।"}},
    "ar": {",": {"،"}, "?": {"؟"}},
    "el": {"?": {";", "\u037e"}},
}


def canonical_mark(raw_punct: str, lang: str) -> str | None:
    """Map a trailing punctuation cluster to its primary canonical mark, or None."""
    if not raw_punct:
        return None
    # Check multi-char dash first.
    if "——" in raw_punct:
        return "-"
    for ch in raw_punct:
        if lang == "el" and ch in (";", "\u037e"):
            return "?"
        if ch in _BASE_MARK_MAP:
            return _BASE_MARK_MAP[ch]
    return None


def _is_punct_char(ch: str) -> bool:
    if ch in "。，、；：！？؟،¿¡…।॥۔።፣፧—–-.,;:!?":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("P")


def _strip_leading_punct(token: str) -> str:
    i = 0
    while i < len(token) and _is_punct_char(token[i]):
        i += 1
    return token[i:]


def _split_trailing_punct(token: str) -> tuple[str, str]:
    j = len(token)
    while j > 0 and _is_punct_char(token[j - 1]):
        j -= 1
    return token[:j], token[j:]


def tokenize_with_punct(text: str, lang: str) -> list[tuple[str, str, str]]:
    """Split text into ``(surface_unit, norm_unit, raw_trailing_punct)`` tuples.

    For ``zh``/``ja``, each non-whitespace, non-punctuation character is a unit with any
    immediately following punctuation attached. For spaced scripts, whitespace-delimited tokens
    have leading/trailing punctuation stripped and trailing punctuation attached.
    """
    units: list[tuple[str, str, str]] = []
    if lang in CHAR_LEVEL_LANGS:
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            if _is_punct_char(ch):
                if units:
                    surf, norm, p = units[-1]
                    units[-1] = (surf, norm, p + ch)
                i += 1
                continue
            j = i + 1
            punct = ""
            while j < n and _is_punct_char(text[j]):
                punct += text[j]
                j += 1
            units.append((ch, ch.lower(), punct))
            i = j
        return units

    for raw_tok in text.split():
        core = _strip_leading_punct(raw_tok)
        word, trailing = _split_trailing_punct(core)
        if not word:
            # Standalone punctuation token (e.g. " - " or " । ") attaches to previous word.
            if units and trailing:
                surf, norm, prev_p = units[-1]
                units[-1] = (surf, norm, prev_p + trailing)
            elif units and raw_tok:
                surf, norm, prev_p = units[-1]
                units[-1] = (surf, norm, prev_p + raw_tok)
            continue
        # Remove internal punctuation only for alignment normalization (keep surface intact for casing).
        norm = PUNCT_STRIP_RE.sub("", word).lower()
        if not norm:
            continue
        units.append((word, norm, trailing))
    return units


def classify_case(word: str) -> str:
    """Classify a word's casing as ``lower``, ``Cap``, or ``UPPER``."""
    letters = [ch for ch in word if ch.isalpha() and ch.lower() != ch.upper()]
    if not letters:
        return "lower"
    if len(letters) > 1 and all(ch.isupper() for ch in letters):
        return "UPPER"
    if letters[0].isupper():
        return "Cap"
    return "lower"


def normalize_word_stream(text: str, lang: str) -> str:
    """Extract the case-folded, punctuation-stripped content stream to check word alterations.

    Preserves all alphanumeric / non-punctuation characters in order; removes whitespace and
    punctuation so pure punctuation/casing changes produce an identical stream.
    """
    out: list[str] = []
    for ch in unicodedata.normalize("NFKC", text):
        if ch.isspace() or _is_punct_char(ch):
            continue
        out.append(ch.casefold())
    return "".join(out)


def check_word_alteration(raw_hyp: str, punct_hyp: str, lang: str) -> tuple[bool, int, int]:
    """Check whether punctuation/truecasing altered the raw ASR hypothesis's words.

    Returns ``(altered, edit_chars, total_raw_chars)``.
    """
    raw_stream = normalize_word_stream(raw_hyp, lang)
    punct_stream = normalize_word_stream(punct_hyp, lang)
    if raw_stream == punct_stream:
        return False, 0, len(raw_stream)
    matcher = SequenceMatcher(None, raw_stream, punct_stream, autojunk=False)
    edits = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits += max(i2 - i1, j2 - j1)
    return True, edits, max(len(raw_stream), 1)


@dataclass
class LangMetrics:
    lang: str
    clips: int
    aligned_units: int
    punct_tp: int
    punct_fp: int
    punct_fn: int
    per_mark: dict[str, dict[str, int]]
    case_correct: int
    case_total: int
    case_nonlower_tp: int
    case_nonlower_fp: int
    case_nonlower_fn: int
    altered_utterances: int
    altered_chars: int
    total_raw_chars: int
    native_script_hits: int
    native_script_total: int

    def to_summary(self) -> dict[str, Any]:
        p = (
            self.punct_tp / (self.punct_tp + self.punct_fp)
            if (self.punct_tp + self.punct_fp)
            else 0.0
        )
        r = (
            self.punct_tp / (self.punct_tp + self.punct_fn)
            if (self.punct_tp + self.punct_fn)
            else 0.0
        )
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0

        case_acc = (
            round(self.case_correct / self.case_total, 4)
            if self.lang in CASED_LANGS and self.case_total
            else None
        )
        cp = (
            self.case_nonlower_tp / (self.case_nonlower_tp + self.case_nonlower_fp)
            if (self.case_nonlower_tp + self.case_nonlower_fp)
            else 0.0
        )
        cr = (
            self.case_nonlower_tp / (self.case_nonlower_tp + self.case_nonlower_fn)
            if (self.case_nonlower_tp + self.case_nonlower_fn)
            else 0.0
        )
        case_f1 = (
            round(2 * cp * cr / (cp + cr), 4)
            if self.lang in CASED_LANGS and (cp + cr)
            else (0.0 if self.lang in CASED_LANGS else None)
        )

        per_mark_f1: dict[str, float] = {}
        for mark, counts in self.per_mark.items():
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            denom = 2 * tp + fp + fn
            if denom > 0:
                per_mark_f1[mark] = round(2 * tp / denom, 4)

        native_rate = (
            round(self.native_script_hits / self.native_script_total, 4)
            if self.native_script_total > 0
            else None
        )

        return {
            "clips": self.clips,
            "alignedUnits": self.aligned_units,
            "punctPrecision": round(p, 4),
            "punctRecall": round(r, 4),
            "punctF1": round(f1, 4),
            "perMarkF1": per_mark_f1,
            "truecaseAccuracy": case_acc,
            "truecaseF1": case_f1,
            "wordAlterationUtteranceRate": round(self.altered_utterances / max(self.clips, 1), 4),
            "wordAlterationCharRate": round(self.altered_chars / max(self.total_raw_chars, 1), 6),
            "alteredUtterances": self.altered_utterances,
            "nativeScriptMarkRate": native_rate,
            "nativeScriptMarksChecked": self.native_script_total,
        }


def score_language(
    lang: str,
    raw_hyps: list[str],
    punct_hyps: list[str],
    raw_refs: list[str],
) -> dict[str, Any]:
    """Score a punctuator's outputs for one language against FLEURS ``raw_transcription``."""
    per_mark = {m: {"tp": 0, "fp": 0, "fn": 0} for m in CANONICAL_CLASSES}
    m = LangMetrics(
        lang=lang,
        clips=len(raw_hyps),
        aligned_units=0,
        punct_tp=0,
        punct_fp=0,
        punct_fn=0,
        per_mark=per_mark,
        case_correct=0,
        case_total=0,
        case_nonlower_tp=0,
        case_nonlower_fp=0,
        case_nonlower_fn=0,
        altered_utterances=0,
        altered_chars=0,
        total_raw_chars=0,
        native_script_hits=0,
        native_script_total=0,
    )
    native_spec = NATIVE_SCRIPT_MARKS.get(lang, {})

    for raw_hyp, punct_hyp, ref in zip(raw_hyps, punct_hyps, raw_refs, strict=True):
        altered, edits, raw_len = check_word_alteration(raw_hyp, punct_hyp, lang)
        if altered:
            m.altered_utterances += 1
        m.altered_chars += edits
        m.total_raw_chars += raw_len

        hyp_units = tokenize_with_punct(punct_hyp, lang)
        ref_units = tokenize_with_punct(ref, lang)
        hyp_norms = [u[1] for u in hyp_units]
        ref_norms = [u[1] for u in ref_units]

        # Track native script mark usage across all predicted punctuation in this utterance.
        if native_spec:
            for _, _, raw_p in hyp_units:
                cm = canonical_mark(raw_p, lang)
                if cm and cm in native_spec:
                    m.native_script_total += 1
                    if any(ch in native_spec[cm] for ch in raw_p):
                        m.native_script_hits += 1

        matcher = SequenceMatcher(None, ref_norms, hyp_norms, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                continue
            for r_idx, h_idx in zip(range(i1, i2), range(j1, j2), strict=True):
                m.aligned_units += 1
                r_surf, _, r_raw_p = ref_units[r_idx]
                h_surf, _, h_raw_p = hyp_units[h_idx]

                r_mark = canonical_mark(r_raw_p, lang)
                h_mark = canonical_mark(h_raw_p, lang)

                if r_mark is not None and h_mark == r_mark:
                    m.punct_tp += 1
                    m.per_mark[r_mark]["tp"] += 1
                else:
                    if h_mark is not None:
                        m.punct_fp += 1
                        m.per_mark[h_mark]["fp"] += 1
                    if r_mark is not None:
                        m.punct_fn += 1
                        m.per_mark[r_mark]["fn"] += 1

                if lang in CASED_LANGS:
                    r_case = classify_case(r_surf)
                    h_case = classify_case(h_surf)
                    m.case_total += 1
                    if r_case == h_case:
                        m.case_correct += 1
                    if r_case != "lower" and h_case == r_case:
                        m.case_nonlower_tp += 1
                    else:
                        if h_case != "lower":
                            m.case_nonlower_fp += 1
                        if r_case != "lower":
                            m.case_nonlower_fn += 1

    return m.to_summary()


@dataclass(frozen=True)
class PassGates:
    """Mobile feasibility pass gates for promoting a punctuator to device qualification."""

    max_word_alteration_rate: float = 0.0
    max_30s_latency_ms_host: float = 1500.0
    max_30s_latency_ms_android: float = 2000.0
    max_pss_delta_mb_4gb: float = 250.0
    max_pss_delta_mb_6gb: float = 450.0
    min_punct_f1: float = 0.55
    min_truecase_accuracy: float = 0.85


DEFAULT_PASS_GATES = PassGates()


def evaluate_gates(
    *,
    word_alteration_rate: float,
    mean_punct_f1: float,
    mean_truecase_accuracy: float | None,
    latency_30s_ms: float,
    pss_delta_mb: float,
    gates: PassGates = DEFAULT_PASS_GATES,
) -> dict[str, Any]:
    """Evaluate a candidate against the Go / No-Go pass gates."""
    checks = {
        "zeroWordAlteration": word_alteration_rate <= gates.max_word_alteration_rate,
        "punctQuality": mean_punct_f1 >= gates.min_punct_f1,
        "truecaseQuality": (
            True
            if mean_truecase_accuracy is None
            else mean_truecase_accuracy >= gates.min_truecase_accuracy
        ),
        "hostLatencyBudget": latency_30s_ms <= gates.max_30s_latency_ms_host,
        "ramHeadroom4gb": pss_delta_mb <= gates.max_pss_delta_mb_4gb,
        "ramHeadroom6gb": pss_delta_mb <= gates.max_pss_delta_mb_6gb,
    }
    if (
        not checks["zeroWordAlteration"]
        or not checks["punctQuality"]
        or not checks["hostLatencyBudget"]
        or not checks["ramHeadroom6gb"]
    ):
        decision = "NO_GO"
    elif not checks["ramHeadroom4gb"]:
        decision = "CONDITIONAL_6GB_ONLY"
    else:
        decision = "GO_TO_ANDROID_PROFILING"
    return {"checks": checks, "decision": decision}
