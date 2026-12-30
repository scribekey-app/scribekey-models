"""Shared ASR scoring, entity matching, bootstrap CI, and hallucination detection helpers."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from _common.fleurs import CER_LANGS

N_BOOT = 10_000
HINTS_COUNT = 30
PUNCT_RE = re.compile(r"[.,!?;:，。！？；：、¿¡]")

_BASE_TAG_LANGUAGES: tuple[str, ...] = (
    "english",
    "chinese",
    "cantonese",
    "arabic",
    "japanese",
    "korean",
)


@lru_cache(maxsize=1)
def _normalizers() -> tuple[Any, Any]:
    from whisper_normalizer.basic import BasicTextNormalizer
    from whisper_normalizer.english import EnglishTextNormalizer

    return EnglishTextNormalizer(), BasicTextNormalizer()


def key(s: str) -> str:
    """Normalize an entity or token to lowercase ASCII alphanumerics."""
    s = unicodedata.normalize("NFKD", s)
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s if not unicodedata.combining(c)).lower())


def spans(hyp: str) -> set[str]:
    """Return normalized 1..4 word concatenated spans from `hyp` for entity matching."""
    words = [key(w) for w in re.split(r"[\s\-/]+", hyp)]
    words = [w for w in words if w]
    return {
        "".join(words[i:j])
        for i in range(len(words))
        for j in range(i + 1, min(i + 5, len(words) + 1))
    }


def boot_rate(num: Any, den: Any, idx: Any) -> Any:
    """Compute bootstrap ratio estimates across resampled index matrix `idx`."""
    import numpy as np

    return num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1.0)


def ci95(samples: Any, scale: float = 100.0) -> list[float]:
    """Return the rounded [2.5%, 97.5%] percentile interval for `samples`."""
    import numpy as np

    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(lo) * scale, 2), round(float(hi) * scale, 2)]


def hint_list(
    row: dict[str, Any], dictionary: Sequence[str], count: int = HINTS_COUNT
) -> list[str]:
    """Deterministically build a `count`-term hotword list seeded by `row['id']`."""
    rng = random.Random(row["id"])
    terms = row.get("terms", [])
    others = [t for t in dictionary if t not in terms]
    return list(terms) + rng.sample(others, count - len(terms))


def has_repetition_loop(text: str) -> bool:
    """Return True if `text` exhibits an autoregressive character, phrase, or word loop."""
    # Strip known CTC silence markers (<sil>) before checking for autoregressive repetition loops.
    t = re.sub(r"<sil>|/sil", " ", text).strip()
    if not t:
        return False
    # 1. Same character or CJK unit repeated >= 6 times (ignoring whitespace/punctuation)
    compact = re.sub(r"[\s,.;:!?，。！？、]+", "", t)
    if re.search(r"(.)\1{5,}", compact):
        return True
    # 2. Same 2..16-char substring repeated >= 4 times consecutively
    if re.search(r"(.{2,16}?)\1{3,}", compact):
        return True
    # 3. Same word repeated >= 5 times consecutively
    return bool(re.search(r"\b(\w+)(?:\s+\1){4,}\b", t, re.IGNORECASE))


def has_language_tag_leak(
    text: str,
    *,
    extra_tokens: Iterable[str] = (),
    extra_languages: Iterable[str] = (),
) -> bool:
    """Return True if `text` leaks language headers, silence markers, or control tokens."""
    t = text.strip()
    if not t:
        return False
    low = t.lower()
    if low.startswith("language ") or "<|" in t or "|>" in t or "<sil>" in low or "/sil" in low:
        return True
    if any(tok.lower() in low for tok in extra_tokens):
        return True
    langs = (*_BASE_TAG_LANGUAGES, *(lang.lower() for lang in extra_languages))
    pattern = r"\b(" + "|".join(re.escape(lang) for lang in langs) + r")\s*[:：]"
    return bool(re.search(pattern, low))


def compute_clip_errors(lang: str, rows: list[dict[str, Any]]) -> tuple[Any, Any]:
    """Compute per-clip edit counts and reference unit counts (characters for CER, words for WER)."""
    import jiwer
    import numpy as np

    en_norm, basic_norm = _normalizers()
    norm = en_norm if lang == "en" else basic_norm
    errs, units = [], []
    for r in rows:
        ref = norm(r["ref"])
        hyp = norm(r["hyp"])
        if lang in CER_LANGS:
            ref_c = "".join(ref.split())
            hyp_c = "".join(hyp.split())
            if not ref_c:
                errs.append(0.0)
                units.append(0.0)
                continue
            m = jiwer.process_characters(ref_c, hyp_c or "")
            errs.append(float(m.substitutions + m.deletions + m.insertions))
            units.append(float(len(ref_c)))
        else:
            if not ref.strip():
                errs.append(0.0)
                units.append(0.0)
                continue
            m = jiwer.process_words(ref, hyp or "<empty>")
            errs.append(float(m.substitutions + m.deletions + m.insertions))
            units.append(float(len(ref.split())))
    return np.array(errs, dtype=float), np.array(units, dtype=float)


def score_language(
    language: str,
    refs: list[str],
    hyps: list[str],
    *,
    include_samples: bool = False,
) -> dict[str, object]:
    """Compute corpus WER/CER, empty-clip dropout rate, and punctuation density for one language."""
    import jiwer

    en_norm, basic_norm = _normalizers()
    norm = en_norm if language == "en" else basic_norm
    pairs = [(norm(r), norm(h)) for r, h in zip(refs, hyps, strict=True)]
    if language in CER_LANGS:
        pairs = [("".join(r.split()), "".join(h.split())) for r, h in pairs]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    r_list, h_list = zip(*pairs, strict=True)
    metric = "cer" if language in CER_LANGS else "wer"
    err = (
        jiwer.cer(list(r_list), list(h_list))
        if metric == "cer"
        else jiwer.wer(list(r_list), list(h_list))
    )

    empty_clips = sum(1 for h in hyps if not h.strip())
    punct_clips = sum(1 for h in hyps if PUNCT_RE.search(h))
    total_chars = sum(len(h) for h in hyps)
    total_punct = sum(len(PUNCT_RE.findall(h)) for h in hyps)
    ref_punct_clips = sum(1 for r in refs if PUNCT_RE.search(r))

    out: dict[str, object] = {
        "metric": metric,
        "errorPercent": round(err * 100, 2),
        "scoredClips": len(pairs),
        "emptyClips": empty_clips,
        "emptyClipRate": round(empty_clips / max(len(hyps), 1) * 100, 2),
        "punctuationClipRate": round(punct_clips / max(len(hyps), 1) * 100, 2),
        "refPunctuationClipRate": round(ref_punct_clips / max(len(refs), 1) * 100, 2),
        "punctuationPer100Chars": round(total_punct / max(total_chars, 1) * 100, 2),
    }
    if include_samples:
        out["sampleTranscripts"] = [h for h in hyps if h.strip()][:3]
    return out


def score_fleurs(
    out_dir: Path,
    fleurs_ref_dir: Path,
    *,
    all_langs: Sequence[str],
    seed: int = 20261219,
    tag_leak_fn: Callable[[str], bool] = has_language_tag_leak,
) -> dict[str, Any]:
    """Score FLEURS JSONL outputs with paired 95% bootstrap CIs against catalogue baselines."""
    import numpy as np

    rng = np.random.default_rng(seed)
    fleurs_dir = out_dir / "fleurs"
    by_lang: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for path in sorted(fleurs_dir.glob("*.jsonl")):
        model, lang = path.name[: -len(".jsonl")].rsplit(".", 1)
        rows = [json.loads(line) for line in path.open()]
        by_lang.setdefault(lang, {})[model] = rows

    full_refs: dict[str, Any] = {}
    for mid in ("sensevoice-small", "qwen3-asr-0.6b"):
        p = fleurs_ref_dir / f"{mid}.json"
        if p.exists():
            full_refs[mid] = json.loads(p.read_text()).get("languages", {})

    summary: dict[str, Any] = {}
    for lang in all_langs:
        models_map = by_lang.get(lang, {})
        if not models_map:
            continue
        first_rows = next(iter(models_map.values()))
        clip_ids = [r["id"] for r in first_rows]
        n = len(clip_ids)
        idx = rng.integers(0, n, size=(N_BOOT, n))

        per_model: dict[str, Any] = {}
        boots: dict[str, tuple[Any, float]] = {}
        for model, rows in sorted(models_map.items()):
            row_by_id = {r["id"]: r for r in rows}
            aligned = [row_by_id[cid] for cid in clip_ids if cid in row_by_id]
            if len(aligned) != n:
                continue
            errs, units = compute_clip_errors(lang, aligned)
            rate = float(errs.sum() / max(units.sum(), 1.0)) * 100.0
            b = boot_rate(errs, units, idx)
            boots[model] = (b, rate)
            audio_s = sum(r["seconds"] for r in aligned)
            decode_s = sum(r["decodeSeconds"] for r in aligned)
            entry: dict[str, Any] = {
                "metric": "cer" if lang in CER_LANGS else "wer",
                "clips": n,
                "audioSeconds": round(audio_s, 1),
                "errorPercent": round(rate, 2),
                "ci95": ci95(b),
                "realTimeFactor": round(audio_s / max(decode_s, 1e-6), 2),
                "loopClips": sum(1 for r in aligned if has_repetition_loop(r["hyp"])),
                "langTagLeakClips": sum(1 for r in aligned if tag_leak_fn(r["hyp"])),
            }
            if model in full_refs and lang in full_refs[model]:
                entry["catalogueFullSplitErrorPercent"] = full_refs[model][lang]["errorPercent"]
                entry["catalogueFullSplitClips"] = full_refs[model][lang]["clips"]
            per_model[model] = entry

        for model, entry in per_model.items():
            for base in ("sensevoice-small", "qwen3-asr-0.6b"):
                if base in boots and model != base:
                    diff_b = boots[model][0] - boots[base][0]
                    diff_pt = round(boots[model][1] - boots[base][1], 2)
                    diff_ci = ci95(diff_b)
                    sig = (diff_ci[0] > 0) or (diff_ci[1] < 0)
                    tag = "VsSenseVoice" if base == "sensevoice-small" else "VsQwen3"
                    entry[f"diff{tag}"] = diff_pt
                    entry[f"diff{tag}Ci95"] = diff_ci
                    entry[f"diff{tag}Significant"] = sig
        summary[lang] = per_model
    return summary


def score_entities(
    out_dir: Path,
    *,
    seed: int = 20261220,
    tag_leak_fn: Callable[[str], bool] = has_language_tag_leak,
) -> dict[str, Any]:
    """Score synthetic entity JSONL outputs with 95% bootstrap CIs and unsaid-hint counts."""
    import numpy as np

    rng = np.random.default_rng(seed)
    ent_dir = out_dir / "entities"
    results: dict[str, Any] = {}
    for path in sorted(ent_dir.glob("*.entities.jsonl")):
        run = path.name[: -len(".entities.jsonl")]
        rows = [json.loads(line) for line in path.open()]
        if not rows:
            continue
        n = len(rows)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        errs, words = compute_clip_errors("en", rows)
        hits = np.array(
            [sum(key(t) in spans(r["hyp"]) for t in r["terms"]) for r in rows], dtype=float
        )
        ents = np.array([len(r["terms"]) for r in rows], dtype=float)
        unsaid = sum(
            sum(key(h) in spans(r["hyp"]) for h in r.get("hints", []) if h not in r["terms"])
            for r in rows
        )
        audio_s = sum(r["seconds"] for r in rows)
        decode_s = sum(r["decodeSeconds"] for r in rows)
        wer_b = boot_rate(errs, words, idx)
        em_b = boot_rate(hits, ents, idx)
        results[run] = {
            "clips": n,
            "entities": int(ents.sum()),
            "werPercent": round(float(errs.sum() / max(words.sum(), 1.0)) * 100.0, 2),
            "werCi95": ci95(wer_b),
            "entityMatchPercent": round(float(hits.sum() / max(ents.sum(), 1.0)) * 100.0, 2),
            "entityMatchCi95": ci95(em_b),
            "unsaidHintTermsWritten": int(unsaid) if "+hints" in run else None,
            "realTimeFactor": round(audio_s / max(decode_s, 1e-6), 2),
            "loopClips": sum(1 for r in rows if has_repetition_loop(r["hyp"])),
            "langTagLeakClips": sum(1 for r in rows if tag_leak_fn(r["hyp"])),
        }
    return results


def score_stress(
    out_dir: Path,
    *,
    tag_leak_fn: Callable[[str], bool] = has_language_tag_leak,
    include_digits_probes: bool = False,
) -> dict[str, Any]:
    """Score silence, 5 dB babble-noise, and optional digits-probe stress JSONL outputs."""
    _, basic_norm = _normalizers()
    stress_dir = out_dir / "stress"
    results: dict[str, Any] = {}
    for path in sorted(stress_dir.glob("*.stress.jsonl")):
        model = path.name[: -len(".stress.jsonl")]
        rows = [json.loads(line) for line in path.open()]
        sil = [r for r in rows if r["condition"] == "silence"]
        bab = [r for r in rows if r["condition"] == "babble5db"]

        sil_phantom = [r for r in sil if basic_norm(r["hyp"]).strip()]
        sil_loops = [r for r in sil if has_repetition_loop(r["hyp"])]
        sil_tags = [r for r in sil if tag_leak_fn(r["hyp"])]

        bab_loops = [r for r in bab if has_repetition_loop(r["hyp"])]
        bab_tags = [r for r in bab if tag_leak_fn(r["hyp"])]
        bab_by_lang: dict[str, Any] = {}
        for lang in sorted({r["lang"] for r in bab}):
            lrows = [r for r in bab if r["lang"] == lang]
            errs, units = compute_clip_errors(lang, lrows)
            bab_by_lang[lang] = {
                "clips": len(lrows),
                "metric": "cer" if lang in CER_LANGS else "wer",
                "errorPercent": round(float(errs.sum() / max(units.sum(), 1.0)) * 100.0, 2),
            }

        entry: dict[str, Any] = {
            "silenceClips": len(sil),
            "silencePhantomCount": len(sil_phantom),
            "silencePhantomRatePercent": round(100.0 * len(sil_phantom) / max(len(sil), 1), 2),
            "silenceLoopCount": len(sil_loops),
            "silenceLangTagLeaks": len(sil_tags),
            "silenceExamples": [{"id": r["id"], "hyp": r["hyp"][:120]} for r in sil_phantom[:3]],
            "babbleClips": len(bab),
            "babbleLoopCount": len(bab_loops),
            "babbleLoopRatePercent": round(100.0 * len(bab_loops) / max(len(bab), 1), 2),
            "babbleLangTagLeaks": len(bab_tags),
            "babbleByLanguage": bab_by_lang,
        }
        if include_digits_probes:
            dig = [r for r in rows if r["condition"] == "digits_probe"]
            dig_leaks = [
                r
                for r in dig
                if any(
                    tok in r["hyp"].lower()
                    for tok in (
                        "<digits>",
                        "<nodigits>",
                        "<filler>",
                        "<nofiller>",
                        "<verbatim>",
                        "<|",
                    )
                )
            ]
            dig_expected = sum(len(r.get("expectedDigits", [])) for r in dig)
            dig_matched = sum(
                sum(1 for d in r.get("expectedDigits", []) if d in re.sub(r"[,.:$]", "", r["hyp"]))
                for r in dig
            )
            entry.update(
                {
                    "digitsProbeClips": len(dig),
                    "digitsControlTokenLeaks": len(dig_leaks),
                    "digitsMatched": dig_matched,
                    "digitsExpected": dig_expected,
                    "digitsExamples": [{"id": r["id"], "hyp": r["hyp"][:140]} for r in dig],
                }
            )
        results[model] = entry
    return results
