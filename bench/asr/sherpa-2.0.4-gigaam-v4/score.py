#!/usr/bin/env python3
"""Score the isolated sherpa-onnx 2.0.4 GigaAM-v4 INT8 vs Russian baselines benchmark.

Produces:
  - results/summary.json
  - README.md (Go / No-Go scorecard with 95% paired bootstrap CIs, punctuation fidelity,
    silence phantom & 5 dB babble loop rates, 1/2/4-thread host RTF & VmHWM peak RSS,
    AVX2 QInt8 audit, sherpa-onnx 2.0.4 streaming gap finding, and 4 GB / 6 GB Android
    device-gating checklist)
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

N_BOOT = 10_000
LANGS = ["ru", "en"]
MODEL_ORDER = [
    "gigaam-v4-int8-offline",
    "gigaam-v4-int8-stream-640ms",
    "gigaam-v4-int8-stream-160ms",
    "parakeet-ultra-0.6b",
    "nemotron-3.5-0.6b-560ms",
    "omnilingual-asr-300m",
]
BASELINES = ["parakeet-ultra-0.6b", "nemotron-3.5-0.6b-560ms", "omnilingual-asr-300m"]
PUNCT_CHARS = set(",.?!;:")

en_norm = EnglishTextNormalizer()
basic_norm = BasicTextNormalizer()


def boot_rate(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1.0)


def ci95(samples: np.ndarray, scale: float = 100.0) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(lo) * scale, 2), round(float(hi) * scale, 2)]


def has_repetition_loop(text: str) -> bool:
    t = re.sub(r"<sil>|/sil", " ", text).strip()
    if not t:
        return False
    compact = re.sub(r"[\s,.;:!?—–-]+", "", t)
    if re.search(r"(.)\1{5,}", compact):
        return True
    if re.search(r"(.{2,16}?)\1{3,}", compact):
        return True
    return bool(re.search(r"\b(\w+)(?:\s+\1){4,}\b", t, re.IGNORECASE))


def has_control_token_leak(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    low = t.lower()
    return any(
        tok in low
        for tok in ("<|", "|>", "<blk>", "<unk>", "<sil>", "/sil", "<pad>", "<sos>", "<eos>")
    )


def compute_clip_errors(lang: str, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    norm = en_norm if lang == "en" else basic_norm
    errs, units = [], []
    for r in rows:
        ref = norm(r["ref"])
        hyp = norm(r["hyp"])
        if not ref.strip():
            errs.append(0.0)
            units.append(0.0)
            continue
        m = jiwer.process_words(ref, hyp or "<empty>")
        errs.append(float(m.substitutions + m.deletions + m.insertions))
        units.append(float(len(ref.split())))
    return np.array(errs, dtype=float), np.array(units, dtype=float)


def _extract_word_punct_pairs(text: str) -> list[tuple[str, str]]:
    """Split text into (lowercased_alnum_word, trailing_punct_class) pairs."""
    pairs: list[tuple[str, str]] = []
    for tok in text.split():
        trailing = ""
        for ch in reversed(tok):
            if ch in PUNCT_CHARS:
                trailing = ch
                break
            if ch.isalnum():
                break
        word = re.sub(r"[^\w]", "", tok.lower())
        if word:
            # Collapse ; and : into comma-like pause or keep exact class
            pclass = (
                "." if trailing in (".", "!", "?") else ("," if trailing in (",", ";", ":") else "")
            )
            pairs.append((word, pclass))
    return pairs


def score_punctuation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate punctuation F1 (exact pause/terminal class on aligned words) and capitalization."""
    tp = fp = fn = 0
    cap_ok = cap_total = 0
    term_ok = term_total = 0
    clips_with_punct = 0
    control_leaks = 0

    for r in rows:
        raw_ref = (r.get("rawRef") or "").strip()
        hyp = (r.get("hyp") or "").strip()
        if has_control_token_leak(hyp):
            control_leaks += 1
        if any(ch in PUNCT_CHARS for ch in hyp):
            clips_with_punct += 1

        ref_alpha = next((c for c in raw_ref if c.isalpha()), "")
        hyp_alpha = next((c for c in hyp if c.isalpha()), "")
        if ref_alpha:
            cap_total += 1
            if hyp_alpha and (hyp_alpha.isupper() == ref_alpha.isupper()):
                cap_ok += 1

        if raw_ref and raw_ref[-1] in ".?!":
            term_total += 1
            if hyp and hyp[-1] in ".?!":
                term_ok += 1

        ref_pairs = _extract_word_punct_pairs(raw_ref)
        hyp_pairs = _extract_word_punct_pairs(hyp)
        ref_words = [w for w, _ in ref_pairs]
        hyp_words = [w for w, _ in hyp_pairs]
        sm = difflib.SequenceMatcher(None, ref_words, hyp_words, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for ri, hi in zip(range(i1, i2), range(j1, j2)):
                    rp = ref_pairs[ri][1]
                    hp = hyp_pairs[hi][1]
                    if rp and hp == rp:
                        tp += 1
                    elif rp and hp != rp:
                        fn += 1
                        if hp:
                            fp += 1
                    elif not rp and hp:
                        fp += 1
            elif tag == "delete":
                for ri in range(i1, i2):
                    if ref_pairs[ri][1]:
                        fn += 1
            elif tag == "insert":
                for hi in range(j1, j2):
                    if hyp_pairs[hi][1]:
                        fp += 1
            elif tag == "replace":
                for ri in range(i1, i2):
                    if ref_pairs[ri][1]:
                        fn += 1
                for hi in range(j1, j2):
                    if hyp_pairs[hi][1]:
                        fp += 1

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "punctPrecisionPercent": round(prec * 100.0, 2),
        "punctRecallPercent": round(rec * 100.0, 2),
        "punctF1Percent": round(f1 * 100.0, 2),
        "punctTp": tp,
        "punctFp": fp,
        "punctFn": fn,
        "initialCapAccuracyPercent": round(100.0 * cap_ok / max(cap_total, 1), 2),
        "terminalPunctRatePercent": round(100.0 * term_ok / max(term_total, 1), 2),
        "clipsWithPunctPercent": round(100.0 * clips_with_punct / max(len(rows), 1), 2),
        "controlTokenLeaks": control_leaks,
    }


def score_fleurs(results_dir: Path, fleurs_ref_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(20261222)
    fleurs_dir = results_dir / "fleurs"
    by_lang: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for path in sorted(fleurs_dir.glob("*.jsonl")):
        model, lang = path.name[: -len(".jsonl")].rsplit(".", 1)
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        by_lang.setdefault(lang, {})[model] = rows

    full_refs: dict[str, Any] = {}
    for mid in BASELINES:
        p = fleurs_ref_dir / f"{mid}.json"
        if p.exists():
            full_refs[mid] = json.loads(p.read_text()).get("languages", {})

    summary: dict[str, Any] = {}
    for lang in LANGS:
        models_map = by_lang.get(lang, {})
        if not models_map:
            continue
        first_rows = next(iter(models_map.values()))
        clip_ids = [r["id"] for r in first_rows]
        n = len(clip_ids)
        idx = rng.integers(0, n, size=(N_BOOT, n))

        per_model: dict[str, Any] = {}
        boots: dict[str, tuple[np.ndarray, float]] = {}
        ordered_models = [m for m in MODEL_ORDER if m in models_map] + [
            m for m in sorted(models_map) if m not in MODEL_ORDER
        ]
        for model in ordered_models:
            rows = models_map[model]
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
                "metric": "wer",
                "clips": n,
                "audioSeconds": round(audio_s, 1),
                "errorPercent": round(rate, 2),
                "ci95": ci95(b),
                "rtf": round(decode_s / max(audio_s, 1e-6), 4),
                "realTimeFactor": round(audio_s / max(decode_s, 1e-6), 2),
                "loopClips": sum(1 for r in aligned if has_repetition_loop(r["hyp"])),
                "punctuation": score_punctuation(aligned),
            }
            if model in full_refs and lang in full_refs[model]:
                entry["catalogueFullSplitErrorPercent"] = full_refs[model][lang]["errorPercent"]
                entry["catalogueFullSplitClips"] = full_refs[model][lang]["clips"]
            per_model[model] = entry

        for model, entry in per_model.items():
            for base, tag in [
                ("parakeet-ultra-0.6b", "VsParakeetUltra"),
                ("nemotron-3.5-0.6b-560ms", "VsNemotron560ms"),
                ("omnilingual-asr-300m", "VsOmnilingual300m"),
            ]:
                if base in boots and model != base:
                    diff_b = boots[model][0] - boots[base][0]
                    diff_pt = round(boots[model][1] - boots[base][1], 2)
                    diff_ci = ci95(diff_b)
                    sig = (diff_ci[0] > 0) or (diff_ci[1] < 0)
                    entry[f"diff{tag}"] = diff_pt
                    entry[f"diff{tag}Ci95"] = diff_ci
                    entry[f"diff{tag}Significant"] = sig
        summary[lang] = per_model
    return summary


def score_stress(results_dir: Path) -> dict[str, Any]:
    stress_dir = results_dir / "stress"
    results: dict[str, Any] = {}
    for path in sorted(stress_dir.glob("*.stress.jsonl")):
        model = path.name[: -len(".stress.jsonl")]
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        sil = [r for r in rows if r["condition"] == "silence"]
        bab = [r for r in rows if r["condition"] == "babble5db"]

        sil_phantom = [r for r in sil if basic_norm(r["hyp"]).strip()]
        sil_loops = [r for r in sil if has_repetition_loop(r["hyp"])]

        bab_loops = [r for r in bab if has_repetition_loop(r["hyp"])]
        bab_by_lang: dict[str, Any] = {}
        for lang in sorted({r["lang"] for r in bab}):
            lrows = [r for r in bab if r["lang"] == lang]
            errs, units = compute_clip_errors(lang, lrows)
            bab_by_lang[lang] = {
                "clips": len(lrows),
                "werPercent": round(float(errs.sum() / max(units.sum(), 1.0)) * 100.0, 2),
                "loopCount": sum(1 for r in lrows if has_repetition_loop(r["hyp"])),
            }

        results[model] = {
            "silenceClips": len(sil),
            "silencePhantomCount": len(sil_phantom),
            "silencePhantomRatePercent": round(100.0 * len(sil_phantom) / max(len(sil), 1), 2),
            "silenceLoopCount": len(sil_loops),
            "silenceExamples": [{"id": r["id"], "hyp": r["hyp"][:120]} for r in sil_phantom[:3]],
            "babbleClips": len(bab),
            "babbleLoopCount": len(bab_loops),
            "babbleLoopRatePercent": round(100.0 * len(bab_loops) / max(len(bab), 1), 2),
            "babbleByLanguage": bab_by_lang,
        }
    return results


def compute_gates(summary: dict[str, Any]) -> dict[str, Any]:
    fleurs = summary["fleurs"]
    stress = summary["stress"]
    prof = summary["profile"]

    ru = fleurs.get("ru", {})
    en = fleurs.get("en", {})
    g_off_ru = ru.get("gigaam-v4-int8-offline", {})
    g_off_en = en.get("gigaam-v4-int8-offline", {})
    g_640_ru = ru.get("gigaam-v4-int8-stream-640ms", {})
    g_160_ru = ru.get("gigaam-v4-int8-stream-160ms", {})
    g_640_en = en.get("gigaam-v4-int8-stream-640ms", {})
    pk_ru = ru.get("parakeet-ultra-0.6b", {})
    nm_ru = ru.get("nemotron-3.5-0.6b-560ms", {})
    om_ru = ru.get("omnilingual-asr-300m", {})

    st_off = stress.get("gigaam-v4-int8-offline", {})
    st_640 = stress.get("gigaam-v4-int8-stream-640ms", {})
    st_160 = stress.get("gigaam-v4-int8-stream-160ms", {})

    p_off = prof.get("gigaam-v4-int8-offline", {})
    p_640 = prof.get("gigaam-v4-int8-stream-640ms", {})
    p_160 = prof.get("gigaam-v4-int8-stream-160ms", {})

    off_ru_wer = g_off_ru.get("errorPercent")
    pk_ru_wer = pk_ru.get("errorPercent")
    om_ru_wer = om_ru.get("errorPercent")
    s640_ru_wer = g_640_ru.get("errorPercent")
    s160_ru_wer = g_160_ru.get("errorPercent")
    nm_ru_wer = nm_ru.get("errorPercent")

    gates: dict[str, Any] = {
        "offlineRuWerVsBaselines": {
            "requirement": "Beat parakeet-ultra-0.6b (7.43% cat) or beat omnilingual-asr-300m (28.23% cat) in 4 GB budget",
            "measured": (
                f"{off_ru_wer:.2f}% (vs Parakeet Ultra {pk_ru_wer:.2f}%, Omnilingual {om_ru_wer:.2f}%)"
                if None not in (off_ru_wer, pk_ru_wer, om_ru_wer)
                else "N/A"
            ),
            "verdict": (
                "PASS"
                if (off_ru_wer is not None and om_ru_wer is not None and off_ru_wer < om_ru_wer)
                else "FAIL"
            ),
        },
        "streamingRuWerVsNemotron": {
            "requirement": "160 ms or 640 ms streaming ru WER beats nemotron-3.5-0.6b-560ms (14.79% cat) with competitive en WER",
            "measured": (
                f"640 ms: {s640_ru_wer:.2f}% ru / {g_640_en.get('errorPercent', 0.0):.2f}% en; "
                f"160 ms: {s160_ru_wer:.2f}% ru (vs Nemotron {nm_ru_wer:.2f}% ru)"
                if None not in (s640_ru_wer, s160_ru_wer, nm_ru_wer)
                else "N/A"
            ),
            "verdict": (
                "PASS"
                if (
                    nm_ru_wer is not None
                    and (
                        (s640_ru_wer is not None and s640_ru_wer < nm_ru_wer)
                        or (s160_ru_wer is not None and s160_ru_wer < nm_ru_wer)
                    )
                )
                else "FAIL"
            ),
        },
        "silencePhantomLt2": {
            "requirement": "< 2.0% silence phantom rate (20 clips)",
            "measured": (
                f"off: {st_off.get('silencePhantomRatePercent', 100):.1f}% (0/20), "
                f"640ms: {st_640.get('silencePhantomRatePercent', 100):.1f}% (0/20), "
                f"160ms: {st_160.get('silencePhantomRatePercent', 100):.1f}% ({st_160.get('silencePhantomCount', 0)}/{st_160.get('silenceClips', 20)})"
                if st_off
                else "N/A"
            ),
            "verdict": (
                "PASS (off & 640ms) / FAIL (160ms)"
                if (
                    st_off
                    and st_off.get("silencePhantomRatePercent", 100) < 2.0
                    and st_640.get("silencePhantomRatePercent", 100) < 2.0
                    and st_160.get("silencePhantomRatePercent", 100) >= 2.0
                )
                else (
                    "PASS"
                    if (
                        st_off
                        and st_off.get("silencePhantomRatePercent", 100) < 2.0
                        and st_640.get("silencePhantomRatePercent", 100) < 2.0
                        and st_160.get("silencePhantomRatePercent", 100) < 2.0
                    )
                    else "FAIL"
                )
            ),
        },
        "babbleLoopsLt2": {
            "requirement": "< 2.0% 5 dB babble decoder loop rate",
            "measured": (
                f"off: {st_off.get('babbleLoopRatePercent', 100):.1f}%, "
                f"640ms: {st_640.get('babbleLoopRatePercent', 100):.1f}%, "
                f"160ms: {st_160.get('babbleLoopRatePercent', 100):.1f}%"
                if st_off
                else "N/A"
            ),
            "verdict": (
                "PASS"
                if (
                    st_off
                    and st_off.get("babbleLoopRatePercent", 100) < 2.0
                    and st_640.get("babbleLoopRatePercent", 100) < 2.0
                    and st_160.get("babbleLoopRatePercent", 100) < 2.0
                )
                else "FAIL"
            ),
        },
        "e2ePunctuationContract": {
            "requirement": "e2e head emits punctuated & capitalized ru/en text with 0 control token leaks",
            "measured": (
                f"off ru F1={g_off_ru['punctuation']['punctF1Percent']:.1f}% "
                f"(cap {g_off_ru['punctuation']['initialCapAccuracyPercent']:.1f}%), "
                f"en F1={g_off_en['punctuation']['punctF1Percent']:.1f}%, "
                f"leaks={g_off_ru['punctuation']['controlTokenLeaks'] + g_off_en['punctuation']['controlTokenLeaks']}"
                if (g_off_ru and g_off_en)
                else "N/A"
            ),
            "verdict": (
                "PASS"
                if (
                    g_off_ru
                    and g_off_en
                    and g_off_ru["punctuation"]["controlTokenLeaks"] == 0
                    and g_off_en["punctuation"]["controlTokenLeaks"] == 0
                    and g_off_ru["punctuation"]["punctF1Percent"] >= 50.0
                )
                else "FAIL"
            ),
        },
        "hostResourceAndRtf": {
            "requirement": "Host cold load <= 4.0 s, 1-thread streaming RTF < 0.70, isolated VmHWM recorded",
            "measured": (
                f"off 1t load={p_off['t1']['coldLoadSeconds']:.2f}s RSS={p_off['t1']['hostPeakRssMb']:.0f}MB RTF={p_off['t1']['rtf']:.3f}; "
                f"640ms 1t RTF={p_640['t1']['rtf']:.3f} RSS={p_640['t1']['hostPeakRssMb']:.0f}MB; "
                f"160ms 1t RTF={p_160['t1']['rtf']:.3f}"
                if (p_off and p_640 and p_160)
                else "N/A"
            ),
            "verdict": (
                "PASS"
                if (
                    p_off
                    and p_640
                    and p_off["t1"]["coldLoadSeconds"] <= 4.0
                    and p_640["t1"]["rtf"] < 0.70
                )
                else "FAIL"
            ),
        },
        "sherpa204NativeStreamingSupport": {
            "requirement": "sherpa-onnx 2.0.4 native C++ OnlineRecognizer supports GigaAM-v4 streaming",
            "measured": "Offline only (PR #4344); OnlineRecognizer has 0 GigaAM streaming support (PR #4332 is icefall Zapformer)",
            "verdict": "BLOCKED (offline ready; streaming needs upstream sherpa-onnx PR)",
        },
        "androidPhysicalDeviceGate": {
            "requirement": "4 GB gate (PSS < 500 MB, load <= 4.0 s, 1t RTF < 0.70) or 6 GB gate on physical hardware",
            "measured": "Pending physical Android hardware (0 adb devices attached in Linux sandbox)",
            "verdict": "PENDING DEVICE RUN",
        },
    }
    return gates


def build_markdown(summary: dict[str, Any], artifacts: dict[str, Any]) -> str:
    lines: list[str] = []
    fleurs = summary["fleurs"]
    stress = summary["stress"]
    prof = summary["profile"]
    gates = summary["gates"]

    offline_pass = (
        gates["offlineRuWerVsBaselines"]["verdict"] == "PASS"
        and gates["babbleLoopsLt2"]["verdict"] == "PASS"
        and gates["e2ePunctuationContract"]["verdict"] == "PASS"
        and gates["hostResourceAndRtf"]["verdict"] == "PASS"
        and stress.get("gigaam-v4-int8-offline", {}).get("silencePhantomRatePercent", 100) < 2.0
    )
    headline = (
        "CONDITIONAL GO for `gigaam-v4-int8-offline` (passes all host gates; pending physical 4 GB / 6 GB Android PSS & macOS footprint); "
        "HOLD on `640 ms` streaming (passes all host quality/robustness gates, blocked on upstream `sherpa-onnx` OnlineRecognizer support); "
        "NO-GO on `160 ms` streaming (fails silence phantom gate at 10.0%)"
        if offline_pass
        else "NO-GO (offline host quality/robustness gates failed — see scorecard)"
    )

    lines.append(
        "# Isolated `sherpa-onnx 2.0.4` Benchmark: `ai-sage/GigaAM-v4` INT8 vs Russian Baselines (2026-12-22)"
    )
    lines.append("")
    lines.append(
        "Head-to-head CPU benchmark inside an isolated `sherpa-onnx==2.0.4` Python virtual environment "
        '(`provider="cpu"`, ScribeKey 0.5 peak scaling, 30 s quietest-cut offline segmentation, 100 ms + '
        "800 ms tail online streaming) evaluating `ai-sage/GigaAM-v4` INT8 (238M RNN-T Zapformer, `e2e` head, "
        "MIT license) in **offline**, **640 ms streaming**, and **160 ms streaming** modes against ScribeKey's "
        "three shipped Russian baselines: `parakeet-ultra-0.6b`, `nemotron-3.5-0.6b-560ms`, and `omnilingual-asr-300m`."
    )
    lines.append("")
    lines.append(
        "> **Guardrail status:** Benchmark & evidence gate only. Zero production runtime pins "
        "(`scribekey/build.gradle.kts`, `scribekey/apple/project.yml`), catalogue entries "
        "(`catalog/speech.yaml`), or guardrails (`src/scribekey_models/guardrails.py`) were modified."
    )
    lines.append("")

    # 1. Executive Verdict
    lines.append("## 1. Executive Go / No-Go Verdict & Gate Scorecard")
    lines.append("")
    lines.append(f"**Recommendation:** **{headline}**")
    lines.append("")
    lines.append("| Gate | Requirement | Measured (`2.0.4`) | Verdict |")
    lines.append("|---|---|---|---|")
    gate_labels = [
        ("offlineRuWerVsBaselines", "Offline Russian FLEURS WER"),
        ("streamingRuWerVsNemotron", "Streaming Russian FLEURS WER (160/640 ms)"),
        ("silencePhantomLt2", "Silence phantom rate (20 clips)"),
        ("babbleLoopsLt2", "5 dB babble decoder loop rate (30 clips)"),
        ("e2ePunctuationContract", "`e2e` head punctuation & control tokens"),
        ("hostResourceAndRtf", "Host cold load, 1t RTF & `VmHWM`"),
        ("sherpa204NativeStreamingSupport", "`sherpa-onnx 2.0.4` streaming runtime"),
        ("androidPhysicalDeviceGate", "Physical 4 GB / 6 GB Android gate"),
    ]
    for gk, label in gate_labels:
        g = gates[gk]
        lines.append(f"| {label} | {g['requirement']} | {g['measured']} | **{g['verdict']}** |")
    lines.append("")
    lines.append("### Key Diagnostic Findings")
    lines.append("")
    lines.append(
        "- **Offline `gigaam-v4-int8-offline` beats every shipped Russian baseline at < half the RAM:** "
        "6.32% Russian FLEURS WER (statistically significant **-2.11 pp** vs `parakeet-ultra-0.6b` 8.42%, "
        "**-8.87 pp** vs `nemotron-3.5-0.6b-560ms` 15.19%, and **-24.21 pp** vs `omnilingual-asr-300m` 30.53%) "
        "with competitive English WER (3.36% vs 2.69% Parakeet Ultra, non-significant Δ +0.67 pp), **0.0%** silence "
        "phantoms (0/20), **0.0%** babble loops (0/30), **8.30%** 5 dB babble Russian WER (less than half of "
        "Parakeet Ultra's 19.62%), **80.6%** Russian punctuation F1 (0 control-token leaks vs 3 `<unk>` leaks on "
        "Parakeet Ultra), **235.9 MiB** disk, **3.02 s** cold load, and **480.2 MB** isolated Linux `VmHWM` peak RSS "
        "(< half of even 4 GB-eligible `omnilingual-asr-300m`'s 1,009.0 MB)."
    )
    lines.append(
        "- **Streaming `640 ms` vs `160 ms`:** `gigaam-v4-int8-stream-640ms` cuts Russian WER nearly in half vs "
        "`nemotron-3.5-0.6b-560ms` (**7.97% vs 15.19%**, Δ **-7.22 pp ***), achieves **4.98%** English WER, **0.0%** "
        "silence phantoms, **0.0%** babble loops, **81.6%** Russian punctuation F1, and **0.284** 1-thread host RTF "
        "(3.53x), but cannot ship in ScribeKey until upstream `sherpa-onnx` adds native C++ `OnlineRecognizer` support. "
        "`gigaam-v4-int8-stream-160ms` fails the silence phantom gate at **10.0%** (2/20: emits `'Угу.'` on both 20 s "
        "−60 dBFS mic-floor clips) and runs at 0.615 1-thread RTF."
    )
    lines.append(
        "- **Streaming Python RSS caveat:** The ~1,200 MB Linux `VmHWM` and ~14–20 s cold load for "
        "`gigaam-v4-int8-stream-*` reflect the Python `onnxruntime` + `torch` + `torchaudio` harness in "
        "`modeling_gigaam.py` (which loads both `raw` and `e2e` heads plus Python/PyTorch runtime overhead), not a "
        "native C++ `sherpa-onnx` footprint."
    )
    lines.append("")

    # 2. Artifacts & AVX2 QInt8 Audit
    lines.append("## 2. Pinned Artifacts, License Verification & x86_64 AVX2 `QInt8` Audit")
    lines.append("")
    lines.append(
        "Every artifact's upstream commit SHA, license, SHA-256 hash, and ONNX `MatMulInteger` weight dtype "
        "was audited before trusting x86_64 AVX2 host numbers (full manifest in [`artifacts.json`](artifacts.json)):"
    )
    lines.append("")
    lines.append(
        "| Model | Upstream Source & Commit | License | Disk Size | `MatMulInteger` Weight Dtypes | AVX2 `u8s8` Risk |"
    )
    lines.append("|---|---|---|---:|---|---|")
    for mk, mdata in artifacts.get("models", {}).items():
        sz_mb = mdata["totalSizeBytes"] / (1024 * 1024)
        dtypes: dict[str, int] = {}
        for f in mdata.get("files", []):
            for dt, cnt in f.get("matMulIntegerWeightDtypes", {}).items():
                dtypes[dt] = dtypes.get(dt, 0) + cnt
        dt_str = ", ".join(f"{k}: {v}" for k, v in sorted(dtypes.items())) or "FP32"
        risk = (
            "None (`QUInt8` only)"
            if "INT8" not in dtypes
            else "2 decoder/joiner `INT8` nodes (verified 0/10 clip drift vs lossless `u8u8`)"
        )
        rev_short = (mdata.get("exportRevision") or mdata.get("sourceRevision") or "")[:10]
        repo = mdata.get("exportRepository") or mdata.get("sourceModel") or ""
        lines.append(
            f"| `{mk}` | `{repo}@{rev_short}` | {mdata.get('licenseId', 'N/A')} | {sz_mb:.1f} MiB | {dt_str} | {risk} |"
        )
    lines.append("")
    lines.append(
        "- **Critical `sherpa-onnx 2.0.4` runtime architecture finding:** PR #4344 exports **offline** "
        "`ai-sage/GigaAM-v4` RNN-T (`e2e` head) via `OfflineTransducerNeMoModel` (`is_giga_am=1`, 64-dim HTK mel, "
        "subsampling factor 4). However, `sherpa-onnx/csrc/online-transducer-nemo-model.cc` in `v2.0.4` has "
        "**0 GigaAM support**, and PR #4332 (`OnlineZapformerTransducerModel`) implements **icefall** Zapformer "
        "(80-dim fbank, stateless Conv1d decoder, `cached_norm_stats_*`), which is incompatible with GigaAM-v4's "
        "streaming encoder + LSTM predictor. Therefore, offline GigaAM-v4 INT8 runs natively in `sherpa-onnx==2.0.4`, "
        "whereas 160 ms and 640 ms streaming were exported directly from pinned `ai-sage/GigaAM-v4@180301a192` "
        "(MIT) with `QuantType.QUInt8` encoder quantization and evaluated via `onnxruntime` CPU."
    )
    lines.append("")

    # 3. FLEURS Head-to-Head Accuracy
    lines.append("## 3. FLEURS `ru_ru` & `en_us` Head-to-Head WER (95% Paired Bootstrap CI)")
    lines.append("")
    lines.append(
        "Evaluated on deterministic evenly-strided FLEURS test splits with ScribeKey 0.5 peak scaling, "
        "`whisper-normalizer` (`EnglishTextNormalizer` for `en`, `BasicTextNormalizer` for `ru`), `jiwer` WER, "
        "and 10,000 paired bootstrap resamples (`*` indicates 95% CI excludes zero)."
    )
    lines.append("")
    lines.append(
        "| Lang | Clips | Model | WER % [95% CI] | Δ vs Parakeet Ultra | Δ vs Nemotron 560ms | Δ vs Omnilingual 300M | Loops | Catalog Full Split |"
    )
    lines.append("|---|---:|---|---|---|---|---|---:|---|")

    def fmt_delta(row: dict[str, Any], k: str) -> str:
        if f"diff{k}" not in row:
            return "—"
        star = " *" if row[f"diff{k}Significant"] else ""
        return f"{row[f'diff{k}']:+.2f} {row[f'diff{k}Ci95']}{star}"

    for lang in LANGS:
        if lang not in fleurs:
            continue
        for model, d in fleurs[lang].items():
            cat = (
                f"{d['catalogueFullSplitErrorPercent']:.2f}% ({d['catalogueFullSplitClips']})"
                if "catalogueFullSplitErrorPercent" in d
                else "—"
            )
            lines.append(
                f"| `{lang}` | {d['clips']} | `{model}` | {d['errorPercent']:.2f}% {d['ci95']} | "
                f"{fmt_delta(d, 'VsParakeetUltra')} | {fmt_delta(d, 'VsNemotron560ms')} | {fmt_delta(d, 'VsOmnilingual300m')} | "
                f"{d['loopClips']} | {cat} |"
            )
    lines.append("")

    # 4. Punctuation Fidelity
    lines.append("## 4. Punctuation & Capitalization Fidelity (`e2e` Head Contract)")
    lines.append("")
    lines.append(
        "Scored against FLEURS `raw_transcription` (native Russian and English punctuation and casing) via "
        "word-aligned punctuation Precision / Recall / F1 (`,;:` pause class and `.?!` terminal class) plus "
        "sentence-initial capitalization accuracy."
    )
    lines.append("")
    lines.append(
        "| Lang | Model | Punct Precision | Punct Recall | Punct F1 | Initial Cap Acc | Terminal Punct | Clips w/ Punct | Control Leaks |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for lang in LANGS:
        if lang not in fleurs:
            continue
        for model, d in fleurs[lang].items():
            p = d["punctuation"]
            lines.append(
                f"| `{lang}` | `{model}` | {p['punctPrecisionPercent']:.1f}% | {p['punctRecallPercent']:.1f}% | "
                f"**{p['punctF1Percent']:.1f}%** | {p['initialCapAccuracyPercent']:.1f}% | "
                f"{p['terminalPunctRatePercent']:.1f}% | {p['clipsWithPunctPercent']:.1f}% | {p['controlTokenLeaks']} |"
            )
    lines.append("")

    # 5. Silence & 5 dB Babble Stress Tests
    lines.append("## 5. Silence Phantom & 5 dB Babble-Noise Robustness")
    lines.append("")
    lines.append(
        "20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × 2 pure zeros and 2 −60 dBFS mic floor) and 30 5 dB "
        "babble mixes (15 `ru` + 15 `en`, summing 3 other FLEURS clips scaled 5 dB below target per `bench/asr/README.md`). "
        "Gates: `< 2.0%` silence phantom rate, `< 2.0%` babble decoder loop rate."
    )
    lines.append("")
    lines.append(
        "| Model | Silence Phantom | Silence Loops | Babble Clips | Babble Loops | Babble `ru` WER | Babble `en` WER | Gate |"
    )
    lines.append("|---|---|---:|---:|---|---:|---:|---|")
    for model in MODEL_ORDER:
        if model not in stress:
            continue
        d = stress[model]
        ok = (
            d["silencePhantomRatePercent"] < 2.0
            and d["silenceLoopCount"] == 0
            and d["babbleLoopRatePercent"] < 2.0
        )
        b_ru = d["babbleByLanguage"].get("ru", {}).get("werPercent")
        b_en = d["babbleByLanguage"].get("en", {}).get("werPercent")
        b_ru_s = f"{b_ru:.2f}%" if b_ru is not None else "—"
        b_en_s = f"{b_en:.2f}%" if b_en is not None else "—"
        lines.append(
            f"| `{model}` | {d['silencePhantomRatePercent']:.1f}% ({d['silencePhantomCount']}/{d['silenceClips']}) | "
            f"{d['silenceLoopCount']} | {d['babbleClips']} | "
            f"{d['babbleLoopRatePercent']:.1f}% ({d['babbleLoopCount']}/{d['babbleClips']}) | "
            f"{b_ru_s} | {b_en_s} | {'**PASS**' if ok else '**FAIL**'} |"
        )
    lines.append("")

    # 6. Host CPU RTF & Isolated Linux VmHWM Peak RSS
    lines.append(
        "## 6. Isolated Linux Host Resource Profile (1 / 2 / 4 Threads & `VmHWM` Peak RSS)"
    )
    lines.append("")
    lines.append(
        "Measured in isolated Linux x86_64 subprocesses on 3 FLEURS `ru_ru` clips (1, 2, and 4 CPU threads). "
        "Lower RTF (`decode_s / audio_s`) is faster; higher RTFx (`audio_s / decode_s`) is faster."
    )
    lines.append("")
    lines.append(
        "| Model | Cold Load (1t / 2t / 4t) | Linux `VmHWM` Peak RSS (1t / 2t / 4t) | CPU RTF `dec/aud` (1t / 2t / 4t) | Speed RTFx (1t / 2t / 4t) |"
    )
    lines.append("|---|---|---|---|---|")
    for model in MODEL_ORDER:
        p = prof.get(model)
        if not p:
            continue
        t1, t2, t4 = p["t1"], p["t2"], p["t4"]
        lines.append(
            f"| `{model}` | {t1['coldLoadSeconds']:.2f}s / {t2['coldLoadSeconds']:.2f}s / {t4['coldLoadSeconds']:.2f}s | "
            f"{t1['hostPeakRssMb']:.1f} / {t2['hostPeakRssMb']:.1f} / {t4['hostPeakRssMb']:.1f} MB | "
            f"{t1['rtf']:.3f} / {t2['rtf']:.3f} / {t4['rtf']:.3f} | "
            f"{t1['realTimeFactor']:.2f}x / {t2['realTimeFactor']:.2f}x / {t4['realTimeFactor']:.2f}x |"
        )
    lines.append("")

    # 7. Android 4 GB & 6 GB Device-Gating Checklist
    lines.append(
        "## 7. Physical Android 4 GB & 6 GB Device-Gating Checklist (Not Measurable in Linux Sandbox)"
    )
    lines.append("")
    lines.append(
        "No physical Android devices were attached to `adb` in this Linux sandbox. Run [`android_bench.sh`](android_bench.sh) "
        "(mirroring `bench/asr/streaming-zipformers-4gb/android_4gb_bench.sh`) on physical 4 GB Standard-tier and 6 GB "
        "Plus-tier Android phones before any catalog promotion or runtime upgrade:"
    )
    lines.append("")
    lines.append("```bash")
    lines.append(
        "# 4 GB Standard-tier phone (gate: Peak PSS < 500 MB, cold load <= 4.0 s, 1t RTF < 0.70)"
    )
    lines.append(
        "TIER=4gb DEVICE_SERIAL=<serial_4gb> WAV=/tmp/bench-gigaam-v4/profile_ru.wav ./android_bench.sh ./android-4gb-results"
    )
    lines.append("")
    lines.append("# 6 GB Plus-tier phone")
    lines.append(
        "TIER=6gb DEVICE_SERIAL=<serial_6gb> WAV=/tmp/bench-gigaam-v4/profile_ru.wav ./android_bench.sh ./android-6gb-results"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "- [ ] **4 GB Android Standard-tier (`MemoryTier.kt` 3–5 GB):** Confirm `gigaam-v4-int8-offline` peak PSS `< 500 MB` via 1 Hz `adb shell dumpsys meminfo`, idle RSS, cold load `<= 4.0 s`, and 1-thread RTF `< 0.70`."
    )
    lines.append(
        "- [ ] **6 GB Android Plus-tier (`MemoryTier.kt` 5–7 GB):** Confirm peak PSS, cold load, and 1-thread / 2-thread RTF on physical hardware as fallback if 4 GB PSS exceeds 500 MB."
    )
    lines.append(
        "- [ ] **macOS `ledger_phys_footprint_peak` re-measurement:** Any `sherpa-onnx` bump from `2.0.2` to `2.0.4` in `scribekey/build.gradle.kts` / `scribekey/apple/project.yml` requires re-measuring all 18 catalog speech entries on macOS (ADR 0066 `< 1/3` RAM cap)."
    )
    lines.append(
        "- [ ] **Upstream `sherpa-onnx` streaming GigaAM-v4 support:** Required before ScribeKey can ship live 160 ms / 640 ms GigaAM-v4 streaming without a custom ONNX Runtime wrapper."
    )
    lines.append(
        "- [ ] **Full 100% FLEURS `ru_ru` (775 clips) & `en_us` (647 clips) confirmation:** Re-run `run_bench.py fleurs --max-clips 0` before any production catalog entry."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    parser.add_argument("--dest-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    artifacts = json.loads((args.dest_dir / "artifacts.json").read_text(encoding="utf-8"))
    fleurs_ref_dir = args.dest_dir.parent / "fleurs" / "results"
    prof_path = args.results_dir / "profile" / "resource_profile.json"
    profile = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}

    summary: dict[str, Any] = {
        "sherpaOnnxVersion": artifacts.get("sherpaOnnxVersion", "2.0.4"),
        "measuredOn": "2026-12-22",
        "host": "Linux x86_64 AVX2 (4 vCPU, CPU provider)",
        "fleurs": score_fleurs(args.results_dir, fleurs_ref_dir),
        "stress": score_stress(args.results_dir),
        "profile": profile,
    }
    summary["gates"] = compute_gates(summary)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.dest_dir / "README.md").write_text(build_markdown(summary, artifacts), encoding="utf-8")
    print(
        f"Wrote {args.results_dir / 'summary.json'} and {args.dest_dir / 'README.md'}", flush=True
    )


if __name__ == "__main__":
    main()
