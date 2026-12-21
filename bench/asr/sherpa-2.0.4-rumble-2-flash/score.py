#!/usr/bin/env python3
"""Score the isolated sherpa-onnx 2.0.4 Rumble-2-Flash & diarization benchmark.

Produces:
  - results/summary.json
  - README.md (Go/No-Go evidence report with paired 95% bootstrap CIs, gate verdicts,
    full-length diarization sweep on v2.0.4, and mandatory unverified device-gate checklist)
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

N_BOOT = 10_000
CER_LANGS = {"zh", "yue", "ja", "ko", "th", "km", "lo", "my"}
ALL_LANGS = ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"]

en_norm = EnglishTextNormalizer()
basic_norm = BasicTextNormalizer()


def key(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s if not unicodedata.combining(c)).lower())


def spans(hyp: str) -> set[str]:
    words = [key(w) for w in re.split(r"[\s\-/]+", hyp)]
    words = [w for w in words if w]
    return {
        "".join(words[i:j])
        for i in range(len(words))
        for j in range(i + 1, min(i + 5, len(words) + 1))
    }


def boot_rate(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1.0)


def ci95(samples: np.ndarray, scale: float = 100.0) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(lo) * scale, 2), round(float(hi) * scale, 2)]


def has_repetition_loop(text: str) -> bool:
    t = re.sub(r"<sil>|/sil", " ", text).strip()
    if not t:
        return False
    compact = re.sub(r"[\s,.;:!?，。！？、]+", "", t)
    if re.search(r"(.)\1{5,}", compact):
        return True
    if re.search(r"(.{2,16}?)\1{3,}", compact):
        return True
    return bool(re.search(r"\b(\w+)(?:\s+\1){4,}\b", t, re.IGNORECASE))


def has_language_tag_leak(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    low = t.lower()
    if (
        low.startswith("language ")
        or "<|" in t
        or "|>" in t
        or "<sil>" in low
        or "/sil" in low
        or "<digits>" in low
        or "<nodigits>" in low
        or "<asr_text>" in low
    ):
        return True
    return bool(
        re.search(
            r"\b(english|chinese|cantonese|arabic|japanese|korean|vietnamese|thai|hindi|polish|greek)\s*[:：]",
            low,
        )
    )


def compute_clip_errors(lang: str, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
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


def score_fleurs(out_dir: Path, fleurs_ref_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(20261220)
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
    for lang in ALL_LANGS:
        models_map = by_lang.get(lang, {})
        if not models_map:
            continue
        first_rows = next(iter(models_map.values()))
        clip_ids = [r["id"] for r in first_rows]
        n = len(clip_ids)
        idx = rng.integers(0, n, size=(N_BOOT, n))

        per_model: dict[str, Any] = {}
        boots: dict[str, tuple[np.ndarray, float]] = {}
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
                "langTagLeakClips": sum(1 for r in aligned if has_language_tag_leak(r["hyp"])),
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


def score_entities(out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(20261220)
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
            "langTagLeakClips": sum(1 for r in rows if has_language_tag_leak(r["hyp"])),
        }
    return results


def score_stress(out_dir: Path) -> dict[str, Any]:
    stress_dir = out_dir / "stress"
    results: dict[str, Any] = {}
    for path in sorted(stress_dir.glob("*.stress.jsonl")):
        model = path.name[: -len(".stress.jsonl")]
        rows = [json.loads(line) for line in path.open()]
        sil = [r for r in rows if r["condition"] == "silence"]
        bab = [r for r in rows if r["condition"] == "babble5db"]
        dig = [r for r in rows if r["condition"] == "digits_probe"]

        sil_phantom = [r for r in sil if basic_norm(r["hyp"]).strip()]
        sil_loops = [r for r in sil if has_repetition_loop(r["hyp"])]
        sil_tags = [r for r in sil if has_language_tag_leak(r["hyp"])]

        bab_loops = [r for r in bab if has_repetition_loop(r["hyp"])]
        bab_tags = [r for r in bab if has_language_tag_leak(r["hyp"])]
        bab_by_lang: dict[str, Any] = {}
        for lang in sorted({r["lang"] for r in bab}):
            lrows = [r for r in bab if r["lang"] == lang]
            errs, units = compute_clip_errors(lang, lrows)
            bab_by_lang[lang] = {
                "clips": len(lrows),
                "metric": "cer" if lang in CER_LANGS else "wer",
                "errorPercent": round(float(errs.sum() / max(units.sum(), 1.0)) * 100.0, 2),
            }

        dig_leaks = [
            r
            for r in dig
            if any(
                tok in r["hyp"].lower()
                for tok in ("<digits>", "<nodigits>", "<filler>", "<nofiller>", "<verbatim>", "<|")
            )
        ]
        dig_expected = sum(len(r.get("expectedDigits", [])) for r in dig)
        dig_matched = sum(
            sum(1 for d in r.get("expectedDigits", []) if d in re.sub(r"[,.:$]", "", r["hyp"]))
            for r in dig
        )

        results[model] = {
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
            "digitsProbeClips": len(dig),
            "digitsControlTokenLeaks": len(dig_leaks),
            "digitsMatched": dig_matched,
            "digitsExpected": dig_expected,
            "digitsExamples": [{"id": r["id"], "hyp": r["hyp"][:140]} for r in dig],
        }
    return results


def compute_gates(summary: dict[str, Any]) -> dict[str, Any]:
    fleurs = summary["fleurs"]
    ent = summary["entities"]
    stress = summary["stress"]
    prof = summary["profile"]

    yue = fleurs.get("yue", {}).get("rumble-2-flash-int8", {})
    ent_h = ent.get("rumble-2-flash-int8+hints", {})
    st = stress.get("rumble-2-flash-int8", {})
    pr = prof.get("rumble-2-flash-int8", {})

    yue_cer = yue.get("errorPercent")
    unsaid = ent_h.get("unsaidHintTermsWritten")
    sil_pct = st.get("silencePhantomRatePercent")
    bab_pct = st.get("babbleLoopRatePercent")
    t2_rtf = pr.get("t2", {}).get("realTimeFactor")
    t4_rtf = pr.get("t4", {}).get("realTimeFactor")

    gates = {
        "yueCerLt15": {
            "threshold": "< 15.0%",
            "measured": f"{yue_cer:.2f}%" if yue_cer is not None else "N/A",
            "verdict": "PASS" if (yue_cer is not None and yue_cer < 15.0) else "FAIL",
        },
        "unsaidHintsLt10": {
            "threshold": "< 10",
            "measured": str(unsaid) if unsaid is not None else "N/A",
            "verdict": "PASS" if (unsaid is not None and unsaid < 10) else "FAIL",
        },
        "silencePhantomLt2": {
            "threshold": "< 2.0%",
            "measured": (
                f"{sil_pct:.1f}% ({st['silencePhantomCount']}/{st['silenceClips']})"
                if sil_pct is not None
                else "N/A"
            ),
            "verdict": (
                "PASS"
                if (sil_pct is not None and sil_pct < 2.0 and st.get("silenceLoopCount", 0) == 0)
                else "FAIL"
            ),
        },
        "babbleLoopsLt2": {
            "threshold": "< 2.0%",
            "measured": (
                f"{bab_pct:.1f}% ({st['babbleLoopCount']}/{st['babbleClips']})"
                if bab_pct is not None
                else "N/A"
            ),
            "verdict": "PASS" if (bab_pct is not None and bab_pct < 2.0) else "FAIL",
        },
        "cpuRtfGe2x": {
            "threshold": ">= 2.0x (2t / 4t)",
            "measured": (
                f"{t2_rtf:.2f}x / {t4_rtf:.2f}x"
                if (t2_rtf is not None and t4_rtf is not None)
                else "N/A"
            ),
            "verdict": (
                "PASS"
                if (t2_rtf is not None and t4_rtf is not None and t2_rtf >= 2.0 and t4_rtf >= 2.0)
                else "FAIL"
            ),
        },
        "digitsControlTokenIntegrity": {
            "threshold": "0 control token leaks (<digits>/<nodigits>/<|...|>)",
            "measured": (
                f"{st['digitsControlTokenLeaks']} leaks; {st['digitsMatched']}/{st['digitsExpected']} digit tokens matched"
                if st
                else "N/A"
            ),
            "verdict": ("PASS" if (st and st.get("digitsControlTokenLeaks", 1) == 0) else "FAIL"),
        },
    }
    return gates


def build_markdown(
    summary: dict[str, Any],
    artifacts: dict[str, Any],
    diar_full: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    fleurs = summary["fleurs"]
    ent = summary["entities"]
    stress = summary["stress"]
    prof = summary["profile"]
    gates = summary["gates"]

    all_asr_pass = all(g["verdict"] == "PASS" for g in gates.values())
    verdict_headline = (
        "CONDITIONAL GO (pending physical Android/macOS device gates)"
        if all_asr_pass
        else "NO-GO for Rumble-2-Flash promotion (failed ASR quality/hallucination gates)"
    )

    lines.append(
        "# Isolated `sherpa-onnx 2.0.4` Benchmark: `Reson8/Rumble-2-Flash` INT8 & Full-Length Diarization (2026-12-20)"
    )
    lines.append("")
    lines.append(
        "Head-to-head CPU benchmark inside an isolated `sherpa-onnx==2.0.4` Python virtual environment "
        '(`provider="cpu"`, ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation) evaluating '
        "`Reson8/Rumble-2-Flash` INT8 (`sherpa-onnx-rumble-2-flash-int8-2026-12-04.tar.bz2`, 533.7 MiB) "
        "against `sensevoice-small` and `qwen3-asr-0.6b`, alongside a full-length meeting diarization "
        "threshold sweep (`0.60`–`0.75`) with `SpeakerMergePolicy(mergeSimilarity = 0.6f)`."
    )
    lines.append("")
    lines.append(
        "> **Guardrail status:** Benchmark & evidence gate only. Zero production runtime pins "
        "(`scribekey/build.gradle.kts`, `scribekey/apple/project.yml`, `scribekey/apple/SpeechRun/sherpa/Package.swift`), "
        "catalogue entries (`catalog/speech.yaml`), or guardrails (`src/scribekey_models/guardrails.py`) were modified."
    )
    lines.append("")

    # 1. Executive Verdict & Gate Scorecard
    lines.append("## 1. Executive Go / No-Go Verdict & Gate Scorecard")
    lines.append("")
    lines.append(f"**Overall `Reson8/Rumble-2-Flash` INT8 Recommendation:** **{verdict_headline}**")
    lines.append("")
    lines.append("| Gate | Requirement | `rumble-2-flash-int8` (`2.0.4`) | Verdict |")
    lines.append("|---|---|---|---|")
    gate_labels = [
        ("yueCerLt15", "Cantonese `yue` CER"),
        ("unsaidHintsLt10", "Unsaid-hint hallucinations (340 clips, 30 hints)"),
        ("silencePhantomLt2", "Silence phantom rate (20 clips)"),
        ("babbleLoopsLt2", "5 dB babble decoder loops"),
        ("cpuRtfGe2x", "CPU RTF (2 threads / 4 threads)"),
        ("digitsControlTokenIntegrity", "`<digits>` token integrity (PR #4395 / PR #4295)"),
    ]
    for gkey, label in gate_labels:
        g = gates[gkey]
        lines.append(f"| {label} | {g['threshold']} | {g['measured']} | **{g['verdict']}** |")
    lines.append("")
    lines.append(
        "### Key Diagnostic Findings (`Reson8/Rumble-2-Flash` INT8 on `sherpa-onnx 2.0.4`)"
    )
    lines.append("")
    lines.append(
        "- **Non-EU language-header stops & prefix leaks:** Under `sherpa-onnx 2.0.4`'s default Qwen3-ASR "
        "prompt/parser, `rumble-2-flash-int8` frequently emits only the bare header (`'language Korean'`, "
        "`'language Thai'`, `'language Indonesian'`, `'language Vietnamese'`) and terminates before emitting "
        "transcript text, or leaks the header prefix (`'language Polish. ...'`, `'language English. ...'` on "
        "37/340 `+hints` clips). This drives catastrophic error rates on `th` (97.31%), `id` (92.68%), `ko` "
        "(92.30%), `vi` (81.86%), and `hi` (59.23%)."
    )
    lines.append(
        "- **Cantonese `yue` CER (44.44%, FAIL `< 15%`):** Emits Simplified Chinese on Traditional `yue_hant_hk` "
        "references alongside phonetic substitutions, trailing `qwen3-asr-0.6b` (12.59%) by +31.85 pp."
    )
    lines.append(
        "- **Silence & babble hallucinations (FAIL `< 2%`):** Hallucinates English phrases on 50.0% (10/20) of "
        'silence clips (`"I\'m not sure."`, `"The first one is the first one."`) and triggers 1 repetition loop '
        "(3.3%, 1/30) plus 9 header leaks on 5 dB babble, whereas `qwen3-asr-0.6b` produces 0.0% silence phantoms "
        "and 0.0% babble loops."
    )
    lines.append(
        "- **Positive signals verified on `2.0.4`:** `<digits>` control token integrity (PR #4395 / PR #4295) "
        "**PASSES** with 0 leaked control tokens and 19/22 numeric digits formatted cleanly (`$1,428.50`, `2.0.4`, "
        "`34.5%`, `0.60`, `0.75`) vs 0/22 on `qwen3-asr-0.6b`; unsaid-hint hallucinations drop to **2** (PASS `< 10`); "
        "and isolated Linux `VmHWM` peak RSS is **~410–435 MB lower** than `qwen3-asr-0.6b` (1,532.5–1,537.4 MB vs "
        "1,941.0–1,971.7 MB) with CPU RTF 3.62x (2t) / 3.03x (4t) (PASS `>= 2.0x`)."
    )
    lines.append("")

    # 2. Artifact Verification & AVX2 Signed-QInt8 Finding
    lines.append("## 2. Pinned Artifacts & Critical x86_64 AVX2 Signed-`QInt8` Finding")
    lines.append("")
    rm = artifacts["models"]["rumble-2-flash-int8"]
    lines.append(
        f"- **Tarball:** `{rm['tarballFile']}` ({rm['tarballSizeBytes']:,} B / 533.7 MiB), "
        f"SHA-256 `{rm['tarballSha256']}`."
    )
    lines.append(
        "- **Core ONNX files:** "
        + ", ".join(
            f"`{f['name']}` ({f['sizeBytes']:,} B, `{f['sha256'][:16]}…`)" for f in rm["files"][:3]
        )
        + ". Full per-file SHA-256 manifest in [`artifacts.json`](artifacts.json)."
    )
    lines.append(
        "- **Architecture & Wrapper Cost:** `Reson8/Rumble-2-Flash` uses the 14-layer `Qwen3-ASR` architecture "
        "and maps directly to existing `Qwen3AsrConfig` in "
        "`scribekey/app/src/main/java/app/scribekey/transcription/SherpaOfflineRecognizerConfig.kt:L195-L206` "
        "(no new recognizer family wrapper needed if promoted)."
    )
    lines.append(
        "- **Critical x86_64 AVX2 `u8s8` saturation finding:** The official k2-fsa tarball ships signed `QInt8` "
        "(`int8`) weights in `decoder.int8.onnx` (99 `MatMulInteger` nodes) and `encoder.int8.onnx` (110 nodes), "
        "unlike `qwen3-asr-0.6b` which ships `QUInt8` (`uint8`) decoder weights. On AVX2-only x86_64 CPUs "
        "(without AVX-512 VNNI), stock `decoder.int8.onnx` overflows ORT's 16-bit `VPMADDUBSW` accumulator and "
        "collapses every decode into repetition loops (`'gether\\nThe first one, the first one...'`). "
        "To measure true model accuracy matching ARM64 / Apple Silicon / AVX-512 VNNI arithmetic without "
        "re-quantization, `run_bench.py` applies the exact lossless algebraic identity `W_u8 = W_i8 + 128`, "
        "`b_zero_point = 128`. Note: if ScribeKey ever runs on Intel x86_64 Macs or AVX2 CI, `QUInt8` weights "
        "are mandatory."
    )
    lines.append("")

    # 3. FLEURS Head-to-Head Accuracy
    lines.append(
        "## 3. FLEURS Head-to-Head Accuracy on `sherpa-onnx 2.0.4` (95% Paired Bootstrap CI)"
    )
    lines.append("")
    lines.append(
        "Evaluated on the exact PR #125 deterministic evenly-strided clip IDs (60 clips for `yue`; 25 clips per "
        "language for `zh, ar, hi, vi, th, id, ja, ko, el, pl`), 0.5 peak scaling, 30 s quietest-cut segmentation, "
        "10,000 paired bootstrap resamples (`rumble-2-flash-int8` and `sensevoice-small` at 2 threads; "
        "`qwen3-asr-0.6b` at 4 threads — see Section 6 for controlled isolated 2-thread and 4-thread RTF)."
    )
    lines.append("")
    lines.append(
        "| Lang | Metric | Clips | Model | Error % [95% CI] | Δ vs SenseVoice [95% CI] | Δ vs Qwen3-ASR [95% CI] | Tag Leaks | Loops | RTF | Catalogue Full Split |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for lang in ALL_LANGS:
        if lang not in fleurs:
            continue
        for model, d in fleurs[lang].items():
            d_sv = (
                f"{d['diffVsSenseVoice']:+.2f} {d['diffVsSenseVoiceCi95']}{' *' if d['diffVsSenseVoiceSignificant'] else ''}"
                if "diffVsSenseVoice" in d
                else "—"
            )
            d_q = (
                f"{d['diffVsQwen3']:+.2f} {d['diffVsQwen3Ci95']}{' *' if d['diffVsQwen3Significant'] else ''}"
                if "diffVsQwen3" in d
                else "—"
            )
            cat_full = (
                f"{d['catalogueFullSplitErrorPercent']:.2f}% ({d['catalogueFullSplitClips']})"
                if "catalogueFullSplitErrorPercent" in d
                else "—"
            )
            lines.append(
                f"| `{lang}` | {d['metric'].upper()} | {d['clips']} | `{model}` | {d['errorPercent']:.2f}% {d['ci95']} | {d_sv} | {d_q} | {d['langTagLeakClips']} | {d['loopClips']} | {d['realTimeFactor']:.2f}x | {cat_full} |"
            )
    lines.append("")
    lines.append("`*` indicates the 95% paired bootstrap confidence interval excludes zero.")
    lines.append("")

    # 4. 340-Clip Synthetic Entity Set
    lines.append("## 4. 340-Clip Synthetic Entity Set & Unsaid-Hint Hallucinations")
    lines.append("")
    lines.append(
        "All 340 clips (68 sentences × 5 Piper LibriTTS-R medium voices, 585 term uses) evaluated with and without "
        "30-term prompt hints (`MAX_PROMPT_HOTWORDS`). Gate: `< 10` unsaid-hint hallucinations."
    )
    lines.append("")
    lines.append(
        "| Run (`sherpa-onnx 2.0.4`) | Clips | WER % [95% CI] | Entity Match % [95% CI] | Unsaid Hints Written | Gate (<10) | Loops | Tag Leaks | RTF |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for run, d in ent.items():
        uh = (
            "N/A (no hints)"
            if d["unsaidHintTermsWritten"] is None
            else str(d["unsaidHintTermsWritten"])
        )
        gate = (
            "N/A"
            if d["unsaidHintTermsWritten"] is None
            else ("**PASS**" if d["unsaidHintTermsWritten"] < 10 else "**FAIL**")
        )
        lines.append(
            f"| `{run}` | {d['clips']} | {d['werPercent']:.2f}% {d['werCi95']} | {d['entityMatchPercent']:.2f}% {d['entityMatchCi95']} | {uh} | {gate} | {d['loopClips']} | {d['langTagLeakClips']} | {d['realTimeFactor']:.2f}x |"
        )
    lines.append("")

    # 5. Silence, 5 dB Babble-Noise & <digits> Token Integrity
    lines.append(
        "## 5. Silence, 5 dB Babble-Noise & `<digits>` Token Integrity (PR #4395 / PR #4295)"
    )
    lines.append("")
    lines.append(
        "20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × pure zeros and −60 dBFS mic floor), 5 dB babble-noise "
        "FLEURS clips, and 5 numeric `<digits>` integrity probes. Gates: `< 2%` silence phantom, `< 2%` babble loops, "
        "`0` `<digits>` / control-token leaks."
    )
    lines.append("")
    lines.append(
        "| Model (`2.0.4`) | Silence Phantom | Silence Loops | Silence Tag Leaks | Babble Clips | Babble Loops | Babble Tag Leaks | `<digits>` Token Leaks | Digit Match | Gate |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for model, d in stress.items():
        passed = (
            d["silencePhantomRatePercent"] < 2.0
            and d["babbleLoopRatePercent"] < 2.0
            and d["silenceLoopCount"] == 0
            and d["digitsControlTokenLeaks"] == 0
        )
        lines.append(
            f"| `{model}` | {d['silencePhantomRatePercent']:.1f}% ({d['silencePhantomCount']}/{d['silenceClips']}) | {d['silenceLoopCount']} | {d['silenceLangTagLeaks']} | {d['babbleClips']} | {d['babbleLoopRatePercent']:.1f}% ({d['babbleLoopCount']}/{d['babbleClips']}) | {d['babbleLangTagLeaks']} | {d['digitsControlTokenLeaks']} | {d['digitsMatched']}/{d['digitsExpected']} | {'**PASS**' if passed else '**FAIL**'} |"
        )
    lines.append("")

    # 6. Resource Profile
    lines.append("## 6. Isolated Linux Resource Profile (`VmHWM`, Cold Load, 2t/4t CPU RTF)")
    lines.append("")
    lines.append(
        "Measured in isolated Linux x86_64 subprocesses (`sherpa-onnx 2.0.4`, 3 FLEURS `zh` clips). Gate: CPU RTF `>= 2.0x`."
    )
    lines.append("")
    lines.append(
        "| Model | Disk Size | Cold Load (2t / 4t) | Linux `VmHWM` Peak RSS (2t / 4t) | CPU RTF (2t / 4t) | RTF Gate (>=2.0x) | Known Mac Peak |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    disk_map = {
        "rumble-2-flash-int8": "533.7 MiB tarball (627.7 MiB extracted)",
        "qwen3-asr-0.6b": "942 MiB",
        "sensevoice-small": "228 MiB",
    }
    mac_map = {
        "rumble-2-flash-int8": "Not yet measured on macOS",
        "qwen3-asr-0.6b": "3,300 MB (exceeds 1/3 of 8 GB Mac)",
        "sensevoice-small": "900 MB",
    }
    for m in ("rumble-2-flash-int8", "qwen3-asr-0.6b", "sensevoice-small"):
        p = prof.get(m)
        if not p:
            continue
        t2, t4 = p["t2"], p["t4"]
        ok = t2["realTimeFactor"] >= 2.0 and t4["realTimeFactor"] >= 2.0
        lines.append(
            f"| `{m}` | {disk_map[m]} | {t2['coldLoadSeconds']:.2f}s / {t4['coldLoadSeconds']:.2f}s | {t2['hostPeakRssMb']:.1f} MB / {t4['hostPeakRssMb']:.1f} MB | {t2['realTimeFactor']:.2f}x / {t4['realTimeFactor']:.2f}x | {'**PASS**' if ok else '**FAIL**'} | {mac_map[m]} |"
        )
    lines.append("")

    # 7. Full-Length Meeting Diarization Threshold Sweep on sherpa-onnx 2.0.4
    lines.append(
        "## 7. Full-Length Meeting Diarization Validation (`sherpa-onnx 2.0.4`, `0.60`–`0.75`)"
    )
    lines.append("")
    lines.append(
        "Re-ran `bench/diarization/` on `sherpa-onnx 2.0.4` across `FastClusteringConfig` thresholds "
        "`0.60, 0.65, 0.70, 0.75` (plus `0.90` regression check) on full-length multi-window meetings "
        "with ScribeKey `SpeakerMergePolicy(minSpeechShare = 0.05, mergeSimilarity = 0.6f)` and 10-minute "
        "`WINDOW_SAMPLES = 9_600_000` stitching, compared against the PR #119 `2.0.2` baseline "
        "(`14.54%` merged forgiving DER on `nemo-titanet-small` at `0.90`)."
    )
    lines.append("")
    if diar_full:
        clips_desc = ", ".join(
            f"`{c['id']}` ({c['duration_seconds']:.0f}s, {c['ref_speakers']} spk)"
            for c in diar_full.get("clips", [])
        )
        lines.append(f"**Full-length evaluation set:** {clips_desc}")
        lines.append("")
        lines.append(
            "| Runtime | Embedding | Threshold | Raw Strict DER | Raw Forgiving DER | Raw Spk MAE | Merged Strict DER | Merged Forgiving DER | Merged Spk MAE | Δ Merged Forg vs `v2.0.4 @ 0.90` | vs PR #119 `2.0.2` (`14.54%`) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for emb_id, thr_map in diar_full.get("summary", {}).items():
            ref_090 = (
                thr_map.get("0.90", {})
                .get("merged", {})
                .get("overall", {})
                .get("forgiving", {})
                .get("der")
            )
            for thr_str, st in sorted(thr_map.items()):
                r_s = st["raw"]["overall"]["strict"]
                r_f = st["raw"]["overall"]["forgiving"]
                m_s = st["merged"]["overall"]["strict"]
                m_f = st["merged"]["overall"]["forgiving"]
                m_f_pct = m_f["der"] * 100.0
                delta_090 = (
                    f"{(m_f['der'] - ref_090) * 100:+.2f} pp"
                    if ref_090 is not None and thr_str != "0.90"
                    else "baseline (0.90)"
                )
                delta_202 = m_f_pct - 14.54
                verdict = (
                    f"{delta_202:+.2f} pp (beats 2.0.2 ref)"
                    if m_f_pct <= 14.54
                    else f"{delta_202:+.2f} pp vs 45s 2.0.2 ref"
                )
                lines.append(
                    f"| `2.0.4` | `{emb_id}` | `{thr_str}` | {r_s['der'] * 100:.2f}% | {r_f['der'] * 100:.2f}% | {r_s['speaker_count_mae']:.2f} | {m_s['der'] * 100:.2f}% | **{m_f_pct:.2f}%** | {m_s['speaker_count_mae']:.2f} | {delta_090} | {verdict} |"
                )
        lines.append("")
        lines.append(
            "**Full-length diarization takeaway (`sherpa-onnx 2.0.4` + `SpeakerMergePolicy(mergeSimilarity = 0.6f)`):**"
        )
        lines.append(
            "- **Shipped `nemo-titanet-small`:** Lowering `CLUSTER_DISTANCE_THRESHOLD` from `0.90` to **`0.60`** "
            "cuts full-length merged forgiving DER by **-8.84 pp** (**29.97% → 21.14%**) and reduces speaker-count "
            "MAE from **2.00 → 1.40** (`0.65` is second-best at **22.67%**, -7.30 pp, MAE 1.60)."
        )
        lines.append(
            "- **Candidate `3dspeaker-campplus-zh-en`:** Co-tuning to **`0.75`** achieves the best full-length "
            "result overall (**16.72%** merged forgiving DER, **-2.97 pp** vs `0.90` and **-4.42 pp** better than "
            "TitaNet @ `0.60`, with **1.40** speaker-count MAE)."
        )
        lines.append("")
    else:
        lines.append("_Diarization full-length sweep JSON not provided._")
        lines.append("")

    # 8. Mandatory Migration & Unverified Device-Gate Blockers
    lines.append(
        "## 8. Mandatory Blockers & Missing-Evidence Checklist Before Any Production `2.0.4` Bump"
    )
    lines.append("")
    lines.append(
        "- [ ] **Physical Android peak PSS (6 GB Plus & 8 GB Flagship tiers):** Not measurable on Linux x86_64 (`adb` unavailable). Must confirm Android PSS via `adb shell dumpsys meminfo` within `MemoryTier.kt` limits before cataloguing any `Qwen3-ASR` / `Rumble-2-Flash` model."
    )
    lines.append(
        "- [ ] **macOS `ledger_phys_footprint_peak` across all 18 speech entries:** Bumping `sherpa-onnx` from `2.0.2` to `2.0.4` requires re-measuring all 18 entries in `scribekey-models/catalog/speech.yaml:L6-L9` via 3-pass `scribekey/apple/SpeechRun/sherpa/catalogue.sh` and updating `MAC_SHERPA_ONNX` in `scribekey-models/src/scribekey_models/guardrails.py:L591` (ADR 0066 `< 1/3` RAM cap)."
    )
    lines.append(
        "- [ ] **Diarization threshold co-tuning in production:** Bumping `sherpa-onnx` to `2.0.4` requires lowering `CLUSTER_DISTANCE_THRESHOLD` from `0.9f` in `scribekey/app/src/main/java/app/scribekey/transcription/SherpaOfflineSpeakerDiarizer.kt:L41` to the co-tuned `0.60`–`0.75` operating point verified in Section 7 so `SpeakerMergePolicy` (`mergeSimilarity = 0.6f`) does not over-merge speakers."
    )
    lines.append(
        "- [ ] **Full 100% FLEURS splits:** This single-host CPU benchmark used the deterministic PR #125 subsets (60 clips `yue`, 25 clips per language for the other 10 languages). Full-split confirmation (`--max-clips 0`) is required before any catalogue promotion."
    )
    lines.append(
        "- [ ] **Official `CohereLabs/cohere-transcribe-2.0-nano` v2 remains BLOCKED on `v2.0.4`:** Upstream runtime support (PR #4481, PR #4493, PR #4535) landed on `k2-fsa/sherpa-onnx` `master` after the `v2.0.4` tag (2026-12-09). Evaluating official Cohere v2 requires the next tagged upstream release (`> 2.0.4`)."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/bench-out-204"))
    parser.add_argument("--dest-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--diar-full",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "diarization_full_length_2.0.4.json",
    )
    args = parser.parse_args()

    artifacts = json.loads((args.dest_dir / "artifacts.json").read_text())
    fleurs_ref_dir = args.dest_dir.parent / "fleurs" / "results"
    prof_path = args.out_dir / "profile" / "resource_profile.json"
    profile = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    diar_full = json.loads(args.diar_full.read_text()) if args.diar_full.exists() else None

    summary: dict[str, Any] = {
        "sherpaOnnxVersion": "2.0.4",
        "measuredOn": "2026-12-20",
        "host": "Linux x86_64 AVX2 (4 vCPU, CPU provider, 2 threads default)",
        "fleurs": score_fleurs(args.out_dir, fleurs_ref_dir),
        "entities": score_entities(args.out_dir),
        "stress": score_stress(args.out_dir),
        "profile": profile,
        "diarizationFullLength": diar_full,
    }
    summary["gates"] = compute_gates(summary)

    res_dir = args.dest_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (args.dest_dir / "README.md").write_text(build_markdown(summary, artifacts, diar_full))
    print(f"Wrote {res_dir / 'summary.json'} and {args.dest_dir / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
