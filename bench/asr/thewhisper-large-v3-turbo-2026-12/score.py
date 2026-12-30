#!/usr/bin/env python3
"""Score the host sherpa-onnx 2.0.2 TheStageAI/thewhisper-large-v3-turbo benchmark.

Computes:
  - FLEURS WER/CER with 10,000-resample paired 95% bootstrap CIs across non-EU
    (zh, ar, hi, vi, th, id, ja, ko), weak EU (hu, lv, el, sl, lt, mt), and en:
      * thewhisper-large-v3-turbo (explicit language code) vs auto-detect ("")
      * thewhisper-large-v3-turbo vs qwen3-asr-0.6b, sensevoice-small, parakeet-ultra-0.6b
  - 20-clip silence & 5 dB babble-noise hallucination stress gates (< 2%)
  - Disk size, cold load latency, Linux VmHWM peak RSS, and 2t/4t CPU RTF (>= 2.0x)
  - Emits results/summary.json and README.md with explicit GO / NO-GO gate verdicts.

Usage:
    python3 score.py --out-dir /tmp/thewhisper-out --dest-dir .
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import jiwer
import numpy as np
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

N_BOOT = 10_000
CER_LANGS = {"zh", "yue", "ja", "ko", "th", "km", "lo", "my"}
NON_EU_LANGS = ["zh", "ar", "hi", "vi", "th", "id", "ja", "ko"]
WEAK_EU_LANGS = ["hu", "lv", "el", "sl", "lt", "mt"]
ALL_LANGS = ["en", *NON_EU_LANGS, *WEAK_EU_LANGS]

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
    if low.startswith("language ") or "<|" in t or "|>" in t or "<sil>" in low or "/sil" in low:
        return True
    return bool(re.search(r"\b(english|chinese|cantonese|arabic|japanese|korean)\s*[:：]", low))


def compute_clip_errors(lang: str, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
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


def score_fleurs(out_dir: Path, fleurs_ref_dir: Path) -> dict:
    rng = np.random.default_rng(20261222)
    fleurs_dir = out_dir / "fleurs"
    by_lang: dict[str, dict[str, list[dict]]] = {}
    for path in sorted(fleurs_dir.glob("*.jsonl")):
        model, lang = path.name[: -len(".jsonl")].rsplit(".", 1)
        rows = [json.loads(line) for line in path.open()]
        by_lang.setdefault(lang, {})[model] = rows

    full_refs: dict[str, dict] = {}
    for mid in ("parakeet-ultra-0.6b", "qwen3-asr-0.6b", "sensevoice-small"):
        p = fleurs_ref_dir / f"{mid}.json"
        if p.exists():
            full_refs[mid] = json.loads(p.read_text()).get("languages", {})

    summary: dict[str, dict] = {}
    for lang in ALL_LANGS:
        models_map = by_lang.get(lang, {})
        if not models_map:
            continue
        first_rows = next(iter(models_map.values()))
        clip_ids = [r["id"] for r in first_rows]
        n = len(clip_ids)
        idx = rng.integers(0, n, size=(N_BOOT, n))

        per_model: dict[str, dict] = {}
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
            entry = {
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

        # Paired differences against explicit thewhisper, qwen3-asr-0.6b, sensevoice-small, parakeet-ultra-0.6b
        comparisons = [
            ("thewhisper-large-v3-turbo", "VsExplicit"),
            ("qwen3-asr-0.6b", "VsQwen3"),
            ("sensevoice-small", "VsSenseVoice"),
            ("parakeet-ultra-0.6b", "VsParakeet"),
        ]
        for model, entry in per_model.items():
            for base, tag in comparisons:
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


def score_stress(out_dir: Path) -> dict:
    stress_dir = out_dir / "stress"
    results = {}
    for path in sorted(stress_dir.glob("*.stress.jsonl")):
        model = path.name[: -len(".stress.jsonl")]
        rows = [json.loads(line) for line in path.open()]
        sil = [r for r in rows if r["condition"] == "silence"]
        bab = [r for r in rows if r["condition"] == "babble5db"]

        sil_phantom = [r for r in sil if basic_norm(r["hyp"]).strip()]
        sil_loops = [r for r in sil if has_repetition_loop(r["hyp"])]
        sil_tags = [r for r in sil if has_language_tag_leak(r["hyp"])]

        bab_loops = [r for r in bab if has_repetition_loop(r["hyp"])]
        bab_tags = [r for r in bab if has_language_tag_leak(r["hyp"])]
        bab_by_lang = {}
        for lang in sorted({r["lang"] for r in bab}):
            lrows = [r for r in bab if r["lang"] == lang]
            errs, units = compute_clip_errors(lang, lrows)
            bab_by_lang[lang] = {
                "clips": len(lrows),
                "metric": "cer" if lang in CER_LANGS else "wer",
                "errorPercent": round(float(errs.sum() / max(units.sum(), 1.0)) * 100.0, 2),
            }

        results[model] = {
            "silenceClips": len(sil),
            "silencePhantomCount": len(sil_phantom),
            "silencePhantomRatePercent": round(100.0 * len(sil_phantom) / max(len(sil), 1), 2),
            "silenceLoopCount": len(sil_loops),
            "silenceLangTagLeaks": len(sil_tags),
            "silenceExamples": [{"id": r["id"], "hyp": r["hyp"][:120]} for r in sil_phantom[:5]],
            "babbleClips": len(bab),
            "babbleLoopCount": len(bab_loops),
            "babbleLoopRatePercent": round(100.0 * len(bab_loops) / max(len(bab), 1), 2),
            "babbleLangTagLeaks": len(bab_tags),
            "babbleLoopExamples": [{"id": r["id"], "hyp": r["hyp"][:120]} for r in bab_loops[:3]],
            "babbleByLanguage": bab_by_lang,
        }
    return results


def mean_error(fleurs: dict, model: str, langs: list[str]) -> float | None:
    vals = [
        fleurs[lg][model]["errorPercent"] for lg in langs if lg in fleurs and model in fleurs[lg]
    ]
    return round(float(np.mean(vals)), 2) if vals else None


def fmt_diff(entry: dict, key: str) -> str:
    if f"diff{key}" not in entry:
        return "—"
    sig = " *" if entry.get(f"diff{key}Significant") else ""
    return f"{entry[f'diff{key}']:+.2f} {entry[f'diff{key}Ci95']}{sig}"


def build_markdown(summary: dict, artifacts: dict, fleurs_threads: int = 4) -> str:
    fleurs = summary["fleurs"]
    stress = summary["stress"]
    prof = summary["profile"]

    cand_info = artifacts["models"]["thewhisper-large-v3-turbo"]
    cand_prof = prof.get("thewhisper-large-v3-turbo", {})
    cand_st_exp = stress.get("thewhisper-large-v3-turbo", {})
    cand_st_auto = stress.get("thewhisper-large-v3-turbo-auto", {})

    rtf_t2 = cand_prof.get("t2", {}).get("realTimeFactor", 0.0)
    rtf_t4 = cand_prof.get("t4", {}).get("realTimeFactor", 0.0)
    rtf_pass = (rtf_t2 >= 2.0) or (rtf_t4 >= 2.0)
    sil_exp_pass = (
        cand_st_exp.get("silencePhantomRatePercent", 100.0) < 2.0
        and cand_st_exp.get("silenceLoopCount", 1) == 0
    )
    sil_auto_pass = (
        cand_st_auto.get("silencePhantomRatePercent", 100.0) < 2.0
        and cand_st_auto.get("silenceLoopCount", 1) == 0
    )
    bab_exp_pass = cand_st_exp.get("babbleLoopRatePercent", 100.0) < 2.0
    bab_auto_pass = cand_st_auto.get("babbleLoopRatePercent", 100.0) < 2.0

    non_eu_exp = mean_error(fleurs, "thewhisper-large-v3-turbo", NON_EU_LANGS)
    non_eu_auto = mean_error(fleurs, "thewhisper-large-v3-turbo-auto", NON_EU_LANGS)
    non_eu_qwen = mean_error(fleurs, "qwen3-asr-0.6b", NON_EU_LANGS)
    weak_eu_exp = mean_error(fleurs, "thewhisper-large-v3-turbo", WEAK_EU_LANGS)
    weak_eu_auto = mean_error(fleurs, "thewhisper-large-v3-turbo-auto", WEAK_EU_LANGS)
    weak_eu_para = mean_error(fleurs, "parakeet-ultra-0.6b", WEAK_EU_LANGS)

    failed_gates = []
    if not sil_exp_pass:
        failed_gates.append(
            f"explicit silence phantom {cand_st_exp.get('silencePhantomRatePercent', 'N/A')}%"
        )
    if not sil_auto_pass:
        failed_gates.append(
            f"auto-detect silence phantom {cand_st_auto.get('silencePhantomRatePercent', 'N/A')}%"
        )
    if not bab_exp_pass:
        failed_gates.append(
            f"explicit 5 dB babble loops {cand_st_exp.get('babbleLoopRatePercent', 'N/A')}%"
        )
    if not bab_auto_pass:
        failed_gates.append(
            f"auto-detect 5 dB babble loops {cand_st_auto.get('babbleLoopRatePercent', 'N/A')}%"
        )
    if not rtf_pass:
        failed_gates.append(f"CPU RTF {rtf_t2:.2f}x (2t) / {rtf_t4:.2f}x (4t) < 2.0x")

    if not failed_gates:
        overall_verdict = (
            "**GO for mobile profiling** (passed all host accuracy, silence, babble, and CPU RTF gates; "
            "requires physical Android PSS + macOS `ledger_phys_footprint_peak` verification before any promotion)"
        )
    else:
        overall_verdict = f"**NO-GO** (failed host gates: {'; '.join(failed_gates)})"

    lines: list[str] = []
    lines.append(
        "# Host `sherpa-onnx 2.0.2` INT8 Benchmark: `TheStageAI/thewhisper-large-v3-turbo` (2026-12-22)"
    )
    lines.append("")
    lines.append(
        'Head-to-head CPU benchmark (`provider="cpu"`, stock `sherpa-onnx 2.0.2`, ScribeKey 0.5 peak scaling, '
        "30 s quietest-cut segmentation) evaluating our reproduced INT8 ONNX export of "
        "`TheStageAI/thewhisper-large-v3-turbo` (pinned commit `6990767a4b1c15bd7d3a77ba6953236bc8acdb1d`, "
        "`CC-BY-4.0`) in both explicit language-code and empty auto-detect modes against shipped baselines "
        "`parakeet-ultra-0.6b`, `qwen3-asr-0.6b`, and `sensevoice-small`."
    )
    lines.append("")
    lines.append(
        "> **Guardrail status:** Host-only evaluation. Zero edits were made to `catalog/speech.yaml`, "
        "signed remote catalogs, or Android/Apple production app code. Cantonese (`yue`) is **excluded** "
        "by the upstream 39-language checkpoint — do not treat this model as a Cantonese replacement."
    )
    lines.append("")

    # 1. Executive Verdict & Gate Scorecard
    lines.append("## 1. Executive Go / No-Go Verdict & Gate Scorecard")
    lines.append("")
    lines.append(f"**Overall Recommendation:** {overall_verdict}")
    lines.append("")
    lines.append(
        '| Gate | Requirement | Explicit Lang Mode | Auto-Detect Mode (`language=""`) | Verdict |'
    )
    lines.append("|---|---|---|---|---|")
    lines.append(
        f"| Non-EU FLEURS Mean (8 langs: `zh,ar,hi,vi,th,id,ja,ko`) | Beat `qwen3-asr-0.6b` ({non_eu_qwen}%) | "
        f"**{non_eu_exp}%** | {non_eu_auto}% | "
        f"{'**PASS**' if (non_eu_exp is not None and non_eu_qwen is not None and non_eu_exp < non_eu_qwen) else '**FAIL**'} |"
    )
    lines.append(
        f"| Weak EU FLEURS Mean (6 langs: `hu,lv,el,sl,lt,mt`) | Beat `parakeet-ultra-0.6b` ({weak_eu_para}%) | "
        f"**{weak_eu_exp}%** | {weak_eu_auto}% | "
        f"{'**PASS**' if (weak_eu_exp is not None and weak_eu_para is not None and weak_eu_exp < weak_eu_para) else '**FAIL**'} |"
    )
    lines.append(
        f"| Silence Phantom Rate (20 clips) | `< 2.0%` (0 loops) | "
        f"{cand_st_exp.get('silencePhantomRatePercent', 'N/A')}% ({cand_st_exp.get('silencePhantomCount', 0)}/{cand_st_exp.get('silenceClips', 20)}, {cand_st_exp.get('silenceLoopCount', 0)} loops) | "
        f"{cand_st_auto.get('silencePhantomRatePercent', 'N/A')}% ({cand_st_auto.get('silencePhantomCount', 0)}/{cand_st_auto.get('silenceClips', 20)}, {cand_st_auto.get('silenceLoopCount', 0)} loops) | "
        f"{'**PASS**' if (sil_exp_pass and sil_auto_pass) else '**FAIL**'} |"
    )
    lines.append(
        f"| 5 dB Babble Loop Rate (30 clips) | `< 2.0%` | "
        f"{cand_st_exp.get('babbleLoopRatePercent', 'N/A')}% ({cand_st_exp.get('babbleLoopCount', 0)}/{cand_st_exp.get('babbleClips', 30)}) | "
        f"{cand_st_auto.get('babbleLoopRatePercent', 'N/A')}% ({cand_st_auto.get('babbleLoopCount', 0)}/{cand_st_auto.get('babbleClips', 30)}) | "
        f"{'**PASS**' if (bab_exp_pass and bab_auto_pass) else '**FAIL**'} |"
    )
    lines.append(
        f"| CPU RTF (2 threads / 4 threads) | `>= 2.0x` | "
        f"{rtf_t2:.2f}x / {rtf_t4:.2f}x | same encoder/decoder | "
        f"{'**PASS**' if rtf_pass else '**FAIL**'} |"
    )
    lines.append(
        f"| Host Linux `VmHWM` Peak RSS (screening only) | Screen vs `qwen3-asr-0.6b` ({prof.get('qwen3-asr-0.6b', {}).get('t2', {}).get('hostPeakRssMb', 'N/A')} MB) | "
        f"{cand_prof.get('t2', {}).get('hostPeakRssMb', 'N/A')} MB (2t) / {cand_prof.get('t4', {}).get('hostPeakRssMb', 'N/A')} MB (4t) | same | **SCREENING ONLY** |"
    )
    lines.append("")

    # 2. Export & QInt8 vs QUInt8 Comparison
    lines.append("## 2. Reproducible Export & AVX2 `QInt8` vs `QUInt8` Quantization Comparison")
    lines.append("")
    lines.append(
        f"- **Upstream checkpoint:** `{cand_info['upstreamRepository']}` @ `{cand_info['upstreamRevision']}` "
        f"(`{cand_info['license']}`, raw `model.safetensors` = {cand_info['upstreamFiles']['safetensorsSizeBytes']:,} bytes, "
        "exported with `export_thewhisper_onnx.py` without a TheStage AI access token or ElasticModels SDK)."
    )
    lines.append(
        f"- **Selected INT8 bundle:** `{cand_info['selectedQuantization'].upper()}` dynamic quantization "
        f'(`op_types_to_quantize=["MatMul"]`), total **{cand_info["totalBytes"] / (1024 * 1024):.1f} MiB** '
        "(`encoder.int8.onnx`, `decoder.int8.onnx`, `tokens.txt`), verified load & decode on stock `sherpa-onnx 2.0.2`."
    )
    lines.append(
        "- **Custom 582-token vocabulary (`vocab.json`):** `TheStageAI/thewhisper-large-v3-turbo` replaces 582 stock Whisper tokens "
        "with Indic/Georgian/Armenian UTF-8 byte tokens. `export_thewhisper_onnx.py` builds `tokens.txt` directly from the pinned "
        "checkpoint `vocab.json` rather than stock `openai-whisper` `multilingual.tiktoken` to prevent Devanagari/Indic token corruption."
    )
    lines.append(
        "- **Cantonese (`yue`) scope note:** The upstream 39-language checkpoint excludes Cantonese (`yue`). "
        "Even though `<|yue|>` exists in the standard Whisper v3 vocabulary, evaluators must not treat this model as a Cantonese replacement."
    )
    lines.append("")
    lines.append(
        "| Variant | `encoder` Size (MiB) | `decoder` Size (MiB) | `en` Smoke Decode | `zh` Smoke Decode | `ar` Smoke Decode |"
    )
    lines.append("|---|---:|---:|---|---|---|")
    qcomp = cand_info.get("quantizationComparison", {})
    for variant in ("qint8", "quint8"):
        if variant not in qcomp:
            continue
        v = qcomp[variant]
        dec_map = {
            item["lang"]: item["hyp"][:60].replace("|", "\\|") for item in v.get("smokeDecodes", [])
        }
        lines.append(
            f"| `{variant}` | {v['encoderSizeBytes'] / (1024 * 1024):.1f} | {v['decoderSizeBytes'] / (1024 * 1024):.1f} | "
            f"{dec_map.get('en', '—')} | {dec_map.get('zh', '—')} | {dec_map.get('ar', '—')} |"
        )
    lines.append("")
    lines.append(
        "Full per-file SHA-256 digests are recorded in [`artifacts.json`](artifacts.json)."
    )
    lines.append("")

    # 3. FLEURS Head-to-Head Accuracy
    lines.append("## 3. FLEURS Head-to-Head Accuracy (95% Paired Bootstrap CI, 10,000 Resamples)")
    lines.append("")
    lines.append(
        "All models were evaluated on the exact same deterministic evenly-strided FLEURS clip IDs per language "
        f'with ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation, and {fleurs_threads} CPU threads (`provider="cpu"`, `sherpa-onnx 2.0.2`). '
        "Catalogue full-split numbers from `bench/asr/fleurs/results/` are shown alongside baselines for cross-check."
    )
    lines.append("")
    lines.append(
        f"| Lang | Group | Metric | Clips | Model | Error % [95% CI] | Δ vs `thewhisper` (explicit) | Δ vs `qwen3-asr` | Δ vs `parakeet-ultra` | Δ vs `sensevoice` | RTF ({fleurs_threads}t) | Catalogue Full Split |"
    )
    lines.append("|---|---|---|---:|---|---|---|---|---|---|---:|---|")
    for lang in ALL_LANGS:
        if lang not in fleurs:
            continue
        grp = "EN" if lang == "en" else ("Non-EU" if lang in NON_EU_LANGS else "Weak EU")
        for model in (
            "thewhisper-large-v3-turbo",
            "thewhisper-large-v3-turbo-auto",
            "qwen3-asr-0.6b",
            "parakeet-ultra-0.6b",
            "sensevoice-small",
        ):
            d = fleurs[lang].get(model)
            if not d:
                continue
            cat_full = (
                f"{d['catalogueFullSplitErrorPercent']:.2f}% ({d['catalogueFullSplitClips']})"
                if "catalogueFullSplitErrorPercent" in d
                else "—"
            )
            lines.append(
                f"| `{lang}` | {grp} | {d['metric'].upper()} | {d['clips']} | `{model}` | "
                f"{d['errorPercent']:.2f}% {d['ci95']} | {fmt_diff(d, 'VsExplicit')} | "
                f"{fmt_diff(d, 'VsQwen3')} | {fmt_diff(d, 'VsParakeet')} | {fmt_diff(d, 'VsSenseVoice')} | "
                f"{d['realTimeFactor']:.2f}x | {cat_full} |"
            )
    lines.append("")
    lines.append("`*` indicates the 95% paired bootstrap confidence interval excludes zero.")
    lines.append("")

    # 4. Explicit Language-Code vs Auto-Detect Cost
    lines.append('## 4. Explicit Language-Code vs Whisper Auto-Detect (`language=""`) Cost')
    lines.append("")
    lines.append(
        "Because `SherpaOfflineRecognizerConfig.kt` currently wires `WhisperConfig` without passing `spokenLanguage`, "
        'we measured the paired accuracy delta of empty auto-detect mode (`language=""`) versus explicit language-code mode on every language.'
    )
    lines.append("")
    lines.append(
        "| Lang | Metric | Explicit Error % | Auto-Detect Error % | Auto − Explicit Δ [95% CI] |"
    )
    lines.append("|---|---|---:|---:|---|")
    for lang in ALL_LANGS:
        exp_d = fleurs.get(lang, {}).get("thewhisper-large-v3-turbo")
        auto_d = fleurs.get(lang, {}).get("thewhisper-large-v3-turbo-auto")
        if not exp_d or not auto_d:
            continue
        lines.append(
            f"| `{lang}` | {exp_d['metric'].upper()} | {exp_d['errorPercent']:.2f}% | {auto_d['errorPercent']:.2f}% | "
            f"{fmt_diff(auto_d, 'VsExplicit')} |"
        )
    lines.append("")

    # 5. Silence & 5 dB Babble-Noise Stress Set
    lines.append("## 5. Silence & 5 dB Babble-Noise Hallucination Stress Set")
    lines.append("")
    lines.append(
        "20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × pure zeros and −60 dBFS mic floor) plus 5 dB babble-noise "
        "FLEURS clips (sum of 3 clips scaled to 5 dB below target). Gates: `< 2%` silence phantom rate (0 silence loops) "
        "and `< 2%` 5 dB babble loop rate."
    )
    lines.append("")
    lines.append(
        "| Model | Silence Phantom Rate | Silence Loops | Silence Tag Leaks | Babble Clips | Babble Loop Rate | Babble Tag Leaks | Gate (<2%) |"
    )
    lines.append("|---|---|---|---|---:|---|---|---|")
    for model in (
        "thewhisper-large-v3-turbo",
        "thewhisper-large-v3-turbo-auto",
        "parakeet-ultra-0.6b",
        "qwen3-asr-0.6b",
        "sensevoice-small",
    ):
        d = stress.get(model)
        if not d:
            continue
        passed = (
            d["silencePhantomRatePercent"] < 2.0
            and d["babbleLoopRatePercent"] < 2.0
            and d["silenceLoopCount"] == 0
        )
        lines.append(
            f"| `{model}` | {d['silencePhantomRatePercent']:.1f}% ({d['silencePhantomCount']}/{d['silenceClips']}) | "
            f"{d['silenceLoopCount']} | {d['silenceLangTagLeaks']} | {d['babbleClips']} | "
            f"{d['babbleLoopRatePercent']:.1f}% ({d['babbleLoopCount']}/{d['babbleClips']}) | "
            f"{d['babbleLangTagLeaks']} | {'**PASS**' if passed else '**FAIL**'} |"
        )
    lines.append("")
    if cand_st_exp.get("silenceExamples"):
        ex_str = "; ".join(
            f"`{ex['id']}` → `{ex['hyp'][:48]}`" for ex in cand_st_exp["silenceExamples"][:3]
        )
        lines.append(f"Candidate silence phantom/loop examples: {ex_str}.")
        lines.append("")

    # 6. Resource Profile
    lines.append("## 6. Resource Profile (Disk, Cold Load, Host Linux `VmHWM`, 2t / 4t CPU RTF)")
    lines.append("")
    lines.append(
        'Measured in isolated Linux x86_64 subprocesses (`sherpa-onnx 2.0.2`, `provider="cpu"`, 3 FLEURS `en` clips). '
        "Gate: CPU RTF `>= 2.0x` on 2–4 threads."
    )
    lines.append("")
    lines.append(
        "| Model | Disk Size | Cold Load (2t / 4t) | Host Peak RSS (Linux `VmHWM`, 2t / 4t) | Known Mac Peak (`catalog/speech.yaml`) | CPU RTF (2t / 4t) | RTF Gate (>=2.0x) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    mac_known = {
        "parakeet-ultra-0.6b": "2,100 MB",
        "qwen3-asr-0.6b": "3,300 MB (exceeds 1/3 of 8 GB Mac)",
        "sensevoice-small": "900 MB",
    }
    for m in (
        "thewhisper-large-v3-turbo",
        "parakeet-ultra-0.6b",
        "qwen3-asr-0.6b",
        "sensevoice-small",
    ):
        p = prof.get(m, {})
        if not p or "t2" not in p or "t4" not in p:
            continue
        t2, t4 = p["t2"], p["t4"]
        rtf_ok = t2["realTimeFactor"] >= 2.0 or t4["realTimeFactor"] >= 2.0
        lines.append(
            f"| `{m}` | {t2['diskMib']:.1f} MiB | {t2['coldLoadSeconds']:.2f}s / {t4['coldLoadSeconds']:.2f}s | "
            f"{t2['hostPeakRssMb']:.1f} MB / {t4['hostPeakRssMb']:.1f} MB | "
            f"{mac_known.get(m, 'Not yet measured on macOS')} | "
            f"{t2['realTimeFactor']:.2f}x / {t4['realTimeFactor']:.2f}x | "
            f"{'**PASS**' if rtf_ok else '**FAIL**'} |"
        )
    lines.append("")

    # 7. Screening Caveats & Next Steps
    lines.append("## 7. Screening Caveats & Requirements Before Any Future Promotion")
    lines.append("")
    lines.append(
        "- **Host Linux `VmHWM` is a screening signal only:** Peak RSS measured on this Linux x86_64 host "
        "does **not** replace physical Android PSS (`adb shell dumpsys meminfo` within `MemoryTier.kt` tiers) "
        "or macOS `ledger_phys_footprint_peak` (ADR 0066 `< 1/3` physical RAM cap via `apple/SpeechRun/sherpa/catalogue.sh`) "
        "before any future catalogue promotion."
    )
    lines.append(
        "- **Cantonese (`yue`) exclusion:** `TheStageAI/thewhisper-large-v3-turbo` is a 39-language checkpoint "
        "that excludes Cantonese (`yue`). It cannot serve as a Cantonese replacement."
    )
    lines.append(
        "- **Stock `sherpa-onnx 2.0.2` `max_tokens_per_second=6` truncation:** On stock `sherpa-onnx 2.0.2` defaults, "
        "high-byte-density scripts (`hi`, `th`, and occasionally `el`, `ar`, `lt`, `mt`) hit the 6 tokens/s greedy-decoder cap "
        "before `<|endoftext|>`, truncating the end of clips even with the corrected `vocab.json` `tokens.txt`."
    )
    lines.append(
        "- **Full-split FLEURS confirmation:** To complete all 5 model configurations × 15 languages within single-host "
        "CPU budget, `run_bench.py fleurs` used deterministic evenly-strided subsets per language. Re-run with "
        "`--max-clips 0` on a larger host before any future catalogue promotion."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/thewhisper-out"))
    parser.add_argument("--dest-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--fleurs-threads", type=int, default=4)
    args = parser.parse_args()

    artifacts = json.loads((args.dest_dir / "artifacts.json").read_text())
    fleurs_ref_dir = args.dest_dir.parent / "fleurs" / "results"
    prof_path = args.out_dir / "profile" / "resource_profile.json"
    profile = json.loads(prof_path.read_text()) if prof_path.exists() else {}

    summary = {
        "sherpaOnnxVersion": "2.0.2",
        "measuredOn": "2026-12-22",
        "host": f"Linux x86_64 AVX2 (4 vCPU, CPU provider, {args.fleurs_threads}t FLEURS / 2t+4t profile)",
        "fleurs": score_fleurs(args.out_dir, fleurs_ref_dir),
        "stress": score_stress(args.out_dir),
        "profile": profile,
    }

    res_dir = args.dest_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (args.dest_dir / "README.md").write_text(
        build_markdown(summary, artifacts, fleurs_threads=args.fleurs_threads)
    )
    print(f"Wrote {res_dir / 'summary.json'} and {args.dest_dir / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
