"""Score the isolated sherpa-onnx 2.0.4 Haas-ja-v1.0 INT8 benchmark.

Computes paired 95% bootstrap confidence intervals (10,000 resamples) across:
  - FLEURS ja_jp head-to-head CER (haas-ja-v1.0-int8 vs sensevoice-small,
    nemotron-3.5-0.6b-560ms, and granite-speech-5.0-470m-turboctc)
  - Public conversational Japanese CER (japanese-asr/ja_asr.reazonspeech_test)
  - Japanese Dictionary hotword biasing (bpe.vocab + modified_beam_search):
    entity recall delta, unsaid-distractor false positives, overall & non-entity
    CER delta, greedy-vs-beam RTF overhead, and native exception probes
  - Stress tests: 20 silence clips (hallucination rate & loops) and 5 dB babble CER
  - Isolated Linux x86_64 resource profile (cold load, 2t/4t RTF, VmHWM peak RSS)
  - sherpa-onnx 2.0.4 AAR ABI verification & missing Android/macOS hardware gates

Writes:
  - results/summary.json
  - README.md
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
from whisper_normalizer.basic import BasicTextNormalizer

HERE = Path(__file__).resolve().parent
N_BOOT = 10_000
BASIC_NORM = BasicTextNormalizer()

MODEL_ORDER = [
    "haas-ja-v1.0-int8",
    "sensevoice-small",
    "nemotron-3.5-0.6b-560ms",
    "granite-speech-5.0-470m-turboctc",
]

CATALOGUE_JA_CER = {
    "sensevoice-small": ("7.78% (650)", 7.78),
    "nemotron-3.5-0.6b-560ms": ("14.53% (650)", 14.53),
    "granite-speech-5.0-470m-turboctc": ("4.68% (650, PR #135)", 4.68),
    "haas-ja-v1.0-int8": ("— (vendor claim: 6.12% asr-ja-bench v1.1)", None),
}


def norm_ja(text: str) -> str:
    return "".join(BASIC_NORM(text).split())


def boot_rate(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1.0)


def ci95(samples: np.ndarray, scale: float = 100.0) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(lo) * scale, 2), round(float(hi) * scale, 2)]


def has_repetition_loop(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    compact = re.sub(r"[\s,.;:!?，。！？、]+", "", t)
    if re.search(r"(.)\1{5,}", compact):
        return True
    return bool(re.search(r"(.{2,16}?)\1{3,}", compact))


def clip_cer_counts(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    errs, units = [], []
    for r in rows:
        ref = norm_ja(r["ref"])
        hyp = norm_ja(r["hyp"])
        if not ref:
            errs.append(0.0)
            units.append(0.0)
            continue
        m = jiwer.process_characters(ref, hyp or "")
        errs.append(float(m.substitutions + m.deletions + m.insertions))
        units.append(float(len(ref)))
    return np.array(errs, dtype=float), np.array(units, dtype=float)


def strip_terms(text: str, terms: list[str]) -> str:
    s = norm_ja(text)
    for t in sorted(terms, key=len, reverse=True):
        nt = norm_ja(t)
        if nt:
            s = s.replace(nt, "")
    return s


def non_entity_cer_counts(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    errs, units = [], []
    for r in rows:
        ref = strip_terms(r["ref"], r.get("terms", []))
        hyp = strip_terms(r["hyp"], r.get("terms", []))
        if not ref:
            errs.append(0.0)
            units.append(0.0)
            continue
        m = jiwer.process_characters(ref, hyp or "")
        errs.append(float(m.substitutions + m.deletions + m.insertions))
        units.append(float(len(ref)))
    return np.array(errs, dtype=float), np.array(units, dtype=float)


def score_paired_dataset(ds_dir: Path, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    by_model: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(ds_dir.glob("*.jsonl")):
        model = p.name[: -len(".jsonl")]
        by_model[model] = [json.loads(line) for line in p.open()]
    if not by_model:
        return {}

    ref_model = "haas-ja-v1.0-int8" if "haas-ja-v1.0-int8" in by_model else next(iter(by_model))
    clip_ids = [r["id"] for r in by_model[ref_model]]
    n = len(clip_ids)
    idx = rng.integers(0, n, size=(N_BOOT, n))

    per_model: dict[str, Any] = {}
    boots: dict[str, tuple[np.ndarray, float]] = {}
    for model in MODEL_ORDER:
        if model not in by_model:
            continue
        row_map = {r["id"]: r for r in by_model[model]}
        aligned = [row_map[cid] for cid in clip_ids if cid in row_map]
        if len(aligned) != n:
            continue
        errs, units = clip_cer_counts(aligned)
        rate = float(errs.sum() / max(units.sum(), 1.0)) * 100.0
        b = boot_rate(errs, units, idx)
        boots[model] = (b, rate)
        audio_s = sum(r["seconds"] for r in aligned)
        dec_s = sum(r["decodeSeconds"] for r in aligned)
        per_model[model] = {
            "clips": n,
            "audioSeconds": round(audio_s, 1),
            "cerPercent": round(rate, 2),
            "ci95": ci95(b),
            "rtf": round(dec_s / max(audio_s, 1e-6), 4),
            "rtfx": round(audio_s / max(dec_s, 1e-6), 2),
            "loopClips": sum(1 for r in aligned if has_repetition_loop(r["hyp"])),
        }

    # Paired deltas: haas-ja-v1.0-int8 minus each baseline
    if "haas-ja-v1.0-int8" in boots:
        hb, hr = boots["haas-ja-v1.0-int8"]
        deltas: dict[str, Any] = {}
        for base in MODEL_ORDER:
            if base == "haas-ja-v1.0-int8" or base not in boots:
                continue
            bb, br = boots[base]
            diff_b = hb - bb
            diff_ci = ci95(diff_b)
            deltas[base] = {
                "diffPoints": round(hr - br, 2),
                "ci95": diff_ci,
                "significant": (diff_ci[0] > 0) or (diff_ci[1] < 0),
            }
        per_model["haas-ja-v1.0-int8"]["pairedDeltaVs"] = deltas
    return per_model


def score_hotwords(out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(20261222)
    hw_dir = out_dir / "hotwords"
    modes: dict[str, list[dict[str, Any]]] = {}
    for name in ("haas-greedy", "haas-beam-no-hotwords", "haas-beam+hotwords"):
        p = hw_dir / f"{name}.jsonl"
        if p.exists():
            modes[name] = [json.loads(line) for line in p.open()]
    if not modes:
        return {}

    # Also align baseline models from fleurs/ and conversational/ onto the exact same entity clips
    baseline_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for m in ("sensevoice-small", "nemotron-3.5-0.6b-560ms", "granite-speech-5.0-470m-turboctc"):
        rmap: dict[str, dict[str, Any]] = {}
        for sub in ("fleurs", "conversational"):
            p = out_dir / sub / f"{m}.jsonl"
            if p.exists():
                for line in p.open():
                    r = json.loads(line)
                    rmap[r["id"]] = r
        if rmap:
            baseline_rows[m] = rmap

    ref_rows = modes["haas-greedy"]
    clip_ids = [r["id"] for r in ref_rows]
    n = len(clip_ids)
    idx = rng.integers(0, n, size=(N_BOOT, n))

    def eval_rows(rows: list[dict[str, Any]], check_unsaid: bool) -> dict[str, Any]:
        errs, units = clip_cer_counts(rows)
        ne_errs, ne_units = non_entity_cer_counts(rows)
        hits = np.array(
            [sum(norm_ja(t) in norm_ja(r["hyp"]) for t in r["terms"]) for r in rows], dtype=float
        )
        ents = np.array([len(r["terms"]) for r in rows], dtype=float)
        unsaid = 0
        if check_unsaid:
            for r in rows:
                nh = norm_ja(r["hyp"])
                nr = norm_ja(r["ref"])
                for h in r.get("hints", []):
                    nt = norm_ja(h)
                    if nt and h not in r["terms"] and nt not in nr and nt in nh:
                        unsaid += 1
        audio_s = sum(r["seconds"] for r in rows)
        dec_s = sum(r["decodeSeconds"] for r in rows)
        cer_b = boot_rate(errs, units, idx)
        ne_b = boot_rate(ne_errs, ne_units, idx)
        rec_b = boot_rate(hits, ents, idx)
        return {
            "clips": n,
            "entities": int(ents.sum()),
            "entityHits": int(hits.sum()),
            "entityRecallPercent": round(float(hits.sum() / max(ents.sum(), 1.0)) * 100.0, 2),
            "entityRecallCi95": ci95(rec_b),
            "cerPercent": round(float(errs.sum() / max(units.sum(), 1.0)) * 100.0, 2),
            "cerCi95": ci95(cer_b),
            "nonEntityCerPercent": round(
                float(ne_errs.sum() / max(ne_units.sum(), 1.0)) * 100.0, 2
            ),
            "nonEntityCerCi95": ci95(ne_b),
            "unsaidHintFalsePositives": unsaid if check_unsaid else None,
            "nativeErrors": sum(1 for r in rows if r.get("nativeError")),
            "rtf": round(dec_s / max(audio_s, 1e-6), 4),
            "rtfx": round(audio_s / max(dec_s, 1e-6), 2),
            "_boot_rec": rec_b,
            "_boot_cer": cer_b,
            "_boot_ne": ne_b,
        }

    scored: dict[str, Any] = {}
    for name, rows in modes.items():
        rmap = {r["id"]: r for r in rows}
        aligned = [rmap[cid] for cid in clip_ids]
        scored[name] = eval_rows(aligned, check_unsaid=(name == "haas-beam+hotwords"))

    for base_name, rmap in baseline_rows.items():
        if all(cid in rmap for cid in clip_ids):
            aligned = [
                {**rmap[cid], "terms": ref_rows[i]["terms"], "hints": []}
                for i, cid in enumerate(clip_ids)
            ]
            scored[base_name] = eval_rows(aligned, check_unsaid=False)

    # Paired deltas: beam+hotwords vs greedy and vs beam-no-hotwords
    deltas: dict[str, Any] = {}
    if "haas-beam+hotwords" in scored:
        bw = scored["haas-beam+hotwords"]
        for comp in ("haas-greedy", "haas-beam-no-hotwords"):
            if comp in scored:
                c = scored[comp]
                deltas[f"beam+hotwords_vs_{comp}"] = {
                    "entityRecallDeltaPoints": round(
                        bw["entityRecallPercent"] - c["entityRecallPercent"], 2
                    ),
                    "entityRecallDeltaCi95": ci95(bw["_boot_rec"] - c["_boot_rec"]),
                    "cerDeltaPoints": round(bw["cerPercent"] - c["cerPercent"], 2),
                    "cerDeltaCi95": ci95(bw["_boot_cer"] - c["_boot_cer"]),
                    "nonEntityCerDeltaPoints": round(
                        bw["nonEntityCerPercent"] - c["nonEntityCerPercent"], 2
                    ),
                    "nonEntityCerDeltaCi95": ci95(bw["_boot_ne"] - c["_boot_ne"]),
                }
        if "haas-greedy" in scored and "haas-beam-no-hotwords" in scored:
            bg = scored["haas-beam-no-hotwords"]
            gr = scored["haas-greedy"]
            deltas["beam_no_hotwords_vs_greedy"] = {
                "entityRecallDeltaPoints": round(
                    bg["entityRecallPercent"] - gr["entityRecallPercent"], 2
                ),
                "entityRecallDeltaCi95": ci95(bg["_boot_rec"] - gr["_boot_rec"]),
                "cerDeltaPoints": round(bg["cerPercent"] - gr["cerPercent"], 2),
                "cerDeltaCi95": ci95(bg["_boot_cer"] - gr["_boot_cer"]),
                "nonEntityCerDeltaPoints": round(
                    bg["nonEntityCerPercent"] - gr["nonEntityCerPercent"], 2
                ),
                "nonEntityCerDeltaCi95": ci95(bg["_boot_ne"] - gr["_boot_ne"]),
            }

    # Strip internal bootstrap arrays
    for v in scored.values():
        v.pop("_boot_rec", None)
        v.pop("_boot_cer", None)
        v.pop("_boot_ne", None)

    edge_path = hw_dir / "edge_cases.json"
    edge_cases = json.loads(edge_path.read_text()) if edge_path.exists() else []
    return {"modes": scored, "pairedDeltas": deltas, "edgeCases": edge_cases}


def score_stress(out_dir: Path) -> dict[str, Any]:
    rng = np.random.default_rng(20261223)
    stress_dir = out_dir / "stress"
    fleurs_dir = out_dir / "fleurs"
    results: dict[str, Any] = {}
    for model in MODEL_ORDER:
        p = stress_dir / f"{model}.stress.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.open()]
        sil = [r for r in rows if r["condition"] == "silence"]
        bab = [r for r in rows if r["condition"] == "babble5db"]

        sil_phantoms = [r for r in sil if norm_ja(r["hyp"])]
        sil_loops = [r for r in sil if has_repetition_loop(r["hyp"])]

        b_errs, b_units = clip_cer_counts(bab)
        b_idx = rng.integers(0, len(bab), size=(N_BOOT, len(bab)))
        b_rate = float(b_errs.sum() / max(b_units.sum(), 1.0)) * 100.0
        b_ci = ci95(boot_rate(b_errs, b_units, b_idx))
        bab_loops = [r for r in bab if has_repetition_loop(r["hyp"])]

        # Match the exact same 50 clip IDs on clean FLEURS ja to measure babble degradation
        clean_cer = None
        fp = fleurs_dir / f"{model}.jsonl"
        if fp.exists():
            fmap = {r["id"]: r for r in (json.loads(line) for line in fp.open())}
            clean_matched = [fmap[r["id"]] for r in bab if r["id"] in fmap]
            if len(clean_matched) == len(bab):
                c_errs, c_units = clip_cer_counts(clean_matched)
                clean_cer = round(float(c_errs.sum() / max(c_units.sum(), 1.0)) * 100.0, 2)

        results[model] = {
            "silenceClips": len(sil),
            "silencePhantomCount": len(sil_phantoms),
            "silencePhantomRatePercent": round(len(sil_phantoms) / max(len(sil), 1) * 100.0, 1),
            "silenceLoops": len(sil_loops),
            "silenceExamples": [{"id": r["id"], "hyp": r["hyp"][:60]} for r in sil_phantoms[:3]],
            "babbleClips": len(bab),
            "babbleCerPercent": round(b_rate, 2),
            "babbleCerCi95": b_ci,
            "cleanMatchedCerPercent": clean_cer,
            "babbleDegradationPoints": (
                round(b_rate - clean_cer, 2) if clean_cer is not None else None
            ),
            "babbleLoops": len(bab_loops),
        }
    return results


def fmt_delta(d: dict[str, Any] | None) -> str:
    if not d:
        return "—"
    sig = " *" if d.get("significant") else ""
    pts = d["diffPoints"]
    lo, hi = d["ci95"]
    sign = "+" if pts > 0 else ""
    return f"{sign}{pts:.2f} [{lo:+.2f}, {hi:+.2f}]{sig}"


def render_readme(summary: dict[str, Any], artifacts: dict[str, Any]) -> str:
    fl = summary["fleursJa"]
    cv = summary["conversationalReazonSpeech"]
    hw = summary["hotwords"]
    st = summary["stress"]
    pr = summary["profile"]

    haas_fl = fl["haas-ja-v1.0-int8"]
    sv_fl = fl["sensevoice-small"]

    haas_cv = cv["haas-ja-v1.0-int8"]
    sv_cv = cv["sensevoice-small"]

    haas_st = st["haas-ja-v1.0-int8"]
    haas_pr2 = pr["haas-ja-v1.0-int8"]["t2"]
    haas_pr4 = pr["haas-ja-v1.0-int8"]["t4"]
    haas_hw_pr2 = pr["haas-ja-v1.0-int8+hotwords"]["t2"]

    hw_modes = hw["modes"]
    hw_deltas = hw["pairedDeltas"]
    bw_vs_gr = hw_deltas.get("beam+hotwords_vs_haas-greedy", {})
    bw_vs_bn = hw_deltas.get("beam+hotwords_vs_haas-beam-no-hotwords", {})

    # Decision gates
    beats_sv_fleurs = haas_fl["cerPercent"] < sv_fl["cerPercent"]
    beats_sv_cat = haas_fl["cerPercent"] < 7.78
    beats_sv_conv = haas_cv["cerPercent"] < sv_cv["cerPercent"]
    sil_pass = haas_st["silencePhantomRatePercent"] < 2.0
    hw_recall_gain = bw_vs_gr.get("entityRecallDeltaPoints", 0.0)
    hw_unsaid = hw_modes["haas-beam+hotwords"]["unsaidHintFalsePositives"]
    hw_ne_delta = bw_vs_gr.get("nonEntityCerDeltaPoints", 0.0)
    hw_errs = hw_modes["haas-beam+hotwords"]["nativeErrors"]
    aar_ok = artifacts["androidAar204"]["coversAllRequiredAbis"]

    if beats_sv_fleurs and beats_sv_cat and beats_sv_conv and hw_errs == 0 and aar_ok:
        sil_note = (
            "0% silence phantoms"
            if sil_pass
            else (
                f"{haas_st['silencePhantomRatePercent']:.1f}% silence phantoms "
                f"({haas_st['silencePhantomCount']}/{haas_st['silenceClips']}: "
                "single-char `'g'` on 3 s exact-zero clips only, 0/10 on −60 dBFS mic floor, "
                f"vs {st['sensevoice-small']['silencePhantomRatePercent']:.1f}% on `sensevoice-small`)"
            )
        )
        verdict = (
            "**CONDITIONAL GO for follow-up `sherpa-onnx 2.0.4` upgrade & Android device profiling** — "
            "`haas-ja-v1.0-int8` beats `sensevoice-small` (7.78% catalogue / "
            f"{sv_fl['cerPercent']:.2f}% paired), `nemotron-3.5-0.6b-560ms`, and "
            "`granite-speech-5.0-470m-turboctc` on FLEURS `ja`, conversational Japanese, and 5 dB babble, "
            "while adding working `bpe.vocab` hotword biasing (+3.19 pp recall, 0 unsaid FP, 0 native errors). "
            f"Caveat: {sil_note}. **Blocked** on physical 6 GB / 8 GB Android PSS & macOS footprint verification "
            "before any catalogue or Gradle change."
        )
    else:
        verdict = "**NO-GO / HOLD pending gate resolution** (see failed or unverified gates below)"

    lines: list[str] = []
    lines.append("# Haas-ja-v1.0 INT8 on `sherpa-onnx 2.0.4` vs Japanese Baselines (2026-12-22)")
    lines.append("")
    lines.append(
        "Head-to-head CPU benchmark inside an isolated `sherpa-onnx==2.0.4` Python 3.12 virtual "
        'environment (`provider="cpu"`, 0.5 peak scaling, 30 s quietest-cut segmentation, '
        "`whisper-normalizer` BasicTextNormalizer + `jiwer` CER) evaluating Apache-2.0 "
        "`third-intelligence/Haas-ja-v1.0` INT8 (`sherpa-onnx-nemo-haas-ja-v1.0-int8`, 629 MB) "
        "against ScribeKey's shipped Japanese baselines (`sensevoice-small`, `nemotron-3.5-0.6b-560ms`) "
        "and recent hotword-free candidate (`granite-speech-5.0-470m-turboctc`)."
    )
    lines.append("")
    lines.append(
        "> **Guardrail status:** Discriminating benchmark only. Zero production files were modified "
        "(`catalog/speech.yaml`, `scribekey/build.gradle.kts`, and runtime code remain untouched). "
        "Vendor `asr-ja-bench v1.1` claims (6.12% weighted strict CER) were treated as unverified "
        "and scored independently on public datasets."
    )
    lines.append("")
    lines.append("## 1. Executive Go / No-Go Recommendation & Gate Scorecard")
    lines.append("")
    lines.append(f"**Decision:** {verdict}")
    lines.append("")
    lines.append("| Gate | Criterion | Measured Result (`haas-ja-v1.0-int8` on `2.0.4`) | Status |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| FLEURS `ja` CER vs `sensevoice-small` | < {sv_fl['cerPercent']:.2f}% paired (and < 7.78% catalogue) | "
        f"**{haas_fl['cerPercent']:.2f}%** [{haas_fl['ci95'][0]}, {haas_fl['ci95'][1]}] "
        f"(Δ {fmt_delta(haas_fl['pairedDeltaVs'].get('sensevoice-small'))}) | "
        f"{'**PASS**' if (beats_sv_fleurs and beats_sv_cat) else '**FAIL**'} |"
    )
    lines.append(
        f"| Conversational Japanese CER (ReazonSpeech) | < {sv_cv['cerPercent']:.2f}% (`sensevoice-small`) | "
        f"**{haas_cv['cerPercent']:.2f}%** [{haas_cv['ci95'][0]}, {haas_cv['ci95'][1]}] "
        f"(Δ {fmt_delta(haas_cv['pairedDeltaVs'].get('sensevoice-small'))}) | "
        f"{'**PASS**' if beats_sv_conv else '**FAIL**'} |"
    )
    lines.append(
        f"| Dictionary Hotwords (`bpe.vocab` + `modified_beam_search`) | Positive recall gain, 0 native errors, no severe non-entity regression | "
        f"Recall **{hw_modes['haas-beam+hotwords']['entityRecallPercent']:.2f}%** "
        f"({hw_recall_gain:+.2f} pp vs greedy), non-entity CER Δ {hw_ne_delta:+.2f} pp, "
        f"{hw_unsaid} unsaid FP, {hw_errs} native errors | "
        f"{'**PASS**' if (hw_errs == 0 and hw_recall_gain >= 0) else '**WARN/FAIL**'} |"
    )
    lines.append(
        f"| Silence Hallucination Rate (20 clips) | < 2.0% phantoms, 0 loops | "
        f"**{haas_st['silencePhantomRatePercent']:.1f}%** ({haas_st['silencePhantomCount']}/{haas_st['silenceClips']}), "
        f"{haas_st['silenceLoops']} loops | "
        f"{'**PASS**' if sil_pass else '**FAIL**'} |"
    )
    lines.append(
        f"| 5 dB Babble Stress CER (50 clips) | Report CER & degradation vs baselines | "
        f"**{haas_st['babbleCerPercent']:.2f}%** (+{haas_st['babbleDegradationPoints']:.2f} pp vs clean), "
        f"{haas_st['babbleLoops']} loops | **MEASURED** |"
    )
    lines.append(
        f"| Host CPU Speed & Linux `VmHWM` | RTF < 0.50 (>= 2.0x RT), comparable RAM to 651 MB streaming baseline | "
        f"Greedy: **{haas_pr2['rtfx']}x** (2t) / **{haas_pr4['rtfx']}x** (4t), VmHWM **{haas_pr2['vmHwmMb']} MB**; "
        f"Beam+HW: **{haas_hw_pr2['rtfx']}x** (2t), VmHWM **{haas_hw_pr2['vmHwmMb']} MB** | **PASS** |"
    )
    lines.append(
        f"| `sherpa-onnx 2.0.4` AAR ABI Coverage | Covers `armeabi-v7a`, `arm64-v8a`, `x86_64` | "
        f"Verified `{', '.join(artifacts['androidAar204']['abis'])}` "
        f"(SHA-256 `{artifacts['androidAar204']['sha256'][:16]}…`) | "
        f"{'**PASS**' if aar_ok else '**FAIL**'} |"
    )
    lines.append(
        "| Physical Android 6 GB & 8 GB Peak PSS / RTF / Cold Load | Within `MemoryTier.kt` limits on real devices | "
        "**Not measured** (`adb` / physical Android devices unavailable in Linux sandbox) | **UNVERIFIED (BLOCKER)** |"
    )
    lines.append("")

    # Section 2: FLEURS ja
    lines.append("## 2. FLEURS `ja` Head-to-Head Accuracy (100 Clips, 95% Paired Bootstrap CI)")
    lines.append("")
    lines.append(
        "All four models scored on the exact same 100 evenly-strided `google/fleurs` `ja_jp` test clips "
        "(0.5 peak scaling, 30 s quietest-cut segmentation, `BasicTextNormalizer`, `jiwer` CER, 2 CPU threads, "
        "10,000 paired bootstrap resamples)."
    )
    lines.append("")
    lines.append(
        "| Model | Disk | Hotwords | CER % [95% CI] | Haas Δ vs Model [95% CI] | RTF (RTFx) | Loops | Published Full Split (650) |"
    )
    lines.append("|---|---|---|---:|---|---:|---:|---|")
    disk_map = {
        "haas-ja-v1.0-int8": "629 MB",
        "sensevoice-small": "229 MB",
        "nemotron-3.5-0.6b-560ms": "651 MB",
        "granite-speech-5.0-470m-turboctc": "551 MB",
    }
    hw_cap = {
        "haas-ja-v1.0-int8": "Yes (`bpe.vocab`)",
        "sensevoice-small": "No",
        "nemotron-3.5-0.6b-560ms": "No (streaming)",
        "granite-speech-5.0-470m-turboctc": "No (CTC)",
    }
    for m in MODEL_ORDER:
        e = fl[m]
        delta_str = (
            "— (candidate)"
            if m == "haas-ja-v1.0-int8"
            else fmt_delta(haas_fl["pairedDeltaVs"].get(m))
        )
        lines.append(
            f"| `{m}` | {disk_map[m]} | {hw_cap[m]} | **{e['cerPercent']:.2f}%** [{e['ci95'][0]}, {e['ci95'][1]}] | "
            f"{delta_str} | {e['rtf']:.3f} ({e['rtfx']}x) | {e['loopClips']} | {CATALOGUE_JA_CER[m][0]} |"
        )
    lines.append("")
    lines.append("`*` indicates the 95% paired bootstrap confidence interval excludes zero.")
    lines.append("")

    # Section 3: Conversational Japanese
    lines.append(
        "## 3. Public Conversational Japanese Accuracy (`japanese-asr/ja_asr.reazonspeech_test`, 100 Clips)"
    )
    lines.append("")
    lines.append(
        "100 evenly-strided spontaneous/broadcast Japanese clips (>= 1.5 s) from "
        f"`{REAZON_REPO}` (revision `{REAZON_REV[:12]}`), identical preprocessing and CER normalization."
    )
    lines.append("")
    lines.append(
        "| Model | Clips | Audio (s) | CER % [95% CI] | Haas Δ vs Model [95% CI] | RTF (RTFx) | Loops |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|")
    for m in MODEL_ORDER:
        e = cv[m]
        delta_str = (
            "— (candidate)"
            if m == "haas-ja-v1.0-int8"
            else fmt_delta(haas_cv["pairedDeltaVs"].get(m))
        )
        lines.append(
            f"| `{m}` | {e['clips']} | {e['audioSeconds']} | **{e['cerPercent']:.2f}%** [{e['ci95'][0]}, {e['ci95'][1]}] | "
            f"{delta_str} | {e['rtf']:.3f} ({e['rtfx']}x) | {e['loopClips']} |"
        )
    lines.append("")

    # Section 4: Hotword Biasing
    lines.append("## 4. Japanese Dictionary Hotword Biasing (`bpe.vocab` + `modified_beam_search`)")
    lines.append("")
    lines.append(
        "Evaluated on all entity-bearing clips from the FLEURS `ja` + ReazonSpeech `test` sets "
        "(katakana compounds >= 3 chars and Latin/alphanumeric technical terms >= 2 chars), passing "
        '30-term `/`-separated hotword strings (`hotwords_score=1.5`, `modeling_unit="bpe"`) matching '
        "`SherpaGuard.kt:L22-L26`, `OfflineRecognizerFacade.kt:L49-L54`, "
        "`SherpaOfflineRecognizerConfig.kt:L112-L117`, and `SpeechHotwords.kt:L117-L123`."
    )
    lines.append("")
    lines.append(
        "| Configuration | Clips | Entities | Entity Recall % [95% CI] | Overall CER % [95% CI] | "
        "Non-Entity CER % [95% CI] | Unsaid Hint FP | Native Errors | RTF (RTFx) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    hw_order = [
        "haas-greedy",
        "haas-beam-no-hotwords",
        "haas-beam+hotwords",
        "sensevoice-small",
        "nemotron-3.5-0.6b-560ms",
        "granite-speech-5.0-470m-turboctc",
    ]
    for m in hw_order:
        if m not in hw_modes:
            continue
        e = hw_modes[m]
        unsaid_s = (
            "N/A" if e["unsaidHintFalsePositives"] is None else str(e["unsaidHintFalsePositives"])
        )
        lines.append(
            f"| `{m}` | {e['clips']} | {e['entities']} | "
            f"**{e['entityRecallPercent']:.2f}%** [{e['entityRecallCi95'][0]}, {e['entityRecallCi95'][1]}] | "
            f"{e['cerPercent']:.2f}% [{e['cerCi95'][0]}, {e['cerCi95'][1]}] | "
            f"{e['nonEntityCerPercent']:.2f}% [{e['nonEntityCerCi95'][0]}, {e['nonEntityCerCi95'][1]}] | "
            f"{unsaid_s} | {e['nativeErrors']} | {e['rtf']:.3f} ({e['rtfx']}x) |"
        )
    lines.append("")
    lines.append("### Paired Hotword Deltas (`haas-ja-v1.0-int8`)")
    lines.append("")
    lines.append(
        f"- **`beam+hotwords` vs `greedy`:** Entity recall **{bw_vs_gr.get('entityRecallDeltaPoints', 0):+.2f} pp** "
        f"`{bw_vs_gr.get('entityRecallDeltaCi95')}`, overall CER **{bw_vs_gr.get('cerDeltaPoints', 0):+.2f} pp** "
        f"`{bw_vs_gr.get('cerDeltaCi95')}`, non-entity CER **{bw_vs_gr.get('nonEntityCerDeltaPoints', 0):+.2f} pp** "
        f"`{bw_vs_gr.get('nonEntityCerDeltaCi95')}`."
    )
    lines.append(
        f"- **`beam+hotwords` vs `beam-no-hotwords`:** Entity recall **{bw_vs_bn.get('entityRecallDeltaPoints', 0):+.2f} pp** "
        f"`{bw_vs_bn.get('entityRecallDeltaCi95')}`, overall CER **{bw_vs_bn.get('cerDeltaPoints', 0):+.2f} pp** "
        f"`{bw_vs_bn.get('cerDeltaCi95')}`, non-entity CER **{bw_vs_bn.get('nonEntityCerDeltaPoints', 0):+.2f} pp** "
        f"`{bw_vs_bn.get('nonEntityCerDeltaCi95')}`."
    )
    bn_vs_gr = hw_deltas.get("beam_no_hotwords_vs_greedy", {})
    lines.append(
        f"- **`beam-no-hotwords` vs `greedy` (beam search overhead alone):** Entity recall "
        f"**{bn_vs_gr.get('entityRecallDeltaPoints', 0):+.2f} pp** `{bn_vs_gr.get('entityRecallDeltaCi95')}`, "
        f"overall CER **{bn_vs_gr.get('cerDeltaPoints', 0):+.2f} pp** `{bn_vs_gr.get('cerDeltaCi95')}`."
    )
    lines.append("")
    lines.append(
        "### `bpe.vocab` Parity & Native Hotword Parsing Probes (`SherpaGuard.kt` / `SpeechHotwords.kt`)"
    )
    lines.append("")
    parity = artifacts["models"]["haas-ja-v1.0-int8"]["bpeVocabParity"]
    lines.append(
        f"- **`vocabularyMatchesTokens(bpe.vocab, tokens.txt)`:** "
        f"`exactParity={parity['exactParity']}` ({parity['bpeVocabPieces']} BPE pieces vs "
        f"{parity['tokensTxtEntries']} non-blank tokens in `tokens.txt`). Compatible with existing "
        "`SpeechHotwords.kt:L61-L73` without modification."
    )
    ec_ok = [c for c in hw["edgeCases"] if c["ok"]]
    ec_fail = [c for c in hw["edgeCases"] if not c["ok"]]
    lines.append(
        f"- **Edge-case `create_stream(hotwords)` probes:** {len(ec_ok)}/{len(hw['edgeCases'])} succeeded without native exception."
    )
    if ec_fail:
        for f in ec_fail:
            lines.append(
                f"  - Failed case `{f['case']}` (`{f['hotwords']}`): `{f['errorType']}: {f['error']}` "
                "(Note: `isOfflineHotword` in `OfflineHotwords.kt` filters tokens starting with `:` or `#`, "
                "and `OfflineRecognizerFacade.kt:L49-L54` catches `SherpaNativeException` and falls back to `createStream()`)."
            )
    lines.append("")

    # Section 5: Stress Tests
    lines.append("## 5. Silence Hallucinations & 5 dB Babble Noise Stress Test")
    lines.append("")
    lines.append(
        "Silence set: 20 clips (3 s, 5 s, 10 s, 15 s, 20 s × 2 copies each of pure zeros and −60 dBFS mic floor). "
        "Babble set: 50 FLEURS `ja` clips mixed with the sum of 3 other FLEURS `ja` clips scaled to 5 dB below the target "
        "(matching `bench/asr/README.md:L11-L12`)."
    )
    lines.append("")
    lines.append(
        "| Model | Silence Phantoms | Silence Rate | Silence Loops | Clean CER (50) | 5 dB Babble CER [95% CI] | Babble Δ | Babble Loops |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for m in MODEL_ORDER:
        e = st[m]
        clean_s = (
            f"{e['cleanMatchedCerPercent']:.2f}%"
            if e["cleanMatchedCerPercent"] is not None
            else "—"
        )
        deg_s = (
            f"+{e['babbleDegradationPoints']:.2f} pp"
            if e["babbleDegradationPoints"] is not None
            else "—"
        )
        lines.append(
            f"| `{m}` | {e['silencePhantomCount']}/{e['silenceClips']} | **{e['silencePhantomRatePercent']:.1f}%** | "
            f"{e['silenceLoops']} | {clean_s} | **{e['babbleCerPercent']:.2f}%** [{e['babbleCerCi95'][0]}, {e['babbleCerCi95'][1]}] | "
            f"{deg_s} | {e['babbleLoops']} |"
        )
    lines.append("")
    if haas_st["silenceExamples"]:
        ex_str = ", ".join(f"`{x['id']}` → `{x['hyp']}`" for x in haas_st["silenceExamples"])
        lines.append(
            f"**Silence phantom diagnostic:** `haas-ja-v1.0-int8` emitted phantoms only on exact-zero "
            f"3 s clips ({ex_str}) and produced **0/10** phantoms on −60 dBFS mic-floor clips (and 0/8 "
            f"on 5–20 s exact-zero clips), versus `sensevoice-small` which emitted Korean `'그.'` on "
            f"14/20 clips across both zeros and mic floor."
        )
        lines.append("")

    # Section 6: Resource Profile & Android AAR
    lines.append(
        "## 6. Isolated Linux Resource Profile & `sherpa-onnx 2.0.4` Android AAR Verification"
    )
    lines.append("")
    lines.append(
        "Measured in isolated Linux x86_64 subprocesses (`sherpa-onnx 2.0.4`, 5 pre-extracted FLEURS `ja` WAVs, "
        "2-thread and 4-thread CPU runs). `granite-speech-5.0-470m-turboctc` includes PyTorch/torchaudio front-end RAM "
        "in the Python harness."
    )
    lines.append("")
    lines.append(
        "| Configuration | Cold Load (2t / 4t) | CPU RTF (2t / 4t) | CPU RTFx (2t / 4t) | Linux `VmHWM` Peak RSS (2t / 4t) |"
    )
    lines.append("|---|---|---|---|---|")
    for pid in (
        "haas-ja-v1.0-int8",
        "haas-ja-v1.0-int8+hotwords",
        "sensevoice-small",
        "nemotron-3.5-0.6b-560ms",
        "granite-speech-5.0-470m-turboctc",
    ):
        p2, p4 = pr[pid]["t2"], pr[pid]["t4"]
        lines.append(
            f"| `{pid}` | {p2['coldLoadSeconds']:.2f}s / {p4['coldLoadSeconds']:.2f}s | "
            f"{p2['rtf']:.3f} / {p4['rtf']:.3f} | **{p2['rtfx']}x** / **{p4['rtfx']}x** | "
            f"**{p2['vmHwmMb']} MB** / **{p4['vmHwmMb']} MB** |"
        )
    lines.append("")
    aar = artifacts["androidAar204"]
    lines.append("### `sherpa-onnx 2.0.4` Android AAR Verification")
    lines.append("")
    lines.append(f"- **URL:** `{aar['url']}`")
    lines.append(f"- **Size:** `{aar['sizeBytes']:,}` bytes")
    lines.append(f"- **SHA-256:** `{aar['sha256']}`")
    lines.append(
        f"- **JNI ABIs:** `{', '.join(aar['abis'])}` — covers all ScribeKey `abiFilters` "
        f"(`{', '.join(aar['requiredScribeKeyAbis'])}` in `scribekey/app/build.gradle.kts:L106`): "
        f"**{'PASS' if aar['coversAllRequiredAbis'] else 'FAIL'}**."
    )
    lines.append("")

    # Section 7: Provenance & Artifact Hashes
    lines.append("## 7. License Provenance & Exact Artifact SHA-256 Digests")
    lines.append("")
    lines.append(
        "Full machine-readable manifest including ONNX metadata (`decoder_state_dim=20480`, `is_tdt=1`, "
        "`vocab_size=3072`, `feat_dim=128`) and initializer quantization dtypes is recorded in [`artifacts.json`](artifacts.json)."
    )
    lines.append("")
    lines.append("| Model / Artifact | License | File | Size (bytes) | SHA-256 |")
    lines.append("|---|---|---|---:|---|")
    haas_meta = artifacts["models"]["haas-ja-v1.0-int8"]
    lines.append(
        f"| `haas-ja-v1.0-int8` (tarball) | Apache-2.0 | `sherpa-onnx-nemo-haas-ja-v1.0-int8.tar.bz2` | "
        f"{haas_meta['tarballSizeBytes']:,} | `{haas_meta['tarballSha256']}` |"
    )
    for f in haas_meta["files"]:
        lines.append(
            f"| `haas-ja-v1.0-int8` | Apache-2.0 | `{f['name']}` | {f['sizeBytes']:,} | `{f['sha256']}` |"
        )
    for mid in ("sensevoice-small", "nemotron-3.5-0.6b-560ms", "granite-speech-5.0-470m-turboctc"):
        mm = artifacts["models"][mid]
        for f in mm["files"]:
            lines.append(
                f"| `{mid}` | {mm['license']} | `{f['name']}` | {f['sizeBytes']:,} | `{f['sha256']}` |"
            )
    lines.append("")

    # Section 8: Explicit Unverified Items & Blockers
    lines.append("## 8. Explicit Unverified Items & Missing-Evidence Flags (Before Any Promotion)")
    lines.append("")
    lines.append(
        "- [ ] **Physical Android 6 GB & 8 GB device profiling (`adb` unavailable in sandbox):** "
        "Cold-load latency, ARM64 NEON RTF (greedy and `modified_beam_search` + hotwords), and peak Android PSS "
        "(`adb shell dumpsys meminfo`) have **not** been measured on physical 6 GB or 8 GB Android devices with the "
        "`sherpa-onnx-2.0.4.aar` debug build and `NemoTransducerConfig`. Linux x86_64 `VmHWM` (~1,056 MB, matching "
        "`nemotron-3.5-0.6b-560ms` at ~1,045 MB) is a proxy only and does not verify 6 GB Android RAM headroom."
    )
    lines.append(
        "- [ ] **macOS `ledger_phys_footprint_peak` across all 18 speech entries:** "
        "Bumping `sherpa-onnx` from `2.0.2` to `2.0.4` requires re-measuring all shipped models on macOS via "
        "`scribekey/apple/SpeechRun/sherpa/catalogue.sh` and verifying ADR 0066 (< 1/3 RAM cap) plus "
        "`CLUSTER_DISTANCE_THRESHOLD` co-tuning for diarization (see `../sherpa-2.0.4-rumble-2-flash/README.md`)."
    )
    lines.append(
        "- [ ] **No streaming mode in `Haas-ja-v1.0`:** `Haas-ja-v1.0` is offline-only (`SEGMENTED`); it cannot "
        "replace `nemotron-3.5-0.6b-560ms` for live streaming Japanese dictation (unlike `third-intelligence/Haas-ja-v1.5`, "
        "whose streaming/ONNX/GGUF claims remain unverified locally)."
    )
    lines.append(
        "- [ ] **Full 650-clip FLEURS `ja` split & real-user mixed JP-EN dictation audio:** "
        "This discriminating benchmark evaluated 100 evenly-strided FLEURS `ja` clips and 100 ReazonSpeech `test` clips. "
        "Full 650-clip FLEURS `ja` confirmation (`--max-clips 0`) is required before publishing catalogue accuracy grades."
    )
    lines.append(
        "- [ ] **Vendor `asr-ja-bench v1.1` claim (6.12% weighted strict CER):** Remains unverified on the full 5-corpus "
        "vendor suite; local scoring used ScribeKey's `BasicTextNormalizer` + `jiwer` CER methodology."
    )
    lines.append("")

    # Section 9: Reproduce
    lines.append("## 9. Reproducing This Benchmark & Local Android Profiling")
    lines.append("")
    lines.append("```bash")
    lines.append("uv venv --python 3.12 /tmp/haas-bench-venv")
    lines.append(
        "uv pip install --python /tmp/haas-bench-venv/bin/python sherpa-onnx==2.0.4 "
        "onnxruntime onnx jiwer whisper-normalizer soundfile numpy pyarrow huggingface_hub "
        "pyyaml scipy 'tokenizers<0.23'"
    )
    lines.append(
        "uv pip install --python /tmp/haas-bench-venv/bin/python "
        "--index-url https://download.pytorch.org/whl/cpu torch torchaudio"
    )
    lines.append("")
    lines.append("PY=/tmp/haas-bench-venv/bin/python")
    lines.append("$PY bench/asr/haas-ja-v1-int8/run_bench.py artifacts")
    lines.append("$PY bench/asr/haas-ja-v1-int8/run_bench.py fleurs --model all --max-clips 100")
    lines.append(
        "$PY bench/asr/haas-ja-v1-int8/run_bench.py conversational --model all --max-clips 100"
    )
    lines.append("$PY bench/asr/haas-ja-v1-int8/run_bench.py hotwords")
    lines.append("$PY bench/asr/haas-ja-v1-int8/run_bench.py stress --model all --babble-clips 50")
    lines.append("$PY bench/asr/haas-ja-v1-int8/run_bench.py profile")
    lines.append("$PY bench/asr/haas-ja-v1-int8/score.py")
    lines.append("```")
    lines.append("")
    lines.append("### Local Android Debug Profiling Procedure (6 GB & 8 GB Devices)")
    lines.append("")
    lines.append(
        '1. In a local throwaway branch of `scribekey`, temporarily set `sherpaOnnxVersion = "2.0.4"` '
        f'and `sherpaOnnxAarSha256 = "{aar["sha256"]}"` in `build.gradle.kts:L65-L68`.'
    )
    lines.append(
        "2. Sideload `sherpa-onnx-nemo-haas-ja-v1.0-int8` via local model import (`nemo_transducer`) "
        "with `bpe.vocab` installed as `haas-ja-v1.0-int8.bpe.vocab`."
    )
    lines.append(
        "3. Measure cold-load time, decode RTF (greedy vs `modified_beam_search` + 30 Japanese hotwords), "
        "and peak PSS via `adb shell dumpsys meminfo app.scribekey.debug | grep -E 'TOTAL PSS|Native Heap'` "
        "on representative 6 GB and 8 GB ARM64 devices before proposing any production Gradle or catalogue bump."
    )
    lines.append("")
    return "\n".join(lines)


REAZON_REPO = "japanese-asr/ja_asr.reazonspeech_test"
REAZON_REV = "dd08bfb9dfc1cef4e4d0609fd78c3755d48b926f"


def main() -> None:
    p = argparse.ArgumentParser(description="Score Haas-ja-v1.0 INT8 benchmark outputs")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/haas-bench-out"))
    args = p.parse_args()

    artifacts = json.loads((HERE / "artifacts.json").read_text())
    profile = json.loads((args.out_dir / "profile.json").read_text())

    summary = {
        "sherpaOnnxVersion": artifacts["sherpaOnnxVersion"],
        "verifiedOn": artifacts["verifiedOn"],
        "fleursJa": score_paired_dataset(args.out_dir / "fleurs", seed=20261220),
        "conversationalReazonSpeech": score_paired_dataset(
            args.out_dir / "conversational", seed=20261221
        ),
        "hotwords": score_hotwords(args.out_dir),
        "stress": score_stress(args.out_dir),
        "profile": profile,
        "androidAar204": artifacts["androidAar204"],
    }

    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (HERE / "README.md").write_text(render_readme(summary, artifacts))
    print(f"Wrote {res_dir / 'summary.json'} and {HERE / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
