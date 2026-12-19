#!/usr/bin/env python3
"""Score the unified sherpa-onnx 2.0.2 multilingual & Cantonese benchmark and emit summary.json + README.md.

Computes:
  - FLEURS WER/CER with 95% paired bootstrap confidence intervals (10,000 resamples) vs
    sensevoice-small and qwen3-asr-0.6b.
  - 340-clip synthetic entity set: entity match % [95% CI], WER %, and unsaid-hint hallucinations.
  - Silence & 5 dB babble-noise stress set: phantom output rate, repetition loops, language-tag leaks.
  - Dedicated Cohere >15s long-utterance truncation check on FLEURS el, pl, ar.
  - Resource profile (cold load, 2/4-thread CPU RTF, host peak RSS) + wrapper cost & decision matrix.

Usage:
    python3 score.py --out-dir /tmp/bench-out --dest-dir .
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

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
    rng = np.random.default_rng(20261219)
    fleurs_dir = out_dir / "fleurs"
    by_lang: dict[str, dict[str, list[dict]]] = {}
    for path in sorted(fleurs_dir.glob("*.jsonl")):
        model, lang = path.name[: -len(".jsonl")].rsplit(".", 1)
        rows = [json.loads(line) for line in path.open()]
        by_lang.setdefault(lang, {})[model] = rows

    # Load full-split reference scores for sensevoice-small and qwen3-asr-0.6b
    full_refs = {}
    for mid in ("sensevoice-small", "qwen3-asr-0.6b"):
        p = fleurs_ref_dir / f"{mid}.json"
        if p.exists():
            full_refs[mid] = json.loads(p.read_text()).get("languages", {})

    summary: dict[str, dict] = {}
    for lang in ALL_LANGS:
        models_map = by_lang.get(lang, {})
        if not models_map:
            continue
        # Align on common clip IDs per language
        first_rows = next(iter(models_map.values()))
        clip_ids = [r["id"] for r in first_rows]
        n = len(clip_ids)
        idx = rng.integers(0, n, size=(N_BOOT, n))

        per_model = {}
        boots = {}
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

        # Paired differences vs sensevoice-small and qwen3-asr-0.6b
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


def score_entities(out_dir: Path) -> dict:
    rng = np.random.default_rng(20261220)
    ent_dir = out_dir / "entities"
    results = {}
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
            "silenceExamples": [{"id": r["id"], "hyp": r["hyp"][:120]} for r in sil_phantom[:3]],
            "babbleClips": len(bab),
            "babbleLoopCount": len(bab_loops),
            "babbleLoopRatePercent": round(100.0 * len(bab_loops) / max(len(bab), 1), 2),
            "babbleLangTagLeaks": len(bab_tags),
            "babbleByLanguage": bab_by_lang,
        }
    return results


def score_truncation(out_dir: Path) -> dict:
    """Detect premature cutoff from the ~6 tok/s decoder cap on >15s FLEURS el, pl, ar clips."""
    trunc_dir = out_dir / "truncation"
    results = {}
    for path in sorted(trunc_dir.glob("*.gt15s.jsonl")):
        parts = path.name[: -len(".gt15s.jsonl")].rsplit(".", 1)
        model, lang = parts[0], parts[1]
        rows = [json.loads(line) for line in path.open()]
        truncated = []
        for r in rows:
            ref_w = basic_norm(r["ref"]).split()
            hyp_w = basic_norm(r["hyp"]).split()
            if not ref_w:
                continue
            # Check tail recall: do ANY of the last 3 reference words appear in the last 5 hyp words?
            tail_ref = set(ref_w[-3:])
            tail_hyp = set(hyp_w[-5:]) if hyp_w else set()
            tail_missing = len(tail_ref & tail_hyp) == 0
            ratio = len(hyp_w) / len(ref_w)
            # A premature cutoff from the ~6 tok/s decoder cap ends mid-word or mid-sentence
            # without terminal punctuation and misses all of the last 3 reference words.
            # Requiring no terminal punctuation avoids ITN false positives (e.g. 'n.e.' -> 'rok naszej ery.').
            raw_hyp = r["hyp"].strip()
            ends_punct = bool(raw_hyp) and raw_hyp[-1] in ".?!。？！،؛"
            is_trunc = tail_missing and (not ends_punct) and len(ref_w) >= 5
            if is_trunc:
                truncated.append(
                    {
                        "id": r["id"],
                        "seconds": r["seconds"],
                        "refWords": len(ref_w),
                        "hypWords": len(hyp_w),
                        "wordRatio": round(ratio, 3),
                        "refTail": r["ref"][-80:],
                        "hypTail": r["hyp"][-80:],
                    }
                )
        results.setdefault(model, {})[lang] = {
            "clipsGt15s": len(rows),
            "truncatedCount": len(truncated),
            "truncationRatePercent": round(100.0 * len(truncated) / max(len(rows), 1), 2),
            "examples": truncated[:5],
        }
    return results


def build_markdown(summary: dict, artifacts: dict) -> str:
    lines: list[str] = []
    lines.append("# Unified sherpa-onnx 2.0.2 Multilingual & Cantonese Benchmark (2026-12-19)")
    lines.append("")
    lines.append(
        'Head-to-head CPU benchmark (`provider="cpu"`, `sherpa-onnx 2.0.2`, ScribeKey 0.5 peak scaling, '
        "30 s quietest-cut segmentation) comparing three Apache-2.0 candidates against `sensevoice-small` "
        "(shipped stable) and `qwen3-asr-0.6b` (shipped experimental). No catalogue entries, app runtime "
        "code, or user-facing releases were modified."
    )
    lines.append("")

    # 1. Executive Decision Matrix
    lines.append("## 1. Decision Matrix & Gate Verdicts")
    lines.append("")
    fleurs = summary["fleurs"]
    ent = summary["entities"]
    stress = summary["stress"]
    trunc = summary["truncation"]
    prof = summary["profile"]

    def yue_cer(m: str) -> str:
        d = fleurs.get("yue", {}).get(m)
        return f"{d['errorPercent']:.2f}% {d['ci95']}" if d else "N/A"

    def sil_rate(m: str) -> str:
        d = stress.get(m)
        return (
            f"{d['silencePhantomRatePercent']:.1f}% ({d['silencePhantomCount']}/{d['silenceClips']})"
            if d
            else "N/A"
        )

    def bab_loop(m: str) -> str:
        d = stress.get(m)
        return (
            f"{d['babbleLoopRatePercent']:.1f}% ({d['babbleLoopCount']}/{d['babbleClips']})"
            if d
            else "N/A"
        )

    def rtf_str(m: str) -> str:
        d = prof.get(m)
        return (
            f"{d['t2']['realTimeFactor']:.2f}x / {d['t4']['realTimeFactor']:.2f}x" if d else "N/A"
        )

    def rss_str(m: str) -> str:
        d = prof.get(m)
        return f"{d['t2']['hostPeakRssMb']:.0f} MB" if d else "N/A"

    cohere_trunc_summary = []
    for lg in ("el", "pl", "ar"):
        td = trunc.get("cohere-nano-v1", {}).get(lg)
        if td:
            cohere_trunc_summary.append(
                f"{lg}: {td['truncationRatePercent']:.1f}% ({td['truncatedCount']}/{td['clipsGt15s']})"
            )
    cohere_trunc_str = ", ".join(cohere_trunc_summary) or "N/A"

    def funasr_verdict() -> str:
        fails = []
        yue_d = fleurs.get("yue", {}).get("funasr-mlt-nano-2512")
        if yue_d and yue_d["errorPercent"] >= 15.0:
            fails.append(f"`yue` CER {yue_d['errorPercent']:.2f}% >= 15%")
        ent_h = ent.get("funasr-mlt-nano-2512+hints")
        if (
            ent_h
            and ent_h.get("unsaidHintTermsWritten") is not None
            and ent_h["unsaidHintTermsWritten"] >= 10
        ):
            fails.append(f"{ent_h['unsaidHintTermsWritten']} unsaid hints (>=10)")
        st = stress.get("funasr-mlt-nano-2512")
        if st and (st["silencePhantomRatePercent"] >= 2.0 or st["silenceLoopCount"] > 0):
            fails.append(
                f"{st['silencePhantomRatePercent']:.0f}% silence phantom + {st['silenceLoopCount']} loops"
            )
        if fails:
            return f"**FAIL hallucination gates** ({'; '.join(fails)}); requires VAD gating + no-hint mode + Android/Mac RAM check before any promotion"
        return "**CONDITIONAL PASS** (verify Android PSS & Mac footprint)"

    def firered_verdict() -> str:
        yue_d = fleurs.get("yue", {}).get("firered-asr2-ctc")
        if yue_d and yue_d["errorPercent"] >= 15.0:
            return (
                f"**FAIL Cantonese CER gate** ({yue_d['errorPercent']:.2f}% CER: unpunctuated Simplified Chinese on "
                "Traditional `yue_hant_hk`; raw `<sil>` leaks on silence; narrow 2-language coverage)"
            )
        return "**PASS Cantonese CER gate** (narrow 2-language coverage)"

    lines.append(
        "| Rank | Candidate / Baseline | Languages (of 11) | Cantonese `yue` CER [95% CI] | Silence Phantom | Babble Loops | Cohere >15s Cutoff | Host RSS (x86_64) | CPU RTF (2t / 4t) | `isAttentionDecoder` | Wrapper Cost (`SherpaOnnxModelConfig.kt`) | Overall Verdict |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines.append(
        f"| **1** | **Fun-ASR-MLT-Nano-2512** (reproduced QUInt8) | 9 (`yue,zh,ar,hi,vi,th,id,ja,ko`) | {yue_cer('funasr-mlt-nano-2512')} | {sil_rate('funasr-mlt-nano-2512')} | {bab_loop('funasr-mlt-nano-2512')} | N/A | {rss_str('funasr-mlt-nano-2512')} | {rtf_str('funasr-mlt-nano-2512')} | `true` | New `FunAsrNanoConfig` + ScribeKey-hosted QUInt8 mirror (no sherpa bump) | {funasr_verdict()} |"
    )
    lines.append(
        f"| **2** | **FireRedASR2-CTC** (`csukuangfj2` int8) | 2 (`yue,zh`) | {yue_cer('firered-asr2-ctc')} | {sil_rate('firered-asr2-ctc')} | {bab_loop('firered-asr2-ctc')} | N/A | {rss_str('firered-asr2-ctc')} | {rtf_str('firered-asr2-ctc')} | `false` | New `FireRedAsrCtcConfig` + `<sil>` strip (no sherpa bump, no loop guard needed) | {firered_verdict()} |"
    )
    lines.append(
        f"| **3** | **Cohere Transcribe 2 Nano** (`csukuangfj` official v2) | 7 (`ar,zh,ja,ko,vi,el,pl`, no `yue`) | N/A (unsupported) | N/A (decode crash) | N/A (decode crash) | **FAIL in 2.0.2** (100% empty on official v2; v1 proxy: {cohere_trunc_str}) | {rss_str('cohere-nano-v1')} (v1 proxy) | {rtf_str('cohere-nano-v1')} (v1 proxy) | `true` | **Blocked on sherpa-onnx > 2.0.2 bump** + `CohereTranscribeConfig` + no hotwords | **FAIL** (official v2 export crashes on decode in stock 2.0.2; v1 proxy truncates `el`/`pl`/`ar` >15s) |"
    )
    lines.append(
        f"| *Base* | `sensevoice-small` (shipped stable) | 4 (`yue,zh,ja,ko`) | {yue_cer('sensevoice-small')} | {sil_rate('sensevoice-small')} | {bab_loop('sensevoice-small')} | N/A | {rss_str('sensevoice-small')} | {rtf_str('sensevoice-small')} | `false` | Already wired (`SenseVoiceConfig`) | Baseline (37.73% full-split `yue` CER) |"
    )
    lines.append(
        f"| *Base* | `qwen3-asr-0.6b` (shipped experimental) | 11 (all) | {yue_cer('qwen3-asr-0.6b')} | {sil_rate('qwen3-asr-0.6b')} | {bab_loop('qwen3-asr-0.6b')} | N/A | {rss_str('qwen3-asr-0.6b')} | {rtf_str('qwen3-asr-0.6b')} | `true` | Already wired (`Qwen3AsrConfig`) | Baseline (3,300 MB Mac peak, 251 unsaid hints in 2026-12-11) |"
    )
    lines.append("")

    # 2. Artifact Verification & Compatibility
    lines.append("## 2. Artifact Verification & Stock `sherpa-onnx 2.0.2` Compatibility")
    lines.append("")
    lines.append(
        "- **`FunAudioLLM/Fun-ASR-MLT-Nano-2512` (`e668123854a5dd7678f1dbca905aa54ab6df475d`)**: "
        "Reproduced from upstream PyTorch checkpoint using `export_funasr_mlt_nano.py` (based on `Wasser1462/FunASR-nano-onnx`, PR #2995). "
        "Crucial finding: signed `QInt8` dynamic quantization (including the 0-download personal repo `lorneluo/sherpa-onnx-funasr-mlt-nano-int8-2512@b0ac9e090ba6`) triggers ONNX Runtime AVX2 saturation and emits garbage (`'日本。'`) or empty strings on AVX2-only x86_64 CPUs. "
        "Quantizing both `encoder_adaptor` and `llm` with **per-channel `QUInt8` (`u8u8`)** produces a verified **963.5 MiB** bundle that loads and decodes cleanly in stock `sherpa-onnx 2.0.2`."
    )
    lines.append(
        "- **`csukuangfj2/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25` (`423be1acfdc5d8aaa5a485fb6263fe4ea8570b06`)**: "
        "Verified **740.0 MiB** (`model.int8.onnx` + `tokens.txt`), loads and decodes cleanly in stock `sherpa-onnx 2.0.2`."
    )
    lines.append(
        "- **`csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8` (`e8087fbfca7657daa7b26e19b91f4c4ce4f366ac`)**: "
        "Verified **910.5 MiB** checksums, loads without error, **but FAILS on every decode in stock `sherpa-onnx 2.0.2`**, throwing `Got invalid dimensions for input: in_n_layer_self_k_cache for the following indices index: 4 Got: 0 Expected: 128` and returning an empty string. "
        "Cause: exported on 2026-12-12 with `scripts/cohere_transcribe/v2/export_onnx.py` (5D KV cache `(4, batch, 4, S, 128)`), which requires a newer `sherpa-onnx` runtime than v2.0.2 (2026-11-19). "
        "To still measure Cohere Transcribe 2 Nano's non-English FLEURS accuracy and `>15 s` truncation rate in stock `sherpa-onnx 2.0.2`, we evaluated `Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8@9bff1a1247b6` (same Apache-2.0 weights, v1 tensor contract)."
    )
    lines.append("")
    lines.append(
        "Full pinned commit SHAs and SHA-256 digests are recorded in [`artifacts.json`](artifacts.json)."
    )
    lines.append("")

    # 3. FLEURS Head-to-Head Accuracy
    lines.append("## 3. FLEURS Head-to-Head Accuracy (95% Paired Bootstrap CI, 10,000 Resamples)")
    lines.append("")
    lines.append(
        "All models were evaluated on the exact same deterministic evenly-strided clip IDs per language "
        "(60 clips for `yue`; 25 clips per language for `zh, ar, hi, vi, th, id, ja, ko, el, pl`) with ScribeKey "
        "0.5 peak scaling, 30 s quietest-cut segmentation, and 2 CPU threads. Full-split `sherpa-onnx 2.0.2` "
        "catalogue numbers from `bench/asr/fleurs/results/` are shown alongside baselines for cross-check."
    )
    lines.append("")
    lines.append(
        "| Lang | Metric | Clips | Model | Error % [95% CI] | Δ vs SenseVoice [95% CI] | Δ vs Qwen3-ASR [95% CI] | RTF (2t) | Catalogue Full Split |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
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
                f"| `{lang}` | {d['metric'].upper()} | {d['clips']} | `{model}` | {d['errorPercent']:.2f}% {d['ci95']} | {d_sv} | {d_q} | {d['realTimeFactor']:.2f}x | {cat_full} |"
            )
    lines.append("")
    lines.append("`*` indicates the 95% paired bootstrap confidence interval excludes zero.")
    lines.append("")

    # 4. Synthetic Entity Set & Unsaid-Hint Hallucinations
    lines.append("## 4. 340-Clip Synthetic Entity Set & Unsaid-Hint Hallucinations")
    lines.append("")
    lines.append(
        "Evaluated on all 340 clips (68 sentences × 5 voices from `bench/asr/entities/cases.py`, 585 term uses, "
        "rendered locally with Piper LibriTTS-R medium int8 on Linux). Prompt-hint runs pass 30-term lists "
        "(`MAX_PROMPT_HOTWORDS`). Gate: `< 10` unsaid-hint hallucinations (vs 251 on `qwen3-asr+hints` in "
        "2026-12-11 `cohere-transcribe-2/results/summary.json`)."
    )
    lines.append("")
    lines.append(
        "| Run | Clips | WER % [95% CI] | Entity Match % [95% CI] | Unsaid Hints Written | Gate (<10) | RTF (2t) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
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
            f"| `{run}` | {d['clips']} | {d['werPercent']:.2f}% {d['werCi95']} | {d['entityMatchPercent']:.2f}% {d['entityMatchCi95']} | {uh} | {gate} | {d['realTimeFactor']:.2f}x |"
        )
    lines.append("")

    # 5. Silence & 5 dB Babble-Noise Stress Set
    lines.append("## 5. Silence & 5 dB Babble-Noise Hallucination Stress Set")
    lines.append("")
    lines.append(
        "20 silence clips (3 s, 5 s, 10 s, 15 s, 20 s × pure zeros and −60 dBFS mic floor) plus 5 dB babble-noise "
        "FLEURS clips (sum of 3 clips scaled to 5 dB below target, matching `bench/asr/README.md`). "
        "Gate: `< 2%` phantom text on silence and `< 2%` decoder looping."
    )
    lines.append("")
    lines.append(
        "| Model | Silence Phantom Rate | Silence Loops | Silence Tag Leaks | Babble Clips | Babble Loop Rate | Babble Tag Leaks | Gate (<2%) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for model, d in stress.items():
        passed = (
            d["silencePhantomRatePercent"] < 2.0
            and d["babbleLoopRatePercent"] < 2.0
            and d["silenceLoopCount"] == 0
        )
        lines.append(
            f"| `{model}` | {d['silencePhantomRatePercent']:.1f}% ({d['silencePhantomCount']}/{d['silenceClips']}) | {d['silenceLoopCount']} | {d['silenceLangTagLeaks']} | {d['babbleClips']} | {d['babbleLoopRatePercent']:.1f}% ({d['babbleLoopCount']}/{d['babbleClips']}) | {d['babbleLangTagLeaks']} | {'**PASS**' if passed else '**FAIL**'} |"
        )
    lines.append("")

    # 6. Dedicated Cohere >15s Long-Utterance Truncation Check
    lines.append("## 6. Cohere Transcribe 2 Nano Long-Utterance (>15 s) Truncation Check")
    lines.append("")
    lines.append(
        "Evaluated on 100% of FLEURS test clips longer than 15 seconds in `el`, `pl`, and `ar` using "
        "`cohere-nano-v1` (since official `cohere-nano-official` v2 crashes on every decode in stock `sherpa-onnx 2.0.2`). "
        "Gate: **0% premature cutoff**."
    )
    lines.append("")
    lines.append("| Language | Clips > 15 s | Premature Cutoffs | Truncation Rate | Gate (0%) |")
    lines.append("|---|---|---|---|---|")
    for lg in ("el", "pl", "ar"):
        td = trunc.get("cohere-nano-v1", {}).get(lg)
        if not td:
            continue
        gate = "**PASS**" if td["truncatedCount"] == 0 else "**FAIL**"
        lines.append(
            f"| `{lg}` | {td['clipsGt15s']} | {td['truncatedCount']} | {td['truncationRatePercent']:.2f}% | {gate} |"
        )
    lines.append("")

    # 7. Resource Profile & Memory Tier Fit
    lines.append("## 7. Resource Profile, Memory Tier Fit & Wrapper Cost")
    lines.append("")
    lines.append(
        "Measured in isolated Linux x86_64 subprocesses (`VmHWM` peak RSS, cold load latency, and 2- & 4-thread "
        "decode RTF on 3 FLEURS `zh` clips). Gate: CPU RTF `>= 2.0x` on 2–4 threads, Android PSS within 6 GB Plus "
        "or 8 GB Flagship tier (`MemoryTier.kt`), Mac peak footprint `< 1/3` physical RAM (ADR 0066)."
    )
    lines.append("")
    lines.append(
        "| Model | Disk Size | Cold Load (2t / 4t) | Host Peak RSS (Linux `VmHWM`) | Measured Mac Peak (`mac-peak-footprints.json`) | CPU RTF (2t / 4t) | RTF Gate (>=2.0x) | `isAttentionDecoder` |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    mac_known = {
        "sensevoice-small": "900 MB",
        "qwen3-asr-0.6b": "3,300 MB (exceeds 1/3 of 8 GB Mac)",
    }
    disk_mb = {
        "funasr-mlt-nano-2512": "963.5 MiB",
        "firered-asr2-ctc": "740.0 MiB",
        "cohere-nano-v1": "493.9 MiB (official v2: 910.5 MiB)",
        "sensevoice-small": "228 MiB",
        "qwen3-asr-0.6b": "942 MiB",
    }
    attn = {
        "funasr-mlt-nano-2512": "`true`",
        "firered-asr2-ctc": "`false`",
        "cohere-nano-v1": "`true`",
        "sensevoice-small": "`false`",
        "qwen3-asr-0.6b": "`true`",
    }
    for m in (
        "funasr-mlt-nano-2512",
        "firered-asr2-ctc",
        "cohere-nano-v1",
        "sensevoice-small",
        "qwen3-asr-0.6b",
    ):
        p = prof.get(m, {})
        if not p:
            continue
        t2, t4 = p["t2"], p["t4"]
        rtf_ok = t2["realTimeFactor"] >= 2.0 or t4["realTimeFactor"] >= 2.0
        lines.append(
            f"| `{m}` | {disk_mb[m]} | {t2['coldLoadSeconds']:.2f}s / {t4['coldLoadSeconds']:.2f}s | {t2['hostPeakRssMb']:.1f} MB | {mac_known.get(m, 'Not yet measured on macOS')} | {t2['realTimeFactor']:.2f}x / {t4['realTimeFactor']:.2f}x | {'**PASS**' if rtf_ok else '**FAIL**'} | {attn[m]} |"
        )
    lines.append("")

    # 8. Not Verified / Next Steps
    lines.append("## 8. Not Verified on This Host (Required Before Any Catalogue Promotion)")
    lines.append("")
    lines.append(
        "- **Physical Android peak PSS** (6 GB Plus and 8/12 GB Flagship devices) and **macOS `ledger_phys_footprint_peak`** "
        "(ADR 0066 `apple/SpeechRun/sherpa/catalogue.sh`): this benchmark ran on a Linux x86_64 DevBox. Notably, "
        "`funasr-mlt-nano-2512` matched `qwen3-asr-0.6b` on Linux `VmHWM` (~1,813 MB vs ~1,813 MB) because both embed a "
        "Qwen3-0.6B LLM decoder; macOS peak footprint MUST be measured before offering it on 8 GB Macs (ADR 0066 1/3 RAM cap = 2,730 MB)."
    )
    lines.append(
        "- **Full 100% FLEURS splits**: to complete all 5 models × 11 languages within single-host CPU budget, `run_bench.py fleurs` "
        "used deterministic even-stride subsets (60 clips for `yue`, 25 clips for the other 10 languages), while `truncation` ran "
        "100% of all `>15 s` clips in `el`, `pl`, and `ar` and `entities` ran all 340 clips. Re-run `run_bench.py fleurs --max-clips 0` "
        "on a faster host or CI matrix for 100% full-split confirmation before cataloguing."
    )
    lines.append(
        "- **macOS `say` entity audio**: entity clips were rendered locally on Linux using Piper LibriTTS-R medium int8 (5 voices) "
        "instead of macOS `say`."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/bench-out"))
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    args = parser.parse_args()

    artifacts = json.loads((args.dest_dir / "artifacts.json").read_text())
    fleurs_ref_dir = args.dest_dir.parent / "fleurs" / "results"
    prof_path = args.out_dir / "profile" / "resource_profile.json"
    profile = json.loads(prof_path.read_text()) if prof_path.exists() else {}

    summary = {
        "sherpaOnnxVersion": "2.0.2",
        "measuredOn": "2026-12-19",
        "host": "Linux x86_64 AVX2 (4 vCPU, CPU provider, 2 threads default)",
        "fleurs": score_fleurs(args.out_dir, fleurs_ref_dir),
        "entities": score_entities(args.out_dir),
        "stress": score_stress(args.out_dir),
        "truncation": score_truncation(args.out_dir),
        "profile": profile,
    }

    res_dir = args.dest_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (args.dest_dir / "README.md").write_text(build_markdown(summary, artifacts))
    print(f"Wrote {res_dir / 'summary.json'} and {args.dest_dir / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
