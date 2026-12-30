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
import sys
from pathlib import Path

from whisper_normalizer.basic import BasicTextNormalizer

ASR_ROOT = Path(__file__).resolve().parents[1]
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common.scoring import score_entities, score_fleurs, score_stress

ALL_LANGS = ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"]
basic_norm = BasicTextNormalizer()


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
        "fleurs": score_fleurs(args.out_dir, fleurs_ref_dir, all_langs=ALL_LANGS, seed=20261219),
        "entities": score_entities(args.out_dir, seed=20261220),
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
