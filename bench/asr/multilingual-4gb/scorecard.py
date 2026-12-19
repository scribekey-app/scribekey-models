#!/usr/bin/env python3
"""Merge per-language benchmark outputs and generate summary.json + scorecard.md."""

from __future__ import annotations

import json
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
BASELINE_DIR = BENCH_DIR.parent / "fleurs" / "results"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_fleurs(pattern: str, out_name: str) -> dict:
    files = sorted(RESULTS_DIR.glob(pattern))
    if not files:
        existing = RESULTS_DIR / out_name
        if existing.exists():
            return load_json(existing)
        raise SystemExit(f"No result files matching {pattern}")
    merged: dict = {}
    all_results: dict = {}
    for p in files:
        data = load_json(p)
        if not merged:
            merged = {k: v for k, v in data.items() if k != "results"}
        all_results.update(data.get("results", {}))
    merged["results"] = dict(sorted(all_results.items()))
    out_path = RESULTS_DIR / out_name
    out_path.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return merged


def find_profile(profiles: list[dict], model: str, threads: int) -> dict | None:
    for p in profiles:
        if p["model"] == model and p["threads"] == threads:
            return p
    return None


def main() -> None:
    # 1. Consolidate split JSON files into clean per-model JSON files
    tp2 = merge_fleurs("fleurs_transcribepsy2_*.json", "transcribepsy2.json")
    xasr = merge_fleurs("fleurs_x_asr_*.json", "x_asr_zh_en.json")
    dolphin = merge_fleurs("fleurs_dolphin_*.json", "dolphin_small.json")
    zipf_quiet = load_json(RESULTS_DIR / "fleurs_zipformer_en_live_quiet.json")
    sv_punct = load_json(RESULTS_DIR / "fleurs_sensevoice_zh_punct.json")
    host = load_json(RESULTS_DIR / "host_profile.json")

    # 2. Load shipped 4 GB catalog baselines (full FLEURS splits on sherpa-onnx 2.0.2)
    canary_base = load_json(BASELINE_DIR / "canary-180m.json")
    sv_base = load_json(BASELINE_DIR / "sensevoice-small.json")
    zipf_base = load_json(BASELINE_DIR / "zipformer-en-live.json")

    # 3. Evaluate Acceptance Gates
    # --- TranscribePsy2-250M-EU-sub ---
    eu_shared = ["en", "es", "de", "fr"]
    eu_new = ["nl", "it", "pl", "pt"]
    tp2_shared_avg = round(
        sum(tp2["results"][k]["errorPercent"] for k in eu_shared) / len(eu_shared), 2
    )
    canary_shared_avg = round(
        sum(canary_base["languages"][k]["errorPercent"] for k in eu_shared) / len(eu_shared), 2
    )
    tp2_delta = round(tp2_shared_avg - canary_shared_avg, 2)
    tp2_new_max = max(tp2["results"][k]["errorPercent"] for k in eu_new)
    tp2_acc_pass = (tp2_delta <= 1.5) and (tp2_new_max < 12.0)

    # --- X-ASR-zh-en ---
    xasr_en_05 = xasr["results"]["en@0.5"]["errorPercent"]
    xasr_en_raw = xasr["results"]["en@raw"]["errorPercent"]
    xasr_zh_05 = xasr["results"]["zh@0.5"]["errorPercent"]
    xasr_zh_raw = xasr["results"]["zh@raw"]["errorPercent"]
    zipf_en_base = zipf_base["languages"]["en"]["errorPercent"]
    sv_zh_base = sv_base["languages"]["zh"]["errorPercent"]

    xasr_en_delta = round(xasr_en_05 - zipf_en_base, 2)
    xasr_zh_delta = round(xasr_zh_05 - sv_zh_base, 2)
    xasr_acc_quiet_pass = (
        (xasr_en_delta <= 2.0)
        and (xasr_zh_delta <= 2.0)
        and (xasr_en_raw < 25.0)
        and (xasr_zh_raw < 25.0)
    )
    # Critical finding: this export is non-streaming (offline zipformer2), fails OnlineRecognizer load.

    # --- Dolphin-Small ---
    dolphin_yue = dolphin["results"]["yue"]["errorPercent"]
    sv_yue_base = sv_base["languages"]["yue"]["errorPercent"]
    yue_gain = round(sv_yue_base - dolphin_yue, 2)
    cjk_deltas = {
        lang: round(
            dolphin["results"][lang]["errorPercent"] - sv_base["languages"][lang]["errorPercent"],
            2,
        )
        for lang in ("zh", "ja", "ko")
    }
    dolphin_acc_pass = (yue_gain >= 15.0) and all(d <= 3.0 for d in cjk_deltas.values())

    # --- Licenses ---
    licenses = {
        "transcribepsy2": {
            "declaredSpdx": "Apache-2.0",
            "verdict": "HOLD (Legal review required)",
            "notes": (
                "HF model card and README declare Apache-2.0 by Tether Data, S.A. de C.V. "
                "(fine-tuned from Parakeet-TDT-0.6B-v3 CC-BY-4.0; relabeled with Nemotron-3.5 "
                "OpenMDW-1.1 and Whisper CC-BY-4.0). However, the Tether release blog states "
                "'These models are intended to support researchers and for educational purposes.' "
                "Requires written confirmation that Apache-2.0 governs commercial mobile redistribution."
            ),
        },
        "x-asr-zh-en": {
            "declaredSpdx": "Apache-2.0",
            "verdict": "PASS",
            "notes": (
                "Upstream Gilgamesh-J/X-ASR includes standard Apache-2.0 LICENSE file. "
                "Export repo csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03 "
                "lacks HF license tag metadata and should cite upstream Apache-2.0."
            ),
        },
        "dolphin-small": {
            "declaredSpdx": "Apache-2.0",
            "verdict": "PASS",
            "notes": (
                "Both upstream DataoceanAI/Dolphin and export repo "
                "csukuangfj/sherpa-onnx-dolphin-small-ctc-multi-lang-int8-2025-04-02 "
                "declare standard Apache-2.0."
            ),
        },
    }

    summary = {
        "sherpaOnnx": "2.0.2",
        "provider": "cpu",
        "fleursClipsPerLanguage": 100,
        "baselines": {
            "canary-180m": canary_base["languages"],
            "sensevoice-small": sv_base["languages"],
            "zipformer-en-live": zipf_base["languages"],
            "zipformer-en-live-quiet-100": zipf_quiet["results"],
            "sensevoice-small-zh-punct-100": sv_punct["results"]["zh"],
        },
        "hostProfiles": host["profiles"],
        "candidates": {
            "transcribepsy2": {
                "source": "qvac/TranscribePsy2-250M-EU-sub@c3f5ba66eac9",
                "runtime": "nemo_transducer (offline; INT8 encoder/decoder + FP32 joiner)",
                "diskMb": find_profile(host["profiles"], "transcribepsy2", 2)["diskMb"],
                "fleurs": tp2["results"],
                "gates": {
                    "accuracy": "PASS" if tp2_acc_pass else "FAIL",
                    "sharedEuAvgWer": tp2_shared_avg,
                    "canarySharedEuAvgWer": canary_shared_avg,
                    "sharedEuDeltaPp": tp2_delta,
                    "newEuMaxWer": tp2_new_max,
                    "android4gbMemory": "PENDING (4 GB device run required; HIGH RISK — host peak RSS 1098 MB vs canary 765 MB)",
                    "android4gbSpeed": "PENDING (4 GB device run required; host 2T RTF 0.150 / 4T RTF 0.086)",
                    "license": licenses["transcribepsy2"]["verdict"],
                },
                "overall": "HOLD — Accuracy PASS, Export PASS (FP32 joiner required), License HOLD, 4 GB PSS PENDING (High Risk)",
            },
            "x-asr-zh-en": {
                "source": "csukuangfj2/sherpa-onnx-x-asr-zipformer-transducer-zh-en-punct-int8-2026-06-03@ce812cc05d85",
                "runtime": "zipformer2 offline transducer (NOT streaming; OnlineRecognizer load fails)",
                "diskMb": find_profile(host["profiles"], "x-asr-zh-en", 1)["diskMb"],
                "fleurs": xasr["results"],
                "gates": {
                    "streamingSupport": "FAIL (non-streaming zipformer2 export; missing encoder_dims metadata)",
                    "accuracyAndQuietAudio": "PASS" if xasr_acc_quiet_pass else "FAIL",
                    "enDeltaVsZipformerPp": xasr_en_delta,
                    "zhDeltaVsSenseVoicePp": xasr_zh_delta,
                    "rawQuietEnWer": xasr_en_raw,
                    "rawQuietZhCer": xasr_zh_raw,
                    "android4gbMemory": "PENDING (4 GB device run required; host peak RSS 746 MB offline vs 287 MB streaming zipformer-en-live)",
                    "android4gbSpeed": "FAIL for live streaming (non-streaming export); offline host 1T RTF 0.122",
                    "license": licenses["x-asr-zh-en"]["verdict"],
                },
                "overall": "FAIL (as live streaming candidate — export is offline-only); PASS on quiet-audio & accuracy if evaluated as offline zh-en model",
            },
            "dolphin-small": {
                "source": "csukuangfj/sherpa-onnx-dolphin-small-ctc-multi-lang-int8-2025-04-02@c8b6689509ac",
                "runtime": "dolphin_ctc (offline; requires prototype JNI wrapper on Android)",
                "diskMb": find_profile(host["profiles"], "dolphin-small", 2)["diskMb"],
                "fleurs": dolphin["results"],
                "gates": {
                    "accuracy": "FAIL" if not dolphin_acc_pass else "PASS",
                    "yueImprovementPp": yue_gain,
                    "cjkDeltasVsSenseVoicePp": cjk_deltas,
                    "englishWer": dolphin["results"]["en"]["errorPercent"],
                    "android4gbMemory": "PENDING (4 GB device run required; host peak RSS 813 MB vs sensevoice 527 MB)",
                    "android4gbSpeed": "PENDING (4 GB device run required; host load 1.11 s, 2T RTF 0.153 / 4T RTF 0.091)",
                    "license": licenses["dolphin-small"]["verdict"],
                },
                "overall": "FAIL — Beats SenseVoice on yue (-15.93 pp), but regresses on zh (+5.13 pp) & ja (+3.95 pp), fails en (99.96% WER), and lacks punctuation",
            },
        },
        "licenses": licenses,
    }

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 4. Generate concise scorecard.md
    lines = [
        "# 4 GB Android Multilingual Speech Benchmark Scorecard (sherpa-onnx 2.0.2)",
        "",
        "| Candidate | Mode / Runtime | Disk | Accuracy Gate | Quiet-Audio Gate | License Gate | Host Peak RSS (30.8 s) | 4 GB Android PSS / Speed Gate | Overall Verdict |",
        "| --- | --- | ---: | --- | --- | --- | ---: | --- | --- |",
        f"| **TranscribePsy2-250M-EU-sub** (`c3f5ba66`) | Offline `nemo_transducer` (INT8 enc/dec + FP32 joiner) | {summary['candidates']['transcribepsy2']['diskMb']} MB | **PASS** (EU4 avg {tp2_shared_avg}% vs Canary {canary_shared_avg}%; new EU max {tp2_new_max}% < 12%) | N/A (offline) | **HOLD** (Apache-2.0 vs Tether research/education blog wording) | 1,098.2 MB (vs Canary 765.1 MB) | **PENDING** (4 GB device required; High PSS Risk) | **HOLD** |",
        f"| **X-ASR-zh-en** (`ce812cc0`) | **Offline** `zipformer2` (NOT streaming) | {summary['candidates']['x-asr-zh-en']['diskMb']} MB | **PASS** (`en@0.5` {xasr_en_05}% vs 9.63%; `zh@0.5` {xasr_zh_05}% vs 8.05%) | **PASS** (`en@raw` {xasr_en_raw}%, `zh@raw` {xasr_zh_raw}%, 0% drop-out vs Zipformer 58.76% / 45% drop-out) | **PASS** (Apache-2.0) | 745.9 MB (vs Zipformer-live 287.0 MB) | **FAIL** streaming (offline-only export); PSS **PENDING** | **FAIL** (Live) / **CONDITIONAL** (Offline) |",
        f"| **Dolphin-Small** (`c8b66895`) | Offline `dolphin_ctc` (needs JNI wrapper) | {summary['candidates']['dolphin-small']['diskMb']} MB | **FAIL** (`yue` {dolphin_yue}% beats SV by {yue_gain} pp, but `zh` +{cjk_deltas['zh']} pp & `ja` +{cjk_deltas['ja']} pp > +3 pp; `en` 99.96% WER) | N/A (offline) | **PASS** (Apache-2.0) | 813.2 MB (vs SenseVoice 527.1 MB) | **PENDING** (4 GB device required; needs JNI wrapper) | **FAIL** |",
        "",
        "> **Note:** Physical 4 GB Android PSS, cold load time, and on-device RTF cannot be measured on this Linux x86_64 sandbox (`adb devices` empty). Host Linux RSS and RTF are reported alongside all three shipped 4 GB baselines (`canary-180m`, `sensevoice-small`, `zipformer-en-live`); run `./android_4gb_bench.sh` on a 4 GB Standard-tier Android phone to close the on-device gates.",
        "",
    ]
    (RESULTS_DIR / "scorecard.md").write_text("\n".join(lines), encoding="utf-8")
    print("Generated results/summary.json and results/scorecard.md")


if __name__ == "__main__":
    main()
