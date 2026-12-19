#!/usr/bin/env python3
"""Aggregate sherpa-onnx 2.0.2 and 2.0.4 diarization benchmark outputs into summary.json."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

EMBEDDING_ORDER = [
    "nemo-titanet-small",
    "3dspeaker-campplus-zh-en",
    "3dspeaker-eres2net-en",
    "wespeaker-resnet34-lm",
]

RUNTIMES = ["2.0.2", "2.0.4"]


def _merge_sweeps(work_dir: Path, version: str) -> dict[str, Any]:
    pattern = str(work_dir / f"sweep_{version}_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No sweep files matching {pattern}")

    merged_summary: dict[str, dict[str, Any]] = {}
    clips: list[dict[str, Any]] = []
    thresholds_set: set[float] = set()

    for fp in files:
        data = json.loads(Path(fp).read_text(encoding="utf-8"))
        if not clips:
            clips = data["clips"]
        for t in data.get("thresholds", []):
            thresholds_set.add(float(t))
        for emb_id, thr_map in data["summary"].items():
            merged_summary.setdefault(emb_id, {}).update(thr_map)

    return {
        "sherpa_onnx_version": version,
        "clips": clips,
        "thresholds": sorted(thresholds_set),
        "summary": {
            emb: dict(sorted(merged_summary[emb].items()))
            for emb in EMBEDDING_ORDER
            if emb in merged_summary
        },
    }


def _load_window10m(work_dir: Path, version: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for emb in EMBEDDING_ORDER:
        p = work_dir / f"win10m_{version}_{emb}.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def _best_threshold(
    thr_map: dict[str, Any],
    stage: str,
    metric_kind: str = "forgiving",
) -> tuple[str, dict[str, Any]]:
    best_thr = min(
        thr_map.keys(),
        key=lambda t: (
            thr_map[t][stage]["overall"][metric_kind]["der"],
            thr_map[t][stage]["overall"]["strict"]["der"],
            thr_map[t][stage]["overall"]["strict"]["speaker_count_mae"],
        ),
    )
    return best_thr, thr_map[best_thr][stage]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/diarization_bench"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "summary.json",
    )
    args = parser.parse_args()

    sweeps = {v: _merge_sweeps(args.work_dir, v) for v in RUNTIMES}
    win10m = {v: _load_window10m(args.work_dir, v) for v in RUNTIMES}

    optimal: dict[str, dict[str, Any]] = {}
    for v in RUNTIMES:
        optimal[v] = {}
        for emb in EMBEDDING_ORDER:
            thr_map = sweeps[v]["summary"][emb]
            raw_best_t, raw_best = _best_threshold(thr_map, "raw", "forgiving")
            mrg_best_t, mrg_best = _best_threshold(thr_map, "merged", "forgiving")
            optimal[v][emb] = {
                "raw_optimal_threshold": float(raw_best_t),
                "raw_optimal": raw_best,
                "merged_optimal_threshold": float(mrg_best_t),
                "merged_optimal": mrg_best,
                "at_shipped_0.90": {
                    "raw": thr_map["0.90"]["raw"],
                    "merged": thr_map["0.90"]["merged"],
                },
            }

    payload = {
        "clips": sweeps["2.0.4"]["clips"],
        "thresholds": sweeps["2.0.4"]["thresholds"],
        "sweeps": {v: sweeps[v]["summary"] for v in RUNTIMES},
        "optimal": optimal,
        "window10m": win10m,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {args.output} ({args.output.stat().st_size} bytes)\n")

    # Print readable analysis tables
    print("=== OPTIMAL THRESHOLD SUMMARY (selected by overall forgiving DER) ===")
    hdr = f"{'Runtime':7s} {'Embedding':26s} {'Stage':6s} {'OptThr':6s} {'StrictDER':9s} {'ForgDER':8s} {'SpkMAE':6s} {'Exact%':6s} | {'EN_Forg':7s} {'ZH_Forg':7s}"
    print(hdr)
    print("-" * len(hdr))
    for v in RUNTIMES:
        for emb in EMBEDDING_ORDER:
            for stage_key, thr_key, label in [
                ("raw_optimal", "raw_optimal_threshold", "raw"),
                ("merged_optimal", "merged_optimal_threshold", "merged"),
            ]:
                st = optimal[v][emb][stage_key]
                thr = optimal[v][emb][thr_key]
                ov_s = st["overall"]["strict"]
                ov_f = st["overall"]["forgiving"]
                en_f = st["by_language"]["en"]["forgiving"]["der"] * 100
                zh_f = st["by_language"]["zh"]["forgiving"]["der"] * 100
                print(
                    f"{v:7s} {emb:26s} {label:6s} {thr:6.2f} "
                    f"{ov_s['der'] * 100:8.2f}% {ov_f['der'] * 100:7.2f}% "
                    f"{ov_s['speaker_count_mae']:6.2f} {ov_s['exact_speaker_count_rate'] * 100:5.1f}% | "
                    f"{en_f:6.2f}% {zh_f:6.2f}%"
                )

    print("\n=== AT SHIPPED THRESHOLD 0.90 ===")
    print(hdr)
    print("-" * len(hdr))
    for v in RUNTIMES:
        for emb in EMBEDDING_ORDER:
            for label in ("raw", "merged"):
                st = optimal[v][emb]["at_shipped_0.90"][label]
                ov_s = st["overall"]["strict"]
                ov_f = st["overall"]["forgiving"]
                en_f = st["by_language"]["en"]["forgiving"]["der"] * 100
                zh_f = st["by_language"]["zh"]["forgiving"]["der"] * 100
                print(
                    f"{v:7s} {emb:26s} {label:6s} {0.90:6.2f} "
                    f"{ov_s['der'] * 100:8.2f}% {ov_f['der'] * 100:7.2f}% "
                    f"{ov_s['speaker_count_mae']:6.2f} {ov_s['exact_speaker_count_rate'] * 100:5.1f}% | "
                    f"{en_f:6.2f}% {zh_f:6.2f}%"
                )

    print("\n=== PER-CORPUS AT MERGED OPTIMAL THRESHOLD ===")
    for v in RUNTIMES:
        for emb in EMBEDDING_ORDER:
            thr = optimal[v][emb]["merged_optimal_threshold"]
            st = optimal[v][emb]["merged_optimal"]
            parts = []
            for corp in ("ami_sdm", "ami_ihm", "voxconverse", "aishell4"):
                c = st["by_corpus"][corp]
                parts.append(
                    f"{corp}={c['strict']['der'] * 100:.1f}%/{c['forgiving']['der'] * 100:.1f}%(mae={c['strict']['speaker_count_mae']:.1f})"
                )
            print(f"{v} {emb:25s} (thr={thr:.2f}): " + " | ".join(parts))


if __name__ == "__main__":
    main()
