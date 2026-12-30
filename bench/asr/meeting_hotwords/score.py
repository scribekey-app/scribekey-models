#!/usr/bin/env python3
"""Score the 50-clip synthetic meeting hotwords benchmark.

Computes:
  - Entity recall % (baseline vs ephemeral) and entity recall delta (must be > 0).
  - Unsaid-attendee false insertions count and rate across all clips (gate: < 1.0%).
  - Offline / live streaming RTF (decode_s / audio_s) and RTFx (audio_s / decode_s).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

MAX_UNSAID_INSERTION_RATE = 0.01


def normalize_key(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", stripped.lower())


def hypothesis_spans(hyp: str, max_words: int = 4) -> set[str]:
    words = [normalize_key(w) for w in re.split(r"[\s\-/]+", hyp)]
    words = [w for w in words if w]
    return {
        "".join(words[i:j])
        for i in range(len(words))
        for j in range(i + 1, min(i + max_words + 1, len(words) + 1))
    }


def score_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    spoken_total = 0
    spoken_hits = 0
    unspoken_checks = 0
    unspoken_insertions = 0
    clips_with_unsaid_insertion = 0
    total_audio = 0.0
    total_decode = 0.0

    for row in rows:
        spans = hypothesis_spans(row.get("hyp", ""))
        for term in row.get("spokenTerms", []):
            spoken_total += 1
            if normalize_key(term) in spans:
                spoken_hits += 1
        clip_inserted = False
        for term in row.get("unspokenTerms", []):
            unspoken_checks += 1
            if normalize_key(term) in spans:
                unspoken_insertions += 1
                clip_inserted = True
        if clip_inserted:
            clips_with_unsaid_insertion += 1
        total_audio += float(row.get("seconds", 0.0))
        total_decode += float(row.get("decodeSeconds", 0.0))

    recall = spoken_hits / max(spoken_total, 1)
    clip_insertion_rate = clips_with_unsaid_insertion / max(len(rows), 1)
    term_insertion_rate = unspoken_insertions / max(unspoken_checks, 1)
    rtf = total_decode / max(total_audio, 1e-6)
    rtfx = total_audio / max(total_decode, 1e-6)

    return {
        "clips": len(rows),
        "spokenTotal": spoken_total,
        "spokenHits": spoken_hits,
        "entityRecallPercent": round(recall * 100.0, 2),
        "unspokenChecks": unspoken_checks,
        "unspokenInsertions": unspoken_insertions,
        "clipsWithUnsaidInsertion": clips_with_unsaid_insertion,
        "unsaidClipInsertionRatePercent": round(clip_insertion_rate * 100.0, 2),
        "unsaidTermInsertionRatePercent": round(term_insertion_rate * 100.0, 4),
        "unsaidGatePassed": clip_insertion_rate < MAX_UNSAID_INSERTION_RATE
        and term_insertion_rate < MAX_UNSAID_INSERTION_RATE,
        "audioSeconds": round(total_audio, 2),
        "decodeSeconds": round(total_decode, 2),
        "rtf": round(rtf, 4),
        "rtfx": round(rtfx, 2),
    }


def compare_model(
    baseline_rows: list[dict[str, Any]],
    ephemeral_rows: list[dict[str, Any]],
    *,
    is_live: bool = False,
) -> dict[str, Any]:
    base = score_run(baseline_rows)
    eph = score_run(ephemeral_rows)
    recall_delta = round(eph["entityRecallPercent"] - base["entityRecallPercent"], 2)
    realtime_passed = max(base["rtf"], eph["rtf"]) < 1.0 if is_live else None
    passed = recall_delta > 0 and eph["unsaidGatePassed"] and realtime_passed is not False
    return {
        "baseline": base,
        "ephemeral": eph,
        "entityRecallDeltaPercent": recall_delta,
        "realtimeGatePassed": realtime_passed,
        "passed": passed,
    }


def score_directory(results_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for base_path in sorted(results_dir.glob("*.baseline.jsonl")):
        model_id = base_path.name.removesuffix(".baseline.jsonl")
        eph_path = results_dir / f"{model_id}.ephemeral.jsonl"
        if not base_path.exists() or not eph_path.exists():
            continue
        base_rows = [json.loads(line) for line in base_path.open(encoding="utf-8") if line.strip()]
        eph_rows = [json.loads(line) for line in eph_path.open(encoding="utf-8") if line.strip()]
        if len(base_rows) != 50 or len(eph_rows) != 50:
            raise ValueError(f"{model_id}: expected 50 clips in both runs")
        if [row["id"] for row in base_rows] != [row["id"] for row in eph_rows]:
            raise ValueError(f"{model_id}: mismatched clip IDs")
        summary[model_id] = compare_model(
            base_rows, eph_rows, is_live=model_id != "parakeet-0.6b-v3"
        )
    return summary


def format_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Model | Clips | Baseline Recall % | +Meeting Hotwords % | Delta (pp) | Unsaid Insertions | Unsaid Rate % | RTF | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for model_id, item in summary.items():
        base = item["baseline"]
        eph = item["ephemeral"]
        gate = "PASS" if item["passed"] else "FAIL"
        lines.append(
            f"| `{model_id}` | {eph['clips']} | {base['entityRecallPercent']:.2f}% | "
            f"{eph['entityRecallPercent']:.2f}% | {item['entityRecallDeltaPercent']:+.2f} | "
            f"{eph['unspokenInsertions']} ({eph['clipsWithUnsaidInsertion']} clips) | "
            f"{eph['unsaidClipInsertionRatePercent']:.2f}% | {eph['rtf']:.3f} ({eph['rtfx']:.1f}x) | "
            f"**{gate}** |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    summary = score_directory(args.results_dir)
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(format_markdown(summary), end="")


if __name__ == "__main__":
    main()
