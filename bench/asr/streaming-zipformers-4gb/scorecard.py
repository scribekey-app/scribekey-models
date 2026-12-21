#!/usr/bin/env python3
"""Aggregate metadata, FLEURS accuracy/quiet-audio, and host profile results into a scorecard."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from candidates import (
    CANDIDATES,
    NEMOTRON_35_CATALOG_ACCURACY,
    ZIPFORMER_EN_LIVE_BASELINE,
)


def fmt_pct(val: float | None) -> str:
    return f"{val:.2f}%" if val is not None else "—"


def fmt_delta(val: float | None) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.2f} pp"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent / "results",
    )
    args = parser.parse_args()
    rdir = args.results_dir

    meta_data = json.loads((rdir / "metadata_check.json").read_text())
    host_data = json.loads((rdir / "host_profile.json").read_text())

    meta_by_id = {c["id"]: c for c in meta_data["candidates"]}
    host_by_id = {p["model"]: p for p in host_data["profiles"]}

    fleurs_by_id: dict[str, dict] = {}
    for spec in CANDIDATES:
        path = rdir / f"{spec.id}.json"
        if path.exists():
            fleurs_by_id[spec.id] = json.loads(path.read_text())

    rows: list[dict[str, object]] = []
    for spec in CANDIDATES:
        meta = meta_by_id.get(spec.id, {})
        host = host_by_id.get(spec.id, {})
        fleurs = fleurs_by_id.get(spec.id, {}).get("results", {})
        for lang in spec.languages:
            raw = fleurs.get(f"{lang}@raw", {})
            p05 = fleurs.get(f"{lang}@0.5", {})
            p09 = fleurs.get(f"{lang}@0.9", {})
            nem_metric, nem_err = NEMOTRON_35_CATALOG_ACCURACY[lang]
            delta_nem_05 = (
                round(p05["errorPercent"] - nem_err, 2) if "errorPercent" in p05 else None
            )
            rows.append(
                {
                    "id": spec.id,
                    "repo": spec.repo,
                    "revision": spec.revision,
                    "license": spec.license_id,
                    "language": lang,
                    "metric": raw.get("metric", nem_metric),
                    "streamingGate": meta.get("streamingGate", "UNKNOWN"),
                    "modelType": meta.get("onnx", {}).get("metadata", {}).get("model_type"),
                    "diskMb": meta.get("diskMb"),
                    "rawErrorPercent": raw.get("errorPercent"),
                    "rawEmptyClips": raw.get("emptyClips"),
                    "rawPunctRate": raw.get("punctuationClipRate"),
                    "peak05ErrorPercent": p05.get("errorPercent"),
                    "peak05EmptyClips": p05.get("emptyClips"),
                    "peak05PunctRate": p05.get("punctuationClipRate"),
                    "peak09ErrorPercent": p09.get("errorPercent"),
                    "peak09EmptyClips": p09.get("emptyClips"),
                    "peak09PunctRate": p09.get("punctuationClipRate"),
                    "nemotron35CatalogError": nem_err,
                    "deltaVsNemotron35Peak05Pp": delta_nem_05,
                    "hostLoadSeconds": host.get("loadSeconds"),
                    "hostIdleRssMb": host.get("rssAfterLoadMb"),
                    "hostPeakRssMb": host.get("peakRssMb"),
                    "hostRtf1T": host.get("rtf"),
                    "hostRtfx1T": host.get("rtfx"),
                    "android4gbGate": "PENDING (no 4 GB Android device connected)",
                }
            )

    summary = {
        "generatedOn": datetime.now(UTC).date().isoformat(),
        "sherpaOnnx": meta_data.get("sherpaOnnx"),
        "baselines": {
            "zipformer-en-live": {
                **ZIPFORMER_EN_LIVE_BASELINE,
                "hostProfile": host_by_id.get("zipformer-en-live"),
            },
            "nemotron-3.5-0.6b-560ms": {
                lang: {"metric": m, "errorPercent": e}
                for lang, (m, e) in NEMOTRON_35_CATALOG_ACCURACY.items()
            },
        },
        "rows": rows,
    }
    (rdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# Apache-2.0 Streaming Zipformer 4 GB Scorecard",
        "",
        "| Candidate | Lang | Metric | Stream Meta | Disk | Raw Err (Empty) | Peak 0.5 Err (Empty) | Peak 0.9 Err (Empty) | Punct @0.5 | Nemotron 3.5 | Delta vs Nem @0.5 | Host Load | Host Peak RSS | Host 1T RTF | 4 GB Android |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    z_host = host_by_id.get("zipformer-en-live", {})
    lines.append(
        "| `zipformer-en-live` (baseline) | `en` | WER | PASS | "
        f"{z_host.get('diskMb', 179.9)} MB | "
        f"{ZIPFORMER_EN_LIVE_BASELINE['pr120EnRawWer']:.2f}% ({ZIPFORMER_EN_LIVE_BASELINE['pr120EnRawEmpty']}/100) | "
        f"{ZIPFORMER_EN_LIVE_BASELINE['pr120En05Wer']:.2f}% ({ZIPFORMER_EN_LIVE_BASELINE['pr120En05Empty']}/100) | "
        f"{ZIPFORMER_EN_LIVE_BASELINE['pr120En09Wer']:.2f}% ({ZIPFORMER_EN_LIVE_BASELINE['pr120En09Empty']}/100) | "
        f"0.0% | 8.19% | +1.69 pp | "
        f"{z_host.get('loadSeconds', 2.201):.2f} s | "
        f"{z_host.get('peakRssMb', 297.7):.1f} MB | "
        f"{z_host.get('rtf', 0.1354):.3f} | Shipped (4 GB) |"
    )
    for r in rows:
        raw_str = f"{fmt_pct(r['rawErrorPercent'])} ({r['rawEmptyClips']}/100)"
        p05_str = f"{fmt_pct(r['peak05ErrorPercent'])} ({r['peak05EmptyClips']}/100)"
        p09_str = f"{fmt_pct(r['peak09ErrorPercent'])} ({r['peak09EmptyClips']}/100)"
        lines.append(
            f"| `{r['id']}` | `{r['language']}` | {str(r['metric']).upper()} | "
            f"{r['streamingGate']} | {r['diskMb']} MB | {raw_str} | {p05_str} | {p09_str} | "
            f"{r['peak05PunctRate']:.1f}% | {r['nemotron35CatalogError']:.2f}% | "
            f"{fmt_delta(r['deltaVsNemotron35Peak05Pp'])} | "
            f"{r['hostLoadSeconds']:.2f} s | {r['hostPeakRssMb']:.1f} MB | "
            f"{r['hostRtf1T']:.3f} | PENDING |"
        )
    lines.append("")
    (rdir / "scorecard.md").write_text("\n".join(lines))
    print(f"Wrote {rdir / 'summary.json'} and {rdir / 'scorecard.md'}")


if __name__ == "__main__":
    main()
