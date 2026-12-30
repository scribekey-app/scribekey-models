"""Evaluate multilingual and zh+en punctuation candidates on noisy omnilingual-asr-300m transcripts.

Runs on host CPU with ``num_threads=2`` and writes structured metrics to
``bench/punctuation/results/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Allow running as a standalone script without installing as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import CASED_LANGS, score_language
from models import (
    CACHE,
    HORIZON_ONNX_FILE,
    HORIZON_REPO,
    HORIZON_REV,
    SHERPA_OFFLINE_ZH_EN_URL,
    SHERPA_ONLINE_EN_URL,
    THREADS,
    BaselinePunctuator,
    HorizonOnnxPunctuator,
    SherpaOfflineZhEnPunctuator,
    SherpaOnlineEnPunctuator,
    archive_sha256,
    load_candidate,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_LANGS = ("en", "es", "de", "zh", "ja", "hi", "ar", "el", "ru")
DEFAULT_MODELS = (
    BaselinePunctuator.id,
    HorizonOnnxPunctuator.id,
    SherpaOfflineZhEnPunctuator.id,
    SherpaOnlineEnPunctuator.id,
)


def _percentile(values: list[float], pct: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1)
    return round(ordered[idx], 2)


def _load_slice(lang: str) -> list[dict[str, Any]]:
    path = CACHE / "slices" / f"{lang}.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing slice {path}. Run generate_slice.py first.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _make_30s_utterances(rows: list[dict[str, Any]], lang: str) -> list[str]:
    """Concatenate consecutive raw hypotheses to form realistic ~30 s utterances."""
    sep = "" if lang in {"zh", "ja"} else " "
    out: list[str] = []
    buf: list[str] = []
    dur = 0.0
    for r in rows:
        if not r["rawHyp"].strip():
            continue
        buf.append(r["rawHyp"].strip())
        dur += float(r["durationSec"])
        if dur >= 28.0:
            out.append(sep.join(buf))
            buf, dur = [], 0.0
    if buf and not out:
        out.append(sep.join(buf))
    return out


def _wer_bucket_scores(
    lang: str,
    rows: list[dict[str, Any]],
    punct_hyps: list[str],
) -> dict[str, Any]:
    """Split clips into low-error (<20%) vs high-error (>=20%) buckets to inspect noisy CTC impact."""
    low = [
        (r["rawHyp"], p, r["rawTranscription"])
        for r, p in zip(rows, punct_hyps, strict=True)
        if r["clipErrorPercent"] < 20.0
    ]
    high = [
        (r["rawHyp"], p, r["rawTranscription"])
        for r, p in zip(rows, punct_hyps, strict=True)
        if r["clipErrorPercent"] >= 20.0
    ]
    buckets: dict[str, Any] = {}
    for name, items in (("errorLt20", low), ("errorGe20", high)):
        if not items:
            buckets[name] = None
            continue
        s = score_language(
            lang, [x[0] for x in items], [x[1] for x in items], [x[2] for x in items]
        )
        buckets[name] = {
            "clips": s["clips"],
            "punctF1": s["punctF1"],
            "truecaseAccuracy": s["truecaseAccuracy"],
            "wordAlterationUtteranceRate": s["wordAlterationUtteranceRate"],
        }
    return buckets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=list(DEFAULT_LANGS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()

    slices = {lang: _load_slice(lang) for lang in args.langs}
    slice_meta: dict[str, Any] = {}
    for lang, rows in slices.items():
        errs = [r["clipErrorPercent"] for r in rows]
        durs = [r["durationSec"] for r in rows]
        slice_meta[lang] = {
            "clips": len(rows),
            "metric": rows[0]["metric"],
            "meanClipErrorPercent": round(statistics.mean(errs), 2),
            "medianClipErrorPercent": round(statistics.median(errs), 2),
            "totalAudioSec": round(sum(durs), 1),
            "meanClipDurationSec": round(statistics.mean(durs), 2),
            "maxClipDurationSec": round(max(durs), 2),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "summary.json"
    summary: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {}
    summary.update(
        {
            "generatedOn": time.strftime("%Y-%m-%d"),
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpuCount": os.cpu_count(),
                "threads": args.threads,
            },
            "asrModel": "omnilingual-asr-300m",
            "slice": slice_meta,
            "artifacts": {
                HorizonOnnxPunctuator.id: {
                    "repo": HORIZON_REPO,
                    "revision": HORIZON_REV,
                    "file": HORIZON_ONNX_FILE,
                    "license": "Apache-2.0",
                    "runtime": "onnxruntime (direct)",
                },
                SherpaOfflineZhEnPunctuator.id: {
                    "url": SHERPA_OFFLINE_ZH_EN_URL,
                    "license": "Apache-2.0",
                    "runtime": "sherpa-onnx 2.0.2 OfflinePunctuation",
                },
                SherpaOnlineEnPunctuator.id: {
                    "url": SHERPA_ONLINE_EN_URL,
                    "license": "Apache-2.0",
                    "runtime": "sherpa-onnx 2.0.2 OnlinePunctuation",
                },
            },
        }
    )
    models_out: dict[str, Any] = summary.setdefault("models", {})

    for model_id in args.models:
        t_load = time.perf_counter()
        runner = load_candidate(model_id, num_threads=args.threads)
        load_ms = round((time.perf_counter() - t_load) * 1000, 1)
        if model_id in summary["artifacts"] and hasattr(runner, "onnx_size_bytes"):
            summary["artifacts"][model_id]["onnxSizeBytes"] = runner.onnx_size_bytes
        if model_id in (SherpaOfflineZhEnPunctuator.id, SherpaOnlineEnPunctuator.id):
            sha = archive_sha256(model_id)
            if sha:
                summary["artifacts"][model_id]["archiveSha256"] = sha

        lang_results: dict[str, Any] = {}
        all_30s_latencies: list[float] = []
        samples: dict[str, list[dict[str, str]]] = {}

        for lang in args.langs:
            if lang not in runner.supported_langs:
                continue
            rows = slices[lang]
            punct_hyps: list[str] = []
            latencies_ms: list[float] = []
            # Warmup 1 call before timing.
            if rows and rows[0]["rawHyp"].strip():
                _ = runner(rows[0]["rawHyp"])
            for r in rows:
                t0 = time.perf_counter()
                out = runner(r["rawHyp"])
                latencies_ms.append((time.perf_counter() - t0) * 1000)
                punct_hyps.append(out)

            # Measure 30 s utterance latency directly.
            utts_30s = _make_30s_utterances(rows, lang)
            lat_30s_ms: list[float] = []
            for utt in utts_30s:
                t0 = time.perf_counter()
                _ = runner(utt)
                lat_30s_ms.append((time.perf_counter() - t0) * 1000)
            all_30s_latencies.extend(lat_30s_ms)

            scored = score_language(
                lang,
                [r["rawHyp"] for r in rows],
                punct_hyps,
                [r["rawTranscription"] for r in rows],
            )
            scored["latencyP50Ms"] = _percentile(latencies_ms, 50)
            scored["latencyP95Ms"] = _percentile(latencies_ms, 95)
            scored["latency30sP50Ms"] = _percentile(lat_30s_ms, 50)
            scored["latency30sP95Ms"] = _percentile(lat_30s_ms, 95)
            scored["utterances30sCount"] = len(utts_30s)
            scored["byErrorBucket"] = _wer_bucket_scores(lang, rows, punct_hyps)
            lang_results[lang] = scored

            # Keep 2 compact qualitative samples per language for report verification.
            samples[lang] = [
                {
                    "id": rows[i]["id"],
                    "clipErrorPercent": rows[i]["clipErrorPercent"],
                    "rawHyp": rows[i]["rawHyp"],
                    "punctHyp": punct_hyps[i],
                    "rawRef": rows[i]["rawTranscription"],
                }
                for i in range(min(2, len(rows)))
            ]
            print(
                f"{model_id:34s} {lang}: punctF1={scored['punctF1']:.3f} "
                f"caseAcc={scored['truecaseAccuracy']!s:6s} "
                f"wordAlt={scored['wordAlterationUtteranceRate'] * 100:.2f}% "
                f"30s_p50={scored['latency30sP50Ms']:.1f}ms",
                flush=True,
            )

        punct_f1s = [v["punctF1"] for v in lang_results.values()]
        case_accs = [
            v["truecaseAccuracy"]
            for k, v in lang_results.items()
            if k in CASED_LANGS and v["truecaseAccuracy"] is not None
        ]
        word_alt_utts = sum(v["alteredUtterances"] for v in lang_results.values())
        total_clips = sum(v["clips"] for v in lang_results.values())

        models_out[model_id] = {
            "loadTimeMs": load_ms,
            "languagesEvaluated": list(lang_results.keys()),
            "aggregate": {
                "meanPunctF1": round(statistics.mean(punct_f1s), 4) if punct_f1s else 0.0,
                "meanTruecaseAccuracy": round(statistics.mean(case_accs), 4) if case_accs else None,
                "wordAlterationUtteranceRate": round(word_alt_utts / max(total_clips, 1), 4),
                "alteredUtterances": word_alt_utts,
                "totalClips": total_clips,
                "latency30sP50Ms": _percentile(all_30s_latencies, 50),
                "latency30sP95Ms": _percentile(all_30s_latencies, 95),
            },
            "languages": lang_results,
            "samples": samples,
        }

    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
