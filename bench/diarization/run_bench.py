#!/usr/bin/env python3
"""Benchmark drop-in speaker embeddings across sherpa-onnx runtimes and thresholds.

Runs inside a virtualenv containing a specific `sherpa-onnx` version (e.g. 2.0.2 or 2.0.4).

Modes:
  --mode sweep      Run all 4 embeddings x 10 FastClustering thresholds (0.50..0.95)
                    on the prepared public corpora, scoring raw and ScribeKey post-merged output.
  --mode window10m  Run each embedding on a 10-minute window (WINDOW_SAMPLES = 9_600_000)
                    with 4 CPU threads in an isolated subprocess to measure RTF and peak PSS/RSS.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx
import soundfile as sf

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from merge_policy import (
    SAMPLE_RATE_HZ,
    WINDOW_ID_STRIDE,
    WINDOW_SAMPLES,
    DetectedSpeakerSegment,
    SpeakerMergePolicy,
    compute_window_centroids,
    merge_speaker_clusters,
    speaker_windows,
    stitch_speaker_clusters,
)
from metrics import DerScore, Segment, aggregate_scores, compute_der

SEGMENTATION_MODEL = {
    "file_name": "pyannote-segmentation-3.0-int8.onnx",
    "url": (
        "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/"
        "340b52f1f5cd12d45a30fa284691417eaad2ff92/model.int8.onnx"
    ),
    "sha256": "10a438c2e0d90ed5f5da545cec2244d887315f6dbbbf1d3d564d00745b01952e",
}

EMBEDDING_MODELS = [
    {
        "id": "nemo-titanet-small",
        "file_name": "nemo_en_titanet_small.onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/nemo_en_titanet_small.onnx"
        ),
        "sha256": "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
        "license": "Apache-2.0",
    },
    {
        "id": "3dspeaker-campplus-zh-en",
        "file_name": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
        ),
        "sha256": "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
        "license": "Apache-2.0",
    },
    {
        "id": "3dspeaker-eres2net-en",
        "file_name": "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
        ),
        "sha256": "c4947caf150b8502fdd75bbe4089b971ab1ec42e90ee3ba547faca2cde44d9ee",
        "license": "Apache-2.0",
    },
    {
        "id": "wespeaker-resnet34-lm",
        "file_name": "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
        ),
        "sha256": "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
        "license": "CC-BY-4.0",
    },
]

THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]  # 0.50 .. 0.95


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_models(models_dir: Path) -> tuple[Path, dict[str, Path]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    seg_path = models_dir / SEGMENTATION_MODEL["file_name"]
    if not seg_path.exists():
        urllib.request.urlretrieve(SEGMENTATION_MODEL["url"], seg_path)
    if _sha256_file(seg_path) != SEGMENTATION_MODEL["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {seg_path}")

    emb_paths: dict[str, Path] = {}
    for spec in EMBEDDING_MODELS:
        p = models_dir / spec["file_name"]
        if not p.exists():
            urllib.request.urlretrieve(spec["url"], p)
        if _sha256_file(p) != spec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {p}")
        emb_paths[spec["id"]] = p
    return seg_path, emb_paths


def _read_linux_pss_mb() -> float | None:
    rollup = Path("/proc/self/smaps_rollup")
    if not rollup.exists():
        return None
    for line in rollup.read_text(encoding="utf-8").splitlines():
        if line.startswith("Pss:"):
            kb = int(line.split()[1])
            return round(kb / 1024.0, 2)
    return None


def _peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in kilobytes.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _run_diarization_with_sessions(
    samples: np.ndarray,
    sd: sherpa_onnx.OfflineSpeakerDiarization,
    ext: sherpa_onnx.SpeakerEmbeddingExtractor,
) -> tuple[list[DetectedSpeakerSegment], list[DetectedSpeakerSegment], float, float]:
    """Run sherpa-onnx diarization + ScribeKey merge/stitch post-processing using prebuilt sessions."""

    def embed_fn(waveforms: list[np.ndarray]) -> list[float]:
        stream = ext.create_stream()
        for wf in waveforms:
            stream.accept_waveform(SAMPLE_RATE_HZ, wf)
        stream.input_finished()
        return list(ext.compute(stream))

    windows = speaker_windows(len(samples), WINDOW_SAMPLES)
    all_raw: list[DetectedSpeakerSegment] = []
    all_centroids: dict[int, list[float]] = {}

    t_diar = 0.0
    t_post = 0.0
    for idx, (w_start, w_end) in enumerate(windows):
        win_samples = samples[w_start:w_end]
        t0 = time.perf_counter()
        raw_res = sd.process(win_samples).sort_by_start_time()
        t_diar += time.perf_counter() - t0

        detected = [
            DetectedSpeakerSegment(
                speaker_id=int(seg.speaker),
                start_seconds=float(seg.start),
                end_seconds=float(seg.end),
            )
            for seg in raw_res
        ]

        t1 = time.perf_counter()
        own_centroids = compute_window_centroids(detected, win_samples, embed_fn, SAMPLE_RATE_HZ)
        t_post += time.perf_counter() - t1

        offset_sec = w_start / float(SAMPLE_RATE_HZ)
        stride = idx * WINDOW_ID_STRIDE
        for seg in detected:
            all_raw.append(
                DetectedSpeakerSegment(
                    speaker_id=stride + seg.speaker_id,
                    start_seconds=seg.start_seconds + offset_sec,
                    end_seconds=seg.end_seconds + offset_sec,
                )
            )
        for spk_id, vec in own_centroids.items():
            all_centroids[stride + spk_id] = vec

    t2 = time.perf_counter()
    if len(windows) > 1:
        merged = stitch_speaker_clusters(all_raw, all_centroids, SpeakerMergePolicy())
    else:
        merged = merge_speaker_clusters(all_raw, all_centroids, SpeakerMergePolicy())
    t_post += time.perf_counter() - t2

    return all_raw, merged, t_diar, t_post


def _run_diarization_with_scribe_postproc(
    samples: np.ndarray,
    seg_model: str,
    emb_model: str,
    threshold: float,
    num_threads: int,
) -> tuple[list[DetectedSpeakerSegment], list[DetectedSpeakerSegment], float, float]:
    """Run sherpa-onnx diarization + ScribeKey merge/stitch post-processing."""
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=seg_model,
            ),
            num_threads=num_threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=emb_model,
            num_threads=num_threads,
        ),
        clustering=sherpa_onnx.FastClusteringConfig(threshold=threshold),
    )
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb_model, num_threads=num_threads)
    )
    return _run_diarization_with_sessions(samples, sd, ext)


def _score_pair(
    ref_segments: list[Segment],
    hyp_detected: list[DetectedSpeakerSegment],
) -> dict[str, Any]:
    hyp = [Segment(s.start_seconds, s.end_seconds, str(s.speaker_id)) for s in hyp_detected]
    strict = compute_der(ref_segments, hyp, collar=0.0, skip_overlap=False)
    forgiving = compute_der(ref_segments, hyp, collar=0.25, skip_overlap=True)
    return {
        "strict": _der_to_dict(strict),
        "forgiving": _der_to_dict(forgiving),
    }


def _der_to_dict(score: DerScore) -> dict[str, Any]:
    return {
        "der": round(score.der, 6),
        "missed_speech": round(score.missed_speech, 4),
        "false_alarm": round(score.false_alarm, 4),
        "speaker_confusion": round(score.speaker_confusion, 4),
        "scored_reference_duration": round(score.scored_reference_duration, 4),
        "ref_speakers": score.ref_speakers,
        "hyp_speakers": score.hyp_speakers,
    }


def _eval_batch_worker(batch: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=batch["seg_model"],
            ),
            num_threads=1,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=batch["emb_model"],
            num_threads=1,
        ),
        clustering=sherpa_onnx.FastClusteringConfig(threshold=batch["threshold"]),
    )
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=batch["emb_model"], num_threads=1)
    )

    out: list[dict[str, Any]] = []
    for item in batch["clips"]:
        samples, sr = sf.read(item["wav_path"], dtype="float32")
        if sr != SAMPLE_RATE_HZ:
            raise ValueError(f"Expected 16 kHz WAV, got {sr}")
        if samples.ndim > 1:
            samples = samples[:, 0]
        samples = np.ascontiguousarray(samples, dtype=np.float32)

        raw_segs, merged_segs, t_diar, t_post = _run_diarization_with_sessions(samples, sd, ext)
        ref = [
            Segment(float(s["start"]), float(s["end"]), str(s["speaker"]))
            for s in item["reference"]
        ]
        out.append(
            {
                "embedding_id": batch["embedding_id"],
                "threshold": batch["threshold"],
                "clip_id": item["id"],
                "corpus": item["corpus"],
                "language": item["language"],
                "duration_seconds": item["duration_seconds"],
                "diar_seconds": round(t_diar, 3),
                "post_seconds": round(t_post, 3),
                "raw": _score_pair(ref, raw_segs),
                "merged": _score_pair(ref, merged_segs),
            }
        )
    return out


def _dict_to_der(d: dict[str, Any]) -> DerScore:
    return DerScore(
        der=d["der"],
        missed_speech=d["missed_speech"],
        false_alarm=d["false_alarm"],
        speaker_confusion=d["speaker_confusion"],
        scored_reference_duration=d["scored_reference_duration"],
        ref_speakers=d["ref_speakers"],
        hyp_speakers=d["hyp_speakers"],
    )


def _summarize_sweep(records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    by_emb: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rec in records:
        by_emb.setdefault(rec["embedding_id"], {}).setdefault(f"{rec['threshold']:.2f}", []).append(
            rec
        )

    for emb_id, thr_map in by_emb.items():
        summary[emb_id] = {}
        for thr_str, items in sorted(thr_map.items()):
            entry: dict[str, Any] = {}
            for stage in ("raw", "merged"):
                stage_data: dict[str, Any] = {"overall": {}, "by_corpus": {}, "by_language": {}}
                for metric_kind in ("strict", "forgiving"):
                    stage_data["overall"][metric_kind] = aggregate_scores(
                        [_dict_to_der(it[stage][metric_kind]) for it in items]
                    )
                    corpora = sorted({it["corpus"] for it in items})
                    for corp in corpora:
                        c_items = [it for it in items if it["corpus"] == corp]
                        stage_data["by_corpus"].setdefault(corp, {})[metric_kind] = (
                            aggregate_scores(
                                [_dict_to_der(it[stage][metric_kind]) for it in c_items]
                            )
                        )
                    langs = sorted({it["language"] for it in items})
                    for lang in langs:
                        l_items = [it for it in items if it["language"] == lang]
                        stage_data["by_language"].setdefault(lang, {})[metric_kind] = (
                            aggregate_scores(
                                [_dict_to_der(it[stage][metric_kind]) for it in l_items]
                            )
                        )
                entry[stage] = stage_data
            summary[emb_id][thr_str] = entry
    return summary


def run_sweep(args: argparse.Namespace) -> None:
    manifest = json.loads((args.work_dir / "manifest.json").read_text(encoding="utf-8"))
    seg_path, emb_paths = ensure_models(args.work_dir / "models")

    selected_embs = (
        [e for e in EMBEDDING_MODELS if e["id"] in args.embeddings.split(",")]
        if args.embeddings
        else EMBEDDING_MODELS
    )
    thresholds = [float(x) for x in args.thresholds.split(",")] if args.thresholds else THRESHOLDS

    batches: list[dict[str, Any]] = []
    for emb in selected_embs:
        for thr in thresholds:
            batches.append(
                {
                    "embedding_id": emb["id"],
                    "threshold": thr,
                    "seg_model": str(seg_path),
                    "emb_model": str(emb_paths[emb["id"]]),
                    "clips": manifest,
                }
            )

    print(
        f"Running sweep on sherpa-onnx=={sherpa_onnx.__version__}: "
        f"{len(selected_embs)} embeddings x {len(thresholds)} thresholds x {len(manifest)} clips "
        f"= {len(batches)} batches (workers={args.workers})",
        flush=True,
    )
    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done_idx, batch_recs in enumerate(pool.map(_eval_batch_worker, batches), start=1):
            records.extend(batch_recs)
            elapsed = time.perf_counter() - t_start
            first = batch_recs[0]
            print(
                f"  [{done_idx}/{len(batches)}] {first['embedding_id']} thr={first['threshold']:.2f} "
                f"(elapsed {elapsed:.1f}s)",
                flush=True,
            )

    out_payload = {
        "sherpa_onnx_version": sherpa_onnx.__version__,
        "thresholds": thresholds,
        "clips": [
            {
                "id": m["id"],
                "corpus": m["corpus"],
                "language": m["language"],
                "duration_seconds": m["duration_seconds"],
                "ref_speakers": m["ref_speakers"],
            }
            for m in manifest
        ],
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "summary": _summarize_sweep(records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Wrote sweep summary to {args.output}", flush=True)


def _run_window10m_single(args: argparse.Namespace) -> None:
    """Measure one embedding on a 10-minute window with 4 CPU threads in an isolated process."""
    seg_path, emb_paths = ensure_models(args.work_dir / "models")
    wav_path = args.work_dir / "wavs" / "window_10min_ami_sdm.wav"
    samples, sr = sf.read(wav_path, dtype="float32")
    assert sr == SAMPLE_RATE_HZ and len(samples) == WINDOW_SAMPLES, (sr, len(samples))
    samples = np.ascontiguousarray(samples, dtype=np.float32)

    pss_before = _read_linux_pss_mb()
    t0 = time.perf_counter()
    raw_segs, merged_segs, t_diar, t_post = _run_diarization_with_scribe_postproc(
        samples=samples,
        seg_model=str(seg_path),
        emb_model=str(emb_paths[args.single_embedding]),
        threshold=0.90,
        num_threads=4,
    )
    total_sec = time.perf_counter() - t0
    pss_after = _read_linux_pss_mb()
    peak_rss = _peak_rss_mb()

    result = {
        "embedding_id": args.single_embedding,
        "sherpa_onnx_version": sherpa_onnx.__version__,
        "window_samples": WINDOW_SAMPLES,
        "window_seconds": WINDOW_SAMPLES / SAMPLE_RATE_HZ,
        "num_threads": 4,
        "diar_seconds": round(t_diar, 3),
        "post_seconds": round(t_post, 3),
        "total_seconds": round(total_sec, 3),
        "diar_rtf": round(t_diar / 600.0, 5),
        "total_rtf": round(total_sec / 600.0, 5),
        "pss_before_mb": pss_before,
        "pss_after_mb": pss_after,
        "peak_rss_mb": peak_rss,
        "raw_speakers": len({s.speaker_id for s in raw_segs}),
        "merged_speakers": len({s.speaker_id for s in merged_segs}),
        "raw_segments": len(raw_segs),
    }
    print(json.dumps(result))


def run_window10m(args: argparse.Namespace) -> None:
    results: list[dict[str, Any]] = []
    for emb in EMBEDDING_MODELS:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "window10m-single",
            "--work-dir",
            str(args.work_dir),
            "--single-embedding",
            emb["id"],
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(row)
        print(
            f"10-min window [{sherpa_onnx.__version__}] {emb['id']}: "
            f"diar={row['diar_seconds']}s (RTF={row['diar_rtf']}), "
            f"total={row['total_seconds']}s, peak_rss={row['peak_rss_mb']} MB, "
            f"pss_after={row['pss_after_mb']} MB",
            flush=True,
        )

    payload = {
        "sherpa_onnx_version": sherpa_onnx.__version__,
        "host_cpu": os.uname().machine,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote 10-min window benchmark to {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["sweep", "window10m", "window10m-single"],
        required=True,
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/diarization_bench"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/diarization_bench/out.json"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--embeddings", type=str, default="")
    parser.add_argument("--thresholds", type=str, default="")
    parser.add_argument("--single-embedding", type=str, default="")
    args = parser.parse_args()

    if args.mode == "sweep":
        run_sweep(args)
    elif args.mode == "window10m":
        run_window10m(args)
    else:
        _run_window10m_single(args)


if __name__ == "__main__":
    main()
