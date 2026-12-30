"""Measure offline speech-to-text translation (AST) on FLEURS test splits.

Evaluates the exact sherpa-onnx export shipped in `catalog/speech.yaml` using ScribeKey's
production decoding settings (0.5 peak normalization, 30-second Canary segment ceiling split at
the quietest 50 ms frame) with distinct `src_lang` and `tgt_lang`.

Computes BLEU, chrF++, COMET (Unbabel/wmt22-comet-da, 0-100 scale), and real-time factor (RTF)
on both individual aligned FLEURS test clips and deterministic multi-segment (>30 s) utterances
that cross ScribeKey's 30-second Canary boundary.

    uv run --python 3.12 --with-requirements bench/ast/fleurs/requirements.txt \
        bench/ast/fleurs/measure.py canary-180m 'en->de' 'en->es' 'en->fr' 'de->en' 'es->en' 'fr->en'
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).parent / "results"
CACHE = Path(os.environ.get("BENCH_CACHE", "/tmp/scribekey-fleurs"))
RATE = 16000

# FLEURS test-split configs for Canary's supported languages.
FLEURS: dict[str, str] = {
    "de": "de_de",
    "en": "en_us",
    "es": "es_419",
    "fr": "fr_fr",
}

# App constants mirrored from SherpaOnnxTranscriptionProvider.kt and SherpaOfflineRecognizerConfig.kt.
MAX_SEGMENT_SECONDS = 30
QUIET_SEARCH_SECONDS = 3
QUIET_FRAMES_PER_SECOND = 20
THREADS = 2
PEAK_LEVEL = 0.5
CHUNK_GAP_SECONDS = 0.5
MIN_CHUNKED_UTTERANCE_SECONDS = 35.0

COMET_MODEL_NAME = "Unbabel/wmt22-comet-da"

# Explicit pass thresholds for promoting a translation pair into catalog/speech.yaml.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "minBleu": 18.0,
    "minChrfPp": 45.0,
    "minComet": 70.0,
    "maxRtf": 0.5,
    "minChunkedBleu": 15.0,
    "minChunkedChrfPp": 45.0,
    "minChunkedComet": 60.0,
}


def parse_pair(spec: str) -> tuple[str, str]:
    """Parse a '<src>-><tgt>' translation pair specification."""
    if "->" not in spec:
        raise ValueError(f"Expected '<src>-><tgt>' pair, got '{spec}'")
    src, tgt = (part.strip().lower() for part in spec.split("->", 1))
    if not src or not tgt or src == tgt:
        raise ValueError(f"Invalid translation pair '{spec}'")
    return src, tgt


def evaluate_thresholds(
    metrics: dict[str, Any], thresholds: dict[str, float] = DEFAULT_THRESHOLDS
) -> bool:
    """Return True iff every metric meets or beats its explicit pass threshold."""
    chunked = metrics.get("chunked30s") or {}
    return (
        float(metrics["bleu"]) >= thresholds["minBleu"]
        and float(metrics["chrfPp"]) >= thresholds["minChrfPp"]
        and float(metrics["comet"]) >= thresholds["minComet"]
        and float(metrics["realTimeFactor"]) <= thresholds["maxRtf"]
        and float(chunked["bleu"]) >= thresholds["minChunkedBleu"]
        and float(chunked["chrfPp"]) >= thresholds["minChunkedChrfPp"]
        and float(chunked["comet"]) >= thresholds["minChunkedComet"]
    )


def select_evenly_spaced(items: list[Any], limit: int | None) -> list[Any]:
    """Deterministically select up to `limit` evenly spaced items while preserving order."""
    if limit is None or limit >= len(items):
        return list(items)
    if limit <= 0:
        return []
    if limit == 1:
        return [items[0]]
    step = (len(items) - 1) / (limit - 1)
    indices = [round(i * step) for i in range(limit)]
    return [items[idx] for idx in indices]


def build_multi_segment_groups(
    clips: list[dict[str, Any]],
    *,
    min_duration_seconds: float = MIN_CHUNKED_UTTERANCE_SECONDS,
    gap_seconds: float = CHUNK_GAP_SECONDS,
    max_groups: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Group consecutive clips into multi-segment utterances longer than `min_duration_seconds`."""
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_duration = 0.0
    for clip in clips:
        clip_duration = float(clip["durationSeconds"])
        added = clip_duration + (gap_seconds if current else 0.0)
        current.append(clip)
        current_duration += added
        if current_duration >= min_duration_seconds and len(current) >= 2:
            groups.append(current)
            current = []
            current_duration = 0.0
            if max_groups is not None and len(groups) >= max_groups:
                break
    return groups


def entry(model_id: str) -> dict[str, Any]:
    models = yaml.safe_load((ROOT / "catalog/speech.yaml").read_text(encoding="utf-8"))["models"]
    return next(m for m in models if m["id"] == model_id)


def fetch_model(model: dict[str, Any]) -> Path:
    folder = CACHE / "models" / model["id"]
    folder.mkdir(parents=True, exist_ok=True)
    for file in model["files"]:
        path = folder / file["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.stat().st_size != file["sizeBytes"]:
            print(f"download {file['name']}", flush=True)
            urllib.request.urlretrieve(file["downloadUrl"], path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != file["sha256"]:
            raise SystemExit(f"{file['name']}: sha256 {digest} != catalogue {file['sha256']}")
    return folder


def build_canary_recognizer(
    d: Path, src_lang: str, tgt_lang: str, num_threads: int = THREADS
) -> Any:
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_nemo_canary(
        encoder=f"{d}/encoder.int8.onnx",
        decoder=f"{d}/decoder.int8.onnx",
        tokens=f"{d}/tokens.txt",
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        num_threads=num_threads,
    )


def quietest_cut(audio: Any) -> int:
    import numpy as np

    frame = RATE // QUIET_FRAMES_PER_SECOND
    frames = min(RATE * QUIET_SEARCH_SECONDS, len(audio) // 2) // frame
    if frames == 0:
        return len(audio)
    start = len(audio) - frames * frame
    energy = [
        float(np.sum(audio[start + i * frame : start + (i + 1) * frame] ** 2))
        for i in range(frames)
    ]
    return start + int(np.argmin(energy)) * frame + frame // 2


def segments(audio: Any, ceiling_seconds: int = MAX_SEGMENT_SECONDS) -> list[Any]:
    """SherpaOnnxTranscriptionProvider: seal at the ceiling, at the quietest point before it."""
    ceiling, out = RATE * ceiling_seconds, []
    while len(audio) > ceiling:
        cut = quietest_cut(audio[:ceiling])
        out.append(audio[:cut])
        audio = audio[cut:]
    return [*out, audio]


def translate_offline(rec: Any, audio: Any) -> tuple[str, int]:
    parts = segments(audio, MAX_SEGMENT_SECONDS)
    texts: list[str] = []
    for part in parts:
        stream = rec.create_stream()
        stream.accept_waveform(RATE, part)
        rec.decode_stream(stream)
        texts.append(stream.result.text.strip())
    return " ".join(t for t in texts if t), len(parts)


def load_aligned_fleurs(
    src_lang: str,
    tgt_lang: str,
    *,
    dedupe_by_id: bool = True,
    max_clips: int | None = None,
) -> list[dict[str, Any]]:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    src_cfg, tgt_cfg = FLEURS[src_lang], FLEURS[tgt_lang]
    src_path = hf_hub_download(
        "google/fleurs",
        f"{src_cfg}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=CACHE / "hf",
    )
    tgt_path = hf_hub_download(
        "google/fleurs",
        f"{tgt_cfg}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=CACHE / "hf",
    )
    tgt_rows = pq.read_table(tgt_path, columns=["id", "raw_transcription"]).to_pylist()
    tgt_by_id: dict[int, str] = {}
    for row in tgt_rows:
        uid = int(row["id"])
        text = str(row["raw_transcription"] or "").strip()
        if uid not in tgt_by_id and text:
            tgt_by_id[uid] = text

    src_rows = pq.read_table(
        src_path, columns=["id", "path", "audio", "raw_transcription"]
    ).to_pylist()
    aligned: list[dict[str, Any]] = []
    for row in src_rows:
        uid = int(row["id"])
        tgt_text = tgt_by_id.get(uid)
        src_text = str(row["raw_transcription"] or "").strip()
        if not tgt_text or not src_text:
            continue
        clip_name = Path(row["path"] or row["audio"]["path"]).stem
        aligned.append(
            {
                "id": uid,
                "clip": clip_name,
                "audio_bytes": row["audio"]["bytes"],
                "src_text": src_text,
                "tgt_text": tgt_text,
            }
        )

    aligned.sort(key=lambda item: (item["id"], item["clip"]))
    if dedupe_by_id:
        seen_ids: set[int] = set()
        deduped: list[dict[str, Any]] = []
        for item in aligned:
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                deduped.append(item)
        aligned = deduped

    selected = select_evenly_spaced(aligned, max_clips)
    loaded: list[dict[str, Any]] = []
    for item in selected:
        audio, rate = sf.read(io.BytesIO(item["audio_bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != RATE:
            raise SystemExit(f"{src_lang}: FLEURS clip at {rate} Hz")
        audio = audio * (PEAK_LEVEL / max(float(np.abs(audio).max()), 1e-6))
        loaded.append(
            {
                "id": item["id"],
                "clip": item["clip"],
                "audio": audio,
                "durationSeconds": len(audio) / RATE,
                "src_text": item["src_text"],
                "tgt_text": item["tgt_text"],
            }
        )
    return loaded


def score_translations(
    srcs: list[str],
    refs: list[str],
    hyps: list[str],
    comet_model: Any,
    *,
    comet_batch_size: int = 16,
) -> dict[str, float]:
    import sacrebleu

    bleu = float(sacrebleu.corpus_bleu(hyps, [refs]).score)
    chrf_pp = float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score)
    comet_inputs = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs, strict=True)]
    comet_out = comet_model.predict(
        comet_inputs, batch_size=comet_batch_size, gpus=0, progress_bar=False
    )
    comet_score = float(comet_out.system_score) * 100.0
    return {
        "bleu": round(bleu, 2),
        "chrfPp": round(chrf_pp, 2),
        "comet": round(comet_score, 2),
    }


def measure_pair(
    model: dict[str, Any],
    model_dir: Path,
    src_lang: str,
    tgt_lang: str,
    comet_model: Any,
    *,
    threads: int = THREADS,
    dedupe_by_id: bool = True,
    max_clips: int | None = None,
    max_chunked: int = 15,
) -> dict[str, Any]:
    import numpy as np

    clips = load_aligned_fleurs(src_lang, tgt_lang, dedupe_by_id=dedupe_by_id, max_clips=max_clips)
    rec = build_canary_recognizer(model_dir, src_lang, tgt_lang, num_threads=threads)

    started = time.perf_counter()
    audio_seconds = 0.0
    hyps: list[str] = []
    for clip in clips:
        audio_seconds += clip["durationSeconds"]
        hyp, _ = translate_offline(rec, clip["audio"])
        hyps.append(hyp)
    decode_seconds = time.perf_counter() - started

    srcs = [c["src_text"] for c in clips]
    refs = [c["tgt_text"] for c in clips]
    scores = score_translations(srcs, refs, hyps, comet_model)

    # Multi-segment utterances (>30 s) split at ScribeKey's 30-second Canary boundary.
    groups = build_multi_segment_groups(clips, max_groups=max_chunked)
    gap = np.zeros(int(RATE * CHUNK_GAP_SECONDS), dtype=np.float32)
    chunked_srcs: list[str] = []
    chunked_refs: list[str] = []
    chunked_hyps: list[str] = []
    chunked_audio_seconds = 0.0
    chunked_segments_total = 0
    chunked_started = time.perf_counter()
    for group in groups:
        parts: list[Any] = []
        for idx, clip in enumerate(group):
            if idx > 0:
                parts.append(gap)
            parts.append(clip["audio"])
        combined = np.concatenate(parts)
        chunked_audio_seconds += len(combined) / RATE
        hyp, seg_count = translate_offline(rec, combined)
        chunked_segments_total += seg_count
        chunked_srcs.append(" ".join(c["src_text"] for c in group))
        chunked_refs.append(" ".join(c["tgt_text"] for c in group))
        chunked_hyps.append(hyp)
    chunked_decode_seconds = time.perf_counter() - chunked_started
    chunked_scores = score_translations(chunked_srcs, chunked_refs, chunked_hyps, comet_model)

    rtf = decode_seconds / audio_seconds if audio_seconds > 0 else 0.0
    speedup = audio_seconds / decode_seconds if decode_seconds > 0 else 0.0
    chunked_rtf = (
        chunked_decode_seconds / chunked_audio_seconds if chunked_audio_seconds > 0 else 0.0
    )

    result: dict[str, Any] = {
        "src": src_lang,
        "tgt": tgt_lang,
        "clips": len(clips),
        "audioSeconds": round(audio_seconds, 1),
        "decodeSeconds": round(decode_seconds, 1),
        "realTimeFactor": round(rtf, 3),
        "realtimeSpeedup": round(speedup, 2),
        "bleu": scores["bleu"],
        "chrfPp": scores["chrfPp"],
        "comet": scores["comet"],
        "chunked30s": {
            "utterances": len(groups),
            "avgSegments": round(chunked_segments_total / max(len(groups), 1), 2),
            "audioSeconds": round(chunked_audio_seconds, 1),
            "realTimeFactor": round(chunked_rtf, 3),
            "bleu": chunked_scores["bleu"],
            "chrfPp": chunked_scores["chrfPp"],
            "comet": chunked_scores["comet"],
        },
        "measuredOn": time.strftime("%Y-%m-%d"),
    }
    result["passed"] = evaluate_thresholds(result, DEFAULT_THRESHOLDS)
    return result


def main() -> None:
    import sherpa_onnx
    from comet import download_model, load_from_checkpoint

    parser = argparse.ArgumentParser(description="Measure FLEURS AST on a catalogue speech model.")
    parser.add_argument("model_id", help="Model ID in catalog/speech.yaml (e.g. canary-180m)")
    parser.add_argument("pairs", nargs="+", help="Pairs in '<src>-><tgt>' format (e.g. en->de)")
    parser.add_argument("--threads", type=int, default=THREADS, help="ONNX Runtime CPU threads")
    parser.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="Optional cap on unique FLEURS test utterances per pair (evenly strided)",
    )
    parser.add_argument(
        "--max-chunked",
        type=int,
        default=15,
        help="Maximum number of >30s multi-segment utterances per pair",
    )
    parser.add_argument(
        "--all-speakers",
        action="store_true",
        help="Include duplicate speaker recordings per FLEURS sentence id",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to bench/ast/fleurs/results/<model-id>.json)",
    )
    args = parser.parse_args()

    model = entry(args.model_id)
    if model["sherpaConfig"]["type"] != "canary":
        raise SystemExit(f"{args.model_id}: AST harness currently supports canary models only")

    model_dir = fetch_model(model)
    comet_path = download_model(COMET_MODEL_NAME)
    comet_model = load_from_checkpoint(comet_path)

    out_path = args.out or (RESULTS / f"{args.model_id}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.exists()
        else {"model": args.model_id, "pairs": {}}
    )
    run = {
        "model": args.model_id,
        "export": f"{model['provenance']['exportRepository']}@{model['provenance']['exportRevision']}",
        "sherpaOnnx": sherpa_onnx.__version__,
        "dataset": "google/fleurs test",
        "cometModel": COMET_MODEL_NAME,
        "segmentBoundarySeconds": MAX_SEGMENT_SECONDS,
        "threads": args.threads,
        "thresholds": DEFAULT_THRESHOLDS,
    }
    if any(result.get(k) != run[k] for k in ("export", "sherpaOnnx")):
        result["pairs"] = {}
    result.update(run)

    for spec in args.pairs:
        src_lang, tgt_lang = parse_pair(spec)
        pair_key = f"{src_lang}->{tgt_lang}"
        print(f"measuring {args.model_id} {pair_key} ...", flush=True)
        pair_result = measure_pair(
            model,
            model_dir,
            src_lang,
            tgt_lang,
            comet_model,
            threads=args.threads,
            dedupe_by_id=not args.all_speakers,
            max_clips=args.max_clips,
            max_chunked=args.max_chunked,
        )
        result["pairs"][pair_key] = pair_result
        out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(args.model_id, pair_key, pair_result, flush=True)


if __name__ == "__main__":
    main()
