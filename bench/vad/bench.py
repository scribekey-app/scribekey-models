"""Public VAD benchmark harness: Silero VAD v6.3 vs bundled v4.0 on sherpa-onnx 2.0.2.

Reproduces ScribeKey's exact Silero VAD configuration (16 kHz, 512-sample window,
1 CPU thread, min_silence_duration=0.1s, min_speech_duration=0.25s and 0.064s brief voice)
across public FLEURS (clean, quiet unnormalized, 5 dB babble), synthetic 160-256 ms pauses,
and ESC-50 non-speech audio, plus downstream ASR WER checks on parakeet-unified-0.6b and
zipformer-en-live.

Usage:
    python bench/vad/bench.py --all
    python bench/vad/bench.py --smoke-test
    python bench/vad/bench.py --sweep --clips 100 --esc-clips 200
    python bench/vad/bench.py --asr --asr-clips 50
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import resource
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

# Allow running directly as `python bench/vad/bench.py`.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from metrics import (
    BRIEF_VOICE_SECONDS,
    DEFAULT_THRESHOLD,
    ESC50_HUMAN_VOCAL_CATEGORIES,
    MAX_SPEECH_SECONDS,
    MIN_SILENCE_SECONDS,
    MIN_SPEECH_SECONDS,
    NUM_THREADS,
    PAUSE_DURATIONS_MS,
    PROVIDER,
    SAMPLE_RATE_HZ,
    SWEEP_THRESHOLDS,
    WINDOW_MS,
    WINDOW_SAMPLES,
    apk_size_delta,
    compute_eos_latency_ms,
    mix_babble,
    pause_was_segmented,
    resample_to_16k,
    scale_to_peak,
    stitch_with_pause,
    summarize_latencies,
    trim_silence_edges,
    vad_gate_audio,
    validate_manifest_licenses,
)

CACHE = Path(os.environ.get("BENCH_CACHE", "/tmp/scribekey-vad"))
MANIFEST_PATH = HERE / "candidates.yaml"
DEFAULT_OUTPUT = HERE / "results" / "silero_v6_3_vs_v4_0.json"

# Downstream ASR models specified for verifying stricter segmentation does not clip speech.
ASR_MODEL_IDS = ("parakeet-unified-0.6b", "zipformer-en-live")
ONLINE_FEED_MS = 100
ONLINE_TAIL_PADDING_MS = 800
ASR_THREADS = 2


def load_manifest() -> dict[str, Any]:
    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    errors = validate_manifest_licenses(manifest)
    if errors:
        raise SystemExit("License guardrail failure:\n" + "\n".join(errors))
    return manifest


def fetch_vad_model(candidate: dict[str, Any]) -> Path:
    models_dir = CACHE / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / candidate["filename"]
    if not path.exists() or path.stat().st_size != candidate["size_bytes"]:
        print(f"Downloading {candidate['id']} -> {path}", flush=True)
        urllib.request.urlretrieve(candidate["download_url"], path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != candidate["sha256"]:
        raise SystemExit(f"{candidate['id']}: sha256 {digest} != expected {candidate['sha256']}")
    return path


def make_vad(
    model_path: Path,
    threshold: float = DEFAULT_THRESHOLD,
    min_speech_duration: float = MIN_SPEECH_SECONDS,
    min_silence_duration: float = MIN_SILENCE_SECONDS,
):
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(model_path)
    cfg.silero_vad.threshold = float(threshold)
    cfg.silero_vad.min_silence_duration = float(min_silence_duration)
    cfg.silero_vad.min_speech_duration = float(min_speech_duration)
    cfg.silero_vad.max_speech_duration = float(MAX_SPEECH_SECONDS)
    cfg.silero_vad.window_size = WINDOW_SAMPLES
    cfg.sample_rate = SAMPLE_RATE_HZ
    cfg.num_threads = NUM_THREADS
    cfg.provider = PROVIDER
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)


def run_vad_windows(vad: Any, audio: np.ndarray) -> tuple[list[bool], float]:
    """Feed 512-sample windows like SileroVoiceActivityDetector.kt, draining completed segments."""
    vad.reset()
    while not vad.empty():
        vad.pop()
    flags: list[bool] = []
    n_win = len(audio) // WINDOW_SAMPLES
    t0 = time.perf_counter()
    for i in range(n_win):
        start = i * WINDOW_SAMPLES
        vad.accept_waveform(audio[start : start + WINDOW_SAMPLES])
        while not vad.empty():
            vad.pop()
        flags.append(bool(vad.is_speech_detected()))
    elapsed = time.perf_counter() - t0
    return flags, elapsed


def load_fleurs_en_clips(limit: int) -> list[dict[str, Any]]:
    """Load deterministic even-stride FLEURS en_us test clips (raw unnormalized float32)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        "google/fleurs",
        "en_us/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    pf = pq.ParquetFile(parquet_path)
    total = pf.metadata.num_rows
    stride = max(1, total // limit)
    clips: list[dict[str, Any]] = []
    seen = 0
    for batch in pf.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if seen % stride == 0 and len(clips) < limit:
                audio_field = row["audio"] if "audio" in row else {"bytes": row["bytes"]}
                wav, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
                wav16 = resample_to_16k(wav, sr, SAMPLE_RATE_HZ)
                clips.append(
                    {
                        "id": str(row.get("id", len(clips))),
                        "audio_raw": wav16,
                        "audio_scaled": scale_to_peak(wav16, peak=0.5),
                        "peak_raw": float(np.max(np.abs(wav16))) if wav16.size else 0.0,
                        "ref": str(row.get("transcription", "")),
                    }
                )
            seen += 1
        if len(clips) >= limit:
            break
    return clips


def load_esc50_clips(limit: int) -> list[dict[str, Any]]:
    """Load deterministic even-stride ESC-50 non-speech clips resampled to 16 kHz."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        "ashraq/esc50",
        "data/train-00000-of-00002-2f1ab7b824ec751f.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(parquet_path)
    total = pf.metadata.num_rows
    stride = max(1, total // limit)
    clips: list[dict[str, Any]] = []
    seen = 0
    for batch in pf.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if seen % stride == 0 and len(clips) < limit:
                audio_field = row["audio"] if "audio" in row else {"bytes": row["bytes"]}
                wav, sr = sf.read(io.BytesIO(audio_field["bytes"]), dtype="float32")
                wav16 = resample_to_16k(wav, sr, SAMPLE_RATE_HZ)
                category = str(row.get("category", "unknown"))
                clips.append(
                    {
                        "filename": str(row.get("filename", len(clips))),
                        "category": category,
                        "is_human_vocal": category in ESC50_HUMAN_VOCAL_CATEGORIES,
                        "audio": wav16,
                    }
                )
            seen += 1
        if len(clips) >= limit:
            break
    return clips


def build_babble_clips(fleurs_clips: list[dict[str, Any]], snr_db: float = 5.0) -> list[np.ndarray]:
    """Construct 5 dB babble mixtures matching bench/asr/bench.py (sum of 3 other clips)."""
    rng = np.random.default_rng(1)
    n = len(fleurs_clips)
    pool = [c["audio_scaled"] for c in fleurs_clips]
    mixed: list[np.ndarray] = []
    for i in range(n):
        choices = [j for j in range(n) if j != i]
        picked = rng.choice(choices, size=min(3, len(choices)), replace=False)
        mixed.append(mix_babble(pool[i], [pool[int(j)] for j in picked], snr_db=snr_db))
    return mixed


def run_smoke_tests(
    candidates: list[dict[str, Any]],
    model_paths: dict[str, Path],
    sample_speech: np.ndarray | None = None,
) -> dict[str, Any]:
    """Smoke-test all candidates on sherpa-onnx 2.0.2 at 16 kHz / window_size=512."""
    import sherpa_onnx

    baseline_bytes = next(c["size_bytes"] for c in candidates if c["id"] == "silero-v4.0")
    silence = np.zeros(SAMPLE_RATE_HZ, dtype=np.float32)
    rng = np.random.default_rng(0)
    low_noise = (rng.standard_normal(SAMPLE_RATE_HZ) * 0.005).astype(np.float32)

    results: dict[str, Any] = {
        "sherpa_onnx_version": sherpa_onnx.__version__,
        "models": {},
    }
    for cand in candidates:
        cid = cand["id"]
        path = model_paths[cid]
        entry: dict[str, Any] = {
            "filename": cand["filename"],
            "size_bytes": cand["size_bytes"],
            "sha256": cand["sha256"],
            "graph_inputs": cand["graph_inputs"],
            "graph_outputs": cand["graph_outputs"],
            "apk_size_delta": apk_size_delta(cand["size_bytes"], baseline_bytes),
        }
        try:
            vad_main = make_vad(path, DEFAULT_THRESHOLD, MIN_SPEECH_SECONDS)
            vad_brief = make_vad(path, DEFAULT_THRESHOLD, BRIEF_VOICE_SECONDS)
            sil_flags, _ = run_vad_windows(vad_main, silence)
            noise_flags, _ = run_vad_windows(vad_main, low_noise)
            speech_ok = None
            brief_ok = None
            if sample_speech is not None:
                sp_flags, _ = run_vad_windows(vad_main, sample_speech)
                br_flags, _ = run_vad_windows(vad_brief, sample_speech)
                speech_ok = any(sp_flags)
                brief_ok = any(br_flags)
            entry.update(
                {
                    "status": "pass",
                    "silence_false_alarm": any(sil_flags),
                    "low_noise_false_alarm": any(noise_flags),
                    "sample_speech_detected": speech_ok,
                    "brief_voice_detected": brief_ok,
                }
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:  # pragma: no cover - defensive runtime catch
            entry.update({"status": "fail", "error": str(exc)})
        results["models"][cid] = entry
        print(
            f"[smoke] {cid}: status={entry['status']} "
            f"delta={entry['apk_size_delta']['delta_bytes']:+d} B "
            f"({entry['apk_size_delta']['delta_percent']:+.1f}%)",
            flush=True,
        )
    return results


def _evaluate_one_threshold(
    model_path: Path,
    thr: float,
    fleurs_clips: list[dict[str, Any]],
    babble_clips: list[np.ndarray],
    eos_items: list[tuple[np.ndarray, int]],
    pause_pairs: dict[int, list[tuple[np.ndarray, int, int]]],
    esc_clips: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    vad_main = make_vad(model_path, threshold=thr, min_speech_duration=MIN_SPEECH_SECONDS)
    vad_brief = make_vad(model_path, threshold=thr, min_speech_duration=BRIEF_VOICE_SECONDS)

    # 1. Clean FLEURS recall (main).
    clean_hits = 0
    for clip in fleurs_clips:
        flags, _ = run_vad_windows(vad_main, clip["audio_scaled"])
        if any(flags):
            clean_hits += 1

    # 2. Quiet unnormalized FLEURS recall (main & brief-voice).
    quiet_main_hits = 0
    quiet_brief_hits = 0
    quiet_frame_active = 0
    quiet_frame_total = 0
    for clip in fleurs_clips:
        flags_m, _ = run_vad_windows(vad_main, clip["audio_raw"])
        flags_b, _ = run_vad_windows(vad_brief, clip["audio_raw"])
        if any(flags_m):
            quiet_main_hits += 1
        if any(flags_b):
            quiet_brief_hits += 1
        quiet_frame_active += sum(flags_m)
        quiet_frame_total += len(flags_m)

    # 3. 5 dB babble recall (main).
    babble_hits = 0
    babble_frame_active = 0
    babble_frame_total = 0
    for wav in babble_clips:
        flags, _ = run_vad_windows(vad_main, wav)
        if any(flags):
            babble_hits += 1
        babble_frame_active += sum(flags)
        babble_frame_total += len(flags)

    # 4. End-of-speech latency (ms).
    latencies: list[float] = []
    for wav, end_win in eos_items:
        flags, _ = run_vad_windows(vad_main, wav)
        lat = compute_eos_latency_ms(flags, end_win, WINDOW_MS)
        if lat is not None:
            latencies.append(lat)

    # 5. 160-256 ms pause segmentation rate (%).
    pause_rates: dict[str, float | None] = {}
    pause_hits_all = 0
    pause_valid_all = 0
    for p_ms, items in pause_pairs.items():
        hits = 0
        valid = 0
        for wav, p_start, p_end in items:
            flags, _ = run_vad_windows(vad_main, wav)
            seg = pause_was_segmented(flags, p_start, p_end)
            if seg is not None:
                valid += 1
                if seg:
                    hits += 1
        pause_hits_all += hits
        pause_valid_all += valid
        pause_rates[f"{p_ms}ms"] = round(hits / valid * 100.0, 1) if valid else None
    pause_rates["overall_160_256ms"] = (
        round(pause_hits_all / pause_valid_all * 100.0, 1) if pause_valid_all else None
    )

    # 6. ESC-50 non-speech false-alarm rate (main & brief-voice).
    esc_all_fa = 0
    esc_env_fa = 0
    esc_vocal_fa = 0
    esc_brief_all_fa = 0
    esc_frame_fa = 0
    esc_frame_total = 0
    esc_env_total = 0
    esc_vocal_total = 0
    for clip in esc_clips:
        flags_m, _ = run_vad_windows(vad_main, clip["audio"])
        flags_b, _ = run_vad_windows(vad_brief, clip["audio"])
        hit_m = any(flags_m)
        hit_b = any(flags_b)
        if hit_m:
            esc_all_fa += 1
        if hit_b:
            esc_brief_all_fa += 1
        if clip["is_human_vocal"]:
            esc_vocal_total += 1
            if hit_m:
                esc_vocal_fa += 1
        else:
            esc_env_total += 1
            if hit_m:
                esc_env_fa += 1
        esc_frame_fa += sum(flags_m)
        esc_frame_total += len(flags_m)

    row = {
        "clean_recall_pct": round(clean_hits / len(fleurs_clips) * 100.0, 1),
        "quiet_recall_pct": round(quiet_main_hits / len(fleurs_clips) * 100.0, 1),
        "quiet_brief_recall_pct": round(quiet_brief_hits / len(fleurs_clips) * 100.0, 1),
        "quiet_active_frame_pct": round(quiet_frame_active / max(1, quiet_frame_total) * 100.0, 1),
        "babble_5db_recall_pct": round(babble_hits / len(babble_clips) * 100.0, 1),
        "babble_5db_active_frame_pct": round(
            babble_frame_active / max(1, babble_frame_total) * 100.0, 1
        ),
        "eos_latency": summarize_latencies(latencies),
        "pause_segmentation_pct": pause_rates,
        "esc50_far_pct": round(esc_all_fa / len(esc_clips) * 100.0, 1),
        "esc50_env_far_pct": round(esc_env_fa / max(1, esc_env_total) * 100.0, 1),
        "esc50_vocal_far_pct": round(esc_vocal_fa / max(1, esc_vocal_total) * 100.0, 1),
        "esc50_brief_far_pct": round(esc_brief_all_fa / len(esc_clips) * 100.0, 1),
        "esc50_frame_far_pct": round(esc_frame_fa / max(1, esc_frame_total) * 100.0, 2),
    }
    return thr, row


def run_threshold_sweep(
    candidates: list[dict[str, Any]],
    model_paths: dict[str, Path],
    fleurs_clips: list[dict[str, Any]],
    babble_clips: list[np.ndarray],
    esc_clips: list[dict[str, Any]],
    thresholds: tuple[float, ...] = SWEEP_THRESHOLDS,
    workers: int = 1,
) -> dict[str, Any]:
    """Sweep threshold 0.30..0.70 step 0.05 across all conditions and metrics."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # Pre-compute trimmed clips + 1.5 s trailing silence for exact EOS latency.
    trailing_silence = np.zeros(int(1.5 * SAMPLE_RATE_HZ), dtype=np.float32)
    eos_items: list[tuple[np.ndarray, int]] = []
    trimmed_clean: list[np.ndarray] = []
    for clip in fleurs_clips:
        trimmed = trim_silence_edges(clip["audio_scaled"])
        n_win = len(trimmed) // WINDOW_SAMPLES
        if n_win < 16:  # need >= 0.5 s speech for clean onset
            continue
        aligned = trimmed[: n_win * WINDOW_SAMPLES]
        trimmed_clean.append(aligned)
        eos_items.append((np.concatenate([aligned, trailing_silence]), n_win))

    # Build stitched pause pairs for 160 ms, 200 ms, 256 ms pauses.
    pause_pairs: dict[int, list[tuple[np.ndarray, int, int]]] = {}
    n_pairs = min(30, len(trimmed_clean) // 2)
    for p_ms in PAUSE_DURATIONS_MS:
        items = []
        for idx in range(n_pairs):
            first = trimmed_clean[2 * idx]
            second = trimmed_clean[2 * idx + 1]
            # Keep at most 2.0 s of each half to keep runtime brisk.
            cap = 2 * SAMPLE_RATE_HZ
            items.append(stitch_with_pause(first[:cap], second[:cap], p_ms))
        pause_pairs[p_ms] = items

    sweep_out: dict[str, Any] = {
        "thresholds": list(thresholds),
        "counts": {
            "fleurs_clips": len(fleurs_clips),
            "eos_clips": len(eos_items),
            "pause_pairs_per_duration": n_pairs,
            "esc50_clips": len(esc_clips),
            "esc50_env_clips": sum(1 for c in esc_clips if not c["is_human_vocal"]),
            "esc50_vocal_clips": sum(1 for c in esc_clips if c["is_human_vocal"]),
        },
        "models": {},
    }

    for cand in candidates:
        cid = cand["id"]
        path = model_paths[cid]

        # Measure uncontended 1-thread CPU RTF at threshold=0.50 on all clean FLEURS clips.
        vad_rtf = make_vad(
            path, threshold=DEFAULT_THRESHOLD, min_speech_duration=MIN_SPEECH_SECONDS
        )
        rtf_audio_s = 0.0
        rtf_cpu_s = 0.0
        for clip in fleurs_clips:
            _, dt = run_vad_windows(vad_rtf, clip["audio_scaled"])
            rtf_audio_s += len(clip["audio_scaled"]) / SAMPLE_RATE_HZ
            rtf_cpu_s += dt

        model_rows: dict[str, Any] = {}
        if workers > 1:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("spawn")
            ) as pool:
                futures = [
                    pool.submit(
                        _evaluate_one_threshold,
                        path,
                        thr,
                        fleurs_clips,
                        babble_clips,
                        eos_items,
                        pause_pairs,
                        esc_clips,
                    )
                    for thr in thresholds
                ]
                results = [f.result() for f in futures]
        else:
            results = [
                _evaluate_one_threshold(
                    path,
                    thr,
                    fleurs_clips,
                    babble_clips,
                    eos_items,
                    pause_pairs,
                    esc_clips,
                )
                for thr in thresholds
            ]

        for thr, row in sorted(results, key=lambda x: x[0]):
            model_rows[f"{thr:.2f}"] = row
            print(
                f"[sweep] {cid:20s} thr={thr:.2f} | "
                f"EOS p50={row['eos_latency']['median_ms']}ms | "
                f"pause={row['pause_segmentation_pct']['overall_160_256ms']}% | "
                f"quiet={row['quiet_recall_pct']}% | "
                f"ESC50 FAR={row['esc50_far_pct']}% (env={row['esc50_env_far_pct']}%)",
                flush=True,
            )

        rtf = rtf_cpu_s / rtf_audio_s if rtf_audio_s > 0 else 0.0
        rtfx = rtf_audio_s / rtf_cpu_s if rtf_cpu_s > 0 else 0.0
        sweep_out["models"][cid] = {
            "host_cpu_1thread": {
                "audio_seconds": round(rtf_audio_s, 1),
                "cpu_seconds": round(rtf_cpu_s, 3),
                "rtf": round(rtf, 5),
                "rtfx": round(rtfx, 1),
            },
            "thresholds": model_rows,
        }

    return sweep_out


def fetch_catalog_asr_model(model_id: str) -> tuple[dict[str, Any], Path]:
    models = yaml.safe_load((ROOT / "catalog/speech.yaml").read_text(encoding="utf-8"))["models"]
    model = next(m for m in models if m["id"] == model_id)
    folder = CACHE / "asr_models" / model_id
    folder.mkdir(parents=True, exist_ok=True)
    for file in model["files"]:
        path = folder / file["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.stat().st_size != file["sizeBytes"]:
            print(f"Downloading ASR {model_id}/{file['name']}", flush=True)
            urllib.request.urlretrieve(file["downloadUrl"], path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != file["sha256"]:
            raise SystemExit(f"{model_id}/{file['name']}: sha256 mismatch")
    return model, folder


def make_asr_recognizer(model: dict[str, Any], folder: Path):
    import sherpa_onnx

    kind = model["sherpaConfig"]["type"]
    if kind == "nemo_transducer":
        return (
            "offline",
            sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=f"{folder}/encoder.int8.onnx",
                decoder=f"{folder}/decoder.int8.onnx",
                joiner=f"{folder}/joiner.int8.onnx",
                tokens=f"{folder}/tokens.txt",
                model_type="nemo_transducer",
                num_threads=ASR_THREADS,
            ),
        )
    if kind == "zipformer_transducer":
        return (
            "online",
            sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=f"{folder}/encoder.int8.onnx",
                decoder=f"{folder}/decoder.int8.onnx",
                joiner=f"{folder}/joiner.int8.onnx",
                tokens=f"{folder}/tokens.txt",
                num_threads=ASR_THREADS,
                sample_rate=SAMPLE_RATE_HZ,
                feature_dim=80,
                enable_endpoint_detection=False,
            ),
        )
    raise ValueError(f"Unsupported ASR kind: {kind}")


def decode_asr(mode: str, recognizer: Any, audio: np.ndarray) -> str:
    if audio.size == 0:
        return ""
    if mode == "offline":
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE_HZ, audio)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()
    stream = recognizer.create_stream()
    step = SAMPLE_RATE_HZ * ONLINE_FEED_MS // 1000
    tail = np.zeros(SAMPLE_RATE_HZ * ONLINE_TAIL_PADDING_MS // 1000, dtype=np.float32)
    padded = np.concatenate([audio, tail])
    for start in range(0, len(padded), step):
        stream.accept_waveform(SAMPLE_RATE_HZ, padded[start : start + step])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    return recognizer.get_result(stream).strip()


def run_downstream_asr_check(
    model_paths: dict[str, Path],
    fleurs_clips: list[dict[str, Any]],
    babble_clips: list[np.ndarray],
    vad_configs: list[tuple[str, str, float]],
    asr_model_ids: tuple[str, ...] = ASR_MODEL_IDS,
) -> dict[str, Any]:
    """Measure downstream ASR WER on parakeet-unified-0.6b and zipformer-en-live."""
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    normalizer = EnglishTextNormalizer()
    refs = [normalizer(c["ref"]) for c in fleurs_clips]
    keep = [i for i, r in enumerate(refs) if r.strip()]
    kept_refs = [refs[i] for i in keep]

    conditions = {
        "clean": [fleurs_clips[i]["audio_scaled"] for i in keep],
        "quiet_unnormalized": [fleurs_clips[i]["audio_raw"] for i in keep],
        "babble_5db": [babble_clips[i] for i in keep],
    }

    # Pre-compute VAD-gated audio for each (label, model_id, threshold) so we don't repeat VAD.
    gated_sets: dict[str, dict[str, list[np.ndarray]]] = {"unsegmented": conditions}
    kept_ratios: dict[str, dict[str, float]] = {}
    for label, vad_id, thr in vad_configs:
        vad = make_vad(model_paths[vad_id], threshold=thr, min_speech_duration=MIN_SPEECH_SECONDS)
        gated_sets[label] = {}
        kept_ratios[label] = {}
        for cond_name, wavs in conditions.items():
            gated_wavs: list[np.ndarray] = []
            orig_samples = 0
            kept_samples = 0
            for wav in wavs:
                flags, _ = run_vad_windows(vad, wav)
                gated = vad_gate_audio(wav, flags)
                gated_wavs.append(gated)
                orig_samples += len(wav)
                kept_samples += len(gated)
            gated_sets[label][cond_name] = gated_wavs
            kept_ratios[label][cond_name] = round(kept_samples / max(1, orig_samples) * 100.0, 1)

    asr_results: dict[str, Any] = {
        "clips": len(keep),
        "vad_configs": [
            {"label": lbl, "vad_model": vid, "threshold": thr} for lbl, vid, thr in vad_configs
        ],
        "audio_kept_pct": kept_ratios,
        "models": {},
    }

    for asr_id in asr_model_ids:
        model_entry, folder = fetch_catalog_asr_model(asr_id)
        mode, recognizer = make_asr_recognizer(model_entry, folder)
        per_asr: dict[str, dict[str, float]] = {}
        for cond_name in conditions:
            per_asr[cond_name] = {}
            for label, cond_map in gated_sets.items():
                hyps = [normalizer(decode_asr(mode, recognizer, w)) for w in cond_map[cond_name]]
                wer_pct = round(jiwer.wer(kept_refs, hyps) * 100.0, 2)
                per_asr[cond_name][label] = wer_pct
                print(
                    f"[asr] {asr_id:22s} {cond_name:18s} {label:24s} WER={wer_pct:.2f}%",
                    flush=True,
                )
        asr_results["models"][asr_id] = per_asr

    return asr_results


def pick_calibrated_threshold(
    sweep_data: dict[str, Any], model_id: str = "silero-v6.3-16k-op15"
) -> float:
    """Pick the highest v6.3 threshold that preserves >=95% quiet recall and <=v4.0@0.50 env FAR."""
    v4_row = sweep_data["models"]["silero-v4.0"]["thresholds"]["0.50"]
    v4_env_far = v4_row["esc50_env_far_pct"]
    v6_rows = sweep_data["models"][model_id]["thresholds"]
    passing = [
        float(thr)
        for thr, row in v6_rows.items()
        if row["quiet_recall_pct"] >= 95.0 and row["esc50_env_far_pct"] <= v4_env_far
    ]
    if passing:
        # Pick the threshold closest to 0.45 / highest recall-preserving threshold with low FAR.
        return max(passing)
    # Fallback: maximize (quiet_recall_pct - esc50_env_far_pct).
    best_thr = max(
        v6_rows.items(),
        key=lambda kv: kv[1]["quiet_recall_pct"] - kv[1]["esc50_env_far_pct"],
    )[0]
    return float(best_thr)


def generate_plots(report: dict[str, Any], plots_dir: Path) -> list[str]:
    """Generate PNG charts summarizing the threshold sweep and ASR impact."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    sweep = report.get("sweep")
    if not sweep:
        return []

    thresholds = sweep["thresholds"]
    models = sweep["models"]
    colors = {
        "silero-v4.0": "#64748b",
        "silero-v6.3-16k-op15": "#2563eb",
        "silero-v6.3-full": "#16a34a",
    }
    labels = {
        "silero-v4.0": "Silero v4.0 (shipped, 1.81 MB)",
        "silero-v6.3-16k-op15": "Silero v6.3 16k op15 (1.25 MB)",
        "silero-v6.3-full": "Silero v6.3 full (2.20 MB)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=150)
    fig.suptitle(
        "Silero VAD v6.3 vs Shipped v4.0 on sherpa-onnx 2.0.2 (1 CPU thread, 16 kHz, 512-sample window)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: End-of-speech latency (median ms)
    ax = axes[0, 0]
    for cid, mdata in models.items():
        ys = [mdata["thresholds"][f"{t:.2f}"]["eos_latency"]["median_ms"] for t in thresholds]
        ax.plot(thresholds, ys, marker="o", label=labels.get(cid, cid), color=colors.get(cid))
    ax.set_title("End-of-Speech Latency (Median ms, lower is better)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Median EOS Latency (ms)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: 160-256 ms pause segmentation rate (%)
    ax = axes[0, 1]
    for cid, mdata in models.items():
        ys = [
            mdata["thresholds"][f"{t:.2f}"]["pause_segmentation_pct"]["overall_160_256ms"]
            for t in thresholds
        ]
        ax.plot(thresholds, ys, marker="o", label=labels.get(cid, cid), color=colors.get(cid))
    ax.set_title("160-256 ms Pause Segmentation Rate (%, higher is better)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Pauses Segmented (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # Panel 3: Quiet unnormalized FLEURS recall (%)
    ax = axes[1, 0]
    for cid, mdata in models.items():
        ys = [mdata["thresholds"][f"{t:.2f}"]["quiet_recall_pct"] for t in thresholds]
        ax.plot(thresholds, ys, marker="o", label=labels.get(cid, cid), color=colors.get(cid))
    ax.set_title("Quiet Unnormalized FLEURS Recall (%, higher is better)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Clip Recall (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # Panel 4: ESC-50 environmental non-speech false-alarm rate (%)
    ax = axes[1, 1]
    for cid, mdata in models.items():
        ys = [mdata["thresholds"][f"{t:.2f}"]["esc50_env_far_pct"] for t in thresholds]
        ax.plot(thresholds, ys, marker="o", label=labels.get(cid, cid), color=colors.get(cid))
    ax.set_title("ESC-50 Environmental Non-Speech FAR (%, lower is better)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("False-Alarm Rate (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    sweep_png = plots_dir / "vad_threshold_sweep.png"
    fig.savefig(sweep_png)
    plt.close(fig)
    return [str(sweep_png)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Silero VAD v6.3 vs v4.0 on sherpa-onnx 2.0.2"
    )
    parser.add_argument(
        "--all", action="store_true", help="Run smoke test, threshold sweep, and ASR check"
    )
    parser.add_argument(
        "--smoke-test", action="store_true", help="Run sherpa-onnx 2.0.2 compatibility smoke test"
    )
    parser.add_argument("--sweep", action="store_true", help="Run 0.30..0.70 threshold sweep")
    parser.add_argument("--asr", action="store_true", help="Run downstream ASR WER check")
    parser.add_argument(
        "--models",
        type=str,
        default="silero-v4.0,silero-v6.3-16k-op15",
        help="Comma-separated candidate IDs to include in the threshold sweep",
    )
    parser.add_argument(
        "--clips", type=int, default=60, help="Number of FLEURS en_us clips for sweep"
    )
    parser.add_argument("--esc-clips", type=int, default=150, help="Number of ESC-50 clips for FAR")
    parser.add_argument(
        "--asr-models",
        type=str,
        default=",".join(ASR_MODEL_IDS),
        help="Comma-separated catalogue ASR model IDs for downstream WER check",
    )
    parser.add_argument(
        "--asr-clips", type=int, default=20, help="Number of FLEURS en_us clips for ASR WER"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Parallel worker processes across thresholds"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument(
        "--merge", action="store_true", help="Merge into existing --out JSON if present"
    )
    parser.add_argument(
        "--plots-dir", type=Path, default=None, help="Optional directory to write PNG plots"
    )
    args = parser.parse_args()

    if not (args.all or args.smoke_test or args.sweep or args.asr):
        args.all = True

    manifest = load_manifest()
    candidates = manifest["candidates"]
    sweep_ids = {m.strip() for m in args.models.split(",") if m.strip()}
    sweep_candidates = [c for c in candidates if c["id"] in sweep_ids]
    if not sweep_candidates:
        raise SystemExit(f"No matching candidates for --models={args.models}")
    model_paths = {c["id"]: fetch_vad_model(c) for c in candidates}

    fleurs_clips = (
        load_fleurs_en_clips(max(args.clips, args.asr_clips))
        if (args.all or args.sweep or args.asr)
        else []
    )
    babble_clips = build_babble_clips(fleurs_clips) if fleurs_clips else []
    esc_clips = load_esc50_clips(args.esc_clips) if (args.all or args.sweep) else []

    if args.merge and args.out.exists():
        report = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        report = {}

    report.update(
        {
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": platform.python_version(),
            },
            "config": {
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "window_samples": WINDOW_SAMPLES,
                "num_threads": NUM_THREADS,
                "provider": PROVIDER,
                "min_silence_seconds": MIN_SILENCE_SECONDS,
                "min_speech_seconds": MIN_SPEECH_SECONDS,
                "brief_voice_seconds": BRIEF_VOICE_SECONDS,
                "max_speech_seconds": MAX_SPEECH_SECONDS,
            },
            "excluded": manifest.get("excluded", []),
            "watch_items": manifest.get("watch_items", []),
        }
    )

    if args.all or args.smoke_test:
        sample_speech = fleurs_clips[0]["audio_scaled"] if fleurs_clips else None
        report["smoke_test"] = run_smoke_tests(candidates, model_paths, sample_speech)

    if args.all or args.sweep:
        report["sweep"] = run_threshold_sweep(
            sweep_candidates,
            model_paths,
            fleurs_clips[: args.clips],
            babble_clips[: args.clips],
            esc_clips,
            workers=args.workers,
        )

    if args.all or args.asr:
        cal_thr = pick_calibrated_threshold(report["sweep"]) if "sweep" in report else 0.40
        vad_configs = [
            ("v4.0@0.50", "silero-v4.0", 0.50),
            ("v6.3-16k@0.50", "silero-v6.3-16k-op15", 0.50),
        ]
        if abs(cal_thr - 0.50) > 1e-6:
            vad_configs.append((f"v6.3-16k@{cal_thr:.2f}", "silero-v6.3-16k-op15", cal_thr))
        report["calibrated_threshold"] = cal_thr
        selected_asr = tuple(m.strip() for m in args.asr_models.split(",") if m.strip())
        new_asr = run_downstream_asr_check(
            model_paths,
            fleurs_clips[: args.asr_clips],
            babble_clips[: args.asr_clips],
            vad_configs,
            asr_model_ids=selected_asr,
        )
        existing_asr = report.get("downstream_asr") if args.merge else None
        if existing_asr and existing_asr.get("clips") == new_asr["clips"]:
            merged_models = dict(existing_asr.get("models", {}))
            merged_models.update(new_asr["models"])
            new_asr["models"] = merged_models
        report["downstream_asr"] = new_asr

    # Peak RSS in MiB (ru_maxrss is KiB on Linux, bytes on macOS).
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = maxrss / (1024.0 * 1024.0) if sys.platform == "darwin" else maxrss / 1024.0
    report["host"]["peak_rss_mib"] = round(peak_rss_mib, 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {args.out}", flush=True)

    if args.plots_dir is not None:
        written = generate_plots(report, args.plots_dir)
        print(f"Wrote plots: {written}", flush=True)


if __name__ == "__main__":
    main()
