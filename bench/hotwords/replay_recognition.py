"""Replay the independent recognition fixtures against one pinned Sherpa model."""

import argparse
import json
import math
import platform
import resource
import sys
import time
import wave
from importlib.metadata import version
from pathlib import Path

ENTITIES_DIR = Path(__file__).resolve().parents[1] / "asr" / "entities"
sys.path.insert(0, str(ENTITIES_DIR))
from recognition_fixtures import VERSION, digest
from score_recognition import ARMS, GREEDY, MODELS, ON, load_clips
from streaming_hotwords_bench import (
    CATALOG_PATH,
    FEATURE_DIM,
    HOTWORDS_SCORE,
    LIVE_SHERPA_NUM_THREADS,
    ONLINE_TAIL_PADDING_MS,
    SAMPLE_RATE,
    bpe_vocab_path_for_model,
    build_online_recognizer,
    ensure_model_files,
    load_catalog_models,
    resolve_chunk_ms,
    speech_hotwords,
    stream_decode_clip,
    verify_model_artifacts,
)

ENGINE_VERSION = "2.0.2"


def offline_recognizer(sherpa, folder, method, vocab):
    return sherpa.OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        joiner=str(folder / "joiner.int8.onnx"),
        tokens=str(folder / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=LIVE_SHERPA_NUM_THREADS,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,  # Matches the offline API configuration in fleurs/measure.py.
        dither=0.0,
        provider="cpu",
        decoding_method=method,
        hotwords_score=HOTWORDS_SCORE,
        max_active_paths=4,
        blank_penalty=0.0,
        modeling_unit="bpe" if vocab else "cjkchar",
        bpe_vocab=str(vocab) if vocab else "",
    )


def json_times(values):
    return [value if math.isfinite(value) else str(value) for value in values]


def decode(recognizer, audio, chunk_ms, hotwords):
    if chunk_ms is not None:
        row = stream_decode_clip(recognizer, audio, chunk_ms=chunk_ms, hotwords=hotwords)
        return {
            "text": row["hyp"],
            "tokens": row["tokens"],
            "starts": json_times(row["timestamps"]),
            "active_chunk_ms": row["activeChunkDecodeMs"],
        }
    stream = recognizer.create_stream(hotwords) if hotwords else recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, audio)
    recognizer.decode_stream(stream)
    result = stream.result
    return {
        "text": result.text,
        "tokens": list(result.tokens),
        "starts": json_times(result.timestamps),
        "durations": json_times(getattr(result, "durations", [])),
    }


def host_identity():
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith(("model name", "Hardware"))
            ),
            cpu,
        )
    return {
        "device": "host",
        "os": platform.system(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "cpu": cpu or None,
        "python": platform.python_version(),
    }


def replay(args):
    manifest, clips = load_clips(args.manifest, args.groups)
    run = {
        "version": VERSION,
        "model": args.model,
        "groups": args.groups,
        "manifest_sha256": digest(args.manifest),
        "metadata": {},
        "rows": [],
    }
    arms = [arm for arm in ARMS if arm not in MODELS[args.model]]
    if not arms:
        return run

    import numpy as np
    import sherpa_onnx

    engine = version("sherpa-onnx")
    core = version("sherpa-onnx-core")
    if engine != ENGINE_VERSION or core != ENGINE_VERSION:
        raise ValueError(f"Expected Sherpa and core {ENGINE_VERSION}, found {engine}/{core}")
    model = load_catalog_models(args.catalog)[args.model]
    folder = ensure_model_files(model, args.models_dir, allow_download=args.download)
    offline = model["transcriptionMode"] == "SEGMENTED"
    chunk_ms = None if offline else resolve_chunk_ms(model)
    if not offline and model["transcriptionMode"] not in {"CACHE_AWARE_ONLINE", "BUFFERED_ONLINE"}:
        raise ValueError(f"Unexpected route: {model['transcriptionMode']}")
    vocab = None
    if ON in arms:
        vocab = bpe_vocab_path_for_model(args.model)
        verify_model_artifacts(model, folder, vocab)
    hints = speech_hotwords(manifest["hints"], uppercase=args.model == "zipformer-en-live")
    run["metadata"] = {
        "engine": "sherpa-onnx",
        "engine_version": engine,
        "core_version": core,
        "numpy_version": np.__version__,
        "host": host_identity(),
        "export_repository": model["provenance"]["exportRepository"],
        "export_revision": model["provenance"]["exportRevision"],
        "artifact_sha256": {
            name: digest(folder / name)
            for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
        },
        "catalog_sha256": digest(args.catalog),
        "bpe_vocab_sha256": digest(vocab) if vocab else None,
        "route": model["transcriptionMode"],
        "expected_language": "en",
        "language_override": None,
        "provider": "cpu",
        "feature_dim": 80 if offline else FEATURE_DIM[model["sherpaConfig"]["type"]],
        "threads": LIVE_SHERPA_NUM_THREADS,
        "sample_rate": SAMPLE_RATE,
        "dither": 0.0,
        "segmentation": "one fixture per stream; no VAD or endpoints",
        "feed_chunk_ms": chunk_ms,
        "appended_tail_ms": 0 if offline else ONLINE_TAIL_PADDING_MS,
        "audio_seconds": sum(clip["frames"] for clip in clips) / SAMPLE_RATE,
        "decoding": {},
    }
    method = None
    recognizer = None
    for arm in arms:
        decoding = "greedy_search" if arm == GREEDY else "modified_beam_search"
        arm_hints = hints if arm == ON else ""
        run["metadata"]["decoding"][arm] = {
            "method": decoding,
            "hotwords": arm_hints.split("/") if arm_hints else [],
            "hotwords_score": HOTWORDS_SCORE if arm == ON else None,
            "max_active_paths": 4 if arm != GREEDY else None,
            "blank_penalty": 0.0,
        }
        if method != decoding:
            del recognizer
            beam_vocab = vocab if arm != GREEDY else None
            recognizer = (
                offline_recognizer(sherpa_onnx, folder, decoding, beam_vocab)
                if offline
                else build_online_recognizer(
                    model, folder, decoding_method=decoding, bpe_vocab=beam_vocab
                )
            )
            method = decoding
        for clip in clips:
            with wave.open(str(args.manifest.parent / clip["audio"]), "rb") as wav:
                audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(
                    "float32"
                )
            audio /= 32768.0
            start = time.perf_counter()
            try:
                row = dict(status="ok", **decode(recognizer, audio, chunk_ms, arm_hints))
            except (RuntimeError, ValueError) as exc:
                row = {"status": "decode_error", "error": f"{type(exc).__name__}: {exc}"}
            run["rows"].append(
                dict(
                    arm=arm,
                    id=clip["id"],
                    sha256=clip["sha256"],
                    latency_ms=round(1000 * (time.perf_counter() - start), 3),
                    **row,
                )
            )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    run["metadata"]["model_process_peak_rss_bytes"] = (
        rss if sys.platform == "darwin" else rss * 1024
    )
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument(
        "manifest", type=Path, help=f"Generated using {ENTITIES_DIR.name}/recognition_fixtures.py"
    )
    parser.add_argument("models_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--groups", nargs="+", help="Bounded replay of complete groups")
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing pinned model artifacts"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        run = replay(args)
        with args.output.open("x") as stream:
            json.dump(run, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
