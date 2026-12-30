"""Measure a catalogue speech model on the FLEURS test split, the way Handy publishes its numbers.

Recipe (transcribe.cpp `docs/tools/wer.md`): the whole FLEURS test split per language, the
`transcription` field as reference, Whisper's English normaliser for English and the basic one
otherwise, character error for zh/yue/ja/ko/th/km/lo/my, greedy decoding.
Three things differ, deliberately: the model is the exact sherpa-onnx export the catalogue ships,
it is decoded the way the app decodes it (offline or streaming, segment ceiling, tail padding), and
each clip is scaled to a 0.5 peak, the level a phone mic's gain control delivers.

    uv run --python 3.12 --with sherpa-onnx==2.0.2 --with jiwer --with whisper-normalizer \
        --with soundfile --with pyarrow --with numpy --with huggingface_hub --with pyyaml \
        bench/asr/fleurs/measure.py <model-id> <lang> [<lang> ...]

Writes bench/asr/fleurs/results/<model-id>.json, merged with earlier runs of other languages.
Audio and model files go under $BENCH_CACHE (default /tmp/scribekey-fleurs) and each language's
parquet is deleted after scoring, so disk use stays at one model plus one language.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import sherpa_onnx
import yaml

ASR_ROOT = Path(__file__).resolve().parents[1]
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common.audio import (
    MAX_SEGMENT_SECONDS,
    ONLINE_FEED_MS,
    ONLINE_TAIL_PADDING_MS,
    PEAK_LEVEL,
    QUIET_FRAMES_PER_SECOND,
    QUIET_SEARCH_SECONDS,
    RATE,
    decode_offline,
    decode_streaming,
    quietest_cut,
    segments,
)
from _common.fleurs import CER_LANGS as CER
from _common.fleurs import FLEURS, load_fleurs_test
from _common.scoring import score_language

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).parent / "results"
CACHE = Path(os.environ.get("BENCH_CACHE", "/tmp/scribekey-fleurs"))

# The app's own constants: SherpaOnnxTranscriptionProvider.kt, SherpaOfflineRecognizerConfig.kt,
# SherpaOnnxOnlineTranscriptionProvider.kt and RuntimeSherpaOnnxProviderFactory.kt.
MOONSHINE_V2_MAX_SEGMENT_SECONDS = 8
FEATURE_DIM = {"nemo_transducer": 128, "zipformer_transducer": 80}
THREADS = 2

__all__ = [
    "CER",
    "FLEURS",
    "MAX_SEGMENT_SECONDS",
    "ONLINE_FEED_MS",
    "ONLINE_TAIL_PADDING_MS",
    "PEAK_LEVEL",
    "QUIET_FRAMES_PER_SECOND",
    "QUIET_SEARCH_SECONDS",
    "RATE",
    "entry",
    "fetch_model",
    "quietest_cut",
    "segments",
]


def entry(model_id: str) -> dict:
    models = yaml.safe_load((ROOT / "catalog/speech.yaml").read_text())["models"]
    return next(m for m in models if m["id"] == model_id)


def fetch_model(model: dict) -> Path:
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


def offline(model: dict, d: Path, language: str) -> sherpa_onnx.OfflineRecognizer:
    kind = model["sherpaConfig"]["type"]
    if kind == "moonshine_v2":
        return sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=f"{d}/encoder_model.ort",
            decoder=f"{d}/decoder_model_merged.ort",
            tokens=f"{d}/tokens.txt",
            num_threads=THREADS,
        )
    if kind == "moonshine":
        return sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=f"{d}/preprocess.onnx",
            encoder=f"{d}/encode.int8.onnx",
            uncached_decoder=f"{d}/uncached_decode.int8.onnx",
            cached_decoder=f"{d}/cached_decode.int8.onnx",
            tokens=f"{d}/tokens.txt",
            num_threads=THREADS,
        )
    if kind == "nemo_ctc":
        return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=f"{d}/model.onnx", tokens=f"{d}/tokens.txt", num_threads=THREADS
        )
    if kind == "canary":
        # The app passes the person's chosen language as both source and target, so it transcribes.
        return sherpa_onnx.OfflineRecognizer.from_nemo_canary(
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            tokens=f"{d}/tokens.txt",
            src_lang=language,
            tgt_lang=language,
            num_threads=THREADS,
        )
    if kind == "qwen3_asr":
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=f"{d}/conv_frontend.onnx",
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            tokenizer=f"{d}/tokenizer",
            num_threads=THREADS,
        )
    if kind == "sense_voice":
        # The app leaves the language blank for detection and turns on inverse text normalisation.
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=f"{d}/model.int8.onnx",
            tokens=f"{d}/tokens.txt",
            language="",
            use_itn=True,
            num_threads=THREADS,
        )
    if kind == "whisper":
        # The app passes no language; an English-only export ignores it either way.
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            tokens=f"{d}/tokens.txt",
            num_threads=THREADS,
        )
    if kind == "omnilingual_ctc":
        return sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=f"{d}/model.int8.onnx", tokens=f"{d}/tokens.txt", num_threads=THREADS
        )
    if kind == "nemo_transducer":
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            joiner=f"{d}/joiner.int8.onnx",
            tokens=f"{d}/tokens.txt",
            model_type="nemo_transducer",
            num_threads=THREADS,
        )
    raise SystemExit(
        f"{model['id']}: no offline setup for {kind} yet; add it from the app's config"
    )


def online(model: dict, d: Path) -> sherpa_onnx.OnlineRecognizer:
    kind = model["sherpaConfig"]["type"]
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=f"{d}/encoder.int8.onnx",
        decoder=f"{d}/decoder.int8.onnx",
        joiner=f"{d}/joiner.int8.onnx",
        tokens=f"{d}/tokens.txt",
        num_threads=THREADS,
        sample_rate=RATE,
        feature_dim=FEATURE_DIM[kind],
        enable_endpoint_detection=False,
        **({"model_type": "nemo_transducer"} if kind == "nemo_transducer" else {}),
    )


def transcribe_offline(rec, model: dict, audio: np.ndarray) -> str:
    ceiling = (
        MOONSHINE_V2_MAX_SEGMENT_SECONDS
        if model["sherpaConfig"]["type"] == "moonshine_v2"
        else MAX_SEGMENT_SECONDS
    )
    return decode_offline(rec, audio, ceiling_seconds=ceiling)


def transcribe_online(rec, audio: np.ndarray) -> str:
    """SherpaOnnxOnlineTranscriptionProvider: live 100 ms feeds, 800 ms silence, input finished."""
    return decode_streaming(rec, audio)


def fleurs_test(language: str) -> list[tuple[str, np.ndarray, str]]:
    return load_fleurs_test(language, CACHE, peak_level=PEAK_LEVEL, delete_parquet=True)


def score(language: str, refs: list[str], hyps: list[str]) -> tuple[float, int]:
    metrics = score_language(language, refs, hyps)
    return float(metrics["errorPercent"]), int(metrics["scoredClips"])


def main() -> None:
    model_id, languages = sys.argv[1], sys.argv[2:]
    model = entry(model_id)
    d = fetch_model(model)
    live = model["transcriptionMode"] == "CACHE_AWARE_ONLINE"
    out_path = RESULTS / f"{model_id}.json"
    RESULTS.mkdir(exist_ok=True)
    result = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {"model": model_id, "languages": {}}
    )
    run = {
        "export": f"{model['provenance']['exportRepository']}@{model['provenance']['exportRevision']}",
        "mode": "streaming" if live else "offline",
        "sherpaOnnx": sherpa_onnx.__version__,
        "dataset": "google/fleurs test",
    }
    if any(result.get(k) != run[k] for k in ("export", "sherpaOnnx")):
        result["languages"] = {}  # numbers from another export or runtime are not this model's
    result.update(run)
    for language in languages:
        rows = fleurs_test(language)
        rec = online(model, d) if live else offline(model, d, language)
        started, audio_seconds, hyps = time.time(), 0.0, []
        for _, audio, _ in rows:
            audio_seconds += len(audio) / RATE
            hyps.append(
                transcribe_online(rec, audio) if live else transcribe_offline(rec, model, audio)
            )
        error, clips = score(language, [r for _, _, r in rows], hyps)
        with open(
            CACHE / f"{model_id}.{language}.hyp.jsonl", "w"
        ) as f:  # for reading errors, not committed
            for (clip, audio, ref), hyp in zip(rows, hyps, strict=True):
                f.write(
                    json.dumps(
                        {"id": clip, "peak": float(np.abs(audio).max()), "ref": ref, "hyp": hyp}
                    )
                    + "\n"
                )
        result["languages"][language] = {
            "metric": "cer" if language in CER else "wer",
            "errorPercent": error,
            "clips": clips,
            "audioSeconds": round(audio_seconds),
            "realTimeFactor": round(audio_seconds / (time.time() - started), 1),
            "measuredOn": time.strftime("%Y-%m-%d"),
        }
        print(model_id, language, result["languages"][language], flush=True)
        out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
