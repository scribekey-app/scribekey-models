"""Isolated sherpa-onnx 2.0.4 CPU benchmark harness for Haas-ja-v1.0 INT8.

Evaluates third-intelligence/Haas-ja-v1.0 INT8 (sherpa-onnx-nemo-haas-ja-v1.0-int8,
629 MB) head-to-head on identical clips and normalization against:
  - sensevoice-small (shipped offline Japanese baseline, 7.78% FLEURS CER, 229 MB)
  - nemotron-3.5-0.6b-560ms (shipped streaming Japanese baseline, 14.53% FLEURS CER, 651 MB)
  - granite-speech-5.0-470m-turboctc (recent candidate, 4.68% FLEURS ja CER, 551 MB)

Subcommands:
  artifacts       Verify license provenance, SHA-256 digests, bpe.vocab parity, and 2.0.4 AAR ABIs
  fleurs          Run FLEURS ja_jp test clips for a model (--max-clips 0 for full 650-clip split)
  conversational  Run public conversational Japanese clips (japanese-asr/ja_asr.reazonspeech_test)
  hotwords        Run Japanese Dictionary hotword biasing (bpe.vocab + modified_beam_search)
                  plus edge-case native exception probes
  stress          Run 20 silence clips + 5 dB babble-noise FLEURS ja stress clips
  profile         Measure isolated subprocess cold load, 2t/4t CPU RTF, and Linux VmHWM peak RSS
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import sherpa_onnx
import soundfile as sf
import yaml
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "fleurs"))
import measure

RATE = 16000
PEAK_LEVEL = 0.5
MAX_SEGMENT_SECONDS = 30
HOTWORDS_SCORE = 1.5
HINTS_COUNT = 30
MAX_SPEECH_HOTWORDS = 100

HAAS_TARBALL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-nemo-haas-ja-v1.0-int8.tar.bz2"
)
HAAS_DIR_NAME = "sherpa-onnx-nemo-haas-ja-v1.0-int8"
AAR_204_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/sherpa-onnx-2.0.4.aar"
GRANITE_REPO = "qwertz92/granite-speech-5.0-470m-turboctc-multilingual-onnx"
GRANITE_REV = "208430c2"
REAZON_REPO = "japanese-asr/ja_asr.reazonspeech_test"
REAZON_REV = "dd08bfb9dfc1cef4e4d0609fd78c3755d48b926f"
REAZON_SHARD = "data/test-00000-of-00002.parquet"

ALL_MODELS = [
    "haas-ja-v1.0-int8",
    "sensevoice-small",
    "nemotron-3.5-0.6b-560ms",
    "granite-speech-5.0-470m-turboctc",
]

# Katakana compounds (>=3 chars) and Latin/alphanumeric technical terms (>=2 chars).
ENTITY_RE = re.compile(r"[\u30A1-\u30FA\u30FC]{3,}|[A-Za-z][A-Za-z0-9\-]{1,}")

# Extra Japanese + mixed-English Dictionary distractors representing ScribeKey user vocabulary.
EXTRA_JP_DISTRACTORS = [
    "スクライブキー",
    "シェーパ",
    "パラキート",
    "トランスクライブ",
    "オープンソース",
    "アンドロイド",
    "マックオーエス",
    "ディクテーション",
    "プロトタイプ",
    "ベンチマーク",
    "クォンタイズ",
    "トークナイザー",
    "コンフォーマー",
    "トランスデューサー",
    "ScribeKey",
    "Kubernetes",
    "TypeScript",
    "PostgreSQL",
    "FastConformer",
    "TensorFlow",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def catalog_entry(model_id: str) -> dict[str, Any]:
    models = yaml.safe_load((REPO_ROOT / "catalog/speech.yaml").read_text())["models"]
    return next(m for m in models if m["id"] == model_id)


def ensure_models(cache_dir: Path) -> dict[str, Path]:
    models_dir = cache_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Haas-ja-v1.0 INT8
    haas_dir = models_dir / HAAS_DIR_NAME
    haas_tar = models_dir / f"{HAAS_DIR_NAME}.tar.bz2"
    if not haas_tar.exists():
        print(f"Downloading {HAAS_TARBALL_URL}...", flush=True)
        urllib.request.urlretrieve(HAAS_TARBALL_URL, haas_tar)
    if not (haas_dir / "encoder.int8.onnx").exists():
        with tarfile.open(haas_tar, "r:bz2") as tf:
            tf.extractall(models_dir)
    paths["haas-ja-v1.0-int8"] = haas_dir

    # 2 & 3. Shipped catalogue models
    for mid in ("sensevoice-small", "nemotron-3.5-0.6b-560ms"):
        m = catalog_entry(mid)
        d = models_dir / mid
        d.mkdir(parents=True, exist_ok=True)
        for f in m["files"]:
            p = d / f["name"]
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists() or p.stat().st_size != f["sizeBytes"]:
                print(f"Downloading {mid}/{f['name']}...", flush=True)
                urllib.request.urlretrieve(f["downloadUrl"], p)
            digest = sha256_file(p)
            if digest != f["sha256"]:
                raise SystemExit(f"{mid}/{f['name']} sha256 {digest} != {f['sha256']}")
        paths[mid] = d

    # 4. Granite Speech 5.0 470M TurboCTC
    gd = models_dir / "granite-speech-5.0-470m-turboctc"
    gd.mkdir(parents=True, exist_ok=True)
    for fname in ("onnx/model_int8.onnx", "tokenizer.json"):
        if not (gd / fname).exists():
            hf_hub_download(
                GRANITE_REPO,
                fname,
                revision=GRANITE_REV,
                local_dir=str(gd),
            )
    paths["granite-speech-5.0-470m-turboctc"] = gd
    return paths


def vocabulary_matches_tokens(vocab_path: Path, tokens_path: Path) -> dict[str, Any]:
    """Mirror SpeechHotwords.kt:vocabularyMatchesTokens exactly."""
    pieces = [
        line.split("\t", 1)[0]
        for line in vocab_path.read_text().splitlines()
        if line and line.split("\t", 1)[0] != "<blk>"
    ]
    model_tokens = []
    for line in tokens_path.read_text().splitlines():
        if not line:
            continue
        tok = line.rsplit(" ", 1)[0]
        if tok == "<blk>":
            continue
        if len(tok) > 1 and tok[0] == "#" and tok[1:].isdigit():
            continue
        model_tokens.append(tok)
    return {
        "bpeVocabPieces": len(pieces),
        "tokensTxtEntries": len(model_tokens),
        "exactParity": bool(pieces) and pieces == model_tokens,
    }


def inspect_onnx_metadata(path: Path) -> dict[str, Any]:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    meta = {p.key: p.value for p in m.metadata_props}
    init_dtypes: dict[str, int] = {}
    dtype_names = {1: "FLOAT", 2: "UINT8", 3: "INT8", 6: "INT32", 7: "INT64"}
    for t in m.graph.initializer:
        k = dtype_names.get(t.data_type, str(t.data_type))
        init_dtypes[k] = init_dtypes.get(k, 0) + 1
    quant_ops: dict[str, int] = {}
    for n in m.graph.node:
        if "Int" in n.op_type or "Quant" in n.op_type:
            quant_ops[n.op_type] = quant_ops.get(n.op_type, 0) + 1
    return {"metadata": meta, "initializerDtypes": init_dtypes, "quantOps": quant_ops}


def load_model(
    model_name: str,
    models_dir: Path,
    threads: int = 2,
    decoding_method: str = "greedy_search",
    use_bpe_vocab: bool = False,
    hotwords_score: float = HOTWORDS_SCORE,
) -> tuple[str, Any]:
    """Return (kind, handle) for offline/online/granite transcription."""
    if model_name == "haas-ja-v1.0-int8":
        d = models_dir / HAAS_DIR_NAME
        kwargs: dict[str, Any] = {
            "encoder": str(d / "encoder.int8.onnx"),
            "decoder": str(d / "decoder.int8.onnx"),
            "joiner": str(d / "joiner.int8.onnx"),
            "tokens": str(d / "tokens.txt"),
            "model_type": "nemo_transducer",
            "num_threads": threads,
            "provider": "cpu",
            "decoding_method": decoding_method,
        }
        if use_bpe_vocab or decoding_method == "modified_beam_search":
            kwargs["modeling_unit"] = "bpe"
            kwargs["bpe_vocab"] = str(d / "bpe.vocab")
            kwargs["hotwords_score"] = hotwords_score
        return "offline", sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)

    if model_name == "sensevoice-small":
        d = models_dir / "sensevoice-small"
        return "offline", sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(d / "model.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language="",
            use_itn=True,
            num_threads=threads,
            provider="cpu",
        )

    if model_name == "nemotron-3.5-0.6b-560ms":
        d = models_dir / "nemotron-3.5-0.6b-560ms"
        return "online", sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=threads,
            provider="cpu",
            sample_rate=RATE,
            feature_dim=128,
            enable_endpoint_detection=False,
        )

    if model_name == "granite-speech-5.0-470m-turboctc":
        sys.path.insert(0, str(HERE.parent / "granite-speech-5-turboctc"))
        import engine as granite_engine

        d = models_dir / "granite-speech-5.0-470m-turboctc"
        measure.THREADS = threads
        return "granite", granite_engine.load(d)

    raise SystemExit(f"Unknown model: {model_name}")


def transcribe_clip(
    kind: str,
    handle: Any,
    audio: np.ndarray,
    hotwords: str | None = None,
) -> str:
    if kind == "granite":
        return str(handle(audio))
    if kind == "online":
        return measure.transcribe_online(handle, audio)
    texts = []
    for part in measure.segments(audio, MAX_SEGMENT_SECONDS):
        stream = handle.create_stream(hotwords) if hotwords else handle.create_stream()
        stream.accept_waveform(RATE, part)
        handle.decode_stream(stream)
        texts.append(stream.result.text.strip())
    return " ".join(t for t in texts if t)


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    peak = float(np.abs(audio).max())
    if peak < 1e-6:
        return audio.astype(np.float32)
    return (audio * (PEAK_LEVEL / peak)).astype(np.float32)


def load_fleurs_ja(cache_dir: Path, max_clips: int = 100) -> list[tuple[str, np.ndarray, str]]:
    path = hf_hub_download(
        "google/fleurs",
        "ja_jp/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=str(cache_dir / "hf"),
    )
    table = pq.read_table(path, columns=["path", "audio", "transcription"]).to_pylist()
    if max_clips > 0 and len(table) > max_clips:
        indices = np.linspace(0, len(table) - 1, max_clips, dtype=int)
        table = [table[int(i)] for i in indices]
    rows = []
    for row in table:
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != RATE:
            raise SystemExit(f"FLEURS ja clip at {rate} Hz")
        clip_id = Path(row["path"] or row["audio"]["path"]).stem
        rows.append((clip_id, peak_normalize(audio), row["transcription"]))
    return rows


def load_reazonspeech_test(
    cache_dir: Path, max_clips: int = 100
) -> list[tuple[str, np.ndarray, str]]:
    path = hf_hub_download(
        REAZON_REPO,
        REAZON_SHARD,
        repo_type="dataset",
        revision=REAZON_REV,
        cache_dir=str(cache_dir / "hf"),
    )
    table = pq.read_table(path, columns=["audio", "transcription"]).to_pylist()
    valid: list[tuple[int, np.ndarray, str]] = []
    for i, row in enumerate(table):
        ref = (row["transcription"] or "").strip()
        if not ref:
            continue
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != RATE or len(audio) < int(1.5 * RATE):
            continue
        valid.append((i, peak_normalize(audio), ref))
    if max_clips > 0 and len(valid) > max_clips:
        indices = np.linspace(0, len(valid) - 1, max_clips, dtype=int)
        valid = [valid[int(i)] for i in indices]
    return [(f"reazon_{i:05d}", audio, ref) for i, audio, ref in valid]


def read_vm_hwm_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return 0.0


def cmd_artifacts(args: argparse.Namespace) -> None:
    paths = ensure_models(args.cache_dir)
    models_dir = args.cache_dir / "models"
    haas_dir = paths["haas-ja-v1.0-int8"]
    haas_tar = models_dir / f"{HAAS_DIR_NAME}.tar.bz2"

    # Verify sherpa-onnx 2.0.4 AAR
    aar_path = Path("/tmp/sherpa-onnx-2.0.4.aar")
    if not aar_path.exists():
        print(f"Downloading {AAR_204_URL}...", flush=True)
        urllib.request.urlretrieve(AAR_204_URL, aar_path)
    with zipfile.ZipFile(aar_path) as zf:
        jni_entries = sorted(n for n in zf.namelist() if n.startswith("jni/") and n.endswith(".so"))
    abis = sorted({e.split("/")[1] for e in jni_entries})
    required_abis = ["arm64-v8a", "armeabi-v7a", "x86_64"]

    haas_files = []
    for fname in (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "bpe.vocab",
        "tokens.txt",
    ):
        p = haas_dir / fname
        entry: dict[str, Any] = {
            "name": fname,
            "sizeBytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        if fname.endswith(".onnx"):
            entry["onnxInfo"] = inspect_onnx_metadata(p)
        haas_files.append(entry)

    granite_dir = paths["granite-speech-5.0-470m-turboctc"]
    granite_files = [
        {
            "name": fname,
            "sizeBytes": (granite_dir / fname).stat().st_size,
            "sha256": sha256_file(granite_dir / fname),
        }
        for fname in ("onnx/model_int8.onnx", "tokenizer.json")
    ]

    artifacts: dict[str, Any] = {
        "sherpaOnnxVersion": sherpa_onnx.__version__,
        "verifiedOn": "2026-12-22",
        "hostArch": "x86_64-avx2",
        "androidAar204": {
            "url": AAR_204_URL,
            "sizeBytes": aar_path.stat().st_size,
            "sha256": sha256_file(aar_path),
            "abis": abis,
            "requiredScribeKeyAbis": required_abis,
            "coversAllRequiredAbis": all(a in abis for a in required_abis),
            "jniLibraries": jni_entries,
        },
        "datasets": {
            "fleursJa": {
                "repo": "google/fleurs",
                "config": "ja_jp",
                "split": "test",
                "revision": "refs/convert/parquet",
                "license": "CC-BY-4.0",
            },
            "reazonSpeechTest": {
                "repo": REAZON_REPO,
                "shard": REAZON_SHARD,
                "revision": REAZON_REV,
                "license": "Apache-2.0 (ReazonSpeech corpus / CDLA-Sharing-1.0 research)",
            },
        },
        "models": {
            "haas-ja-v1.0-int8": {
                "role": "candidate",
                "license": "Apache-2.0",
                "upstreamModelRepository": "third-intelligence/Haas-ja-v1.0",
                "upstreamModelCommit": "7287c52262ae91634c3f9aacb4b99c3e3580d9c4",
                "upstreamExportUrl": HAAS_TARBALL_URL,
                "tarballSizeBytes": haas_tar.stat().st_size,
                "tarballSha256": sha256_file(haas_tar),
                "sherpaConfigType": "nemo_transducer",
                "transcriptionMode": "SEGMENTED",
                "supportsStreaming": False,
                "supportsHotwords": True,
                "minSherpaOnnxVersion": "2.0.4",
                "bpeVocabParity": vocabulary_matches_tokens(
                    haas_dir / "bpe.vocab", haas_dir / "tokens.txt"
                ),
                "extractedCoreBytes": sum(f["sizeBytes"] for f in haas_files),
                "files": haas_files,
            },
            "sensevoice-small": {
                "role": "baseline-offline-shipped",
                "license": "FunASR-Model-License",
                "catalogueModelId": "sensevoice-small",
                "catalogueJaFleursCer": 7.78,
                "sherpaConfigType": "sense_voice",
                "supportsHotwords": False,
                "files": [
                    {
                        "name": f["name"],
                        "sizeBytes": f["sizeBytes"],
                        "sha256": f["sha256"],
                    }
                    for f in catalog_entry("sensevoice-small")["files"]
                ],
            },
            "nemotron-3.5-0.6b-560ms": {
                "role": "baseline-streaming-shipped",
                "license": "NVIDIA-Open-Model-License",
                "catalogueModelId": "nemotron-3.5-0.6b-560ms",
                "catalogueJaFleursCer": 14.53,
                "sherpaConfigType": "nemo_transducer",
                "transcriptionMode": "CACHE_AWARE_ONLINE",
                "supportsHotwords": False,
                "files": [
                    {
                        "name": f["name"],
                        "sizeBytes": f["sizeBytes"],
                        "sha256": f["sha256"],
                    }
                    for f in catalog_entry("nemotron-3.5-0.6b-560ms")["files"]
                ],
            },
            "granite-speech-5.0-470m-turboctc": {
                "role": "baseline-candidate-no-hotwords",
                "license": "Apache-2.0",
                "upstreamModelRepository": "ibm-granite/granite-speech-5.0-470m-turboctc",
                "onnxExportRepository": GRANITE_REPO,
                "onnxExportRevision": GRANITE_REV,
                "priorLocalJaFleursCer": 4.68,
                "supportsHotwords": False,
                "files": granite_files,
            },
        },
    }

    dest = HERE / "artifacts.json"
    dest.write_text(json.dumps(artifacts, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {dest}", flush=True)


def run_dataset_eval(
    dataset_name: str,
    rows: list[tuple[str, np.ndarray, str]],
    model_name: str,
    models_dir: Path,
    out_path: Path,
    threads: int,
    force: bool,
) -> None:
    if out_path.exists() and not force:
        print(f"Exists {out_path}, skipping", flush=True)
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    kind, handle = load_model(model_name, models_dir, threads=threads)
    load_s = time.perf_counter() - t_load
    print(
        f"[{dataset_name}] {model_name} loaded in {load_s:.2f}s ({len(rows)} clips)",
        flush=True,
    )
    records = []
    tot_audio = 0.0
    tot_dec = 0.0
    for idx, (clip_id, audio, ref) in enumerate(rows, 1):
        dur = len(audio) / RATE
        t0 = time.perf_counter()
        hyp = transcribe_clip(kind, handle, audio)
        dt = time.perf_counter() - t0
        tot_audio += dur
        tot_dec += dt
        records.append(
            {
                "id": clip_id,
                "dataset": dataset_name,
                "model": model_name,
                "seconds": round(dur, 3),
                "decodeSeconds": round(dt, 4),
                "ref": ref,
                "hyp": hyp,
            }
        )
        if idx % 25 == 0 or idx == len(rows):
            print(
                f"  [{dataset_name}] {model_name} {idx}/{len(rows)} "
                f"RTFx={tot_audio / max(tot_dec, 1e-6):.2f}x",
                flush=True,
            )
    with out_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    del handle
    gc.collect()


def cmd_fleurs(args: argparse.Namespace) -> None:
    ensure_models(args.cache_dir)
    rows = load_fleurs_ja(args.cache_dir, max_clips=args.max_clips)
    models = ALL_MODELS if args.model == "all" else [args.model]
    for m in models:
        run_dataset_eval(
            "fleurs_ja",
            rows,
            m,
            args.cache_dir / "models",
            args.out_dir / "fleurs" / f"{m}.jsonl",
            args.threads,
            args.force,
        )


def cmd_conversational(args: argparse.Namespace) -> None:
    ensure_models(args.cache_dir)
    rows = load_reazonspeech_test(args.cache_dir, max_clips=args.max_clips)
    models = ALL_MODELS if args.model == "all" else [args.model]
    for m in models:
        run_dataset_eval(
            "reazonspeech_test",
            rows,
            m,
            args.cache_dir / "models",
            args.out_dir / "conversational" / f"{m}.jsonl",
            args.threads,
            args.force,
        )


def extract_entities(ref: str) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    for m in ENTITY_RE.finditer(ref):
        tok = m.group(0).strip()
        if tok and tok not in seen:
            seen.add(tok)
            terms.append(tok)
    return terms


def cmd_hotwords(args: argparse.Namespace) -> None:
    """Evaluate Japanese Dictionary hotword biasing on Haas-ja-v1.0 INT8."""
    ensure_models(args.cache_dir)
    models_dir = args.cache_dir / "models"
    fleurs_rows = load_fleurs_ja(args.cache_dir, max_clips=args.fleurs_clips)
    reazon_rows = load_reazonspeech_test(args.cache_dir, max_clips=args.reazon_clips)

    combined: list[tuple[str, str, np.ndarray, str, list[str]]] = []
    for cid, audio, ref in fleurs_rows:
        terms = extract_entities(ref)
        if terms:
            combined.append(("fleurs_ja", cid, audio, ref, terms))
    for cid, audio, ref in reazon_rows:
        terms = extract_entities(ref)
        if terms:
            combined.append(("reazonspeech_test", cid, audio, ref, terms))

    # Build global distractor pool
    all_terms: list[str] = sorted(
        {t for *_, terms in combined for t in terms} | set(EXTRA_JP_DISTRACTORS)
    )
    print(
        f"[hotwords] Selected {len(combined)} entity-bearing clips "
        f"({sum(len(t) for *_, t in combined)} entity occurrences, pool={len(all_terms)})",
        flush=True,
    )

    out_dir = args.out_dir / "hotwords"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Edge-case native exception probes matching SherpaGuard.kt / SpeechHotwords.kt
    _, rec_beam = load_model(
        "haas-ja-v1.0-int8",
        models_dir,
        threads=args.threads,
        decoding_method="modified_beam_search",
        use_bpe_vocab=True,
        hotwords_score=HOTWORDS_SCORE,
    )
    edge_cases = [
        ("empty", ""),
        ("katakana_pair", "スクライブキー/シェーパ"),
        ("kanji_pair", "東京タワー/渋谷区"),
        ("mixed_jp_en", "ScribeKey/シェーパ/FastConformer/日本語"),
        ("max_100_hotwords", "/".join(all_terms[:MAX_SPEECH_HOTWORDS])),
        ("valid_boost_score", "スクライブキー :2.0/シェーパ :1.5"),
        ("malformed_colon_score", "スクライブキー :abc"),
        ("bare_colon_prefix", ":2.0/スクライブキー"),
        ("hash_prefix", "#tag/スクライブキー"),
        ("rare_kanji_oov", "薔薇/檸檬/鬱病/麒麟"),
        ("punctuation_emoji", "テスト！/🚀テスト"),
        ("trailing_slashes", "スクライブキー//シェーパ/"),
    ]
    probe_results = []
    dummy_audio = np.zeros(RATE, dtype=np.float32)
    for name, hw in edge_cases:
        try:
            stream = rec_beam.create_stream(hw) if hw else rec_beam.create_stream()
            stream.accept_waveform(RATE, dummy_audio)
            rec_beam.decode_stream(stream)
            probe_results.append(
                {"case": name, "hotwords": hw[:80], "ok": True, "text": stream.result.text.strip()}
            )
        except (RuntimeError, ValueError) as exc:
            probe_results.append(
                {
                    "case": name,
                    "hotwords": hw[:80],
                    "ok": False,
                    "errorType": type(exc).__name__,
                    "error": str(exc),
                }
            )
    (out_dir / "edge_cases.json").write_text(
        json.dumps(probe_results, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        f"[hotwords] Edge-case probes: {sum(1 for p in probe_results if p['ok'])}/{len(probe_results)} ok",
        flush=True,
    )

    # Build deterministic 30-term hotword list per clip
    clip_hints: list[tuple[list[str], str]] = []
    for _, cid, _, _, terms in combined:
        rng = random.Random(f"haas-hw-{cid}")
        others = [t for t in all_terms if t not in terms]
        need = max(0, HINTS_COUNT - len(terms))
        hints = terms + rng.sample(others, min(need, len(others)))
        hw_str = "/".join(h.replace("/", " ").strip() for h in hints if h.strip())
        clip_hints.append((hints, hw_str))

    # Run 3 Haas modes: greedy, beam-no-hotwords, beam+hotwords
    modes = [
        ("haas-greedy", "greedy_search", False, False),
        ("haas-beam-no-hotwords", "modified_beam_search", True, False),
        ("haas-beam+hotwords", "modified_beam_search", True, True),
    ]
    for mode_name, dec_method, use_bpe, pass_hw in modes:
        out_path = out_dir / f"{mode_name}.jsonl"
        if out_path.exists() and not args.force:
            print(f"Exists {out_path}, skipping", flush=True)
            continue
        if dec_method == "modified_beam_search":
            kind, handle = "offline", rec_beam
        else:
            kind, handle = load_model(
                "haas-ja-v1.0-int8",
                models_dir,
                threads=args.threads,
                decoding_method="greedy_search",
                use_bpe_vocab=False,
            )
        records = []
        tot_audio = 0.0
        tot_dec = 0.0
        native_errors = 0
        for idx, ((ds, cid, audio, ref, terms), (hints, hw_str)) in enumerate(
            zip(combined, clip_hints), 1
        ):
            dur = len(audio) / RATE
            t0 = time.perf_counter()
            err_msg = None
            try:
                hyp = transcribe_clip(kind, handle, audio, hotwords=hw_str if pass_hw else None)
            except (RuntimeError, ValueError) as exc:
                native_errors += 1
                err_msg = f"{type(exc).__name__}: {exc}"
                hyp = transcribe_clip(kind, handle, audio, hotwords=None)
            dt = time.perf_counter() - t0
            tot_audio += dur
            tot_dec += dt
            records.append(
                {
                    "id": cid,
                    "dataset": ds,
                    "mode": mode_name,
                    "seconds": round(dur, 3),
                    "decodeSeconds": round(dt, 4),
                    "ref": ref,
                    "hyp": hyp,
                    "terms": terms,
                    "hints": hints if pass_hw else [],
                    "nativeError": err_msg,
                }
            )
            if idx % 25 == 0 or idx == len(combined):
                print(
                    f"  [hotwords] {mode_name} {idx}/{len(combined)} "
                    f"RTFx={tot_audio / max(tot_dec, 1e-6):.2f}x errs={native_errors}",
                    flush=True,
                )
        with out_path.open("w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if dec_method != "modified_beam_search":
            del handle
            gc.collect()
    del rec_beam
    gc.collect()


def build_silence_clips() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(20261222)
    clips: list[tuple[str, np.ndarray]] = []
    for secs in (3, 5, 10, 15, 20):
        n = secs * RATE
        for copy_idx in (1, 2):
            clips.append((f"silence_zero_{secs}s_{copy_idx}", np.zeros(n, dtype=np.float32)))
            # -60 dBFS Gaussian mic floor (RMS = 10^(-60/20) = 1e-3)
            floor = (rng.standard_normal(n) * 1e-3).astype(np.float32)
            clips.append((f"silence_floor60db_{secs}s_{copy_idx}", floor))
    return clips


def build_babble_clips(
    fleurs_rows: list[tuple[str, np.ndarray, str]], n_babble: int = 50
) -> list[tuple[str, np.ndarray, str]]:
    """5 dB babble stress test per bench/asr/README.md:L11-L12 and bench/asr/bench.py:L51-L57."""
    rng = np.random.default_rng(1)
    pool = [audio for _, audio, _ in fleurs_rows]
    subset = fleurs_rows[: min(n_babble, len(fleurs_rows))]
    out: list[tuple[str, np.ndarray, str]] = []
    for i, (cid, x, ref) in enumerate(subset):
        others = [j for j in range(len(pool)) if j != i]
        chosen = rng.choice(others, 3, replace=False)
        b = np.zeros_like(x)
        for j in chosen:
            y = np.resize(pool[int(j)], len(x))
            b += y
        g = float(np.sqrt(np.mean(x**2) / (np.mean(b**2) + 1e-9) / (10.0 ** (5.0 / 10.0))))
        mixed = peak_normalize(x + g * b)
        out.append((cid, mixed, ref))
    return out


def cmd_stress(args: argparse.Namespace) -> None:
    ensure_models(args.cache_dir)
    models_dir = args.cache_dir / "models"
    silence_clips = build_silence_clips()
    fleurs_rows = load_fleurs_ja(args.cache_dir, max_clips=args.fleurs_clips)
    babble_clips = build_babble_clips(fleurs_rows, n_babble=args.babble_clips)

    out_dir = args.out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = ALL_MODELS if args.model == "all" else [args.model]

    for m in models:
        out_path = out_dir / f"{m}.stress.jsonl"
        if out_path.exists() and not args.force:
            print(f"Exists {out_path}, skipping", flush=True)
            continue
        kind, handle = load_model(m, models_dir, threads=args.threads)
        records = []
        for cid, audio in silence_clips:
            t0 = time.perf_counter()
            hyp = transcribe_clip(kind, handle, audio)
            dt = time.perf_counter() - t0
            records.append(
                {
                    "id": cid,
                    "condition": "silence",
                    "model": m,
                    "seconds": round(len(audio) / RATE, 3),
                    "decodeSeconds": round(dt, 4),
                    "ref": "",
                    "hyp": hyp,
                }
            )
        print(f"[stress] {m} finished {len(silence_clips)} silence clips", flush=True)
        for idx, (cid, audio, ref) in enumerate(babble_clips, 1):
            t0 = time.perf_counter()
            hyp = transcribe_clip(kind, handle, audio)
            dt = time.perf_counter() - t0
            records.append(
                {
                    "id": cid,
                    "condition": "babble5db",
                    "model": m,
                    "seconds": round(len(audio) / RATE, 3),
                    "decodeSeconds": round(dt, 4),
                    "ref": ref,
                    "hyp": hyp,
                }
            )
            if idx % 25 == 0 or idx == len(babble_clips):
                print(f"  [stress] {m} babble {idx}/{len(babble_clips)}", flush=True)
        with out_path.open("w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        del handle
        gc.collect()


def cmd_profile_one(args: argparse.Namespace) -> None:
    models_dir = args.cache_dir / "models"
    wav_dir = args.cache_dir / "profile_wavs"
    wavs = sorted(wav_dir.glob("*.wav"))
    if not wavs:
        raise SystemExit(f"No profile wavs found in {wav_dir}")
    clips = [sf.read(w, dtype="float32")[0] for w in wavs]

    t0 = time.perf_counter()
    if args.profile_id == "haas-ja-v1.0-int8+hotwords":
        kind, handle = load_model(
            "haas-ja-v1.0-int8",
            models_dir,
            threads=args.threads,
            decoding_method="modified_beam_search",
            use_bpe_vocab=True,
            hotwords_score=HOTWORDS_SCORE,
        )
        hw = "/".join(EXTRA_JP_DISTRACTORS[:HINTS_COUNT])
    else:
        kind, handle = load_model(args.profile_id, models_dir, threads=args.threads)
        hw = None
    cold_load_s = time.perf_counter() - t0

    tot_audio = 0.0
    tot_dec = 0.0
    for audio in clips:
        tot_audio += len(audio) / RATE
        td0 = time.perf_counter()
        transcribe_clip(kind, handle, audio, hotwords=hw)
        tot_dec += time.perf_counter() - td0

    res = {
        "profileId": args.profile_id,
        "threads": args.threads,
        "clips": len(clips),
        "audioSeconds": round(tot_audio, 2),
        "coldLoadSeconds": round(cold_load_s, 3),
        "decodeSeconds": round(tot_dec, 3),
        "rtf": round(tot_dec / max(tot_audio, 1e-6), 4),
        "rtfx": round(tot_audio / max(tot_dec, 1e-6), 2),
        "vmHwmMb": read_vm_hwm_mb(),
    }
    print("PROFILE_JSON:" + json.dumps(res))


def cmd_profile(args: argparse.Namespace) -> None:
    ensure_models(args.cache_dir)
    wav_dir = args.cache_dir / "profile_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    if len(list(wav_dir.glob("*.wav"))) < 5:
        rows = load_fleurs_ja(args.cache_dir, max_clips=5)
        for idx, (cid, audio, _) in enumerate(rows):
            sf.write(wav_dir / f"{idx:02d}_{cid}.wav", audio, RATE)
    profile_ids = [
        "haas-ja-v1.0-int8",
        "haas-ja-v1.0-int8+hotwords",
        "sensevoice-small",
        "nemotron-3.5-0.6b-560ms",
        "granite-speech-5.0-470m-turboctc",
    ]
    results: dict[str, dict[str, Any]] = {}
    for pid in profile_ids:
        results[pid] = {}
        for threads in (2, 4):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--cache-dir",
                str(args.cache_dir),
                "profile-one",
                "--profile-id",
                pid,
                "--threads",
                str(threads),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            parsed = None
            for line in proc.stdout.splitlines():
                if line.startswith("PROFILE_JSON:"):
                    parsed = json.loads(line.split("PROFILE_JSON:", 1)[1])
            if parsed is None:
                raise SystemExit(f"Missing PROFILE_JSON for {pid} t={threads}:\n{proc.stdout}")
            results[pid][f"t{threads}"] = parsed
            print(
                f"[profile] {pid} ({threads}t): load={parsed['coldLoadSeconds']}s "
                f"RTF={parsed['rtf']} ({parsed['rtfx']}x) VmHWM={parsed['vmHwmMb']} MB",
                flush=True,
            )
    out_path = args.out_dir / "profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Isolated sherpa-onnx 2.0.4 Haas-ja-v1.0 benchmark")
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/haas-bench-cache"))
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/haas-bench-out"))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("artifacts")

    pf = sub.add_parser("fleurs")
    pf.add_argument("--model", default="all", choices=["all", *ALL_MODELS])
    pf.add_argument("--max-clips", type=int, default=100)
    pf.add_argument("--threads", type=int, default=2)
    pf.add_argument("--force", action="store_true")

    pc = sub.add_parser("conversational")
    pc.add_argument("--model", default="all", choices=["all", *ALL_MODELS])
    pc.add_argument("--max-clips", type=int, default=100)
    pc.add_argument("--threads", type=int, default=2)
    pc.add_argument("--force", action="store_true")

    ph = sub.add_parser("hotwords")
    ph.add_argument("--fleurs-clips", type=int, default=100)
    ph.add_argument("--reazon-clips", type=int, default=100)
    ph.add_argument("--threads", type=int, default=2)
    ph.add_argument("--force", action="store_true")

    ps = sub.add_parser("stress")
    ps.add_argument("--model", default="all", choices=["all", *ALL_MODELS])
    ps.add_argument("--fleurs-clips", type=int, default=100)
    ps.add_argument("--babble-clips", type=int, default=50)
    ps.add_argument("--threads", type=int, default=2)
    ps.add_argument("--force", action="store_true")

    sub.add_parser("profile")

    po = sub.add_parser("profile-one")
    po.add_argument("--profile-id", required=True)
    po.add_argument("--threads", type=int, required=True)

    args = p.parse_args()
    if args.cmd == "artifacts":
        cmd_artifacts(args)
    elif args.cmd == "fleurs":
        cmd_fleurs(args)
    elif args.cmd == "conversational":
        cmd_conversational(args)
    elif args.cmd == "hotwords":
        cmd_hotwords(args)
    elif args.cmd == "stress":
        cmd_stress(args)
    elif args.cmd == "profile":
        cmd_profile(args)
    elif args.cmd == "profile-one":
        cmd_profile_one(args)


if __name__ == "__main__":
    main()
