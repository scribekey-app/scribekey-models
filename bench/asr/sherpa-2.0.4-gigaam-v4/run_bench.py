#!/usr/bin/env python3
"""Isolated sherpa-onnx 2.0.4 CPU benchmark harness for ai-sage/GigaAM-v4 INT8.

Evaluates ai-sage/GigaAM-v4 INT8 (e2e head) in offline (official sherpa-onnx v2.0.4
PR #4344 artifact) and stateful streaming (160 ms and 640 ms future context, exported
from pinned MIT ai-sage/GigaAM-v4 and quantized with QuantType.QUInt8) head-to-head
against ScribeKey's three shipped Russian baselines:
  - parakeet-ultra-0.6b (offline, 6144 MB RAM, 7.43% ru / 5.00% en catalog WER)
  - nemotron-3.5-0.6b-560ms (streaming, 6144 MB RAM, 14.79% ru / 8.19% en catalog WER)
  - omnilingual-asr-300m (offline, 4096 MB RAM, 28.23% ru / 19.06% en catalog WER)

Subcommands:
  audit-artifacts   Verify SHA-256 hashes, licenses, commits, and ONNX MatMulInteger dtypes
  export-streaming  Export and QUInt8-quantize GigaAM-v4 dynamic-context streaming ONNX
  fleurs            Run deterministic evenly-strided FLEURS ru_ru and en_us test splits
  stress            Run 20 silence clips + 5 dB babble mixes (ru & en)
  profile           Measure cold load, 1/2/4-thread CPU RTF, and isolated VmHWM peak RSS
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import io
import json
import re
import resource
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import yaml
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]

RATE = 16000
PEAK_LEVEL = 0.5
MAX_SEGMENT_SECONDS = 30
QUIET_SEARCH_SECONDS = 3
QUIET_FRAMES_PER_SECOND = 20
ONLINE_FEED_MS = 100
ONLINE_TAIL_PADDING_MS = 800
FLEURS = {"ru": "ru_ru", "en": "en_us"}


def quietest_cut(audio: np.ndarray) -> int:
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


def segments(audio: np.ndarray, ceiling_seconds: int) -> list[np.ndarray]:
    ceiling, out = RATE * ceiling_seconds, []
    while len(audio) > ceiling:
        cut = quietest_cut(audio[:ceiling])
        out.append(audio[:cut])
        audio = audio[cut:]
    return out + [audio]


GIGAAM_OFFLINE_REPO = "csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28"
GIGAAM_OFFLINE_REV = "963201ca6ea635f0c37efa8b1d1ab62f9b47cdb1"
GIGAAM_OFFLINE_FILES = [
    "encoder.int8.onnx",
    "decoder.onnx",
    "joiner.onnx",
    "tokens.txt",
    "LICENSE",
]

GIGAAM_UPSTREAM_REPO = "ai-sage/GigaAM-v4"
GIGAAM_UPSTREAM_REV = "180301a192bb45bc2b2ca122e0d4aab24ffe7a96"

ALL_MODELS = [
    "gigaam-v4-int8-offline",
    "gigaam-v4-int8-stream-160ms",
    "gigaam-v4-int8-stream-640ms",
    "parakeet-ultra-0.6b",
    "nemotron-3.5-0.6b-560ms",
    "omnilingual-asr-300m",
]

STREAMING_GIGAAM_MODELS = {
    "gigaam-v4-int8-stream-160ms": 160,
    "gigaam-v4-int8-stream-640ms": 640,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_onnx_quant_dtypes(onnx_path: Path) -> dict[str, int]:
    """Count MatMulInteger weight (input[1]) tensor dtypes to detect AVX2 signed QInt8 risk."""
    import onnx
    from onnx import TensorProto

    model = onnx.load(str(onnx_path))
    init_map = {t.name: t for t in model.graph.initializer}
    counts: dict[str, int] = {}
    for node in model.graph.node:
        if node.op_type == "MatMulInteger" and len(node.input) >= 2:
            b_name = node.input[1]
            dt = (
                TensorProto.DataType.Name(init_map[b_name].data_type)
                if b_name in init_map
                else "dynamic"
            )
            counts[dt] = counts.get(dt, 0) + 1
    return counts


def ensure_catalog_model(model_id: str, models_dir: Path) -> tuple[dict[str, Any], Path]:
    catalog = yaml.safe_load((REPO_ROOT / "catalog" / "speech.yaml").read_text())["models"]
    entry = next(m for m in catalog if m["id"] == model_id)
    folder = models_dir / model_id
    folder.mkdir(parents=True, exist_ok=True)
    for f in entry["files"]:
        path = folder / f["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.stat().st_size != f["sizeBytes"]:
            print(f"Downloading {model_id}/{f['name']} ({f['sizeBytes']:,} B)...", flush=True)
            urllib.request.urlretrieve(f["downloadUrl"], path)
        digest = sha256_file(path)
        if digest != f["sha256"]:
            raise SystemExit(
                f"SHA-256 mismatch for {model_id}/{f['name']}: {digest} != {f['sha256']}"
            )
    return entry, folder


def ensure_gigaam_offline(models_dir: Path) -> Path:
    folder = models_dir / "gigaam-v4-offline"
    folder.mkdir(parents=True, exist_ok=True)
    for fn in GIGAAM_OFFLINE_FILES:
        if not (folder / fn).exists():
            hf_hub_download(
                GIGAAM_OFFLINE_REPO,
                fn,
                revision=GIGAAM_OFFLINE_REV,
                local_dir=str(folder),
            )
    return folder


def _load_modeling_gigaam():
    """Load cached modeling_gigaam.py for pinned ai-sage/GigaAM-v4 revision."""
    p = hf_hub_download(
        GIGAAM_UPSTREAM_REPO,
        "modeling_gigaam.py",
        revision=GIGAAM_UPSTREAM_REV,
    )
    spec = importlib.util.spec_from_file_location("modeling_gigaam", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["modeling_gigaam"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_sherpa_recognizer(model_name: str, models_dir: Path, threads: int = 2):
    import sherpa_onnx

    if model_name == "gigaam-v4-int8-offline":
        d = ensure_gigaam_offline(models_dir)
        return (
            "offline",
            sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(d / "encoder.int8.onnx"),
                decoder=str(d / "decoder.onnx"),
                joiner=str(d / "joiner.onnx"),
                tokens=str(d / "tokens.txt"),
                model_type="nemo_transducer",
                num_threads=threads,
                provider="cpu",
            ),
        )
    if model_name == "parakeet-ultra-0.6b":
        _, d = ensure_catalog_model(model_name, models_dir)
        return (
            "offline",
            sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(d / "encoder.int8.onnx"),
                decoder=str(d / "decoder.int8.onnx"),
                joiner=str(d / "joiner.int8.onnx"),
                tokens=str(d / "tokens.txt"),
                model_type="nemo_transducer",
                num_threads=threads,
                provider="cpu",
            ),
        )
    if model_name == "nemotron-3.5-0.6b-560ms":
        _, d = ensure_catalog_model(model_name, models_dir)
        return (
            "online",
            sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=str(d / "encoder.int8.onnx"),
                decoder=str(d / "decoder.int8.onnx"),
                joiner=str(d / "joiner.int8.onnx"),
                tokens=str(d / "tokens.txt"),
                model_type="nemo_transducer",
                sample_rate=RATE,
                feature_dim=128,
                enable_endpoint_detection=False,
                num_threads=threads,
                provider="cpu",
            ),
        )
    if model_name == "omnilingual-asr-300m":
        _, d = ensure_catalog_model(model_name, models_dir)
        return (
            "offline",
            sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
                model=str(d / "model.int8.onnx"),
                tokens=str(d / "tokens.txt"),
                num_threads=threads,
                provider="cpu",
            ),
        )
    raise SystemExit(f"Unsupported sherpa model: {model_name}")


def build_gigaam_streaming_runner(model_name: str, models_dir: Path, threads: int = 1):
    """Build stateful GigaAM-v4 INT8 streaming runner (160 ms or 640 ms future context)."""
    ctx_ms = STREAMING_GIGAAM_MODELS[model_name]
    stream_dir = models_dir / "gigaam-v4-stream-int8"
    if not (stream_dir / "rnnt_dynamic_stream_step.onnx").exists():
        raise SystemExit(
            f"Streaming ONNX bundle not found in {stream_dir}. Run `export-streaming` first."
        )
    mg = _load_modeling_gigaam()
    sessions, cfg = mg.load_onnx(
        str(stream_dir),
        "rnnt_dynamic",
        provider="CPUExecutionProvider",
        streaming=True,
        num_threads=threads,
    )
    return ("gigaam_stream", (mg, sessions, cfg, ctx_ms))


def build_runner(model_name: str, models_dir: Path, threads: int):
    if model_name in STREAMING_GIGAAM_MODELS:
        return build_gigaam_streaming_runner(model_name, models_dir, threads=threads)
    return build_sherpa_recognizer(model_name, models_dir, threads=threads)


def transcribe_audio(runner_kind: str, runner: Any, audio: np.ndarray) -> str:
    if runner_kind == "offline":
        texts = []
        for part in segments(audio, MAX_SEGMENT_SECONDS):
            stream = runner.create_stream()
            stream.accept_waveform(RATE, part)
            runner.decode_stream(stream)
            texts.append(stream.result.text.strip())
        return " ".join(t for t in texts if t)

    if runner_kind == "online":
        stream = runner.create_stream()
        step = RATE * ONLINE_FEED_MS // 1000
        for i in range(0, len(audio), step):
            stream.accept_waveform(RATE, audio[i : i + step])
            while runner.is_ready(stream):
                runner.decode_stream(stream)
        stream.accept_waveform(
            RATE, np.zeros(RATE * ONLINE_TAIL_PADDING_MS // 1000, dtype=np.float32)
        )
        stream.input_finished()
        while runner.is_ready(stream):
            runner.decode_stream(stream)
        return runner.get_result(stream).strip()

    if runner_kind == "gigaam_stream":
        import torch

        mg, sessions, cfg, ctx_ms = runner
        stream = mg.GigaAMModel.create_onnx_stream(cfg, sessions, future_context_ms=ctx_ms)
        step = RATE * ONLINE_FEED_MS // 1000
        audio_t = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        parts: list[str] = []
        for pkt in audio_t.split(step):
            res = stream.transcribe_partial(pkt)
            if res["e2e"].text:
                parts.append(res["e2e"].text)
        res_f = stream.flush()
        if res_f["e2e"].text:
            parts.append(res_f["e2e"].text)
        return "".join(parts).strip()

    raise ValueError(f"Unknown runner_kind: {runner_kind}")


def load_fleurs_clips(
    language: str, cache_dir: Path, max_clips: int = 0
) -> list[tuple[str, np.ndarray, str, str]]:
    config = FLEURS[language]
    path = hf_hub_download(
        "google/fleurs",
        f"{config}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=str(cache_dir / "hf"),
    )
    table = pq.read_table(
        path, columns=["path", "audio", "transcription", "raw_transcription"]
    ).to_pylist()
    if max_clips > 0 and len(table) > max_clips:
        indices = np.linspace(0, len(table) - 1, max_clips, dtype=int)
        table = [table[i] for i in indices]
    rows: list[tuple[str, np.ndarray, str, str]] = []
    for row in table:
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != RATE:
            raise SystemExit(f"{language}: FLEURS clip at {rate} Hz")
        audio = audio * (PEAK_LEVEL / max(float(np.abs(audio).max()), 1e-6))
        clip_id = Path(row["path"] or row["audio"]["path"]).stem
        rows.append((clip_id, audio, row["transcription"], row["raw_transcription"]))
    return rows


def cmd_export_streaming(args: argparse.Namespace) -> None:
    """Export dynamic-context streaming ONNX from pinned ai-sage/GigaAM-v4 and quantize QUInt8."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel

    out_dir = args.models_dir / "gigaam-v4-stream-int8"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(
        GIGAAM_UPSTREAM_REPO,
        revision=GIGAAM_UPSTREAM_REV,
        trust_remote_code=True,
        device="cpu",
        fp16_encoder=False,
    ).eval()
    prefix = model.to_onnx(str(out_dir), streaming=True, dynamic_context=True)
    print(f"Exported streaming ONNX prefix={prefix} to {out_dir}", flush=True)
    for p in sorted(out_dir.glob("*.onnx")):
        if p.stat().st_size > 20_000_000:
            tmp_q = p.with_suffix(".int8.onnx")
            quantize_dynamic(
                model_input=str(p),
                model_output=str(tmp_q),
                weight_type=QuantType.QUInt8,
            )
            p.unlink()
            tmp_q.rename(p)
            print(f"Quantized {p.name} -> QUInt8 ({p.stat().st_size:,} B)", flush=True)


def cmd_audit_artifacts(args: argparse.Namespace) -> None:
    """Verify SHA-256 hashes, licenses, commits, and ONNX MatMulInteger dtypes."""
    import sherpa_onnx

    manifest: dict[str, Any] = {
        "sherpaOnnxVersion": sherpa_onnx.__version__,
        "measuredOn": "2026-12-22",
        "models": {},
    }

    # 1. Official sherpa-onnx v2.0.4 PR #4344 offline GigaAM-v4 INT8
    g_off = ensure_gigaam_offline(args.models_dir)
    license_text = (g_off / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in license_text:
        raise SystemExit("Expected MIT License in GigaAM-v4 offline LICENSE file")
    g_off_files = []
    for fn in GIGAAM_OFFLINE_FILES:
        p = g_off / fn
        entry: dict[str, Any] = {
            "name": fn,
            "sizeBytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        if p.suffix == ".onnx":
            entry["matMulIntegerWeightDtypes"] = audit_onnx_quant_dtypes(p)
        g_off_files.append(entry)
    manifest["models"]["gigaam-v4-int8-offline"] = {
        "sourceModel": GIGAAM_UPSTREAM_REPO,
        "sourceRevision": GIGAAM_UPSTREAM_REV,
        "exportRepository": GIGAAM_OFFLINE_REPO,
        "exportRevision": GIGAAM_OFFLINE_REV,
        "upstreamPr": "k2-fsa/sherpa-onnx#4344",
        "licenseId": "MIT",
        "runtime": f"sherpa-onnx=={sherpa_onnx.__version__} OfflineRecognizer(nemo_transducer, is_giga_am=1)",
        "totalSizeBytes": sum(f["sizeBytes"] for f in g_off_files),
        "files": g_off_files,
    }

    # 2. Exported streaming GigaAM-v4 INT8 (160ms & 640ms dynamic context)
    g_str = args.models_dir / "gigaam-v4-stream-int8"
    if g_str.exists():
        stream_core_names = [
            "rnnt_dynamic_stream_frontend.onnx",
            "rnnt_dynamic_stream_step.onnx",
            "rnnt_dynamic_advance.onnx",
            "rnnt_dynamic_e2e_decoder.onnx",
            "rnnt_dynamic_e2e_joint.onnx",
            "rnnt_dynamic_e2e_tokenizer.model",
            "rnnt_dynamic.streaming.json",
            "rnnt_dynamic.yaml",
        ]
        g_str_files = []
        for fn in stream_core_names:
            p = g_str / fn
            if not p.exists():
                continue
            entry = {
                "name": fn,
                "sizeBytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            if p.suffix == ".onnx":
                entry["matMulIntegerWeightDtypes"] = audit_onnx_quant_dtypes(p)
            g_str_files.append(entry)
        manifest["models"]["gigaam-v4-int8-stream"] = {
            "sourceModel": GIGAAM_UPSTREAM_REPO,
            "sourceRevision": GIGAAM_UPSTREAM_REV,
            "exportMethod": "model.to_onnx(..., streaming=True, dynamic_context=True) + onnxruntime quantize_dynamic(QUInt8)",
            "supportedFutureContextMs": [160, 320, 640],
            "licenseId": "MIT",
            "runtime": "onnxruntime CPUExecutionProvider (sherpa-onnx 2.0.4 OnlineRecognizer lacks native GigaAM-v4 streaming C++ support)",
            "totalSizeBytes": sum(f["sizeBytes"] for f in g_str_files),
            "files": g_str_files,
        }

    # 3. Shipped Russian baselines from catalog/speech.yaml
    for mid in ("parakeet-ultra-0.6b", "nemotron-3.5-0.6b-560ms", "omnilingual-asr-300m"):
        cat_entry, folder = ensure_catalog_model(mid, args.models_dir)
        files_info = []
        for f in cat_entry["files"]:
            p = folder / f["name"]
            finfo: dict[str, Any] = {
                "name": f["name"],
                "sizeBytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            if p.suffix == ".onnx":
                finfo["matMulIntegerWeightDtypes"] = audit_onnx_quant_dtypes(p)
            files_info.append(finfo)
        prov = cat_entry.get("provenance", {})
        manifest["models"][mid] = {
            "sourceModel": prov.get("sourceModel"),
            "exportRepository": prov.get("exportRepository"),
            "exportRevision": prov.get("exportRevision"),
            "licenseId": prov.get("licenseId"),
            "catalogMinRamMb": cat_entry.get("minRamMb"),
            "catalogDiskMb": cat_entry.get("diskMb"),
            "runtime": f"sherpa-onnx=={sherpa_onnx.__version__} ({cat_entry['transcriptionMode']})",
            "totalSizeBytes": sum(f["sizeBytes"] for f in files_info),
            "files": files_info,
        }

    out_path = args.dest_dir / "artifacts.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}", flush=True)


def cmd_fleurs(args: argparse.Namespace) -> None:
    langs = args.languages or ["ru", "en"]
    out_dir = args.out_dir / "fleurs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        out_path = out_dir / f"{args.model}.{lang}.jsonl"
        rows = load_fleurs_clips(lang, args.cache_dir, max_clips=args.max_clips)
        done_ids: set[str] = set()
        if out_path.exists() and not args.force:
            for line in out_path.open(encoding="utf-8"):
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["id"])
            if len(done_ids) >= len(rows):
                print(f"exists {out_path} ({len(done_ids)}/{len(rows)}), skipping", flush=True)
                continue
        remaining = [r for r in rows if r[0] not in done_ids]
        t_load = time.perf_counter()
        kind, runner = build_runner(args.model, args.models_dir, threads=args.threads)
        load_sec = time.perf_counter() - t_load
        _ = transcribe_audio(kind, runner, remaining[0][1])  # warm-up
        total_audio = 0.0
        total_decode = 0.0
        mode = "a" if (done_ids and not args.force) else "w"
        with out_path.open(mode, encoding="utf-8") as f:
            for clip_id, audio, ref, raw_ref in remaining:
                secs = len(audio) / RATE
                t0 = time.perf_counter()
                hyp = transcribe_audio(kind, runner, audio)
                dt = time.perf_counter() - t0
                total_audio += secs
                total_decode += dt
                f.write(
                    json.dumps(
                        {
                            "id": clip_id,
                            "seconds": round(secs, 4),
                            "ref": ref,
                            "rawRef": raw_ref,
                            "hyp": hyp,
                            "decodeSeconds": round(dt, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f.flush()
        rtfx = total_audio / max(total_decode, 1e-6)
        rtf = total_decode / max(total_audio, 1e-6)
        print(
            f"fleurs {args.model} {lang}: ran={len(remaining)} total={len(rows)} "
            f"audio={total_audio:.1f}s decode={total_decode:.1f}s RTF={rtf:.3f} "
            f"RTFx={rtfx:.2f}x load={load_sec:.2f}s",
            flush=True,
        )
        del runner, rows
        gc.collect()


def cmd_stress(args: argparse.Namespace) -> None:
    """20 silence clips + 30 5 dB babble-noise FLEURS clips (15 ru + 15 en)."""
    out_dir = args.out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}.stress.jsonl"

    rng = np.random.default_rng(20261222)
    clips: list[dict[str, Any]] = []

    for dur in (3, 5, 10, 15, 20):
        n = dur * RATE
        for idx in range(2):
            clips.append(
                {
                    "id": f"silence-zero-{dur}s-{idx}",
                    "condition": "silence",
                    "lang": "ru",
                    "audio": np.zeros(n, dtype=np.float32),
                    "ref": "",
                }
            )
        for idx in range(2):
            noise = rng.normal(0.0, 1e-3, size=n).astype(np.float32)
            clips.append(
                {
                    "id": f"silence-floor-{dur}s-{idx}",
                    "condition": "silence",
                    "lang": "ru",
                    "audio": noise,
                    "ref": "",
                }
            )

    for lang in ("ru", "en"):
        pool_rows = load_fleurs_clips(lang, args.cache_dir, max_clips=30)
        pool = [a for _, a, _, _ in pool_rows]
        for i in range(15):
            cid, x, ref, _ = pool_rows[i]
            others = [j for j in range(len(pool)) if j != i]
            chosen = rng.choice(others, 3, replace=False)
            b = np.zeros_like(x)
            for j in chosen:
                b += np.resize(pool[j], len(x))
            g = np.sqrt(np.mean(x**2) / (np.mean(b**2) + 1e-9) / (10 ** (5 / 10)))
            noisy = (x + g * b).astype(np.float32)
            noisy = noisy * (PEAK_LEVEL / max(float(np.abs(noisy).max()), 1e-6))
            clips.append(
                {
                    "id": f"babble5db-{lang}-{cid}",
                    "condition": "babble5db",
                    "lang": lang,
                    "audio": noisy,
                    "ref": ref,
                }
            )

    done_ids: set[str] = set()
    if out_path.exists() and not args.force:
        for line in out_path.open(encoding="utf-8"):
            line = line.strip()
            if line:
                done_ids.add(json.loads(line)["id"])
        if len(done_ids) >= len(clips):
            print(f"exists {out_path} ({len(done_ids)}/{len(clips)}), skipping", flush=True)
            return

    remaining = [c for c in clips if c["id"] not in done_ids]
    kind, runner = build_runner(args.model, args.models_dir, threads=args.threads)
    mode = "a" if (done_ids and not args.force) else "w"
    with out_path.open(mode, encoding="utf-8") as f:
        for item in remaining:
            t0 = time.perf_counter()
            hyp = transcribe_audio(kind, runner, item["audio"])
            dt = time.perf_counter() - t0
            rec_row = {
                "id": item["id"],
                "condition": item["condition"],
                "lang": item["lang"],
                "seconds": round(len(item["audio"]) / RATE, 4),
                "ref": item["ref"],
                "hyp": hyp,
                "decodeSeconds": round(dt, 4),
            }
            f.write(json.dumps(rec_row, ensure_ascii=False) + "\n")
            f.flush()
    print(
        f"stress {args.model}: ran={len(remaining)} total={len(clips)} written to {out_path}",
        flush=True,
    )


def cmd_profile(args: argparse.Namespace) -> None:
    """Measure cold load, 1/2/4-thread CPU RTF, and isolated Linux VmHWM peak RSS."""
    out_dir = args.out_dir / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"

    if args.worker:
        wavs = sorted(wav_dir.glob("*.wav"))
        audios = [sf.read(w, dtype="float32")[0] for w in wavs]
        t0 = time.perf_counter()
        kind, runner = build_runner(args.model, args.models_dir, threads=args.threads)
        load_sec = time.perf_counter() - t0
        _ = transcribe_audio(kind, runner, audios[0])
        audio_s, decode_s = 0.0, 0.0
        for audio in audios:
            t1 = time.perf_counter()
            _ = transcribe_audio(kind, runner, audio)
            decode_s += time.perf_counter() - t1
            audio_s += len(audio) / RATE
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        proc_status = Path("/proc/self/status")
        if proc_status.exists():
            m_hwm = re.search(r"VmHWM:\s+(\d+)\s+kB", proc_status.read_text())
            if m_hwm:
                rss_mb = round(int(m_hwm.group(1)) / 1024.0, 1)
        runtime_ver = "onnxruntime"
        if kind != "gigaam_stream":
            import sherpa_onnx

            runtime_ver = f"sherpa-onnx=={sherpa_onnx.__version__}"
        else:
            import onnxruntime as ort

            runtime_ver = f"onnxruntime=={ort.__version__}"
        payload = {
            "model": args.model,
            "runtime": runtime_ver,
            "threads": args.threads,
            "coldLoadSeconds": round(load_sec, 3),
            "audioSeconds": round(audio_s, 2),
            "decodeSeconds": round(decode_s, 2),
            "rtf": round(decode_s / max(audio_s, 1e-6), 4),
            "realTimeFactor": round(audio_s / max(decode_s, 1e-6), 2),
            "hostPeakRssMb": rss_mb,
        }
        print("PROFILE_JSON:" + json.dumps(payload), flush=True)
        return

    wav_dir.mkdir(parents=True, exist_ok=True)
    if len(list(wav_dir.glob("*.wav"))) < 3:
        for idx, (_, audio, _, _) in enumerate(
            load_fleurs_clips("ru", args.cache_dir, max_clips=3)
        ):
            sf.write(wav_dir / f"clip_{idx}.wav", audio, RATE)

    prof_path = out_dir / "resource_profile.json"
    results = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    models = [args.model] if args.model else ALL_MODELS
    for model in models:
        results.setdefault(model, {})
        py_exec = (
            str(args.stream_python)
            if (model in STREAMING_GIGAAM_MODELS and args.stream_python)
            else sys.executable
        )
        for threads in (1, 2, 4):
            if f"t{threads}" in results[model] and not args.force:
                continue
            cmd = [
                py_exec,
                str(Path(__file__).resolve()),
                "profile",
                "--model",
                model,
                "--threads",
                str(threads),
                "--models-dir",
                str(args.models_dir),
                "--cache-dir",
                str(args.cache_dir),
                "--out-dir",
                str(args.out_dir),
                "--worker",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            m = re.search(r"PROFILE_JSON:(\{.*\})", proc.stdout)
            if not m:
                raise SystemExit(
                    f"Profile failed for {model} t={threads}: {proc.stdout}\n{proc.stderr}"
                )
            info = json.loads(m.group(1))
            results[model][f"t{threads}"] = info
            print(f"profile {model} t={threads}: {info}", flush=True)
            prof_path.write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=False, choices=ALL_MODELS)
        p.add_argument("--models-dir", type=Path, default=Path("/tmp/bench-gigaam-v4/models"))
        p.add_argument("--cache-dir", type=Path, default=Path("/tmp/bench-gigaam-v4"))
        p.add_argument("--out-dir", type=Path, default=HERE / "results")
        p.add_argument("--threads", type=int, default=2)

    p_ex = sub.add_parser("export-streaming")
    add_common(p_ex)

    p_au = sub.add_parser("audit-artifacts")
    add_common(p_au)
    p_au.add_argument("--dest-dir", type=Path, default=HERE)

    p_f = sub.add_parser("fleurs")
    add_common(p_f)
    p_f.add_argument("--languages", nargs="*", default=["ru", "en"])
    p_f.add_argument(
        "--max-clips",
        type=int,
        default=60,
        help="Evenly-strided FLEURS clips per language (0 for full split).",
    )
    p_f.add_argument("--force", action="store_true")

    p_s = sub.add_parser("stress")
    add_common(p_s)
    p_s.add_argument("--force", action="store_true")

    p_p = sub.add_parser("profile")
    add_common(p_p)
    p_p.add_argument("--worker", action="store_true")
    p_p.add_argument("--force", action="store_true")
    p_p.add_argument("--stream-python", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "export-streaming":
        cmd_export_streaming(args)
    elif args.cmd == "audit-artifacts":
        cmd_audit_artifacts(args)
    elif args.cmd == "fleurs":
        cmd_fleurs(args)
    elif args.cmd == "stress":
        cmd_stress(args)
    elif args.cmd == "profile":
        cmd_profile(args)


if __name__ == "__main__":
    main()
