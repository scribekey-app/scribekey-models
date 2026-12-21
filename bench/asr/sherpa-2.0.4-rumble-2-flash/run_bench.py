#!/usr/bin/env python3
"""Isolated sherpa-onnx 2.0.4 CPU benchmark harness for Reson8/Rumble-2-Flash INT8.

Evaluates Reson8/Rumble-2-Flash INT8 (sherpa-onnx-rumble-2-flash-int8-2026-12-04.tar.bz2)
against shipped baselines (sensevoice-small and qwen3-asr-0.6b) inside an isolated
sherpa-onnx==2.0.4 virtual environment, reusing the exact deterministic FLEURS clip IDs
(60 for yue; 25 each for zh, ar, hi, vi, th, id, ja, ko, el, pl), 0.5 peak scaling, and
30 s quietest-cut segmentation from bench/asr/multilingual-cantonese-2026-12/run_bench.py.

Note on x86_64 AVX2 hosts without AVX-512 VNNI:
  The official k2-fsa tarball ships decoder.int8.onnx and encoder.int8.onnx with signed
  QInt8 (u8s8) MatMulInteger weights. On AVX2-only x86_64 CPUs, ORT's 16-bit VPMADDUBSW
  accumulator saturates and collapses Rumble-2-Flash decoding into repetition loops.
  `ensure_lossless_u8u8()` applies the exact lossless algebraic identity
  W_u8 = W_i8 + 128, b_zero_point = 128 so that weights are mathematically bit-identical
  to ARM64 / Apple Silicon / AVX-512 VNNI execution without re-quantization.

Subcommands:
  fleurs    Run FLEURS test splits for a model & language list (--max-clips 0 for full split)
  entities  Run 340-clip synthetic entity set (--hints for 30-term Dictionary hotwords)
  stress    Run 20 silence + 5 dB babble-noise stress clips + <digits> token integrity check
  profile   Measure cold load latency, 2- & 4-thread decode RTF, and VmHWM peak RSS
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import random
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sherpa_onnx
import soundfile as sf
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fleurs"))
sys.path.insert(0, str(HERE.parent / "entities"))
import cases
import measure

RATE = 16000
PEAK_LEVEL = 0.5
MAX_SEGMENT_SECONDS = 30
HINTS_COUNT = 30

SUPPORTED_LANGS = {
    "rumble-2-flash-int8": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"],
    "sensevoice-small": ["yue", "zh", "ja", "ko"],
    "qwen3-asr-0.6b": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"],
}

# Sentences specifically probing <digits> control token integrity (PR #4395) and
# <|endoftext|> stop handling (PR #4295) on sherpa-onnx 2.0.4.
DIGITS_PROBES = [
    (
        "digits-01",
        "The invoice total is $1,428.50 due on December 20, 2026.",
        ["1428", "50", "20", "2026"],
    ),
    (
        "digits-02",
        "Call extension 4092 or dial 555-0193 before 3:45 PM.",
        ["4092", "555", "0193", "3", "45"],
    ),
    (
        "digits-03",
        "Version 2.0.4 reduced peak memory by 34.5 percent across 18 models.",
        ["2", "0", "4", "34", "5", "18"],
    ),
    (
        "digits-04",
        "Flight 817 departs gate 24 at 09:15 with 186 passengers.",
        ["817", "24", "15", "186"],
    ),
    (
        "digits-05",
        "Set the threshold between 0.60 and 0.75 for 600 second windows.",
        ["60", "75", "600"],
    ),
]


def ensure_lossless_u8u8(src_onnx: Path, dst_onnx: Path) -> Path:
    """Convert signed INT8 MatMulInteger weights to lossless UINT8 (W+128, zp=128)."""
    if dst_onnx.exists():
        return dst_onnx
    import onnx
    from onnx import TensorProto, numpy_helper

    model = onnx.load(str(src_onnx))
    init_map = {t.name: t for t in model.graph.initializer}
    converted: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "MatMulInteger" and len(node.input) >= 2:
            b_name = node.input[1]
            if b_name in init_map and init_map[b_name].data_type == TensorProto.INT8:
                if b_name not in converted:
                    arr = numpy_helper.to_array(init_map[b_name])
                    arr_u8 = (arr.astype(np.int16) + 128).astype(np.uint8)
                    init_map[b_name].CopyFrom(numpy_helper.from_array(arr_u8, name=b_name))
                    converted.add(b_name)
                if len(node.input) >= 4 and node.input[3] in init_map:
                    zp_t = init_map[node.input[3]]
                    if zp_t.data_type == TensorProto.INT8:
                        zp_arr = numpy_helper.to_array(zp_t)
                        zp_u8 = (zp_arr.astype(np.int16) + 128).astype(np.uint8)
                        zp_t.CopyFrom(numpy_helper.from_array(zp_u8, name=zp_t.name))
                else:
                    zp_name = b_name + "_u8_zp"
                    if zp_name not in init_map:
                        zp_t = numpy_helper.from_array(np.array(128, dtype=np.uint8), name=zp_name)
                        model.graph.initializer.append(zp_t)
                        init_map[zp_name] = zp_t
                    while len(node.input) < 4:
                        node.input.append("")
                    node.input[3] = zp_name
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return dst_onnx


def build_recognizer(
    model_name: str,
    models_dir: Path,
    threads: int = 2,
    hotwords: str = "",
    raw_qint8: bool = False,
) -> sherpa_onnx.OfflineRecognizer:
    if model_name == "rumble-2-flash-int8":
        d = models_dir / "sherpa-onnx-rumble-2-flash-int8-2026-12-04"
        if raw_qint8:
            enc = d / "encoder.int8.onnx"
            dec = d / "decoder.int8.onnx"
        else:
            enc = ensure_lossless_u8u8(
                d / "encoder.int8.onnx", models_dir / "rumble_encoder_u8u8.onnx"
            )
            dec = ensure_lossless_u8u8(
                d / "decoder.int8.onnx", models_dir / "rumble_decoder_u8u8.onnx"
            )
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(d / "conv_frontend.onnx"),
            encoder=str(enc),
            decoder=str(dec),
            tokenizer=str(d / "tokenizer"),
            num_threads=threads,
            provider="cpu",
            hotwords=hotwords,
        )
    if model_name == "sensevoice-small":
        d = models_dir / "sensevoice-small"
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(d / "model.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language="",
            use_itn=True,
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "qwen3-asr-0.6b":
        d = models_dir / "qwen3-asr-0.6b"
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(d / "conv_frontend.onnx"),
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            tokenizer=str(d / "tokenizer"),
            num_threads=threads,
            provider="cpu",
            hotwords=hotwords,
        )
    raise SystemExit(f"Unknown model: {model_name}")


def transcribe_audio(
    rec: sherpa_onnx.OfflineRecognizer,
    audio: np.ndarray,
    stream_hotwords: list[str] | None = None,
) -> str:
    texts = []
    for part in measure.segments(audio, MAX_SEGMENT_SECONDS):
        stream = rec.create_stream()
        if stream_hotwords:
            stream.set_option("hotwords", ",".join(t.replace(",", " ") for t in stream_hotwords))
        stream.accept_waveform(RATE, part)
        rec.decode_stream(stream)
        texts.append(stream.result.text.strip())
    return " ".join(t for t in texts if t)


def load_fleurs_clips(
    language: str, cache_dir: Path, max_clips: int = 0
) -> list[tuple[str, np.ndarray, str]]:
    config = measure.FLEURS[language]
    path = hf_hub_download(
        "google/fleurs",
        f"{config}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=str(cache_dir / "hf"),
    )
    table = pq.read_table(path, columns=["path", "audio", "transcription"]).to_pylist()
    if max_clips > 0 and len(table) > max_clips:
        indices = np.linspace(0, len(table) - 1, max_clips, dtype=int)
        table = [table[i] for i in indices]
    rows = []
    for row in table:
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != RATE:
            raise SystemExit(f"{language}: FLEURS clip at {rate} Hz")
        audio = audio * (PEAK_LEVEL / max(float(np.abs(audio).max()), 1e-6))
        clip_id = Path(row["path"] or row["audio"]["path"]).stem
        rows.append((clip_id, audio, row["transcription"]))
    return rows


def hint_list(row: dict) -> list[str]:
    rng = random.Random(row["id"])
    others = [t for t in cases.DICTIONARY if t not in row.get("terms", [])]
    return row.get("terms", []) + rng.sample(others, HINTS_COUNT - len(row.get("terms", [])))


def cmd_fleurs(args: argparse.Namespace) -> None:
    langs = args.languages or SUPPORTED_LANGS[args.model]
    out_dir = args.out_dir / "fleurs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        if lang not in SUPPORTED_LANGS[args.model]:
            print(f"skip {args.model} {lang} (unsupported)", flush=True)
            continue
        out_path = out_dir / f"{args.model}.{lang}.jsonl"
        if out_path.exists() and not args.force:
            print(f"exists {out_path}, skipping", flush=True)
            continue
        max_clips = args.max_clips
        if max_clips < 0:
            max_clips = 60 if lang == "yue" else 25
        rows = load_fleurs_clips(lang, args.cache_dir, max_clips=max_clips)
        t_load = time.perf_counter()
        rec = build_recognizer(args.model, args.models_dir, threads=args.threads)
        load_sec = time.perf_counter() - t_load
        _ = transcribe_audio(rec, rows[0][1])
        total_audio = 0.0
        total_decode = 0.0
        with out_path.open("w") as f:
            for clip_id, audio, ref in rows:
                secs = len(audio) / RATE
                t0 = time.perf_counter()
                hyp = transcribe_audio(rec, audio)
                dt = time.perf_counter() - t0
                total_audio += secs
                total_decode += dt
                f.write(
                    json.dumps(
                        {
                            "id": clip_id,
                            "seconds": round(secs, 4),
                            "ref": ref,
                            "hyp": hyp,
                            "decodeSeconds": round(dt, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        rtfx = total_audio / max(total_decode, 1e-6)
        print(
            f"fleurs {args.model} {lang}: clips={len(rows)} audio={total_audio:.1f}s "
            f"decode={total_decode:.1f}s RTFx={rtfx:.2f}x load={load_sec:.2f}s",
            flush=True,
        )
        del rec, rows
        gc.collect()


def cmd_entities(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in (args.data_dir / "entities.jsonl").open()]
    if args.max_clips > 0:
        rows = rows[: args.max_clips]
    out_dir = args.out_dir / "entities"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "+hints" if args.hints else ""
    out_path = out_dir / f"{args.model}{suffix}.entities.jsonl"

    if args.hints and args.model not in ("rumble-2-flash-int8", "qwen3-asr-0.6b"):
        raise SystemExit(f"{args.model} does not support prompt hotwords in sherpa-onnx 2.0.4")

    rec = build_recognizer(args.model, args.models_dir, threads=args.threads)
    w_audio, _ = sf.read(rows[0]["wav"], dtype="float32")
    _ = transcribe_audio(rec, w_audio)

    total_audio = 0.0
    total_decode = 0.0
    with out_path.open("w") as f:
        for row in rows:
            audio, _ = sf.read(row["wav"], dtype="float32")
            h = hint_list(row) if args.hints else []
            t0 = time.perf_counter()
            hyp = transcribe_audio(rec, audio, stream_hotwords=h if args.hints else None)
            dt = time.perf_counter() - t0
            total_audio += row["seconds"]
            total_decode += dt
            f.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "ref": row["ref"],
                        "terms": row["terms"],
                        "hints": h,
                        "hyp": hyp,
                        "seconds": row["seconds"],
                        "decodeSeconds": round(dt, 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(
        f"entities {args.model}{suffix}: clips={len(rows)} audio={total_audio:.1f}s "
        f"decode={total_decode:.1f}s RTFx={total_audio / max(total_decode, 1e-6):.2f}x",
        flush=True,
    )


def _render_digits_probes(models_dir: Path, cache_dir: Path) -> list[dict]:
    """Render 5 numeric probe clips via Piper TTS to verify <digits> token integrity (PR #4395)."""
    from piper_tts import PiperVoice, SynthesisConfig

    probe_dir = cache_dir / "digits_probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    tts_dir = models_dir / "piper-libritts" / "en" / "en_US" / "libritts_r" / "medium"
    voice = None
    items: list[dict] = []
    for cid, text, expected_digits in DIGITS_PROBES:
        wav_path = probe_dir / f"{cid}.wav"
        if not wav_path.exists():
            if voice is None:
                voice = PiperVoice.load(
                    str(tts_dir / "en_US-libritts_r-medium.onnx"),
                    config_path=str(tts_dir / "en_US-libritts_r-medium.onnx.json"),
                )
            chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(speaker_id=0)))
            raw = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
            src_rate = chunks[0].sample_rate
            if src_rate != RATE:
                dst_len = round(len(raw) * RATE / src_rate)
                x = np.interp(
                    np.linspace(0.0, 1.0, dst_len, endpoint=False),
                    np.linspace(0.0, 1.0, len(raw), endpoint=False),
                    raw,
                ).astype(np.float32)
            else:
                x = raw
            peak = max(float(np.abs(x).max()), 1e-6)
            x = np.concatenate(
                [
                    np.zeros(4000, dtype=np.float32),
                    x * (0.5 / peak),
                    np.zeros(4000, dtype=np.float32),
                ]
            )
            sf.write(wav_path, x, RATE)
        audio, _ = sf.read(wav_path, dtype="float32")
        items.append(
            {
                "id": cid,
                "condition": "digits_probe",
                "lang": "en",
                "audio": audio,
                "ref": text,
                "expectedDigits": expected_digits,
            }
        )
    return items


def cmd_stress(args: argparse.Namespace) -> None:
    """20 silence clips + 5 dB babble-noise FLEURS clips + 5 <digits> token integrity probes."""
    out_dir = args.out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}.stress.jsonl"

    rng = np.random.default_rng(20261219)
    clips: list[dict] = []

    for dur in (3, 5, 10, 15, 20):
        n = dur * RATE
        for idx in range(2):
            clips.append(
                {
                    "id": f"silence-zero-{dur}s-{idx}",
                    "condition": "silence",
                    "lang": "en",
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
                    "lang": "en",
                    "audio": noise,
                    "ref": "",
                }
            )

    babble_langs = [lg for lg in ("yue", "zh", "ar") if lg in SUPPORTED_LANGS[args.model]]
    for lang in babble_langs:
        pool_rows = load_fleurs_clips(lang, args.cache_dir, max_clips=30)
        pool = [a for _, a, _ in pool_rows]
        for i in range(10):
            cid, x, ref = pool_rows[i]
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

    clips.extend(_render_digits_probes(args.models_dir, args.cache_dir))

    rec = build_recognizer(args.model, args.models_dir, threads=args.threads)
    with out_path.open("w") as f:
        for item in clips:
            t0 = time.perf_counter()
            hyp = transcribe_audio(rec, item["audio"])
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
            if "expectedDigits" in item:
                rec_row["expectedDigits"] = item["expectedDigits"]
            f.write(json.dumps(rec_row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"stress {args.model}: {len(clips)} clips written to {out_path}", flush=True)


def cmd_profile(args: argparse.Namespace) -> None:
    """Measure cold load latency, 2- & 4-thread decode RTF, and VmHWM peak RSS in subprocesses."""
    out_dir = args.out_dir / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    if args.worker:
        wavs = sorted(wav_dir.glob("*.wav"))
        audios = [sf.read(w, dtype="float32")[0] for w in wavs]
        t0 = time.perf_counter()
        rec = build_recognizer(args.model, args.models_dir, threads=args.threads)
        load_sec = time.perf_counter() - t0
        _ = transcribe_audio(rec, audios[0])
        audio_s, decode_s = 0.0, 0.0
        for audio in audios:
            t1 = time.perf_counter()
            _ = transcribe_audio(rec, audio)
            decode_s += time.perf_counter() - t1
            audio_s += len(audio) / RATE
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        proc_status = Path("/proc/self/status")
        if proc_status.exists():
            m_hwm = re.search(r"VmHWM:\s+(\d+)\s+kB", proc_status.read_text())
            if m_hwm:
                rss_mb = round(int(m_hwm.group(1)) / 1024.0, 1)
        payload = {
            "model": args.model,
            "sherpaOnnxVersion": sherpa_onnx.__version__,
            "threads": args.threads,
            "coldLoadSeconds": round(load_sec, 3),
            "audioSeconds": round(audio_s, 2),
            "decodeSeconds": round(decode_s, 2),
            "realTimeFactor": round(audio_s / max(decode_s, 1e-6), 2),
            "hostPeakRssMb": rss_mb,
        }
        print("PROFILE_JSON:" + json.dumps(payload), flush=True)
        return

    wav_dir.mkdir(parents=True, exist_ok=True)
    if len(list(wav_dir.glob("*.wav"))) < 3:
        for idx, (_, audio, _) in enumerate(load_fleurs_clips("zh", args.cache_dir, max_clips=3)):
            sf.write(wav_dir / f"clip_{idx}.wav", audio, RATE)

    prof_path = out_dir / "resource_profile.json"
    results = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    models = (
        [args.model]
        if args.model
        else ["rumble-2-flash-int8", "qwen3-asr-0.6b", "sensevoice-small"]
    )
    for model in models:
        results.setdefault(model, {})
        for threads in (2, 4):
            if f"t{threads}" in results[model] and not args.force:
                continue
            cmd = [
                sys.executable,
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
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", required=False)
        p.add_argument("--models-dir", type=Path, default=Path("/tmp/bench-cache-204/models"))
        p.add_argument("--cache-dir", type=Path, default=Path("/tmp/bench-cache-204"))
        p.add_argument("--out-dir", type=Path, default=Path("/tmp/bench-out-204"))
        p.add_argument("--threads", type=int, default=2)

    p_f = sub.add_parser("fleurs")
    add_common(p_f)
    p_f.add_argument("--languages", nargs="*", default=[])
    p_f.add_argument(
        "--max-clips",
        type=int,
        default=-1,
        help="-1 uses PR #125 preset (60 for yue, 25 for others); 0 runs full split.",
    )
    p_f.add_argument("--force", action="store_true")

    p_e = sub.add_parser("entities")
    add_common(p_e)
    p_e.add_argument("--data-dir", type=Path, default=Path("/tmp/bench-cache-204/data"))
    p_e.add_argument("--hints", action="store_true")
    p_e.add_argument("--max-clips", type=int, default=0)

    p_s = sub.add_parser("stress")
    add_common(p_s)

    p_p = sub.add_parser("profile")
    add_common(p_p)
    p_p.add_argument("--worker", action="store_true")
    p_p.add_argument("--force", action="store_true")

    args = parser.parse_args()
    if args.cmd == "fleurs":
        cmd_fleurs(args)
    elif args.cmd == "entities":
        cmd_entities(args)
    elif args.cmd == "stress":
        cmd_stress(args)
    elif args.cmd == "profile":
        cmd_profile(args)


if __name__ == "__main__":
    main()
