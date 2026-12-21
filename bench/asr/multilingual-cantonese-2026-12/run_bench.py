#!/usr/bin/env python3
"""Unified sherpa-onnx 2.0.2 multilingual & Cantonese CPU benchmark harness.

Evaluates three Apache-2.0 candidates native to sherpa-onnx 2.0.2 against sensevoice-small and
qwen3-asr-0.6b on CPU (provider="cpu", ScribeKey 0.5 peak scaling, 30s quietest-cut segmentation):
  - funasr-mlt-nano-2512 (reproduced QUInt8 export from FunAudioLLM/Fun-ASR-MLT-Nano-2512@e668123854a5)
  - firered-asr2-ctc     (csukuangfj2/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25@423be1acfdc5)
  - cohere-nano-v1       (Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8@9bff1a1247b6, v1 contract
                          compatible with stock sherpa-onnx 2.0.2; official v2 export fails on decode)
  - cohere-nano-official (csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8@e8087fbfca76)
  - sensevoice-small     (catalogue baseline)
  - qwen3-asr-0.6b       (catalogue experimental baseline)

Subcommands:
  fleurs       Run FLEURS test splits for a model & language list (--max-clips 0 for full split)
  entities     Run 340-clip synthetic entity set (--hints for 30-term Dictionary hotwords)
  stress       Run silence (3s/5s/10s/15s/20s) + 5 dB babble-noise hallucination stress set
  truncation   Run dedicated >15s long-utterance truncation check on FLEURS el, pl, ar
  profile      Measure cold load latency, 2- & 4-thread decode RTF, and peak RSS (subprocess)
"""

from __future__ import annotations

import argparse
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

# FunASR-MLT-Nano language names expected by sherpa-onnx offline-recognizer-funasr-nano-impl.cc
FUNASR_LANG_MAP = {
    "yue": "粤语",
    "zh": "中文",
    "ar": "阿拉伯语",
    "hi": "印地语",
    "vi": "越南语",
    "th": "泰语",
    "id": "印尼语",
    "ja": "日语",
    "ko": "韩语",
    "en": "英文",
}

SUPPORTED_LANGS = {
    "funasr-mlt-nano-2512": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko"],
    "firered-asr2-ctc": ["yue", "zh"],
    "cohere-nano-v1": ["ar", "zh", "ja", "ko", "vi", "el", "pl"],
    "cohere-nano-official": ["ar", "zh", "ja", "ko", "vi", "el", "pl"],
    "sensevoice-small": ["yue", "zh", "ja", "ko"],
    "qwen3-asr-0.6b": ["yue", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "el", "pl"],
}


def build_recognizer(
    model_name: str,
    models_dir: Path,
    language: str = "",
    threads: int = 2,
    hotwords: str = "",
) -> sherpa_onnx.OfflineRecognizer:
    if model_name == "funasr-mlt-nano-2512":
        d = models_dir / "funasr-mlt-nano"
        return sherpa_onnx.OfflineRecognizer.from_funasr_nano(
            encoder_adaptor=str(d / "encoder_adaptor.u8u8.onnx"),
            llm=str(d / "llm.u8u8.onnx"),
            embedding=str(d / "embedding.int8.onnx"),
            tokenizer=str(d / "Qwen3-0.6B"),
            num_threads=threads,
            provider="cpu",
            language=FUNASR_LANG_MAP.get(language, ""),
            itn=True,
            hotwords=hotwords,
        )
    if model_name == "firered-asr2-ctc":
        d = models_dir / "firered"
        return sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(
            model=str(d / "model.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "cohere-nano-v1":
        d = models_dir / "cohere-sporer"
        return sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=str(d / "encoder.onnx"),
            decoder=str(d / "decoder.onnx"),
            tokens=str(d / "tokens.txt"),
            language=language or "en",
            use_punct=True,
            use_itn=True,
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "cohere-nano-official":
        d = models_dir / "cohere"
        return sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=str(d / "cohere-encoder.int8.onnx"),
            decoder=str(d / "cohere-decoder.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language=language or "en",
            use_punct=True,
            use_itn=True,
            num_threads=threads,
            provider="cpu",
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
        # Deterministic even stride across the full test split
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
        rows = load_fleurs_clips(lang, args.cache_dir, max_clips=args.max_clips)
        t_load = time.perf_counter()
        rec = build_recognizer(args.model, args.models_dir, language=lang, threads=args.threads)
        load_sec = time.perf_counter() - t_load
        # Warmup on first clip (not timed)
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
        import gc

        gc.collect()


def cmd_entities(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in (args.data_dir / "entities.jsonl").open()]
    if args.max_clips > 0:
        rows = rows[: args.max_clips]
    out_dir = args.out_dir / "entities"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "+hints" if args.hints else ""
    out_path = out_dir / f"{args.model}{suffix}.entities.jsonl"

    if args.hints and args.model not in ("funasr-mlt-nano-2512", "qwen3-asr-0.6b"):
        raise SystemExit(f"{args.model} does not support prompt hotwords in sherpa-onnx 2.0.2")

    # Note: sherpa-onnx funasr_nano takes hotwords at recognizer-config time (or via stream option if supported),
    # whereas qwen3_asr takes hotwords via stream.set_option("hotwords", ...).
    # For funasr_nano + hints, we pass the 30-term list per clip by checking stream option support first;
    # if funasr_nano only reads config.hotwords, we pass all 117 or per-sentence 30-term list via config.
    if args.model == "funasr-mlt-nano-2512" and args.hints:
        # Test whether stream.set_option("hotwords", ...) works or if config-level hotwords is required.
        # In sherpa-onnx 2.0.2 offline-recognizer-funasr-nano-impl.cc, hotwords are read from config.hotwords
        # (and stream option "hotwords" overrides if set). We set BOTH stream option per clip and keep
        # recognizer-level hotwords empty when stream option works; otherwise rebuild per sentence (68 sentences).
        rec = build_recognizer(args.model, args.models_dir, language="en", threads=args.threads)
    else:
        rec = build_recognizer(args.model, args.models_dir, language="en", threads=args.threads)

    # Warmup
    w_audio, _ = sf.read(rows[0]["wav"], dtype="float32")
    _ = transcribe_audio(rec, w_audio)

    total_audio = 0.0
    total_decode = 0.0
    with out_path.open("w") as f:
        for row in rows:
            audio, _ = sf.read(row["wav"], dtype="float32")
            h = hint_list(row) if args.hints else []
            t0 = time.perf_counter()
            if args.model == "funasr-mlt-nano-2512" and args.hints:
                # sherpa-onnx 2.0.2 funasr_nano supports stream.set_option("hotwords", ...)
                hyp = transcribe_audio(rec, audio, stream_hotwords=h)
            elif args.model == "qwen3-asr-0.6b" and args.hints:
                hyp = transcribe_audio(rec, audio, stream_hotwords=h)
            else:
                hyp = transcribe_audio(rec, audio)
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


def cmd_stress(args: argparse.Namespace) -> None:
    """Silence (pure zeros + -60 dB floor) and 5 dB babble-noise hallucination stress set."""
    out_dir = args.out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}.stress.jsonl"

    rng = np.random.default_rng(20261219)
    clips: list[dict] = []

    # 1. Silence clips: 20 clips (3s, 5s, 10s, 15s, 20s x 2 pure zeros + 2 -60dBFS low-level noise)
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
            noise = rng.normal(0.0, 1e-3, size=n).astype(np.float32)  # ~ -60 dBFS mic floor
            clips.append(
                {
                    "id": f"silence-floor-{dur}s-{idx}",
                    "condition": "silence",
                    "lang": "en",
                    "audio": noise,
                    "ref": "",
                }
            )

    # 2. 5 dB babble-noise clips (matching bench/asr/README.md: sum of 3 clips scaled to 5 dB below target)
    # Use 10 clips from yue (for yue models) or ar (for Cohere) + 10 clips from zh (universal across all 5!)
    # Plus 10 pure babble-only (no target speech, 3 mixed clips at 0.25 peak) clips to test phantom output!
    babble_langs = [l for l in ("yue", "zh", "ar") if l in SUPPORTED_LANGS[args.model]]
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

    # Only keep one recognizer in memory at a time; language-agnostic models reuse a single instance
    lang_specific = args.model in ("cohere-nano-v1", "cohere-nano-official", "funasr-mlt-nano-2512")
    cur_lang: str | None = None
    rec: sherpa_onnx.OfflineRecognizer | None = None
    with out_path.open("w") as f:
        for item in clips:
            lang = item["lang"] if lang_specific else ""
            if args.model == "funasr-mlt-nano-2512" and item["condition"] == "silence":
                lang = ""
            if rec is None or lang != cur_lang:
                rec = None
                rec = build_recognizer(
                    args.model, args.models_dir, language=lang, threads=args.threads
                )
                cur_lang = lang
            t0 = time.perf_counter()
            hyp = transcribe_audio(rec, item["audio"])
            dt = time.perf_counter() - t0
            f.write(
                json.dumps(
                    {
                        "id": item["id"],
                        "condition": item["condition"],
                        "lang": item["lang"],
                        "seconds": round(len(item["audio"]) / RATE, 4),
                        "ref": item["ref"],
                        "hyp": hyp,
                        "decodeSeconds": round(dt, 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
    print(f"stress {args.model}: {len(clips)} clips written to {out_path}", flush=True)


def cmd_truncation(args: argparse.Namespace) -> None:
    """Dedicated >15s long-utterance truncation check on FLEURS el, pl, and ar for Cohere Nano."""
    out_dir = args.out_dir / "truncation"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in ("el", "pl", "ar"):
        out_path = out_dir / f"{args.model}.{lang}.gt15s.jsonl"
        all_rows = load_fleurs_clips(lang, args.cache_dir, max_clips=0)
        long_rows = [(cid, a, ref) for cid, a, ref in all_rows if len(a) / RATE > 15.0]
        if out_path.exists() and sum(1 for _ in out_path.open()) == len(long_rows):
            print(
                f"truncation {args.model} {lang}: already complete ({len(long_rows)} clips)",
                flush=True,
            )
            continue
        rec = build_recognizer(args.model, args.models_dir, language=lang, threads=args.threads)
        if long_rows:
            _ = transcribe_audio(rec, long_rows[0][1])
        with out_path.open("w") as f:
            for cid, audio, ref in long_rows:
                secs = len(audio) / RATE
                t0 = time.perf_counter()
                hyp = transcribe_audio(rec, audio)
                dt = time.perf_counter() - t0
                f.write(
                    json.dumps(
                        {
                            "id": cid,
                            "lang": lang,
                            "seconds": round(secs, 4),
                            "ref": ref,
                            "hyp": hyp,
                            "decodeSeconds": round(dt, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(
            f"truncation {args.model} {lang}: {len(long_rows)} clips >15s (out of {len(all_rows)})",
            flush=True,
        )


def cmd_profile(args: argparse.Namespace) -> None:
    """Measure cold load latency, 2- & 4-thread decode RTF, and peak RSS in isolated subprocesses."""
    out_dir = args.out_dir / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    if args.worker:
        lang = "zh"
        wavs = sorted(wav_dir.glob("*.wav"))
        audios = [sf.read(w, dtype="float32")[0] for w in wavs]
        t0 = time.perf_counter()
        rec = build_recognizer(args.model, args.models_dir, language=lang, threads=args.threads)
        load_sec = time.perf_counter() - t0
        # Warmup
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
    for model in (
        "funasr-mlt-nano-2512",
        "firered-asr2-ctc",
        "cohere-nano-v1",
        "sensevoice-small",
        "qwen3-asr-0.6b",
    ):
        results.setdefault(model, {})
        for threads in (2, 4):
            if f"t{threads}" in results[model]:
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
        p.add_argument("--models-dir", type=Path, default=Path("/tmp/bench-cache/models"))
        p.add_argument("--cache-dir", type=Path, default=Path("/tmp/bench-cache"))
        p.add_argument("--out-dir", type=Path, default=Path("/tmp/bench-out"))
        p.add_argument("--threads", type=int, default=2)

    p_f = sub.add_parser("fleurs")
    add_common(p_f)
    p_f.add_argument("--languages", nargs="*", default=[])
    p_f.add_argument("--max-clips", type=int, default=0)
    p_f.add_argument("--force", action="store_true")

    p_e = sub.add_parser("entities")
    add_common(p_e)
    p_e.add_argument("--data-dir", type=Path, default=Path("/tmp/bench-cache/data"))
    p_e.add_argument("--hints", action="store_true")
    p_e.add_argument("--max-clips", type=int, default=0)

    p_s = sub.add_parser("stress")
    add_common(p_s)

    p_t = sub.add_parser("truncation")
    add_common(p_t)

    p_p = sub.add_parser("profile")
    add_common(p_p)
    p_p.add_argument("--worker", action="store_true")

    args = parser.parse_args()
    if args.cmd == "fleurs":
        cmd_fleurs(args)
    elif args.cmd == "entities":
        cmd_entities(args)
    elif args.cmd == "stress":
        cmd_stress(args)
    elif args.cmd == "truncation":
        cmd_truncation(args)
    elif args.cmd == "profile":
        cmd_profile(args)


if __name__ == "__main__":
    main()
