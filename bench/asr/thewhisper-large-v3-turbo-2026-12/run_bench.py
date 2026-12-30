#!/usr/bin/env python3
"""Host sherpa-onnx 2.0.2 CPU benchmark harness for TheStageAI/thewhisper-large-v3-turbo.

Evaluates the exported INT8 ONNX `thewhisper-large-v3-turbo` (both explicit language-code
mode and empty auto-detect mode) head-to-head against shipped baselines (`parakeet-ultra-0.6b`,
`qwen3-asr-0.6b`, and `sensevoice-small`) on stock `sherpa-onnx 2.0.2` (`provider="cpu"`,
ScribeKey 0.5 peak scaling, 30 s quietest-cut segmentation).

Note: Cantonese (`yue`) is excluded by the upstream 39-language checkpoint.

Subcommands:
  fleurs   Run FLEURS test splits across non-EU, weak EU, and English (--max-clips 0 for full split)
  stress   Run 20-clip silence + 5 dB babble-noise hallucination stress set
  profile  Measure disk size, cold load latency, Linux VmHWM peak RSS, and 2t/4t CPU RTF
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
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
import measure

RATE = 16000
PEAK_LEVEL = 0.5
MAX_SEGMENT_SECONDS = 30

NON_EU_LANGS = ["zh", "ar", "hi", "vi", "th", "id", "ja", "ko"]
WEAK_EU_LANGS = ["hu", "lv", "el", "sl", "lt", "mt"]
ALL_LANGS = ["en", *NON_EU_LANGS, *WEAK_EU_LANGS]

SUPPORTED_LANGS: dict[str, list[str]] = {
    "thewhisper-large-v3-turbo": ALL_LANGS,
    "thewhisper-large-v3-turbo-auto": ALL_LANGS,
    "qwen3-asr-0.6b": ["en", "zh", "ar", "hi", "vi", "th", "id", "ja", "ko", "hu", "el"],
    "sensevoice-small": ["en", "zh", "ja", "ko"],
    "parakeet-ultra-0.6b": ["en", "hu", "lv", "el", "sl", "lt", "mt"],
}

CATALOG_MODELS = ("parakeet-ultra-0.6b", "qwen3-asr-0.6b", "sensevoice-small")


def ensure_model_dir(model_name: str, models_dir: Path, cache_dir: Path) -> Path:
    if model_name in ("thewhisper-large-v3-turbo", "thewhisper-large-v3-turbo-auto"):
        d = models_dir / "thewhisper-large-v3-turbo"
        if not (d / "encoder.int8.onnx").is_file():
            raise SystemExit(f"Missing exported model in {d}; run export_thewhisper_onnx.py first")
        return d
    if model_name in CATALOG_MODELS:
        os.environ["BENCH_CACHE"] = str(cache_dir)
        measure.CACHE = cache_dir
        return measure.fetch_model(measure.entry(model_name))
    raise SystemExit(f"Unknown model: {model_name}")


def build_recognizer(
    model_name: str,
    models_dir: Path,
    cache_dir: Path,
    language: str = "",
    threads: int = 2,
) -> sherpa_onnx.OfflineRecognizer:
    d = ensure_model_dir(model_name, models_dir, cache_dir)
    if model_name == "thewhisper-large-v3-turbo":
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language=language,
            task="transcribe",
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "thewhisper-large-v3-turbo-auto":
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language="",
            task="transcribe",
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "parakeet-ultra-0.6b":
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "qwen3-asr-0.6b":
        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(d / "conv_frontend.onnx"),
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            tokenizer=str(d / "tokenizer"),
            num_threads=threads,
            provider="cpu",
        )
    if model_name == "sensevoice-small":
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(d / "model.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            language="",
            use_itn=True,
            num_threads=threads,
            provider="cpu",
        )
    raise SystemExit(f"Unknown model: {model_name}")


def transcribe_audio(rec: sherpa_onnx.OfflineRecognizer, audio: np.ndarray) -> str:
    texts = []
    for part in measure.segments(audio, MAX_SEGMENT_SECONDS):
        stream = rec.create_stream()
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


def cmd_fleurs(args: argparse.Namespace) -> None:
    langs = args.languages or SUPPORTED_LANGS[args.model]
    out_dir = args.out_dir / "fleurs"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Language-agnostic models reuse one recognizer across languages to avoid repeated reloads.
    lang_specific = args.model == "thewhisper-large-v3-turbo"
    rec: sherpa_onnx.OfflineRecognizer | None = None
    load_sec = 0.0

    for lang in langs:
        if lang not in SUPPORTED_LANGS[args.model]:
            print(f"skip {args.model} {lang} (unsupported)", flush=True)
            continue
        out_path = out_dir / f"{args.model}.{lang}.jsonl"
        if out_path.exists() and not args.force:
            print(f"exists {out_path}, skipping", flush=True)
            continue
        rows = load_fleurs_clips(lang, args.cache_dir, max_clips=args.max_clips)
        if lang_specific or rec is None:
            rec = None
            gc.collect()
            t_load = time.perf_counter()
            rec = build_recognizer(
                args.model,
                args.models_dir,
                args.cache_dir,
                language=lang if lang_specific else "",
                threads=args.threads,
            )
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
        del rows
        gc.collect()


def cmd_stress(args: argparse.Namespace) -> None:
    """20-clip silence (pure zeros + -60 dBFS mic floor) + 5 dB babble-noise FLEURS stress set."""
    out_dir = args.out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}.stress.jsonl"
    if out_path.exists() and not args.force:
        print(f"exists {out_path}, skipping", flush=True)
        return

    rng = np.random.default_rng(20261219)
    clips: list[dict] = []

    # 1. 20 silence clips (3s, 5s, 10s, 15s, 20s x 2 pure zeros + 2 -60 dBFS mic floor)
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

    # 2. 5 dB babble-noise FLEURS clips (sum of 3 clips scaled to 5 dB below target)
    babble_candidates = (
        ("en", "el", "hu") if args.model == "parakeet-ultra-0.6b" else ("en", "zh", "ar")
    )
    babble_langs = [lang for lang in babble_candidates if lang in SUPPORTED_LANGS[args.model]]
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

    lang_specific = args.model == "thewhisper-large-v3-turbo"
    cur_lang: str | None = None
    rec: sherpa_onnx.OfflineRecognizer | None = None
    with out_path.open("w") as f:
        for item in clips:
            lang = item["lang"] if lang_specific else ""
            if rec is None or lang != cur_lang:
                rec = None
                gc.collect()
                rec = build_recognizer(
                    args.model,
                    args.models_dir,
                    args.cache_dir,
                    language=lang,
                    threads=args.threads,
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


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def cmd_profile(args: argparse.Namespace) -> None:
    """Measure disk size, cold load latency, isolated Linux VmHWM peak RSS, and 2t/4t CPU RTF."""
    out_dir = args.out_dir / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    if args.worker:
        wavs = sorted(wav_dir.glob("*.wav"))
        audios = [sf.read(w, dtype="float32")[0] for w in wavs]
        model_dir = ensure_model_dir(args.model, args.models_dir, args.cache_dir)
        disk_bytes = dir_size_bytes(model_dir)
        t0 = time.perf_counter()
        rec = build_recognizer(
            args.model,
            args.models_dir,
            args.cache_dir,
            language="en",
            threads=args.threads,
        )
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
            "threads": args.threads,
            "diskBytes": disk_bytes,
            "diskMib": round(disk_bytes / (1024 * 1024), 1),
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
        for idx, (_, audio, _) in enumerate(load_fleurs_clips("en", args.cache_dir, max_clips=3)):
            sf.write(wav_dir / f"clip_{idx}.wav", audio, RATE)

    prof_path = out_dir / "resource_profile.json"
    results = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    models = (
        [args.model]
        if args.model
        else [
            "thewhisper-large-v3-turbo",
            "parakeet-ultra-0.6b",
            "qwen3-asr-0.6b",
            "sensevoice-small",
        ]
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
        p.add_argument("--models-dir", type=Path, default=Path("/tmp/thewhisper-cache/models"))
        p.add_argument("--cache-dir", type=Path, default=Path("/tmp/thewhisper-cache"))
        p.add_argument("--out-dir", type=Path, default=Path("/tmp/thewhisper-out"))
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--force", action="store_true")

    p_f = sub.add_parser("fleurs")
    add_common(p_f)
    p_f.add_argument("--languages", nargs="*", default=[])
    p_f.add_argument("--max-clips", type=int, default=25)

    p_s = sub.add_parser("stress")
    add_common(p_s)

    p_p = sub.add_parser("profile")
    add_common(p_p)
    p_p.add_argument("--worker", action="store_true")

    args = parser.parse_args()
    if args.cmd == "fleurs":
        cmd_fleurs(args)
    elif args.cmd == "stress":
        cmd_stress(args)
    elif args.cmd == "profile":
        cmd_profile(args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
