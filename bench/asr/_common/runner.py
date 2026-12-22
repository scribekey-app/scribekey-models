"""Shared RSS measurement, host profiling, and CLI benchmark runner helpers."""

from __future__ import annotations

import argparse
import gc
import json
import re
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any

from _common.audio import (
    PEAK_LEVEL,
    RATE,
    decode_offline,
    decode_streaming,
    load_wav_16k,
    scale_audio,
)
from _common.fleurs import load_fleurs_test
from _common.scoring import hint_list


def _proc_status_mb(field: str) -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith(field):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        return None
    return None


def current_rss_mb() -> float:
    """Return the current process resident set size (VmRSS) in MiB."""
    return _proc_status_mb("VmRSS:") or 0.0


def peak_rss_mb(*, prefer_vmhwm: bool = True) -> float:
    """Return the process peak resident set size in MiB (VmHWM when available, else ru_maxrss)."""
    if prefer_vmhwm:
        hwm = _proc_status_mb("VmHWM:")
        if hwm is not None:
            return hwm
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def profile_host_single(
    load_model_fn: Callable[[], tuple[Any, str]],
    wav_path: Path,
    repeats: int,
    *,
    base_fields: dict[str, Any],
    disk_bytes: int,
    include_disk_bytes: bool = False,
    prefer_vmhwm: bool = True,
) -> dict[str, Any]:
    """Profile cold load, RSS, and median decode latency for one model in the current process."""
    import statistics

    audio = scale_audio(load_wav_16k(wav_path, mono=True), PEAK_LEVEL)
    clip_s = len(audio) / RATE

    rss_before = current_rss_mb()
    t0 = time.perf_counter()
    rec, mode = load_model_fn()
    load_s = time.perf_counter() - t0
    rss_after_load = current_rss_mb()

    decode_times: list[float] = []
    text = ""
    for _ in range(repeats):
        ts = time.perf_counter()
        if mode == "streaming":
            text = decode_streaming(rec, audio)
        else:
            stream = rec.create_stream()
            stream.accept_waveform(RATE, audio)
            rec.decode_stream(stream)
            text = stream.result.text.strip()
        decode_times.append(time.perf_counter() - ts)

    median_decode_s = float(statistics.median(decode_times))
    out: dict[str, Any] = dict(base_fields)
    if include_disk_bytes:
        out["diskBytes"] = disk_bytes
    out.update(
        {
            "diskMb": round(disk_bytes / (1024 * 1024), 1),
            "clipSeconds": round(clip_s, 2),
            "loadSeconds": round(load_s, 3),
            "rssBeforeLoadMb": rss_before,
            "rssAfterLoadMb": rss_after_load,
            "peakRssMb": peak_rss_mb(prefer_vmhwm=prefer_vmhwm),
            "medianDecodeSeconds": round(median_decode_s, 3),
            "rtf": round(median_decode_s / clip_s, 4),
            "rtfx": round(clip_s / median_decode_s, 2),
            "sampleTranscriptPreview": text[:120],
        }
    )
    return out


def run_host_profile_subprocess(cmd: list[str]) -> dict[str, Any]:
    """Run a single-model host profiler subprocess and parse its JSON stdout line."""
    out = subprocess.check_output(cmd, text=True).strip()
    return json.loads(out)


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    default_models_dir: Path,
    default_cache_dir: Path,
    default_out_dir: Path,
    default_threads: int = 2,
) -> None:
    """Attach common CLI arguments shared across ASR benchmark subcommands."""
    parser.add_argument("--model", required=False)
    parser.add_argument("--models-dir", type=Path, default=default_models_dir)
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir)
    parser.add_argument("--out-dir", type=Path, default=default_out_dir)
    parser.add_argument("--threads", type=int, default=default_threads)


def run_fleurs(
    args: argparse.Namespace,
    *,
    supported_langs: dict[str, list[str]],
    build_recognizer: Callable[..., Any],
    resolve_max_clips: Callable[[int, str], int] | None = None,
) -> None:
    """Run FLEURS test splits for one model and write per-language JSONL transcripts."""
    langs = args.languages or supported_langs[args.model]
    out_dir = args.out_dir / "fleurs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        if lang not in supported_langs[args.model]:
            print(f"skip {args.model} {lang} (unsupported)", flush=True)
            continue
        out_path = out_dir / f"{args.model}.{lang}.jsonl"
        if out_path.exists() and not args.force:
            print(f"exists {out_path}, skipping", flush=True)
            continue
        max_clips = (
            resolve_max_clips(args.max_clips, lang)
            if resolve_max_clips is not None
            else args.max_clips
        )
        rows = load_fleurs_test(lang, args.cache_dir, max_clips=max_clips, peak_level=PEAK_LEVEL)
        t_load = time.perf_counter()
        rec = build_recognizer(args.model, args.models_dir, language=lang, threads=args.threads)
        load_sec = time.perf_counter() - t_load
        # Warmup on first clip (not timed)
        _ = decode_offline(rec, rows[0][1])
        total_audio = 0.0
        total_decode = 0.0
        with out_path.open("w") as f:
            for clip_id, audio, ref in rows:
                secs = len(audio) / RATE
                t0 = time.perf_counter()
                hyp = decode_offline(rec, audio)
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


def run_entities(
    args: argparse.Namespace,
    *,
    build_recognizer: Callable[..., Any],
    dictionary: Sequence[str],
    hints_supported_models: Collection[str],
    hints_unsupported_msg: str | None = None,
) -> None:
    """Run the synthetic entity benchmark with optional 30-term Dictionary hotwords."""
    import soundfile as sf

    rows = [json.loads(line) for line in (args.data_dir / "entities.jsonl").open()]
    if args.max_clips > 0:
        rows = rows[: args.max_clips]
    out_dir = args.out_dir / "entities"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "+hints" if args.hints else ""
    out_path = out_dir / f"{args.model}{suffix}.entities.jsonl"

    if args.hints and args.model not in hints_supported_models:
        raise SystemExit(hints_unsupported_msg or f"{args.model} does not support prompt hotwords")

    rec = build_recognizer(args.model, args.models_dir, language="en", threads=args.threads)
    w_audio, _ = sf.read(rows[0]["wav"], dtype="float32")
    _ = decode_offline(rec, w_audio)

    total_audio = 0.0
    total_decode = 0.0
    with out_path.open("w") as f:
        for row in rows:
            audio, _ = sf.read(row["wav"], dtype="float32")
            h = hint_list(row, dictionary) if args.hints else []
            t0 = time.perf_counter()
            hyp = decode_offline(rec, audio, stream_hotwords=h if args.hints else None)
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


def run_stress(
    args: argparse.Namespace,
    *,
    supported_langs: dict[str, list[str]],
    build_recognizer: Callable[..., Any],
    lang_specific_models: Collection[str] = (),
    silence_lang_override: Callable[[str, str], str] | None = None,
    extra_clips_fn: Callable[[Path, Path], list[dict[str, Any]]] | None = None,
) -> None:
    """Run silence + 5 dB babble-noise hallucination stress set plus optional suite-specific clips."""
    import numpy as np

    out_dir = args.out_dir / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}.stress.jsonl"

    rng = np.random.default_rng(20261219)
    clips: list[dict[str, Any]] = []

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

    babble_langs = [lg for lg in ("yue", "zh", "ar") if lg in supported_langs[args.model]]
    for lang in babble_langs:
        pool_rows = load_fleurs_test(lang, args.cache_dir, max_clips=30, peak_level=PEAK_LEVEL)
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

    if extra_clips_fn is not None:
        clips.extend(extra_clips_fn(args.models_dir, args.cache_dir))

    lang_specific = args.model in lang_specific_models
    cur_lang: str | None = None
    rec: Any = None
    with out_path.open("w") as f:
        for item in clips:
            lang = item["lang"] if lang_specific else ""
            if silence_lang_override is not None and item["condition"] == "silence":
                lang = silence_lang_override(args.model, lang)
            if rec is None or lang != cur_lang:
                rec = None
                rec = build_recognizer(
                    args.model, args.models_dir, language=lang, threads=args.threads
                )
                cur_lang = lang
            t0 = time.perf_counter()
            hyp = decode_offline(rec, item["audio"])
            dt = time.perf_counter() - t0
            rec_row: dict[str, Any] = {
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


def run_profile(
    args: argparse.Namespace,
    *,
    script_path: Path,
    build_recognizer: Callable[..., Any],
    default_models: Sequence[str],
    include_sherpa_version: bool = False,
    allow_single_model: bool = False,
) -> None:
    """Measure cold load latency, 2- & 4-thread decode RTF, and peak RSS in isolated subprocesses."""
    import soundfile as sf

    out_dir = args.out_dir / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    if args.worker:
        wavs = sorted(wav_dir.glob("*.wav"))
        audios = [sf.read(w, dtype="float32")[0] for w in wavs]
        t0 = time.perf_counter()
        rec = build_recognizer(args.model, args.models_dir, language="zh", threads=args.threads)
        load_sec = time.perf_counter() - t0
        _ = decode_offline(rec, audios[0])
        audio_s, decode_s = 0.0, 0.0
        for audio in audios:
            t1 = time.perf_counter()
            _ = decode_offline(rec, audio)
            decode_s += time.perf_counter() - t1
            audio_s += len(audio) / RATE
        rss_mb = peak_rss_mb(prefer_vmhwm=True)
        payload: dict[str, Any] = {"model": args.model}
        if include_sherpa_version:
            import sherpa_onnx

            payload["sherpaOnnxVersion"] = sherpa_onnx.__version__
        payload.update(
            {
                "threads": args.threads,
                "coldLoadSeconds": round(load_sec, 3),
                "audioSeconds": round(audio_s, 2),
                "decodeSeconds": round(decode_s, 2),
                "realTimeFactor": round(audio_s / max(decode_s, 1e-6), 2),
                "hostPeakRssMb": rss_mb,
            }
        )
        print("PROFILE_JSON:" + json.dumps(payload), flush=True)
        return

    wav_dir.mkdir(parents=True, exist_ok=True)
    if len(list(wav_dir.glob("*.wav"))) < 3:
        for idx, (_, audio, _) in enumerate(
            load_fleurs_test("zh", args.cache_dir, max_clips=3, peak_level=PEAK_LEVEL)
        ):
            sf.write(wav_dir / f"clip_{idx}.wav", audio, RATE)

    prof_path = out_dir / "resource_profile.json"
    results = json.loads(prof_path.read_text()) if prof_path.exists() else {}
    models = [args.model] if (allow_single_model and args.model) else list(default_models)
    force = bool(getattr(args, "force", False))
    for model in models:
        results.setdefault(model, {})
        for threads in (2, 4):
            if f"t{threads}" in results[model] and not force:
                continue
            cmd = [
                sys.executable,
                str(script_path.resolve()),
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
