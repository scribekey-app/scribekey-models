#!/usr/bin/env python3
"""Run the 50-clip synthetic meeting hotwords benchmark on on-device transducers.

Evaluates ``parakeet-0.6b-v3`` (offline modified beam search) and ``nemotron-en-0.6b`` (live
streaming modified beam search) at ``HOTWORDS_SCORE = 1.5``, comparing:
  - ``baseline``: static dictionary hotwords only (<= 100 words)
  - ``ephemeral``: ephemeral meeting terms merged ahead of static dictionary (<= 100 words)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hotwords"))
import streaming_hotwords_bench as streaming

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meeting_hotwords import cases

RATE = 16000
OFFLINE_MODEL = "parakeet-0.6b-v3"


def _hotwords_string(words: list[str]) -> str:
    return "/".join(words)


def build_offline_transducer(
    model_dir: Path,
    bpe_vocab: Path,
    threads: int,
    hotwords_score: float = cases.HOTWORDS_SCORE,
) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        model_type="nemo_transducer",
        decoding_method="modified_beam_search",
        modeling_unit="bpe",
        bpe_vocab=str(bpe_vocab),
        hotwords_score=hotwords_score,
        num_threads=threads,
        provider="cpu",
    )


def decode_offline(
    recognizer: sherpa_onnx.OfflineRecognizer,
    audio: np.ndarray,
    hotwords: str,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    stream = recognizer.create_stream(hotwords=hotwords) if hotwords else recognizer.create_stream()
    stream.accept_waveform(RATE, audio)
    recognizer.decode_stream(stream)
    elapsed = time.perf_counter() - t0
    return stream.result.text.strip(), elapsed


def decode_online(
    recognizer: sherpa_onnx.OnlineRecognizer,
    audio: np.ndarray,
    hotwords: str,
    chunk_ms: int,
) -> tuple[str, float]:
    chunk_size = RATE * chunk_ms // 1000
    tail = np.zeros(RATE * streaming.ONLINE_TAIL_PADDING_MS // 1000, dtype=np.float32)
    t0 = time.perf_counter()
    stream = recognizer.create_stream(hotwords=hotwords) if hotwords else recognizer.create_stream()
    for offset in range(0, len(audio), chunk_size):
        stream.accept_waveform(RATE, audio[offset : offset + chunk_size])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
    stream.accept_waveform(RATE, tail)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    text = recognizer.get_result(stream).strip()
    elapsed = time.perf_counter() - t0
    return text, elapsed


def run_model(
    model_id: str,
    model_dir: Path,
    bpe_vocab: Path,
    manifest: Path,
    out_dir: Path,
    threads: int,
    hotwords_score: float,
    blank_penalty: float = 0.0,
    max_active_paths: int = 4,
    modes: tuple[str, ...] = ("baseline", "ephemeral"),
    clip_offset: int = 0,
    clip_limit: int | None = None,
) -> None:
    rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
    rows = rows[clip_offset:]
    if clip_limit is not None:
        rows = rows[:clip_limit]
    if not rows:
        raise ValueError("Meeting benchmark requires at least one clip")
    is_live = model_id != OFFLINE_MODEL
    spec = streaming.load_catalog_models()[model_id]
    streaming.verify_model_artifacts(spec, model_dir, bpe_vocab)
    chunk_ms = streaming.resolve_chunk_ms(spec) if is_live else 0
    recognizer = (
        streaming.build_online_recognizer(
            spec,
            model_dir,
            decoding_method="modified_beam_search",
            bpe_vocab=bpe_vocab,
            hotwords_score=hotwords_score,
            blank_penalty=blank_penalty,
            max_active_paths=max_active_paths,
        )
        if is_live
        else build_offline_transducer(
            model_dir, bpe_vocab, threads=threads, hotwords_score=hotwords_score
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # Warm up recognizer once before timing.
    warmup_audio, _ = sf.read(rows[0]["wav"], dtype="float32")
    if is_live:
        decode_online(recognizer, warmup_audio, "", chunk_ms)
    else:
        decode_offline(recognizer, warmup_audio, "")

    for mode in modes:
        out_path = out_dir / f"{model_id}.{mode}.jsonl"
        total_audio = 0.0
        total_decode = 0.0
        with out_path.open("w", encoding="utf-8", buffering=1) as f:
            for row in rows:
                audio, sr = sf.read(row["wav"], dtype="float32")
                if sr != RATE:
                    raise ValueError(f"Expected {RATE} Hz audio, got {sr} Hz for {row['id']}")
                ephemeral = row["ephemeralTerms"] if mode == "ephemeral" else []
                hints = cases.merge_hotwords(ephemeral, cases.STATIC_DICTIONARY)
                hotwords = _hotwords_string(hints)
                if model_id == "zipformer-en-live":
                    hotwords = hotwords.upper()
                if is_live:
                    hyp, dt = decode_online(recognizer, audio, hotwords, chunk_ms)
                else:
                    hyp, dt = decode_offline(recognizer, audio, hotwords)
                secs = len(audio) / RATE
                total_audio += secs
                total_decode += dt
                f.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "meetingId": row["meetingId"],
                            "ref": row["ref"],
                            "hyp": hyp,
                            "spokenTerms": row["spokenTerms"],
                            "unspokenTerms": row["unspokenTerms"],
                            "hotwordCount": len(hints),
                            "seconds": round(secs, 4),
                            "decodeSeconds": round(dt, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        rtf = total_decode / max(total_audio, 1e-6)
        rtfx = total_audio / max(total_decode, 1e-6)
        print(
            f"{model_id} [{mode}]: clips={len(rows)} audio={total_audio:.1f}s "
            f"decode={total_decode:.1f}s RTF={rtf:.3f} RTFx={rtfx:.2f}x",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            OFFLINE_MODEL,
            *(m for m in streaming.DEFAULT_MODELS if m not in streaming.GREEDY_ONLY_MODELS),
        ),
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--bpe-vocab", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1, help="Offline threads (live uses one)")
    parser.add_argument("--blank-penalty", type=float, default=0.0)
    parser.add_argument("--max-active-paths", type=int, default=4)
    parser.add_argument("--hotwords-score", type=float, default=cases.HOTWORDS_SCORE)
    parser.add_argument("--mode", choices=("baseline", "ephemeral"))
    parser.add_argument("--clip-offset", type=int, default=0)
    parser.add_argument("--clip-limit", type=int)
    args = parser.parse_args()
    run_model(
        model_id=args.model,
        model_dir=args.model_dir,
        bpe_vocab=args.bpe_vocab,
        manifest=args.manifest,
        out_dir=args.out_dir,
        threads=args.threads,
        hotwords_score=args.hotwords_score,
        blank_penalty=args.blank_penalty,
        max_active_paths=args.max_active_paths,
        modes=(args.mode,) if args.mode else ("baseline", "ephemeral"),
        clip_offset=args.clip_offset,
        clip_limit=args.clip_limit,
    )


if __name__ == "__main__":
    main()
