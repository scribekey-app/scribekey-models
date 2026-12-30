#!/usr/bin/env python3
"""Prepare public multi-speaker corpora (AMI SDM, AMI IHM, VoxConverse, AISHELL-4).

Extracts canonical 16 kHz mono float32 WAV clips and reference RTTM JSON from
ungated HuggingFace parquet shards:
- diarizers-community/ami (sdm/test-00000-of-00003.parquet, ihm/test-00000-of-00003.parquet)
- diarizers-community/voxconverse (data/test-00000-of-00011.parquet)
- argmaxinc/aishell-4 (data/test-00000-of-00011.parquet)

For long meetings, selects the densest multi-speaker excerpt of `--max-seconds`
(default 60 s) with 2..6 active speakers, plus writes a full 10-minute
(`WINDOW_SAMPLES = 9_600_000`) clip for the 4-thread RTF & peak PSS benchmark.
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 600

SHARDS = {
    "ami_sdm": (
        "https://huggingface.co/datasets/diarizers-community/ami/resolve/main/"
        "sdm/test-00000-of-00003.parquet"
    ),
    "ami_ihm": (
        "https://huggingface.co/datasets/diarizers-community/ami/resolve/main/"
        "ihm/test-00000-of-00003.parquet"
    ),
    "voxconverse": (
        "https://huggingface.co/datasets/diarizers-community/voxconverse/resolve/main/"
        "data/test-00000-of-00011.parquet"
    ),
    "aishell4": (
        "https://huggingface.co/datasets/argmaxinc/aishell-4/resolve/main/"
        "data/test-00000-of-00011.parquet"
    ),
}

CORPUS_META = {
    "ami_sdm": {"language": "en", "condition": "far-field-meeting"},
    "ami_ihm": {"language": "en", "condition": "close-talk-meeting"},
    "voxconverse": {"language": "en", "condition": "in-the-wild"},
    "aishell4": {"language": "zh", "condition": "far-field-meeting"},
}

# Deterministic row selections per shard (all 2..6 speakers):
# - AMI SDM & IHM: paired meeting IS1009a (row 5, 4 spk)
# - VoxConverse: cqfmj (row 21, 4 spk), mxdpo (row 11, 2 spk)
# - AISHELL-4: L_R003S01C02 (row 0, 6 spk), L_R003S02C02 (row 1, 6 spk)
SELECTED_ROWS = {
    "ami_sdm": [5],
    "ami_ihm": [5],
    "voxconverse": [21, 11],
    "aishell4": [0, 1],
}


def _select_best_window(
    starts: list[float],
    ends: list[float],
    speakers: list[str],
    total_dur: float,
    window_sec: float,
) -> tuple[float, float]:
    """Find the [t0, t0 + window_sec] window maximizing active speakers (2..6) and speech time."""
    if total_dur <= window_sec + 1e-6:
        return 0.0, total_dur
    best_score = (-1, -1.0)
    best_t0 = 0.0
    step = 15.0
    t0 = 0.0
    while t0 + window_sec <= total_dur + 1e-6:
        t1 = t0 + window_sec
        active_spks: set[str] = set()
        speech_dur = 0.0
        for s, e, spk in zip(starts, ends, speakers, strict=True):
            ov = min(e, t1) - max(s, t0)
            if ov > 0.25:
                active_spks.add(spk)
                speech_dur += ov
        n_spk = len(active_spks)
        if 2 <= n_spk <= 6:
            score = (n_spk, speech_dur)
            if score > best_score:
                best_score = score
                best_t0 = t0
        t0 += step
    return best_t0, min(total_dur, best_t0 + window_sec)


def _clip_segments(
    starts: list[float],
    ends: list[float],
    speakers: list[str],
    t0: float,
    t1: float,
) -> list[dict[str, object]]:
    segs: list[dict[str, object]] = []
    for s, e, spk in zip(starts, ends, speakers, strict=True):
        cs = max(s, t0) - t0
        ce = min(e, t1) - t0
        if ce > cs + 1e-3:
            segs.append({"start": round(cs, 4), "end": round(ce, 4), "speaker": str(spk)})
    return segs


def _decode_mono_16k(audio_bytes: bytes) -> np.ndarray:
    samples, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected 16 kHz audio, got {sr} Hz")
    if samples.ndim > 1:
        # Take channel 0 (single distant microphone for multi-channel arrays like AISHELL-4)
        samples = samples[:, 0]
    return np.ascontiguousarray(samples, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/tmp/diarization_bench"),
        help="Working directory for parquet cache, WAVs, and manifest.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=60.0,
        help="Maximum excerpt duration per recording for the 80-config threshold sweep.",
    )
    args = parser.parse_args()

    parquet_dir = args.work_dir / "parquet"
    wav_dir = args.work_dir / "wavs"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest_items: list[dict[str, object]] = []
    ten_min_written = False

    for corpus, url in SHARDS.items():
        pq_path = parquet_dir / f"{corpus}.parquet"
        if not pq_path.exists():
            print(f"Downloading {corpus} shard -> {pq_path}", flush=True)
            urllib.request.urlretrieve(url, pq_path)

        table = pq.read_table(pq_path)
        for row_idx in SELECTED_ROWS[corpus]:
            audio_dict = table["audio"][row_idx].as_py()
            raw_path = str(audio_dict.get("path") or f"{corpus}_{row_idx}.wav")
            rec_id = f"{corpus}__{Path(raw_path).stem}"
            samples = _decode_mono_16k(audio_dict["bytes"])
            total_dur = len(samples) / SAMPLE_RATE

            starts = [float(x) for x in table["timestamps_start"][row_idx].as_py()]
            ends = [float(x) for x in table["timestamps_end"][row_idx].as_py()]
            speakers = [str(x) for x in table["speakers"][row_idx].as_py()]

            # Also save one 10-minute (600 s) canonical clip for Requirement 6 RTF/PSS
            if corpus == "ami_sdm" and not ten_min_written and total_dur >= WINDOW_SECONDS:
                ten_min_wav = wav_dir / "window_10min_ami_sdm.wav"
                sf.write(
                    ten_min_wav,
                    samples[: WINDOW_SECONDS * SAMPLE_RATE],
                    SAMPLE_RATE,
                    subtype="PCM_16",
                )
                ten_min_written = True
                print(f"Wrote 10-min window clip: {ten_min_wav} (600.0 s)", flush=True)

            t0, t1 = _select_best_window(starts, ends, speakers, total_dur, args.max_seconds)
            s0 = round(t0 * SAMPLE_RATE)
            s1 = min(len(samples), round(t1 * SAMPLE_RATE))
            clip = samples[s0:s1]
            segs = _clip_segments(starts, ends, speakers, t0, t1)
            n_spk = len({s["speaker"] for s in segs})

            wav_path = wav_dir / f"{rec_id}.wav"
            sf.write(wav_path, clip, SAMPLE_RATE, subtype="PCM_16")

            item = {
                "id": rec_id,
                "corpus": corpus,
                "language": CORPUS_META[corpus]["language"],
                "condition": CORPUS_META[corpus]["condition"],
                "source_file": raw_path,
                "offset_seconds": round(t0, 2),
                "duration_seconds": round(len(clip) / SAMPLE_RATE, 2),
                "ref_speakers": n_spk,
                "wav_path": str(wav_path),
                "reference": segs,
            }
            manifest_items.append(item)
            print(
                f"Prepared {rec_id}: {item['duration_seconds']}s @ offset {t0:.0f}s, "
                f"{n_spk} speakers, {len(segs)} ref segments",
                flush=True,
            )

    manifest_path = args.work_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_items, indent=2), encoding="utf-8")
    total_sec = sum(float(i["duration_seconds"]) for i in manifest_items)
    print(
        f"Saved {len(manifest_items)} clips ({total_sec:.1f}s total) to {manifest_path}", flush=True
    )


if __name__ == "__main__":
    main()
