"""Evaluate conversational Japanese and JA-EN mixed-script speech against sensevoice-small.

Uses only public, ungated datasets on Hugging Face (zero customer audio):
  1. `japanese-asr/ja_asr.reazonspeech_test` (broadcast/conversational Japanese TV speech)
  2. Public JA-EN mixed-script clips filtered from `japanese-asr/ja_asr.reazonspeech_test`
     and `fixie-ai/common_voice_17_0` (`ja` test split), where references contain both
     Japanese scripts (Hiragana/Katakana/Kanji) and embedded ASCII English words (>= 2 letters).

Scores overall CER and mixed-script English/Latin token accuracy for Granite TurboCTC
(`omnilingual_ctc`) vs `sensevoice-small` on `sherpa-onnx==2.0.2`.

    python bench_japanese.py <granite_package_dir> <out_json>
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import sherpa_onnx
import soundfile as sf
import torch
import torchaudio
from whisper_normalizer.basic import BasicTextNormalizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fleurs"))
import measure

RATE = 16000
REAZON_DATASET = "japanese-asr/ja_asr.reazonspeech_test"
COMMONVOICE_DATASET = "fixie-ai/common_voice_17_0"

JA_SCRIPT_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_parquet(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} ...", flush=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def _read_audio_16k(audio_bytes: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != RATE:
        tensor = torch.from_numpy(audio).unsqueeze(0)
        audio = torchaudio.functional.resample(tensor, sr, RATE).squeeze(0).numpy()
    peak = max(float(np.abs(audio).max()), 1e-6)
    return (audio * (measure.PEAK_LEVEL / peak)).astype(np.float32)


def _has_mixed_ja_en(text: str) -> bool:
    nfkc = unicodedata.normalize("NFKC", text)
    return bool(JA_SCRIPT_RE.search(nfkc) and EN_WORD_RE.search(nfkc))


def load_reazonspeech_conversational(
    cache_dir: Path, max_clips: int = 200
) -> tuple[list[dict], list[dict]]:
    """Load conversational Japanese clips + any naturally occurring JA-EN clips from ReazonSpeech."""
    api_url = f"https://huggingface.co/api/datasets/{REAZON_DATASET}/parquet"
    parquet_map = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
    urls = parquet_map["default"]["test"]

    conv_clips: list[dict] = []
    mixed_clips: list[dict] = []
    for shard_idx, url in enumerate(urls):
        local = _download_parquet(url, cache_dir / f"reazon_test_{shard_idx}.parquet")
        table = pq.read_table(local)
        cols = table.column_names
        text_col = "transcription" if "transcription" in cols else "text"
        rows = table.select(["audio", text_col]).to_pylist()
        stride = max(1, len(rows) // max(1, max_clips // len(urls)))
        for idx, row in enumerate(rows):
            ref = (row[text_col] or "").strip()
            if not ref:
                continue
            is_mixed = _has_mixed_ja_en(ref)
            need_conv = len(conv_clips) < max_clips and (idx % stride == 0)
            if not (need_conv or is_mixed):
                continue
            audio_blob = row["audio"]["bytes"]
            if not audio_blob:
                continue
            audio = _read_audio_16k(audio_blob)
            if len(audio) < RATE * 0.5 or len(audio) > RATE * 30:
                continue
            item = {
                "id": f"reazon_{shard_idx}_{idx}",
                "source": REAZON_DATASET,
                "ref": ref,
                "seconds": round(len(audio) / RATE, 2),
                "audio": audio,
            }
            if need_conv:
                conv_clips.append(item)
            if is_mixed:
                mixed_clips.append(item)
    return conv_clips, mixed_clips


def load_commonvoice_mixed_ja_en(cache_dir: Path, max_clips: int = 100) -> list[dict]:
    """Scan Common Voice 17.0 ja test shards for public clips with both Japanese & English words."""
    api_url = f"https://huggingface.co/api/datasets/{COMMONVOICE_DATASET}/parquet"
    parquet_map = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
    urls = parquet_map["ja"]["test"][:3]  # first 3 shards provide plenty of JA-EN clips

    mixed: list[dict] = []
    for shard_idx, url in enumerate(urls):
        if len(mixed) >= max_clips:
            break
        local = _download_parquet(url, cache_dir / f"cv17_ja_test_{shard_idx}.parquet")
        table = pq.read_table(local)
        cols = table.column_names
        text_col = "sentence" if "sentence" in cols else "transcription"
        rows = table.select(["audio", text_col]).to_pylist()
        for idx, row in enumerate(rows):
            if len(mixed) >= max_clips:
                break
            ref = (row[text_col] or "").strip()
            if not _has_mixed_ja_en(ref):
                continue
            audio_blob = row["audio"]["bytes"]
            if not audio_blob:
                continue
            audio = _read_audio_16k(audio_blob)
            if len(audio) < RATE * 0.5 or len(audio) > RATE * 30:
                continue
            mixed.append(
                {
                    "id": f"cv17_ja_{shard_idx}_{idx}",
                    "source": f"{COMMONVOICE_DATASET} (ja/test)",
                    "ref": ref,
                    "seconds": round(len(audio) / RATE, 2),
                    "audio": audio,
                }
            )
    return mixed


def decode_offline(rec: sherpa_onnx.OfflineRecognizer, audio: np.ndarray) -> str:
    texts = []
    for part in measure.segments(audio, measure.MAX_SEGMENT_SECONDS):
        stream = rec.create_stream()
        stream.accept_waveform(RATE, part)
        rec.decode_stream(stream)
        texts.append(stream.result.text.strip())
    return " ".join(t for t in texts if t).strip()


def score_clips(clips: list[dict], hyps: list[str]) -> dict:
    norm = BasicTextNormalizer()
    refs = [c["ref"] for c in clips]
    cer, scored_n = measure.score("ja", refs, hyps)

    # Also score mixed-script English/Latin token recall & exact match on clips with English tokens
    en_ref_total = 0
    en_ref_hit = 0
    latin_char_refs: list[str] = []
    latin_char_hyps: list[str] = []
    for ref, hyp in zip(refs, hyps, strict=True):
        ref_nfkc = unicodedata.normalize("NFKC", norm(ref))
        hyp_nfkc = unicodedata.normalize("NFKC", norm(hyp))
        ref_words = [w.lower() for w in EN_WORD_RE.findall(ref_nfkc)]
        if not ref_words:
            continue
        hyp_words = {w.lower() for w in EN_WORD_RE.findall(hyp_nfkc)}
        en_ref_total += len(ref_words)
        en_ref_hit += sum(1 for w in ref_words if w in hyp_words)
        latin_char_refs.append(" ".join(ref_words))
        latin_char_hyps.append(" ".join(w.lower() for w in EN_WORD_RE.findall(hyp_nfkc)))

    out: dict = {
        "clips": scored_n,
        "audioSeconds": round(sum(c["seconds"] for c in clips), 1),
        "cerPercent": cer,
    }
    if en_ref_total > 0:
        out["englishWordCount"] = en_ref_total
        out["englishWordRecallPercent"] = round(100.0 * en_ref_hit / en_ref_total, 2)
        out["englishSpanCerPercent"] = round(jiwer.cer(latin_char_refs, latin_char_hyps) * 100, 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("granite_package_dir", type=Path)
    parser.add_argument("out_json", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/granite-ja-cache"))
    parser.add_argument("--conv-limit", type=int, default=150)
    parser.add_argument("--mixed-limit", type=int, default=100)
    args = parser.parse_args()

    conv_clips, reazon_mixed = load_reazonspeech_conversational(args.cache_dir, args.conv_limit)
    cv_mixed = load_commonvoice_mixed_ja_en(
        args.cache_dir, max(0, args.mixed_limit - len(reazon_mixed))
    )
    mixed_clips = (reazon_mixed + cv_mixed)[: args.mixed_limit]
    print(
        f"Loaded {len(conv_clips)} conversational JA clips and {len(mixed_clips)} JA-EN mixed clips "
        f"(reazon_mixed={len(reazon_mixed)}, cv17_mixed={len(cv_mixed)})",
        flush=True,
    )

    datasets = {
        "conversational_ja": conv_clips,
        "code_switched_ja_en": mixed_clips,
    }

    models_out: dict[str, dict] = {}

    # 1. Granite TurboCTC (omnilingual_ctc)
    granite_rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(args.granite_package_dir / "model.int8.onnx"),
        tokens=str(args.granite_package_dir / "tokens.txt"),
        num_threads=measure.THREADS,
    )
    models_out["granite-speech-5.0-470m-turboctc"] = {}
    for ds_name, clips in datasets.items():
        hyps = [decode_offline(granite_rec, c["audio"]) for c in clips]
        res = score_clips(clips, hyps)
        models_out["granite-speech-5.0-470m-turboctc"][ds_name] = res
        print(f"granite {ds_name}: {res}", flush=True)
    del granite_rec

    # 2. sensevoice-small (catalog baseline)
    sv_entry = measure.entry("sensevoice-small")
    sv_dir = measure.fetch_model(sv_entry)
    sv_rec = measure.offline(sv_entry, sv_dir, "ja")
    models_out["sensevoice-small"] = {}
    for ds_name, clips in datasets.items():
        hyps = [decode_offline(sv_rec, c["audio"]) for c in clips]
        res = score_clips(clips, hyps)
        models_out["sensevoice-small"][ds_name] = res
        print(f"sensevoice-small {ds_name}: {res}", flush=True)
    del sv_rec

    payload = {
        "measuredOn": time.strftime("%Y-%m-%d"),
        "sherpaOnnx": sherpa_onnx.__version__,
        "graniteModelSha256": sha256_file(args.granite_package_dir / "model.int8.onnx"),
        "datasets": {
            "conversational_ja": {
                "source": REAZON_DATASET,
                "clips": len(conv_clips),
            },
            "code_switched_ja_en": {
                "sources": [REAZON_DATASET]
                if len(reazon_mixed) >= len(mixed_clips)
                else [REAZON_DATASET, f"{COMMONVOICE_DATASET} (ja/test)"],
                "reazonClips": min(len(reazon_mixed), len(mixed_clips)),
                "commonVoiceClips": max(0, len(mixed_clips) - len(reazon_mixed)),
                "clips": len(mixed_clips),
            },
        },
        "models": models_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
