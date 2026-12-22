#!/usr/bin/env python3
"""Host OnlineRecognizer streaming hotwords benchmark for ScribeKey's live transducer models.

Evaluates both Nemotron models, Parakeet Unified Live, and Zipformer Live in
single-thread streaming chunk mode (``LIVE_SHERPA_NUM_THREADS = 1``) mirroring
``RuntimeSherpaOnnxProviderFactory.kt`` and ``SpeechHotwords.kt``:

- Feeds 560 ms chunks for NeMo transducers and 320 ms chunks for ``zipformer-en-live``,
  decoding after every chunk and timing each chunk decode call, followed by 800 ms tail silence.
- Reuses the 68 sentences x 5 Piper voices (340 clips) and 117-term Dictionary from
  ``bench/asr/entities/cases.py``, including the 10 control sentences with no target term.
- Adds 40 silence and low-level room-tone clips (>= 3 s each) to detect phantom hotword
  insertions when nobody speaks.
- Sweeps ``greedy_search`` (baseline, 0 hotwords) and ``modified_beam_search`` at 0, 20, and 100
  hotwords (``MAX_SPEECH_HOTWORDS = 100``, ``hotwords_score = 1.5``), uppercasing hotwords for
  ``zipformer-en-live``.
- Verifies ``assets/bpe-vocab/<model_id>/bpe.vocab`` matches ``tokens.txt`` piece-for-piece
  (mirroring ``vocabularyMatchesTokens`` in ``SpeechHotwords.kt``) and exits non-zero on mismatch
  or missing model artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
import unicodedata
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "catalog" / "speech.yaml"
BPE_VOCAB_DIR = REPO_ROOT / "assets" / "bpe-vocab"
ENTITIES_DIR = REPO_ROOT / "bench" / "asr" / "entities"

if str(ENTITIES_DIR) not in sys.path:
    sys.path.insert(0, str(ENTITIES_DIR))
import cases as entity_cases

# Constants mirrored from RuntimeSherpaOnnxProviderFactory.kt, SpeechHotwords.kt,
# SherpaOnnxOnlineTranscriptionProvider.kt, HotwordRepeats.kt, and OnlineTailPaddingCatalogTest.kt.
LIVE_SHERPA_NUM_THREADS = 1
SAMPLE_RATE = 16_000
ONLINE_TAIL_PADDING_MS = 800
HOTWORDS_SCORE = 1.5
MAX_SPEECH_HOTWORDS = 100
HOTWORD_SEPARATOR = "/"
BLANK_TOKEN = "<blk>"
PEAK_LEVEL = 0.5
FRAME_ROUNDING_SECONDS = 0.001

DEFAULT_MODELS: tuple[str, ...] = (
    "nemotron-3.5-0.6b-560ms",
    "nemotron-en-0.6b",
    "zipformer-en-live",
    "parakeet-unified-0.6b-streaming-560ms",
)
DEFAULT_HOTWORD_COUNTS: tuple[int, ...] = (0, 20, 100)

# sherpa-onnx 2.0.2 dispatches the buffered preview to its greedy-only recognizer.
GREEDY_ONLY_MODELS = {"parakeet-unified-0.6b-streaming-560ms"}

FEATURE_DIM: dict[str, int] = {
    "nemo_transducer": 128,
    "zipformer_transducer": 80,
}
FRAME_SECONDS: dict[str, float] = {
    "nemo_transducer": 0.08,
    "zipformer_transducer": 0.04,
}
KNOWN_CHUNK_MS: dict[str, int] = {
    # Exported with --decode-chunk-len 32 (10 ms frame hop -> 320 ms).
    "zipformer-en-live": 320,
}

PIPER_VOICES: tuple[tuple[str, int], ...] = (
    ("libritts-0", 0),
    ("libritts-100", 100),
    ("libritts-200", 200),
    ("libritts-300", 300),
    ("libritts-400", 400),
)
PIPER_HF_REPO = "rhasspy/piper-voices"
PIPER_ONNX_FILE = "en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx"
PIPER_JSON_FILE = "en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json"

SILENCE_DURATIONS_S: tuple[int, ...] = (3, 4, 5, 6, 8)
SILENCE_RNG_SEED = 20261222
ROOM_TONE_STD = 1e-3  # ~ -60 dBFS low-level room tone

_CHUNK_RE = re.compile(r"(\d+)\s*ms")
_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Catalog, vocabulary, and hotword helpers (mirroring Kotlin production code)
# ---------------------------------------------------------------------------


def load_catalog_models(catalog_path: Path = CATALOG_PATH) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    return {m["id"]: m for m in data["models"]}


def resolve_chunk_ms(model_spec: dict[str, Any]) -> int:
    """Resolve streaming chunk size in ms from catalog metadata or KNOWN_CHUNK_MS."""
    model_id = model_spec["id"]
    if model_id in KNOWN_CHUNK_MS:
        return KNOWN_CHUNK_MS[model_id]
    variant = model_spec.get("provenance", {}).get("exportVariant", "")
    match = _CHUNK_RE.search(variant)
    if match:
        return int(match.group(1))
    arch = model_spec.get("info", {}).get("architecture", "")
    match = _CHUNK_RE.search(arch)
    if match:
        return int(match.group(1))
    raise ValueError(
        f"{model_id}: unable to resolve streaming chunk size from provenance.exportVariant "
        "or KNOWN_CHUNK_MS"
    )


def _is_disambiguation_token(token: str) -> bool:
    return len(token) > 1 and token[0] == "#" and token[1:].isdigit()


def vocabulary_matches_tokens(vocabulary: str, tokens: str) -> bool:
    """Mirror SpeechHotwords.kt::vocabularyMatchesTokens."""
    pieces = [
        line.split("\t", 1)[0]
        for line in vocabulary.splitlines()
        if line and line.split("\t", 1)[0] != BLANK_TOKEN
    ]
    model_tokens = [
        line.rsplit(" ", 1)[0]
        for line in tokens.splitlines()
        if line
        and line.rsplit(" ", 1)[0] != BLANK_TOKEN
        and not _is_disambiguation_token(line.rsplit(" ", 1)[0])
    ]
    return bool(pieces) and pieces == model_tokens


def bpe_vocab_path_for_model(model_id: str, vocab_root: Path = BPE_VOCAB_DIR) -> Path:
    if model_id in {"nemotron-en-0.6b", "parakeet-unified-0.6b-streaming-560ms"}:
        model_id = "parakeet-unified-0.6b"
    return vocab_root / model_id / "bpe.vocab"


def verify_model_artifacts(
    model_spec: dict[str, Any],
    model_dir: Path,
    vocab_path: Path,
) -> None:
    """Verify required ONNX/token artifacts exist and bpe.vocab matches tokens.txt."""
    model_id = model_spec["id"]
    required_names = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
    missing = [name for name in required_names if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{model_id}: missing required model artifact(s) in {model_dir}: {', '.join(missing)}"
        )
    if not vocab_path.is_file():
        raise FileNotFoundError(f"{model_id}: missing bpe.vocab at {vocab_path}")

    tokens_text = (model_dir / "tokens.txt").read_text(encoding="utf-8")
    vocab_text = vocab_path.read_text(encoding="utf-8")
    if not vocabulary_matches_tokens(vocab_text, tokens_text):
        raise ValueError(
            f"{model_id}: bpe.vocab ({vocab_path}) does not match {model_dir / 'tokens.txt'}"
        )


def speech_hotwords(
    hints: list[str],
    *,
    uppercase: bool = False,
    max_hotwords: int = MAX_SPEECH_HOTWORDS,
) -> str:
    """Mirror SpeechHotwords.kt::speechHotwords and Zipformer uppercasing."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for hint in hints:
        norm = _WHITESPACE_RE.sub(" ", hint.replace(HOTWORD_SEPARATOR, " ")).strip()
        if not norm:
            continue
        low = norm.lower()
        if low in seen:
            continue
        seen.add(low)
        cleaned.append(norm.upper() if uppercase else norm)
        if len(cleaned) >= max_hotwords:
            break
    return HOTWORD_SEPARATOR.join(cleaned)


def select_hotwords_for_clip(
    clip_id: str,
    clip_terms: list[str],
    count: int,
    dictionary: list[str] | None = None,
) -> list[str]:
    """Deterministically build a list of `count` hotwords including `clip_terms`."""
    if count <= 0:
        return []
    vocab = list(dictionary if dictionary is not None else entity_cases.DICTIONARY)
    target_seen = {t.lower() for t in clip_terms}
    others = [term for term in vocab if term.lower() not in target_seen]
    rng = random.Random(f"hotwords:{clip_id}:{count}")
    needed = max(0, min(count, MAX_SPEECH_HOTWORDS) - len(clip_terms))
    sampled = rng.sample(others, min(needed, len(others)))
    return list(clip_terms) + sampled


# ---------------------------------------------------------------------------
# Scoring, repetition, hallucination, and WER metrics
# ---------------------------------------------------------------------------


def entity_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]", "", stripped)


def text_spans(text: str, max_ngram: int = 4) -> set[str]:
    words = [entity_key(w) for w in re.split(r"[\s\-/]+", text)]
    words = [w for w in words if w]
    return {
        "".join(words[i:j])
        for i in range(len(words))
        for j in range(i + 1, min(i + max_ngram + 1, len(words) + 1))
    }


def count_entity_hits(hyp: str, terms: list[str]) -> int:
    if not terms:
        return 0
    hyp_spans = text_spans(hyp)
    return sum(1 for term in terms if entity_key(term) in hyp_spans)


def matched_hotwords(hyp: str, hotword_list: list[str]) -> list[str]:
    if not hotword_list or not hyp.strip():
        return []
    hyp_spans = text_spans(hyp)
    return [hw for hw in hotword_list if entity_key(hw) and entity_key(hw) in hyp_spans]


def count_unsaid_hotwords(hyp: str, active_hotwords: list[str], target_terms: list[str]) -> int:
    if not active_hotwords or not hyp.strip():
        return 0
    target_keys = {entity_key(t) for t in target_terms}
    hyp_spans = text_spans(hyp)
    return sum(
        1
        for hw in active_hotwords
        if entity_key(hw) and entity_key(hw) not in target_keys and entity_key(hw) in hyp_spans
    )


def _word_keys(text: str) -> list[str]:
    return [entity_key(w) for w in re.split(r"[\s\-/]+", text) if entity_key(w)]


def _has_consecutive_phrase(words: list[str], phrase: list[str]) -> bool:
    plen = len(phrase)
    if plen == 0 or len(words) < 2 * plen:
        return False
    for idx in range(len(words) - 2 * plen + 1):
        if words[idx : idx + plen] == phrase and words[idx + plen : idx + 2 * plen] == phrase:
            return True
    return False


def detect_repeated_phrases(hyp: str, ref: str, phrases: list[str]) -> list[str]:
    """Return phrases consecutively repeated in `hyp` that are not repeated in `ref`."""
    hyp_words = _word_keys(hyp)
    ref_words = _word_keys(ref)
    if len(hyp_words) < 2 or not phrases:
        return []
    found: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for phrase in phrases:
        pkeys = _word_keys(phrase)
        if not pkeys:
            continue
        ptup = tuple(pkeys)
        if ptup in seen:
            continue
        seen.add(ptup)
        if _has_consecutive_phrase(hyp_words, pkeys) and not _has_consecutive_phrase(
            ref_words, pkeys
        ):
            found.append(phrase)
    return found


def detect_repeated_words(hyp: str, ref: str) -> list[str]:
    """Return any consecutive repeated words in `hyp` not consecutively repeated in `ref`."""
    hyp_words = _word_keys(hyp)
    ref_words = _word_keys(ref)
    ref_doubles = {
        ref_words[i] for i in range(len(ref_words) - 1) if ref_words[i] == ref_words[i + 1]
    }
    repeated: list[str] = []
    for i in range(len(hyp_words) - 1):
        if hyp_words[i] == hyp_words[i + 1] and hyp_words[i] not in ref_doubles:
            repeated.append(hyp_words[i])
    return repeated


def detect_same_frame_hotword_repeats(
    tokens: list[str],
    timestamps: list[float],
    hotwords: str,
    frame_seconds: float = 0.08,
) -> int:
    """Count same-frame repeated hotword copies, mirroring HotwordRepeats.kt."""
    if not tokens or not hotwords or len(timestamps) != len(tokens):
        return 0
    if not any(t > 0.0 for t in timestamps):
        return 0
    for idx, ts in enumerate(timestamps):
        if not math.isfinite(ts) or ts < 0.0:
            return 0
        frames = ts / frame_seconds
        if abs(frames - round(frames)) * frame_seconds > FRAME_ROUNDING_SECONDS:
            return 0
        if idx > 0 and ts < timestamps[idx - 1]:
            return 0

    phrases: list[list[str]] = []
    seen_phrases: set[tuple[str, ...]] = set()
    for hw in hotwords.split(HOTWORD_SEPARATOR):
        p = [entity_key(w) for w in hw.split() if entity_key(w)]
        if p and tuple(p) not in seen_phrases:
            seen_phrases.add(tuple(p))
            phrases.append(p)
    phrases.sort(key=len, reverse=True)
    if not phrases:
        return 0

    starts = [i for i, tok in enumerate(tokens) if i == 0 or tok.startswith(" ")]
    words: list[tuple[int, str]] = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(tokens)
        words.append((start, entity_key("".join(tokens[start:end]))))

    repeat_copies = 0
    idx = 0
    while idx < len(words):
        matched_phrase = None
        for p in phrases:
            if idx + len(p) <= len(words) and all(
                words[idx + offset][1] == p[offset] for offset in range(len(p))
            ):
                matched_phrase = p
                break
        if matched_phrase is None:
            idx += 1
            continue
        first_ts = timestamps[words[idx][0]]
        copies = 1
        nxt = idx + len(matched_phrase)
        while (
            nxt + len(matched_phrase) <= len(words)
            and all(
                words[nxt + offset][1] == matched_phrase[offset]
                for offset in range(len(matched_phrase))
            )
            and abs(timestamps[words[nxt][0]] - first_ts) <= FRAME_ROUNDING_SECONDS
        ):
            copies += 1
            nxt += len(matched_phrase)
        if copies > 1:
            repeat_copies += copies - 1
        idx += len(matched_phrase) * copies
    return repeat_copies


_NORMALIZER_CACHE: Any = None


def normalize_english(text: str) -> str:
    global _NORMALIZER_CACHE
    if _NORMALIZER_CACHE is None:
        try:
            from whisper_normalizer.english import EnglishTextNormalizer

            _NORMALIZER_CACHE = EnglishTextNormalizer()
        except ImportError:
            _NORMALIZER_CACHE = False
    if _NORMALIZER_CACHE:
        return str(_NORMALIZER_CACHE(text))
    cleaned = re.sub(r"[^\w\s']", " ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _levenshtein_words(ref_words: list[str], hyp_words: list[str]) -> int:
    if not ref_words:
        return len(hyp_words)
    if not hyp_words:
        return len(ref_words)
    prev = list(range(len(hyp_words) + 1))
    for i, rw in enumerate(ref_words, start=1):
        curr = [i] + [0] * len(hyp_words)
        for j, hw in enumerate(hyp_words, start=1):
            cost = 0 if rw == hw else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_wer_stats(refs: list[str], hyps: list[str]) -> tuple[float, int, int]:
    """Return (wer_percent, total_errors, total_ref_words)."""
    total_errors = 0
    total_words = 0
    try:
        import jiwer
    except ImportError:
        jiwer = None

    for ref_raw, hyp_raw in zip(refs, hyps, strict=True):
        ref = normalize_english(ref_raw)
        hyp = normalize_english(hyp_raw)
        ref_words = ref.split()
        if not ref_words:
            continue
        total_words += len(ref_words)
        if jiwer is not None:
            measures = jiwer.process_words(ref, hyp or "")
            total_errors += int(measures.substitutions + measures.deletions + measures.insertions)
        else:
            total_errors += _levenshtein_words(ref_words, hyp.split())
    wer_pct = (total_errors / total_words * 100.0) if total_words > 0 else 0.0
    return round(wer_pct, 2), total_errors, total_words


def percentile_ms(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


def summarize_condition(
    *,
    model_id: str,
    chunk_ms: int,
    decoding_method: str,
    hotword_count: int,
    entity_rows: list[dict[str, Any]],
    silence_rows: list[dict[str, Any]],
    greedy_baseline: dict[str, Any] | None = None,
    blank_penalty: float = 0.0,
    max_active_paths: int = 4,
    hotwords_score: float = HOTWORDS_SCORE,
) -> dict[str, Any]:
    """Compute all summary metrics and pass/fail flags for one (model, method, hotword_count)."""
    all_chunk_ms: list[float] = []
    for row in entity_rows + silence_rows:
        active = row.get("activeChunkDecodeMs")
        all_chunk_ms.extend(active if active is not None else row["chunkDecodeMs"])

    total_audio_s = sum(r["seconds"] for r in entity_rows) + sum(r["seconds"] for r in silence_rows)
    total_decode_s = sum(r["totalDecodeSeconds"] for r in entity_rows) + sum(
        r["totalDecodeSeconds"] for r in silence_rows
    )
    rtf = total_decode_s / max(total_audio_s, 1e-6)
    rtfx = total_audio_s / max(total_decode_s, 1e-6)

    target_rows = [r for r in entity_rows if r["terms"]]
    control_rows = [r for r in entity_rows if not r["terms"]]

    total_entities = sum(len(r["terms"]) for r in target_rows)
    matched_entities = sum(r["entityHits"] for r in target_rows)
    entity_recall_pct = round(matched_entities / max(total_entities, 1) * 100.0, 2)

    overall_wer_pct, overall_errs, overall_words = compute_wer_stats(
        [r["ref"] for r in entity_rows], [r["hyp"] for r in entity_rows]
    )
    control_wer_pct, control_errs, control_words = compute_wer_stats(
        [r["ref"] for r in control_rows], [r["hyp"] for r in control_rows]
    )

    unsaid_hotword_insertions = sum(r["unsaidHotwordInsertions"] for r in entity_rows)
    control_hotword_insertions = sum(r["unsaidHotwordInsertions"] for r in control_rows)

    repeated_hotword_clips = sum(1 for r in entity_rows if r["repeatedHotwords"])
    repeated_hotword_occurrences = sum(len(r["repeatedHotwords"]) for r in entity_rows)
    same_frame_repeat_copies = sum(r["sameFrameHotwordRepeats"] for r in entity_rows)
    repeated_word_clips = sum(1 for r in entity_rows if r["repeatedWords"])

    n_entity_clips = max(len(entity_rows), 1)
    repeated_hotword_rate_pct = round(repeated_hotword_clips / n_entity_clips * 100.0, 2)
    repeated_word_rate_pct = round(repeated_word_clips / n_entity_clips * 100.0, 2)

    n_silence = max(len(silence_rows), 1)
    silence_nonempty_clips = sum(1 for r in silence_rows if r["hyp"].strip())
    silence_hotword_clips = sum(1 for r in silence_rows if r["hallucinatedHotwords"])
    silence_hallucination_rate_pct = round(silence_nonempty_clips / n_silence * 100.0, 2)
    silence_hotword_rate_pct = round(silence_hotword_clips / n_silence * 100.0, 2)

    median_chunk_ms = percentile_ms(all_chunk_ms, 50)
    p95_chunk_ms = percentile_ms(all_chunk_ms, 95)
    max_chunk_ms = round(max(all_chunk_ms), 2) if all_chunk_ms else 0.0

    if greedy_baseline is not None:
        non_target_wer_delta_pp = round(control_wer_pct - greedy_baseline["controlWerPercent"], 2)
        overall_wer_delta_pp = round(overall_wer_pct - greedy_baseline["overallWerPercent"], 2)
        baseline_repeated_hotword_clips = greedy_baseline["repeatedHotwordClips"]
    else:
        non_target_wer_delta_pp = 0.0
        overall_wer_delta_pp = 0.0
        baseline_repeated_hotword_clips = repeated_hotword_clips

    flags: list[str] = []
    if p95_chunk_ms >= chunk_ms:
        flags.append(f"p95_chunk_ms({p95_chunk_ms})>={chunk_ms}")
    if greedy_baseline is not None:
        baseline_silence = greedy_baseline["silenceNonEmptyClips"]
        if silence_nonempty_clips > baseline_silence:
            flags.append(f"silence_with_text({silence_nonempty_clips}>{baseline_silence})")
        if hotword_count > 0:
            recall_gain = round(entity_recall_pct - greedy_baseline["entityRecallPercent"], 2)
            if recall_gain < 5.0:
                flags.append(f"recall_gain({recall_gain}<5pp)")
            if non_target_wer_delta_pp > 0.5:
                flags.append(f"control_wer_delta({non_target_wer_delta_pp}>0.5pp)")
    if silence_hotword_clips > 0:
        flags.append(f"silence_hotword_hallucinations({silence_hotword_clips})")
    if repeated_hotword_clips > baseline_repeated_hotword_clips:
        flags.append(
            f"repeated_hotwords({repeated_hotword_clips}>{baseline_repeated_hotword_clips})"
        )

    return {
        "model": model_id,
        "chunkMs": chunk_ms,
        "decodingMethod": decoding_method,
        "hotwordCount": hotword_count,
        "blankPenalty": blank_penalty,
        "maxActivePaths": max_active_paths,
        "hotwordsScore": hotwords_score if decoding_method == "modified_beam_search" else None,
        "entityClips": len(entity_rows),
        "controlClips": len(control_rows),
        "silenceClips": len(silence_rows),
        "totalChunks": len(all_chunk_ms),
        "audioSeconds": round(total_audio_s, 2),
        "decodeSeconds": round(total_decode_s, 2),
        "chunkLatencyMs": {
            "median": median_chunk_ms,
            "p95": p95_chunk_ms,
            "max": max_chunk_ms,
        },
        "rtf": round(rtf, 4),
        "rtfx": round(rtfx, 2),
        "entityRecallPercent": entity_recall_pct,
        "entityHits": matched_entities,
        "entityTotal": total_entities,
        "overallWerPercent": overall_wer_pct,
        "overallWerDeltaPp": overall_wer_delta_pp,
        "overallWordErrors": overall_errs,
        "overallRefWords": overall_words,
        "controlWerPercent": control_wer_pct,
        "nonTargetWerDeltaPp": non_target_wer_delta_pp,
        "controlWordErrors": control_errs,
        "controlRefWords": control_words,
        "unsaidHotwordInsertions": unsaid_hotword_insertions,
        "controlHotwordInsertions": control_hotword_insertions,
        "silenceNonEmptyClips": silence_nonempty_clips,
        "silenceHallucinationRatePercent": silence_hallucination_rate_pct,
        "silenceHotwordClips": silence_hotword_clips,
        "silenceHotwordRatePercent": silence_hotword_rate_pct,
        "repeatedHotwordClips": repeated_hotword_clips,
        "repeatedHotwordOccurrences": repeated_hotword_occurrences,
        "repeatedHotwordRatePercent": repeated_hotword_rate_pct,
        "sameFrameHotwordRepeats": same_frame_repeat_copies,
        "repeatedWordClips": repeated_word_clips,
        "repeatedWordRatePercent": repeated_word_rate_pct,
        "flags": flags,
        "status": "FAIL" if flags else "PASS",
    }


def diff_against_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Compare current run summary against a saved baseline JSON."""
    base_index = {
        (row["model"], row["decodingMethod"], row["hotwordCount"]): row
        for row in baseline.get("results", [])
    }
    diffs: list[dict[str, Any]] = []
    for row in current.get("results", []):
        key = (row["model"], row["decodingMethod"], row["hotwordCount"])
        prev = base_index.get(key)
        if prev is None or "chunkLatencyMs" not in row or "chunkLatencyMs" not in prev:
            continue
        diffs.append(
            {
                "model": row["model"],
                "decodingMethod": row["decodingMethod"],
                "hotwordCount": row["hotwordCount"],
                "p95ChunkMsDelta": round(
                    row["chunkLatencyMs"]["p95"] - prev["chunkLatencyMs"]["p95"], 2
                ),
                "rtfDelta": round(row["rtf"] - prev["rtf"], 4),
                "entityRecallDeltaPp": round(
                    row["entityRecallPercent"] - prev["entityRecallPercent"], 2
                ),
                "nonTargetWerDeltaDiffPp": round(
                    row["nonTargetWerDeltaPp"] - prev["nonTargetWerDeltaPp"], 2
                ),
                "silenceHotwordClipsDelta": row["silenceHotwordClips"]
                - prev["silenceHotwordClips"],
                "repeatedHotwordClipsDelta": row["repeatedHotwordClips"]
                - prev["repeatedHotwordClips"],
            }
        )
    return {"baselineGeneratedAt": baseline.get("generatedAt"), "entries": diffs}


def render_markdown_report(
    summary: dict[str, Any],
    baseline_diff: dict[str, Any] | None = None,
) -> str:
    env = summary["environment"]
    lines = [
        "# Host `OnlineRecognizer` Streaming Hotwords Benchmark",
        "",
        f"- **Generated at**: `{summary['generatedAt']}`",
        f"- **sherpa-onnx**: `{env['sherpaOnnx']}` (`num_threads={LIVE_SHERPA_NUM_THREADS}`, `provider=cpu`)",
        f"- **Host**: `{env['platform']}` (`{env['cpu']}`)",
        (
            f"- **Dataset**: `{summary['dataset']['entityClips']}` Piper entity clips "
            f"(`{summary['dataset']['targetClips']}` entity-bearing + `{summary['dataset']['controlClips']}` control) "
            f"+ `{summary['dataset']['silenceClips']}` silence/room-tone clips (>= 3 s)"
        ),
        "",
        "> **Note:** Host CPU latency is a relative screening signal for comparing decoding methods",
        "> and hotword list sizes, not a substitute for Android 4 GB and 6 GB phone budgets.",
        "",
        "## Summary Table",
        "",
        "| Model | Chunk | Method | Hotwords | Blank / Paths / Score | Chunk Med / p95 / Max (ms) | RTF (RTFx) | Entity Recall | Control WER (Δ vs greedy) | Silence Halluc. (HW / Any) | Repeat HW (Same-Frame) | Repeat Word | Status |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in summary["results"]:
        if "chunkLatencyMs" not in r:
            flags = ", ".join(r["flags"])
            lines.append(
                f"| `{r['model']}` | {r['chunkMs']} ms | `{r['decodingMethod']}` "
                f"| {r['hotwordCount']} | — | — | — | — | — | — | — | — "
                f"| {r['status']} ({flags}) |"
            )
            continue
        lat = r["chunkLatencyMs"]
        delta_str = f"{r['nonTargetWerDeltaPp']:+.2f} pp"
        flags_str = "PASS" if r["status"] == "PASS" else f"FAIL ({', '.join(r['flags'])})"
        lines.append(
            f"| `{r['model']}` | {r['chunkMs']} ms | `{r['decodingMethod']}` | {r['hotwordCount']} "
            f"| {r['blankPenalty']} / {r['maxActivePaths']} / {r['hotwordsScore']} "
            f"| {lat['median']:.1f} / {lat['p95']:.1f} / {lat['max']:.1f} "
            f"| {r['rtf']:.3f} ({r['rtfx']:.1f}x) "
            f"| {r['entityRecallPercent']:.2f}% ({r['entityHits']}/{r['entityTotal']}) "
            f"| {r['controlWerPercent']:.2f}% ({delta_str}) "
            f"| {r['silenceHotwordClips']}/{r['silenceClips']} ({r['silenceNonEmptyClips']}/{r['silenceClips']}) "
            f"| {r['repeatedHotwordRatePercent']:.2f}% ({r['repeatedHotwordClips']}, sf={r['sameFrameHotwordRepeats']}) "
            f"| {r['repeatedWordRatePercent']:.2f}% "
            f"| {flags_str} |"
        )

    lines.extend(
        [
            "",
            "## Guardrail Thresholds",
            "",
            "- **Chunk latency**: FAIL if `p95 chunk decode time >= chunk duration` (560 ms for NeMo transducers, 320 ms for Zipformer).",
            "- **Silence hallucinations**: FAIL if a silence clip emits a listed hotword or more clips emit text than with greedy.",
            "- **Hint benefit**: FAIL for a hinted run with recall gain below 5 points or control WER more than 0.5 points above greedy.",
            "- **Repeated hotwords**: FAIL if consecutive repeated spoken hotword clips exceed the model's `greedy_search` baseline.",
            "",
        ]
    )

    if baseline_diff and baseline_diff.get("entries"):
        lines.extend(
            [
                "## Diff vs Saved Baseline",
                "",
                "| Model | Method | Hotwords | p95 Chunk Δ (ms) | RTF Δ | Entity Recall Δ | Non-Target WER Δ | Silence HW Δ | Repeat HW Δ |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for d in baseline_diff["entries"]:
            lines.append(
                f"| `{d['model']}` | `{d['decodingMethod']}` | {d['hotwordCount']} "
                f"| {d['p95ChunkMsDelta']:+.2f} | {d['rtfDelta']:+.4f} "
                f"| {d['entityRecallDeltaPp']:+.2f} pp | {d['nonTargetWerDeltaDiffPp']:+.2f} pp "
                f"| {d['silenceHotwordClipsDelta']:+d} | {d['repeatedHotwordClipsDelta']:+d} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Artifact download, Piper synthesis, silence generation, and streaming decode
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model_files(
    model_spec: dict[str, Any],
    models_dir: Path,
    *,
    allow_download: bool,
) -> Path:
    """Download required model files from catalog/speech.yaml if absent and verify SHA-256."""
    model_id = model_spec["id"]
    folder = models_dir / model_id
    required_names = {"encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"}
    if allow_download:
        folder.mkdir(parents=True, exist_ok=True)
    for file_entry in model_spec["files"]:
        name = file_entry["name"]
        if name not in required_names:
            continue
        dest = folder / name
        expected_size = file_entry["sizeBytes"]
        expected_sha = file_entry["sha256"]
        if not dest.is_file() or dest.stat().st_size != expected_size:
            if not allow_download:
                raise FileNotFoundError(
                    f"{model_id}: missing or incomplete artifact {dest} (--no-download set)"
                )
            urls = [file_entry["downloadUrl"], *file_entry.get("downloadUrls", [])]
            last_err: Exception | None = None
            for url in urls:
                try:
                    print(f"[{model_id}] downloading {name} from {url}", flush=True)
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    urllib.request.urlretrieve(url, tmp)
                    tmp.replace(dest)
                    last_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
            if last_err is not None:
                raise RuntimeError(
                    f"{model_id}: failed downloading {name}: {last_err}"
                ) from last_err
        digest = _sha256_file(dest)
        if digest != expected_sha:
            raise ValueError(f"{model_id}/{name}: sha256 {digest} != catalog {expected_sha}")
    return folder


def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    import numpy as np

    if src_rate == dst_rate:
        return audio.astype(np.float32)
    dst_len = round(len(audio) * dst_rate / src_rate)
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def ensure_entity_clips(
    entities_dir: Path,
    cache_dir: Path,
    *,
    allow_download: bool,
) -> list[dict[str, Any]]:
    """Load or render the 340-clip Piper entity dataset (68 sentences x 5 voices)."""
    jsonl_path = entities_dir / "entities.jsonl"
    expected_count = len(PIPER_VOICES) * len(entity_cases.SENTENCES)
    if jsonl_path.is_file():
        rows = [
            json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line
        ]
        if len(rows) == expected_count and all(Path(r["wav"]).is_file() for r in rows):
            return rows

    if not allow_download:
        raise FileNotFoundError(
            f"Pre-rendered entity clips not found at {jsonl_path} (--no-download set)"
        )

    import numpy as np
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from piper_tts import PiperVoice, SynthesisConfig

    hf_cache = cache_dir / "hf"
    onnx_path = hf_hub_download(PIPER_HF_REPO, PIPER_ONNX_FILE, cache_dir=str(hf_cache))
    json_path = hf_hub_download(PIPER_HF_REPO, PIPER_JSON_FILE, cache_dir=str(hf_cache))
    voice = PiperVoice.load(onnx_path, config_path=json_path)

    wav_dir = entities_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(
        f"[dataset] rendering {expected_count} Piper entity clips into {entities_dir}...",
        flush=True,
    )
    with jsonl_path.open("w", encoding="utf-8") as f:
        for voice_name, sid in PIPER_VOICES:
            for idx, sentence in enumerate(entity_cases.SENTENCES):
                clip_id = f"{voice_name}-{idx:02d}"
                wav_path = wav_dir / f"{clip_id}.wav"
                chunks = list(
                    voice.synthesize(
                        entity_cases.spoken(sentence),
                        syn_config=SynthesisConfig(speaker_id=sid),
                    )
                )
                raw = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
                resampled = _resample_linear(raw, chunks[0].sample_rate, SAMPLE_RATE)
                peak = max(float(np.abs(resampled).max()), 1e-6)
                pad = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)  # 250 ms
                audio = np.concatenate([pad, resampled * (PEAK_LEVEL / peak), pad])
                sf.write(str(wav_path), audio, SAMPLE_RATE)
                row = {
                    "id": clip_id,
                    "voice": voice_name,
                    "sentence": idx,
                    "wav": str(wav_path),
                    "ref": entity_cases.reference(sentence),
                    "terms": entity_cases.terms(sentence),
                    "seconds": round(len(audio) / SAMPLE_RATE, 4),
                }
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def build_silence_clips(silence_dir: Path) -> list[dict[str, Any]]:
    """Build 40 deterministic silence and low-level room-tone clips (>= 3 s each)."""
    import numpy as np
    import soundfile as sf

    silence_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SILENCE_RNG_SEED)
    rows: list[dict[str, Any]] = []
    for dur_s in SILENCE_DURATIONS_S:
        n_samples = dur_s * SAMPLE_RATE
        for idx in range(2):
            cid = f"silence-zero-{dur_s}s-{idx}"
            wav_path = silence_dir / f"{cid}.wav"
            if not wav_path.is_file():
                sf.write(str(wav_path), np.zeros(n_samples, dtype=np.float32), SAMPLE_RATE)
            rows.append(
                {
                    "id": cid,
                    "kind": "digital_zero",
                    "wav": str(wav_path),
                    "ref": "",
                    "terms": [],
                    "seconds": float(dur_s),
                }
            )
        for idx in range(2):
            cid = f"silence-roomtone-{dur_s}s-{idx}"
            wav_path = silence_dir / f"{cid}.wav"
            noise = rng.normal(0.0, ROOM_TONE_STD, size=n_samples).astype(np.float32)
            if not wav_path.is_file():
                sf.write(str(wav_path), noise, SAMPLE_RATE)
            rows.append(
                {
                    "id": cid,
                    "kind": "room_tone",
                    "wav": str(wav_path),
                    "ref": "",
                    "terms": [],
                    "seconds": float(dur_s),
                }
            )
    # Keep the original clips and noise seeds, then add distinct low-level noise.
    for dur_s in SILENCE_DURATIONS_S:
        for idx, std in enumerate((0.0003, 0.001, 0.003, 0.01)):
            cid = f"silence-noise-{dur_s}s-{idx}"
            wav_path = silence_dir / f"{cid}.wav"
            noise = rng.normal(0.0, std, size=dur_s * SAMPLE_RATE)
            if not wav_path.is_file():
                sf.write(wav_path, noise, SAMPLE_RATE)
            rows.append(
                {
                    "id": cid,
                    "kind": "room_tone",
                    "wav": str(wav_path),
                    "ref": "",
                    "terms": [],
                    "seconds": float(dur_s),
                }
            )
    return rows


def build_online_recognizer(
    model_spec: dict[str, Any],
    model_dir: Path,
    *,
    decoding_method: str,
    bpe_vocab: Path | None,
    blank_penalty: float = 0.0,
    max_active_paths: int = 4,
    hotwords_score: float = HOTWORDS_SCORE,
) -> Any:
    """Construct sherpa_onnx.OnlineRecognizer matching RuntimeSherpaOnnxProviderFactory.kt."""
    import sherpa_onnx

    kind = model_spec["sherpaConfig"]["type"]
    kwargs: dict[str, Any] = {
        "encoder": str(model_dir / "encoder.int8.onnx"),
        "decoder": str(model_dir / "decoder.int8.onnx"),
        "joiner": str(model_dir / "joiner.int8.onnx"),
        "tokens": str(model_dir / "tokens.txt"),
        "num_threads": LIVE_SHERPA_NUM_THREADS,
        "sample_rate": SAMPLE_RATE,
        "feature_dim": FEATURE_DIM[kind],
        "dither": 0.0,
        "enable_endpoint_detection": False,
        "decoding_method": decoding_method,
        "provider": "cpu",
    }
    if kind == "nemo_transducer":
        kwargs["model_type"] = "nemo_transducer"
    if decoding_method == "modified_beam_search":
        assert bpe_vocab is not None
        kwargs["hotwords_score"] = hotwords_score
        kwargs["blank_penalty"] = blank_penalty
        kwargs["max_active_paths"] = max_active_paths
        kwargs["modeling_unit"] = "bpe"
        kwargs["bpe_vocab"] = str(bpe_vocab)
    return sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)


def stream_decode_clip(
    recognizer: Any,
    audio: np.ndarray,
    *,
    chunk_ms: int,
    hotwords: str,
) -> dict[str, Any]:
    """Stream audio in `chunk_ms` chunks, decoding and timing after every chunk."""
    import numpy as np

    stream = recognizer.create_stream(hotwords) if hotwords else recognizer.create_stream()
    chunk_samples = SAMPLE_RATE * chunk_ms // 1000
    tail_samples = SAMPLE_RATE * ONLINE_TAIL_PADDING_MS // 1000
    tail = np.zeros(tail_samples, dtype=np.float32)

    chunk_decode_ms: list[float] = []
    active_chunk_decode_ms: list[float] = []
    partials: list[str] = []
    t_clip_start = time.perf_counter()

    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        stream.accept_waveform(SAMPLE_RATE, chunk)
        decoded_any = False
        t0 = time.perf_counter()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
            decoded_any = True
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        chunk_decode_ms.append(dt_ms)
        if decoded_any:
            active_chunk_decode_ms.append(dt_ms)
        partials.append(recognizer.get_result(stream).strip())

    stream.accept_waveform(SAMPLE_RATE, tail)
    stream.input_finished()
    t_tail = time.perf_counter()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    tail_decode_ms = round((time.perf_counter() - t_tail) * 1000.0, 3)

    total_decode_s = time.perf_counter() - t_clip_start
    result_all = recognizer.get_result_all(stream)
    final_text = str(result_all.text).strip()
    tokens = list(result_all.tokens) if hasattr(result_all, "tokens") else []
    timestamps = (
        [float(t) for t in result_all.timestamps] if hasattr(result_all, "timestamps") else []
    )

    return {
        "hyp": final_text,
        "partials": partials,
        "chunkDecodeMs": chunk_decode_ms,
        "activeChunkDecodeMs": active_chunk_decode_ms,
        "tailDecodeMs": tail_decode_ms,
        "totalDecodeSeconds": round(total_decode_s, 4),
        "tokens": tokens,
        "timestamps": timestamps,
    }


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _load_saved_condition(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line]
    entity_rows = [r for r in rows if r.get("split") == "entity"]
    silence_rows = [r for r in rows if r.get("split") == "silence"]
    return entity_rows, silence_rows


def _parse_condition_filter(raw: list[str] | None) -> set[tuple[str, int]] | None:
    if not raw:
        return None
    allowed: set[tuple[str, int]] = set()
    for item in raw:
        method, hw_str = item.split(":", 1)
        allowed.add((method, int(hw_str)))
    return allowed


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    catalog = load_catalog_models(args.catalog)
    model_ids = args.models or list(DEFAULT_MODELS)
    hotword_counts = sorted(set(args.hotword_counts))
    condition_filter = _parse_condition_filter(getattr(args, "conditions", None))
    beam_options = {
        "blank_penalty": args.blank_penalty,
        "max_active_paths": args.max_active_paths,
        "hotwords_score": args.hotwords_score,
    }
    report_only = bool(getattr(args, "report_only", False))
    resume = bool(getattr(args, "resume", False))

    # 1. Resolve, download (if allowed), and validate every requested model + bpe.vocab upfront.
    resolved_models: list[tuple[dict[str, Any], Path, Path, int]] = []
    for model_id in model_ids:
        if model_id not in catalog:
            raise ValueError(f"Unknown model id '{model_id}' in {args.catalog}")
        spec = catalog[model_id]
        chunk_ms = resolve_chunk_ms(spec)
        if report_only:
            resolved_models.append(
                (
                    spec,
                    args.models_dir / model_id,
                    bpe_vocab_path_for_model(model_id, args.bpe_vocab_dir),
                    chunk_ms,
                )
            )
            continue
        model_dir = ensure_model_files(spec, args.models_dir, allow_download=not args.no_download)
        vocab_path = bpe_vocab_path_for_model(model_id, args.bpe_vocab_dir)
        verify_model_artifacts(spec, model_dir, vocab_path)
        resolved_models.append((spec, model_dir, vocab_path, chunk_ms))
        print(f"[verify] {model_id}: OK (chunk={chunk_ms}ms, vocab={vocab_path.name})", flush=True)

    if args.verify_only:
        return {"verified": [m[0]["id"] for m in resolved_models]}

    sherpa_version = "unknown"
    try:
        import sherpa_onnx

        sherpa_version = sherpa_onnx.__version__
    except ImportError:
        if not report_only:
            raise

    entity_clips: list[dict[str, Any]] = []
    silence_clips: list[dict[str, Any]] = []
    entity_audio: dict[str, np.ndarray] = {}
    silence_audio: dict[str, np.ndarray] = {}

    if not report_only:
        import soundfile as sf

        entity_clips = ensure_entity_clips(
            args.entities_dir,
            args.cache_dir,
            allow_download=not args.no_download,
        )
        silence_clips = build_silence_clips(args.cache_dir / "silence")

        entity_clips = entity_clips[args.entity_offset :]
        silence_clips = silence_clips[args.silence_offset :]
        if args.max_entity_clips > 0:
            entity_clips = entity_clips[: args.max_entity_clips]
        if args.max_silence_clips > 0:
            silence_clips = silence_clips[: args.max_silence_clips]

        entity_audio = {row["id"]: sf.read(row["wav"], dtype="float32")[0] for row in entity_clips}
        silence_audio = {
            row["id"]: sf.read(row["wav"], dtype="float32")[0] for row in silence_clips
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []
    expected_total_rows = len(entity_clips) + len(silence_clips)

    for spec, model_dir, vocab_path, chunk_ms in resolved_models:
        model_id = spec["id"]
        kind = spec["sherpaConfig"]["type"]
        uppercase_hw = kind == "zipformer_transducer"
        frame_s = FRAME_SECONDS[kind]

        sweep: list[tuple[str, int]] = [("greedy_search", 0)]
        for hw_count in hotword_counts:
            sweep.append(("modified_beam_search", hw_count))

        greedy_summary: dict[str, Any] | None = None
        recognizers: dict[str, Any] = {}

        for decoding_method, hw_count in sweep:
            if condition_filter is not None and (decoding_method, hw_count) not in condition_filter:
                continue
            if model_id in GREEDY_ONLY_MODELS and decoding_method == "modified_beam_search":
                all_summaries.append(
                    {
                        "model": model_id,
                        "chunkMs": chunk_ms,
                        "decodingMethod": decoding_method,
                        "hotwordCount": hw_count,
                        "status": "UNSUPPORTED",
                        "flags": ["sherpa-onnx 2.0.2: buffered recognizer requires greedy_search"],
                    }
                )
                continue
            raw_path = args.out_dir / f"{model_id}.{decoding_method}.hw{hw_count}.jsonl"

            settings = beam_options if decoding_method == "modified_beam_search" else {}
            use_saved = False
            if report_only:
                if not raw_path.is_file():
                    raise FileNotFoundError(f"Missing saved results for --report-only: {raw_path}")
                use_saved = True
            elif resume and raw_path.is_file():
                saved_ent, saved_sil = _load_saved_condition(raw_path)
                if len(saved_ent) + len(saved_sil) == expected_total_rows:
                    entity_results, silence_results = saved_ent, saved_sil
                    use_saved = True
                    print(f"[{model_id}] resuming cached {raw_path.name}", flush=True)

            if use_saved:
                if report_only:
                    entity_results, silence_results = _load_saved_condition(raw_path)
                elapsed = 0.0
            else:
                if decoding_method not in recognizers:
                    print(
                        f"[{model_id}] loading OnlineRecognizer ({decoding_method})...",
                        flush=True,
                    )
                    recognizers[decoding_method] = build_online_recognizer(
                        spec,
                        model_dir,
                        decoding_method=decoding_method,
                        bpe_vocab=vocab_path if decoding_method == "modified_beam_search" else None,
                        **settings,
                    )
                rec = recognizers[decoding_method]

                entity_results = []
                silence_results = []

                t_run = time.perf_counter()
                tmp_raw = raw_path.with_suffix(".jsonl.part")
                with tmp_raw.open("w", encoding="utf-8") as raw_f:
                    for row in entity_clips:
                        hw_list = (
                            select_hotwords_for_clip(row["id"], row["terms"], hw_count)
                            if decoding_method == "modified_beam_search" and hw_count > 0
                            else []
                        )
                        hw_str = speech_hotwords(hw_list, uppercase=uppercase_hw) if hw_list else ""
                        decoded = stream_decode_clip(
                            rec,
                            entity_audio[row["id"]],
                            chunk_ms=chunk_ms,
                            hotwords=hw_str,
                        )
                        repeat_candidates = hw_list if hw_list else row["terms"]
                        rep_hw = detect_repeated_phrases(
                            decoded["hyp"], row["ref"], repeat_candidates
                        )
                        rep_words = detect_repeated_words(decoded["hyp"], row["ref"])
                        sf_repeats = (
                            detect_same_frame_hotword_repeats(
                                decoded["tokens"],
                                decoded["timestamps"],
                                hw_str,
                                frame_seconds=frame_s,
                            )
                            if hw_str
                            else 0
                        )
                        record = {
                            "split": "entity",
                            "id": row["id"],
                            "voice": row["voice"],
                            "sentence": row["sentence"],
                            "seconds": row["seconds"],
                            "ref": row["ref"],
                            "terms": row["terms"],
                            "hotwordCount": len(hw_list),
                            "hyp": decoded["hyp"],
                            "partials": decoded["partials"],
                            "chunkDecodeMs": decoded["chunkDecodeMs"],
                            "activeChunkDecodeMs": decoded["activeChunkDecodeMs"],
                            "tailDecodeMs": decoded["tailDecodeMs"],
                            "totalDecodeSeconds": decoded["totalDecodeSeconds"],
                            "entityHits": count_entity_hits(decoded["hyp"], row["terms"]),
                            "unsaidHotwordInsertions": count_unsaid_hotwords(
                                decoded["hyp"], hw_list, row["terms"]
                            ),
                            "repeatedHotwords": rep_hw,
                            "repeatedWords": rep_words,
                            "sameFrameHotwordRepeats": sf_repeats,
                        }
                        entity_results.append(record)
                        raw_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                    for row in silence_clips:
                        hw_list = (
                            select_hotwords_for_clip(row["id"], [], hw_count)
                            if decoding_method == "modified_beam_search" and hw_count > 0
                            else []
                        )
                        hw_str = speech_hotwords(hw_list, uppercase=uppercase_hw) if hw_list else ""
                        decoded = stream_decode_clip(
                            rec,
                            silence_audio[row["id"]],
                            chunk_ms=chunk_ms,
                            hotwords=hw_str,
                        )
                        hallucinated_hw = matched_hotwords(decoded["hyp"], hw_list)
                        record = {
                            "split": "silence",
                            "id": row["id"],
                            "kind": row["kind"],
                            "seconds": row["seconds"],
                            "ref": "",
                            "terms": [],
                            "hotwordCount": len(hw_list),
                            "hyp": decoded["hyp"],
                            "partials": decoded["partials"],
                            "chunkDecodeMs": decoded["chunkDecodeMs"],
                            "activeChunkDecodeMs": decoded["activeChunkDecodeMs"],
                            "tailDecodeMs": decoded["tailDecodeMs"],
                            "totalDecodeSeconds": decoded["totalDecodeSeconds"],
                            "hallucinatedHotwords": hallucinated_hw,
                        }
                        silence_results.append(record)
                        raw_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                tmp_raw.replace(raw_path)
                elapsed = time.perf_counter() - t_run

            cond_summary = summarize_condition(
                model_id=model_id,
                chunk_ms=chunk_ms,
                decoding_method=decoding_method,
                hotword_count=hw_count,
                entity_rows=entity_results,
                silence_rows=silence_results,
                greedy_baseline=greedy_summary,
                **settings,
            )
            if decoding_method == "greedy_search":
                greedy_summary = cond_summary
            all_summaries.append(cond_summary)

            print(
                f"[{model_id}] {decoding_method} hw={hw_count}: "
                f"p95={cond_summary['chunkLatencyMs']['p95']:.1f}ms "
                f"RTF={cond_summary['rtf']:.3f} "
                f"recall={cond_summary['entityRecallPercent']:.2f}% "
                f"ctrlWER={cond_summary['controlWerPercent']:.2f}% "
                f"silHW={cond_summary['silenceHotwordClips']}/{cond_summary['silenceClips']} "
                f"repHW={cond_summary['repeatedHotwordClips']} "
                f"[{cond_summary['status']}] ({elapsed:.1f}s)",
                flush=True,
            )
        recognizers.clear()

    first_res = all_summaries[0] if all_summaries else {}
    n_entity = first_res.get("entityClips", len(entity_clips))
    n_control = first_res.get("controlClips", sum(1 for r in entity_clips if not r["terms"]))
    n_silence = first_res.get("silenceClips", len(silence_clips))

    summary = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "numThreads": LIVE_SHERPA_NUM_THREADS,
            "sampleRate": SAMPLE_RATE,
            "tailPaddingMs": ONLINE_TAIL_PADDING_MS,
            "hotwordsScore": args.hotwords_score,
            "blankPenalty": args.blank_penalty,
            "maxActivePaths": args.max_active_paths,
            "maxSpeechHotwords": MAX_SPEECH_HOTWORDS,
            "hotwordCounts": hotword_counts,
        },
        "environment": {
            "sherpaOnnx": sherpa_version,
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "cpu": _cpu_model_name(),
            "cpuCount": os.cpu_count(),
        },
        "dataset": {
            "entityClips": n_entity,
            "targetClips": n_entity - n_control,
            "controlClips": n_control,
            "silenceClips": n_silence,
            "dictionarySize": len(entity_cases.DICTIONARY),
            "voices": [v[0] for v in PIPER_VOICES],
        },
        "results": all_summaries,
    }

    baseline_diff = None
    if args.compare_baseline and args.compare_baseline.is_file():
        baseline_data = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
        baseline_diff = diff_against_baseline(summary, baseline_data)
        summary["baselineDiff"] = baseline_diff

    summary_json_path = args.summary_json or (args.out_dir / "summary.json")
    summary_md_path = args.summary_md or (args.out_dir / "summary.md")
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_md_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_text = render_markdown_report(summary, baseline_diff)
    summary_md_path.write_text(md_text, encoding="utf-8")
    print(f"\nWrote {summary_json_path} and {summary_md_path}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Host OnlineRecognizer streaming hotwords benchmark for live transducer models."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Live model IDs from catalog/speech.yaml to evaluate.",
    )
    parser.add_argument(
        "--hotword-counts",
        nargs="+",
        type=int,
        default=list(DEFAULT_HOTWORD_COUNTS),
        help="Hotword counts for modified_beam_search (default: 0 20 100).",
    )
    parser.add_argument("--blank-penalty", type=float, default=0.0)
    parser.add_argument("--max-active-paths", type=int, default=4)
    parser.add_argument("--hotwords-score", type=float, default=HOTWORDS_SCORE)
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--bpe-vocab-dir", type=Path, default=BPE_VOCAB_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/tmp/scribekey-hotwords-bench"),
    )
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--entities-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--summary-md", type=Path, default=None)
    parser.add_argument("--compare-baseline", type=Path, default=None)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail immediately if model or TTS artifacts are missing locally.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify required model artifacts and bpe.vocab alignment, then exit.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Optional filter of method:hotword_count pairs (e.g. greedy_search:0 modified_beam_search:20).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip conditions that already have complete raw JSONL files in --out-dir.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild summary JSON and Markdown from saved raw JSONL files in --out-dir.",
    )
    parser.add_argument("--entity-offset", type=int, default=0)
    parser.add_argument("--silence-offset", type=int, default=0)
    parser.add_argument(
        "--max-entity-clips",
        type=int,
        default=0,
        help="Limit entity clips (0 = full 340-clip set).",
    )
    parser.add_argument(
        "--max-silence-clips",
        type=int,
        default=0,
        help="Limit silence clips (0 = full 40-clip set).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.models_dir is None:
        args.models_dir = args.cache_dir / "models"
    if args.entities_dir is None:
        args.entities_dir = args.cache_dir / "entities"
    if args.out_dir is None:
        args.out_dir = args.cache_dir / "out"
    try:
        run_benchmark(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
