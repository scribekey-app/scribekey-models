"""Search retrieval benchmark & SearchFusion threshold calibration for EmbeddingGemma 2.

Evaluates ``embeddinggemma-2-text-270m`` across Android LiteRT-LM int4 QAT, macOS GGUF Q8_0,
and candidate 4-bit GGUF Q4_K_M builds on frozen, synthetic, zero-PII English and multilingual
(de, es, fr, zh, ru, ja) dictation and meeting corpora.

This harness never modifies production app search models, catalogs, or ``SearchFusion``
constants. Host CPU timings are relative ranking signals only, not phone latency proof.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "bench"
SEARCH_BENCH_DIR = BENCH_DIR / "search"
DEFAULT_CANDIDATES_FILE = SEARCH_BENCH_DIR / "candidates.yaml"
DEFAULT_RESULTS_DIR = SEARCH_BENCH_DIR / "results"

EN_CORPUS_FILE = SEARCH_BENCH_DIR / "corpus_en_v1.jsonl"
EN_CORPUS_SHA256 = "54f60cdf3d1c29ac95e033cbfbac76913ec24d60c258a5f2f6130d97ccfdd9be"

MULTILINGUAL_CORPUS_FILE = SEARCH_BENCH_DIR / "corpus_multilingual_v1.jsonl"
MULTILINGUAL_CORPUS_SHA256 = "243cdd8c05a7fc289ad2730c7c096789060e5df944089697e1bd04fb8314ac11"

MULTILINGUAL_LANGUAGES = ("de", "es", "fr", "zh", "ru", "ja")
ALL_LANGUAGES = ("en", *MULTILINGUAL_LANGUAGES)

# Production EmbeddingPrompt / SearchModel / SearchFusion constants
EMBEDDING_DIMENSIONS = 256
PASSAGE_TOKENS = 256
MAX_TITLE_CHARS = 120
RESERVED_TOKENS = 8
DIGIT_TOKENS = 1.0
ASCII_END = 0x80
ASCII_TOKENS = 0.34
LATIN_EXTENDED_LAST = 0x24F
LATIN_TOKENS = 0.5
OTHER_TOKENS = 1.5

# SearchFusion.kt constants (provisional placeholders + cap)
PLACEHOLDER_TAU = 0.35
PLACEHOLDER_DELTA = 0.15
MAX_MEANING_ONLY = 10

# Spike agreement tolerances (2026-12-16-mac-embeddinggemma-gguf-spike.md)
SPIKE_COSINE_TOLERANCE = 0.05
SPIKE_SPEARMAN_FLOOR = 0.90
SPIKE_TOP1_FLOOR = 0.90

# Default TAU x DELTA calibration sweep grid (always includes placeholder 0.35 / 0.15)
DEFAULT_TAU_GRID = (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.72, 0.75)
DEFAULT_DELTA_GRID = (0.05, 0.08, 0.10, 0.15)

# Supported runtime families matching SearchModelCatalog.kt and EmbeddingRuntime.swift
LITERT_LM_RUNTIME = "litert-lm"
LLAMA_CPP_RUNTIME = "llama.cpp"
SUPPORTED_RUNTIMES = frozenset({LITERT_LM_RUNTIME, LLAMA_CPP_RUNTIME})
SUPPORTED_DIMENSIONS = frozenset({128, 256, 512, 768})
SUPPORTED_PASSAGE_TOKENS = frozenset({128, 256, 512, 1024, 2048, 8192})

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,})\b")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_EMBED_SEP = "\n<<SCRIBEKEY_EMBED_SEP>>\n"


# ---------------------------------------------------------------------------
# Production prompt & vector parity (EmbeddingPrompt.kt / SearchVector.unit)
# ---------------------------------------------------------------------------


def query_prompt(text: str) -> str:
    """Format a query using production EmbeddingPrompt.query."""
    return f"task: search result | query: {text}"


def passage_prompt(title: str | None, text: str) -> str:
    """Format a passage using production EmbeddingPrompt.passage."""
    trimmed = (title or "").strip()[:MAX_TITLE_CHARS]
    shown = trimmed if trimmed else "none"
    return f"title: {shown} | text: {text}"


def _token_cost(code_point: int) -> float:
    if ord("0") <= code_point <= ord("9"):
        return DIGIT_TOKENS
    if code_point < ASCII_END:
        return ASCII_TOKENS
    if code_point <= LATIN_EXTENDED_LAST:
        return LATIN_TOKENS
    return OTHER_TOKENS


def fit_prompt(prompt: str, max_tokens: int = PASSAGE_TOKENS) -> str:
    """Cut prompt to max_tokens using the exact pessimistic estimator in EmbeddingPrompt.fit."""
    if max_tokens <= RESERVED_TOKENS:
        return ""
    budget = float(max_tokens - RESERVED_TOKENS)
    cost = 0.0
    for idx, ch in enumerate(prompt):
        cost += _token_cost(ord(ch))
        if cost > budget:
            return prompt[:idx]
    return prompt


def estimate_prompt_tokens(prompt: str) -> float:
    """Return the pessimistic token estimate for a prompt (including reserved BOS/EOS)."""
    return RESERVED_TOKENS + sum(_token_cost(ord(ch)) for ch in prompt)


def matryoshka_unit_vector(
    vector: Sequence[float],
    dimensions: int = EMBEDDING_DIMENSIONS,
) -> list[float]:
    """Slice to leading ``dimensions`` values and L2-normalize (SearchVector.unit parity)."""
    if dimensions <= 0 or len(vector) < dimensions:
        raise ValueError(
            f"Vector length {len(vector)} is smaller than requested dimensions {dimensions}"
        )
    leading = [float(x) for x in vector[:dimensions]]
    if not all(math.isfinite(x) for x in leading):
        raise ValueError("Embedding contains non-finite values")
    norm = math.sqrt(sum(x * x for x in leading))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("Embedding has zero or non-finite norm")
    unit = [x / norm for x in leading]
    if not all(math.isfinite(x) for x in unit):
        raise ValueError("Normalized embedding contains non-finite values")
    return unit


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------------------
# Corpus & candidate loading with SHA-256 verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchChunk:
    chunk_id: str
    text: str


@dataclass(frozen=True)
class SearchSession:
    id: str
    lang: str
    category: str
    title: str | None
    chunks: tuple[SearchChunk, ...]


@dataclass(frozen=True)
class SearchQuery:
    id: str
    lang: str
    category: str
    text: str
    relevant_sessions: tuple[str, ...]
    hard_negatives: tuple[str, ...]


@dataclass(frozen=True)
class SearchCorpus:
    sessions: tuple[SearchSession, ...]
    queries: tuple[SearchQuery, ...]
    sha256_by_file: dict[str, str]

    def languages(self) -> tuple[str, ...]:
        seen = {q.lang for q in self.queries} | {s.lang for s in self.sessions}
        ordered = [lang for lang in ALL_LANGUAGES if lang in seen]
        extras = sorted(seen - set(ALL_LANGUAGES))
        return tuple(ordered + extras)


@dataclass(frozen=True)
class SearchCandidate:
    id: str
    display_name: str
    role: str
    runtime_family: str
    backend: str
    threads: int
    pooling: str
    source_model: str
    source_revision: str
    repo: str
    revision: str
    file: str
    size_bytes: int
    sha256: str
    quantization: str
    embedding_dimensions: int
    passage_tokens: int
    normalize_embeddings: bool
    license: str
    license_url: str
    policy_review_note: str
    download_url: str = ""
    source_file: str = ""
    source_file_sha256: str = ""
    quantizer_commit: str = ""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_corpus_file(
    path: Path,
    expected_sha256: str | None = None,
    *,
    verify_sha256: bool = True,
) -> tuple[list[SearchSession], list[SearchQuery], str]:
    actual = file_sha256(path)
    if verify_sha256 and expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"Corpus SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )
    sessions: list[SearchSession] = []
    queries: list[SearchQuery] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        if not isinstance(record, dict):
            raise TypeError(f"{path}:{line_no}: expected JSON object")
        rec_type = record.get("type")
        if rec_type == "session":
            raw_chunks = record.get("chunks")
            if not isinstance(raw_chunks, list) or not raw_chunks:
                raise ValueError(f"{path}:{line_no}: session missing non-empty chunks list")
            chunks = tuple(
                SearchChunk(chunk_id=str(c["chunkId"]), text=str(c["text"])) for c in raw_chunks
            )
            title = record.get("title")
            if title is not None and not isinstance(title, str):
                raise TypeError(f"{path}:{line_no}: session title must be string or null")
            sessions.append(
                SearchSession(
                    id=str(record["id"]),
                    lang=str(record["lang"]),
                    category=str(record["category"]),
                    title=title,
                    chunks=chunks,
                )
            )
        elif rec_type == "query":
            queries.append(
                SearchQuery(
                    id=str(record["id"]),
                    lang=str(record["lang"]),
                    category=str(record["category"]),
                    text=str(record["text"]),
                    relevant_sessions=tuple(str(s) for s in record.get("relevantSessions", [])),
                    hard_negatives=tuple(str(s) for s in record.get("hardNegatives", [])),
                )
            )
        else:
            raise ValueError(f"{path}:{line_no}: unknown record type {rec_type!r}")
    return sessions, queries, actual


def load_search_corpus(
    split: str = "all",
    *,
    en_path: Path = EN_CORPUS_FILE,
    multilingual_path: Path = MULTILINGUAL_CORPUS_FILE,
    verify_sha256: bool = True,
) -> SearchCorpus:
    """Load the frozen English, multilingual, or combined search corpus with SHA-256 checks."""
    if split not in {"en", "multilingual", "all"}:
        raise ValueError(f"Unknown corpus split {split!r}; expected 'en', 'multilingual', or 'all'")
    sessions: list[SearchSession] = []
    queries: list[SearchQuery] = []
    hashes: dict[str, str] = {}

    if split in {"en", "all"}:
        en_expected = EN_CORPUS_SHA256 if en_path == EN_CORPUS_FILE else None
        s, q, h = _load_corpus_file(en_path, en_expected, verify_sha256=verify_sha256)
        sessions.extend(s)
        queries.extend(q)
        hashes[en_path.name] = h

    if split in {"multilingual", "all"}:
        ml_expected = (
            MULTILINGUAL_CORPUS_SHA256 if multilingual_path == MULTILINGUAL_CORPUS_FILE else None
        )
        s, q, h = _load_corpus_file(multilingual_path, ml_expected, verify_sha256=verify_sha256)
        sessions.extend(s)
        queries.extend(q)
        hashes[multilingual_path.name] = h

    return SearchCorpus(sessions=tuple(sessions), queries=tuple(queries), sha256_by_file=hashes)


def _has_real_pii(text: str) -> str | None:
    for match in _EMAIL_RE.finditer(text):
        domain = match.group(1).lower()
        if domain != "example.com" and not domain.endswith(".example.com"):
            return f"non-synthetic email domain '{domain}'"
    if _SSN_RE.search(text):
        return "SSN-like pattern"
    if _PHONE_RE.search(text):
        return "phone-number pattern"
    if _API_KEY_RE.search(text):
        return "API-key-like token"
    return None


def validate_search_corpus(corpus: SearchCorpus) -> list[str]:
    """Validate structure, referential integrity, zero-PII guardrails, and language coverage."""
    problems: list[str] = []
    session_ids: dict[str, str] = {}
    chunk_ids: set[str] = set()
    query_ids: set[str] = set()

    for session in corpus.sessions:
        if not session.id:
            problems.append("session missing id")
            continue
        if session.id in session_ids:
            problems.append(f"duplicate session id {session.id!r}")
        session_ids[session.id] = session.lang
        if session.title:
            pii = _has_real_pii(session.title)
            if pii:
                problems.append(f"{session.id}.title: potential PII ({pii})")
        if not session.chunks:
            problems.append(f"{session.id}: must have at least one chunk")
        for chunk in session.chunks:
            if chunk.chunk_id in chunk_ids:
                problems.append(f"duplicate chunk id {chunk.chunk_id!r}")
            chunk_ids.add(chunk.chunk_id)
            if not chunk.text.strip():
                problems.append(f"{chunk.chunk_id}: chunk text is empty")
            pii = _has_real_pii(chunk.text)
            if pii:
                problems.append(f"{chunk.chunk_id}: potential PII ({pii})")

    for query in corpus.queries:
        if not query.id:
            problems.append("query missing id")
            continue
        if query.id in query_ids:
            problems.append(f"duplicate query id {query.id!r}")
        query_ids.add(query.id)
        if not query.text.strip():
            problems.append(f"{query.id}: query text is empty")
        pii = _has_real_pii(query.text)
        if pii:
            problems.append(f"{query.id}: potential PII ({pii})")
        for rel in query.relevant_sessions:
            if rel not in session_ids:
                problems.append(f"{query.id}: unknown relevant session {rel!r}")
            elif session_ids[rel] != query.lang:
                problems.append(
                    f"{query.id}: relevant session {rel!r} lang {session_ids[rel]!r} != {query.lang!r}"
                )
        for neg in query.hard_negatives:
            if neg not in session_ids:
                problems.append(f"{query.id}: unknown hard negative {neg!r}")
            elif session_ids[neg] != query.lang:
                problems.append(
                    f"{query.id}: hard negative {neg!r} lang {session_ids[neg]!r} != {query.lang!r}"
                )
            if neg in query.relevant_sessions:
                problems.append(f"{query.id}: session {neg!r} listed as both relevant and negative")

    return problems


def load_candidates(path: Path = DEFAULT_CANDIDATES_FILE) -> list[SearchCandidate]:
    """Load and parse the pinned search benchmark candidates YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("candidates"), list):
        raise TypeError(f"{path}: expected mapping with 'candidates' list")
    out: list[SearchCandidate] = []
    for raw in data["candidates"]:
        out.append(
            SearchCandidate(
                id=str(raw["id"]),
                display_name=str(raw["displayName"]),
                role=str(raw["role"]),
                runtime_family=str(raw["runtimeFamily"]),
                backend=str(raw["backend"]),
                threads=int(raw["threads"]),
                pooling=str(raw["pooling"]),
                source_model=str(raw["sourceModel"]),
                source_revision=str(raw["sourceRevision"]),
                repo=str(raw["repo"]),
                revision=str(raw["revision"]),
                file=str(raw["file"]),
                size_bytes=int(raw["sizeBytes"]),
                sha256=str(raw["sha256"]),
                quantization=str(raw["quantization"]),
                embedding_dimensions=int(raw["embeddingDimensions"]),
                passage_tokens=int(raw["passageTokens"]),
                normalize_embeddings=bool(raw["normalizeEmbeddings"]),
                license=str(raw["license"]),
                license_url=str(raw["licenseUrl"]),
                policy_review_note=str(raw.get("policyReviewNote", "")).strip(),
                download_url=str(raw.get("downloadUrl", "")),
                source_file=str(raw.get("sourceFile", "")),
                source_file_sha256=str(raw.get("sourceFileSha256", "")),
                quantizer_commit=str(raw.get("quantizerCommit", "")),
            )
        )
    return out


def validate_candidates(candidates: Sequence[SearchCandidate]) -> list[str]:
    """Verify candidate pins, runtime alignment, and governance metadata."""
    problems: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        if c.id in seen:
            problems.append(f"duplicate candidate id {c.id!r}")
        seen.add(c.id)
        if c.runtime_family not in SUPPORTED_RUNTIMES:
            problems.append(f"{c.id}: unsupported runtimeFamily {c.runtime_family!r}")
        if c.backend != "cpu":
            problems.append(f"{c.id}: backend must be 'cpu', got {c.backend!r}")
        if c.pooling != "mean":
            problems.append(f"{c.id}: pooling must be 'mean', got {c.pooling!r}")
        if c.embedding_dimensions not in SUPPORTED_DIMENSIONS:
            problems.append(f"{c.id}: unsupported embeddingDimensions {c.embedding_dimensions}")
        if c.passage_tokens not in SUPPORTED_PASSAGE_TOKENS:
            problems.append(f"{c.id}: unsupported passageTokens {c.passage_tokens}")
        if not c.normalize_embeddings:
            problems.append(f"{c.id}: normalizeEmbeddings must be true")
        if c.runtime_family == LITERT_LM_RUNTIME and not c.file.endswith(".litertlm"):
            problems.append(f"{c.id}: litert-lm candidate must use .litertlm file")
        if c.runtime_family == LLAMA_CPP_RUNTIME and not c.file.endswith(".gguf"):
            problems.append(f"{c.id}: llama.cpp candidate must use .gguf file")
        if not _REVISION_RE.match(c.revision):
            problems.append(f"{c.id}: revision must be 40-char immutable git SHA")
        if not _REVISION_RE.match(c.source_revision):
            problems.append(f"{c.id}: sourceRevision must be 40-char immutable git SHA")
        if not _SHA256_RE.match(c.sha256):
            problems.append(f"{c.id}: sha256 must be 64-char lowercase hex")
        if c.size_bytes <= 0:
            problems.append(f"{c.id}: sizeBytes must be positive")
        if "OPEN" not in c.policy_review_note:
            problems.append(f"{c.id}: policyReviewNote must keep Gemma policy review OPEN")
    return problems


# ---------------------------------------------------------------------------
# Retrieval & SearchFusion calibration metrics
# ---------------------------------------------------------------------------


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, sid in enumerate(ranked_ids[:k], start=1):
        if sid in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    for rank, sid in enumerate(ranked_ids[:k], start=1):
        if sid in relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for sid in ranked_ids[:k] if sid in relevant)
    return hits / len(relevant)


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: -kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for pos in range(i, j + 1):
            ranks[indexed[pos][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    mean_a = sum(ra) / len(ra)
    mean_b = sum(rb) / len(rb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    if var_a <= 0.0 or var_b <= 0.0:
        return 0.0
    return cov / math.sqrt(var_a * var_b)


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(p * (len(ordered) - 1))))
    return ordered[idx]


def admitted_meaning_only(
    session_scores: dict[str, float],
    *,
    tau: float = PLACEHOLDER_TAU,
    delta: float = PLACEHOLDER_DELTA,
    max_meaning_only: int = MAX_MEANING_ONLY,
) -> list[str]:
    """Replicate SearchFusion.fuse meaning-only admission (keyword = empty)."""
    if not session_scores:
        return []
    ordered = sorted(session_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    best = ordered[0][1]
    cut = max(tau, best - delta)
    return [sid for sid, score in ordered if score >= cut][:max_meaning_only]


def summarize_language_metrics(query_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute retrieval metrics and cosine separation over a set of query result rows."""
    pos_rows = [r for r in query_rows if r["relevantSessions"]]
    neg_rows = [r for r in query_rows if not r["relevantSessions"]]

    ndcgs: list[float] = []
    mrrs: list[float] = []
    r1s: list[float] = []
    r3s: list[float] = []
    rel_cosines: list[float] = []
    hard_neg_cosines: list[float] = []
    other_neg_cosines: list[float] = []
    off_topic_max_cosines: list[float] = []

    for row in pos_rows:
        scores: dict[str, float] = row["sessionScores"]
        ranked = [sid for sid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        rel = set(row["relevantSessions"])
        hneg = set(row.get("hardNegatives", []))
        ndcgs.append(ndcg_at_k(ranked, rel, k=10))
        mrrs.append(mrr_at_k(ranked, rel, k=10))
        r1s.append(recall_at_k(ranked, rel, k=1))
        r3s.append(recall_at_k(ranked, rel, k=3))
        for sid, score in scores.items():
            if sid in rel:
                rel_cosines.append(score)
            elif sid in hneg:
                hard_neg_cosines.append(score)
            else:
                other_neg_cosines.append(score)

    for row in neg_rows:
        scores = row["sessionScores"]
        if scores:
            off_topic_max_cosines.append(max(scores.values()))
        for sid in row.get("hardNegatives", []):
            if sid in scores:
                hard_neg_cosines.append(scores[sid])

    mean_rel = statistics.fmean(rel_cosines) if rel_cosines else 0.0
    mean_hneg = statistics.fmean(hard_neg_cosines) if hard_neg_cosines else 0.0
    mean_other = statistics.fmean(other_neg_cosines) if other_neg_cosines else 0.0
    mean_off_max = statistics.fmean(off_topic_max_cosines) if off_topic_max_cosines else 0.0

    return {
        "positiveQueries": len(pos_rows),
        "offTopicQueries": len(neg_rows),
        "ndcg10": statistics.fmean(ndcgs) if ndcgs else 0.0,
        "mrr10": statistics.fmean(mrrs) if mrrs else 0.0,
        "recall1": statistics.fmean(r1s) if r1s else 0.0,
        "recall3": statistics.fmean(r3s) if r3s else 0.0,
        "relCosMean": mean_rel,
        "relCosP10": percentile(rel_cosines, 0.10),
        "hardNegCosMean": mean_hneg,
        "hardNegCosP90": percentile(hard_neg_cosines, 0.90),
        "otherNegCosMean": mean_other,
        "offTopicMaxCosMean": mean_off_max,
        "offTopicMaxCosP90": percentile(off_topic_max_cosines, 0.90),
        "separationHardNeg": mean_rel - mean_hneg,
        "separationAllNeg": mean_rel - mean_other,
    }


def sweep_fusion_thresholds(
    query_rows: Sequence[dict[str, Any]],
    *,
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    delta_grid: Sequence[float] = DEFAULT_DELTA_GRID,
) -> list[dict[str, Any]]:
    """Sweep SearchFusion.TAU and SearchFusion.DELTA over meaning-only admissions."""
    results: list[dict[str, Any]] = []
    total_relevant = sum(len(r["relevantSessions"]) for r in query_rows)
    total_hard_neg_pairs = sum(len(r.get("hardNegatives", [])) for r in query_rows)
    off_topic_queries = [r for r in query_rows if not r["relevantSessions"]]

    for tau in tau_grid:
        for delta in delta_grid:
            tp = 0
            fp = 0
            hard_neg_fp = 0
            off_topic_fp_queries = 0
            total_admitted = 0

            for row in query_rows:
                admitted = admitted_meaning_only(row["sessionScores"], tau=tau, delta=delta)
                admitted_set = set(admitted)
                total_admitted += len(admitted)
                rel_set = set(row["relevantSessions"])
                hneg_set = set(row.get("hardNegatives", []))

                if rel_set:
                    q_tp = len(admitted_set & rel_set)
                    q_fp = len(admitted_set - rel_set)
                    tp += q_tp
                    fp += q_fp
                else:
                    if admitted:
                        off_topic_fp_queries += 1
                        fp += len(admitted)

                hard_neg_fp += len(admitted_set & hneg_set)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / total_relevant if total_relevant > 0 else 0.0
            f1 = (
                (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            )
            hard_neg_fp_rate = (
                hard_neg_fp / total_hard_neg_pairs if total_hard_neg_pairs > 0 else 0.0
            )
            off_topic_fp_rate = (
                off_topic_fp_queries / len(off_topic_queries) if off_topic_queries else 0.0
            )
            results.append(
                {
                    "tau": tau,
                    "delta": delta,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "tp": tp,
                    "fp": fp,
                    "hardNegFpRate": hard_neg_fp_rate,
                    "offTopicFpRate": off_topic_fp_rate,
                    "meanAdmitted": total_admitted / len(query_rows) if query_rows else 0.0,
                }
            )
    return results


def recommend_fusion_threshold(sweep_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest-F1 (TAU, DELTA) pair with off-topic FP rate <= 15% (or lowest FP)."""
    eligible = [r for r in sweep_rows if r["offTopicFpRate"] <= 0.15]
    pool = eligible if eligible else list(sweep_rows)
    return max(
        pool,
        key=lambda r: (
            round(r["f1"], 6),
            -round(r["offTopicFpRate"], 6),
            -round(r["hardNegFpRate"], 6),
            round(r["recall"], 6),
        ),
    )


def compare_runtimes(
    reference_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare query-session cosines and rankings between a reference and candidate runtime."""
    ref_by_id = {r["queryId"]: r for r in reference_rows}
    cand_by_id = {r["queryId"]: r for r in candidate_rows}
    shared_ids = sorted(ref_by_id.keys() & cand_by_id.keys())

    diffs: list[float] = []
    rhos: list[float] = []
    top1_agree = 0
    top3_set_agree = 0

    for qid in shared_ids:
        rs: dict[str, float] = ref_by_id[qid]["sessionScores"]
        cs: dict[str, float] = cand_by_id[qid]["sessionScores"]
        sids = sorted(rs.keys() & cs.keys())
        if len(sids) < 2:
            continue
        r_vals = [rs[s] for s in sids]
        c_vals = [cs[s] for s in sids]
        diffs.extend(abs(a - b) for a, b in zip(r_vals, c_vals, strict=True))
        rhos.append(spearman_rank_correlation(r_vals, c_vals))
        r_order = [
            s for s, _ in sorted(zip(sids, r_vals, strict=True), key=lambda kv: (-kv[1], kv[0]))
        ]
        c_order = [
            s for s, _ in sorted(zip(sids, c_vals, strict=True), key=lambda kv: (-kv[1], kv[0]))
        ]
        if r_order[0] == c_order[0]:
            top1_agree += 1
        if set(r_order[:3]) == set(c_order[:3]):
            top3_set_agree += 1

    n = len(rhos)
    max_diff = max(diffs) if diffs else 0.0
    mean_rho = statistics.fmean(rhos) if rhos else 0.0
    top1_rate = top1_agree / n if n else 0.0
    return {
        "queriesCompared": n,
        "pairsCompared": len(diffs),
        "cosineDeltaMean": statistics.fmean(diffs) if diffs else 0.0,
        "cosineDeltaP95": percentile(diffs, 0.95),
        "cosineDeltaMax": max_diff,
        "withinSpikeTolerance": max_diff <= SPIKE_COSINE_TOLERANCE,
        "spearmanMean": mean_rho,
        "spearmanMin": min(rhos) if rhos else 0.0,
        "meetsSpearmanFloor": mean_rho >= SPIKE_SPEARMAN_FLOOR,
        "top1Agreement": top1_rate,
        "top3SetAgreement": top3_set_agree / n if n else 0.0,
    }


# ---------------------------------------------------------------------------
# Runtime embedding executors (LiteRT-LM & llama.cpp)
# ---------------------------------------------------------------------------


def _verify_model_file(candidate: SearchCandidate, model_path: Path) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file for {candidate.id} not found: {model_path}")
    actual_size = model_path.stat().st_size
    if actual_size != candidate.size_bytes:
        raise ValueError(
            f"{candidate.id}: size mismatch for {model_path} "
            f"(expected {candidate.size_bytes}, got {actual_size})"
        )
    actual_sha = file_sha256(model_path)
    if actual_sha != candidate.sha256:
        raise ValueError(
            f"{candidate.id}: SHA-256 mismatch for {model_path} "
            f"(expected {candidate.sha256}, got {actual_sha})"
        )


def _embed_with_litert_lm(
    candidate: SearchCandidate,
    model_path: Path,
    prompts: Sequence[str],
    *,
    threads: int | None = None,
) -> tuple[list[list[float]], float, float]:
    """Embed all prompts with litert_lm.EmbeddingEngine on CPU."""
    del threads  # litert_lm Python API uses XNNPACK default CPU pool; documented in report
    try:
        import litert_lm
    except ImportError as exc:
        raise RuntimeError(
            "litert-lm-api is required to run LiteRT-LM candidates "
            "(install with `pip install -r bench/search/requirements.txt`)."
        ) from exc

    t0 = time.perf_counter()
    with litert_lm.EmbeddingEngine(
        str(model_path),
        backend=litert_lm.Backend.CPU(),
        max_input_length=candidate.passage_tokens,
    ) as engine:
        load_ms = (time.perf_counter() - t0) * 1000.0
        options = litert_lm.EmbeddingOptions(
            normalize=candidate.normalize_embeddings,
            output_size=candidate.embedding_dimensions,
        )
        vectors: list[list[float]] = []
        t_embed = time.perf_counter()
        for prompt in prompts:
            resp = engine.compute_embedding(prompt, options)
            vectors.append(matryoshka_unit_vector(resp.embedding, candidate.embedding_dimensions))
        total_embed_ms = (time.perf_counter() - t_embed) * 1000.0
    mean_ms = total_embed_ms / len(prompts) if prompts else 0.0
    return vectors, load_ms, mean_ms


def _embed_with_llama_cpp(
    candidate: SearchCandidate,
    model_path: Path,
    prompts: Sequence[str],
    *,
    llama_embedding_bin: Path,
    threads: int | None = None,
) -> tuple[list[list[float]], float, float]:
    """Embed all prompts in one batch with native llama-embedding (mean pooling, raw 768-d)."""
    if not llama_embedding_bin.is_file():
        raise FileNotFoundError(f"llama-embedding binary not found: {llama_embedding_bin}")
    n_threads = threads or candidate.threads
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tf.write(_EMBED_SEP.join(prompts))
        prompts_file = Path(tf.name)
    try:
        cmd = [
            str(llama_embedding_bin),
            "-m",
            str(model_path),
            "-f",
            str(prompts_file),
            "--embd-separator",
            _EMBED_SEP,
            "-c",
            str(candidate.passage_tokens),
            "-b",
            str(candidate.passage_tokens),
            "-ub",
            str(candidate.passage_tokens),
            "-t",
            str(n_threads),
            "-tb",
            str(n_threads),
            "--pooling",
            candidate.pooling,
            "--embd-normalize",
            "-1",
            "--embd-output-format",
            "json",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        prompts_file.unlink(missing_ok=True)

    payload = json.loads(proc.stdout)
    entries = payload.get("data", [])
    if len(entries) != len(prompts):
        raise RuntimeError(
            f"{candidate.id}: llama-embedding returned {len(entries)} vectors for {len(prompts)} prompts"
        )
    vectors = [
        matryoshka_unit_vector(item["embedding"], candidate.embedding_dimensions)
        for item in sorted(entries, key=lambda x: x["index"])
    ]
    mean_ms = elapsed_ms / len(prompts) if prompts else 0.0
    # Batch CLI includes load + embed; report total wall time as load_ms=0.0 and mean_ms inclusive
    return vectors, 0.0, mean_ms


def evaluate_candidate(
    candidate: SearchCandidate,
    corpus: SearchCorpus,
    *,
    embed_fn: Callable[[Sequence[str]], tuple[list[list[float]], float, float]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one candidate on the corpus using an embedding function."""
    chunk_keys: list[tuple[str, str, str]] = []  # (lang, session_id, chunk_id)
    prompts: list[str] = []

    for session in corpus.sessions:
        for chunk in session.chunks:
            raw_prompt = passage_prompt(session.title, chunk.text)
            fitted = fit_prompt(raw_prompt, candidate.passage_tokens)
            chunk_keys.append((session.lang, session.id, chunk.chunk_id))
            prompts.append(fitted)

    n_chunks = len(prompts)
    for query in corpus.queries:
        fitted = fit_prompt(query_prompt(query.text), candidate.passage_tokens)
        prompts.append(fitted)

    vectors, load_ms, mean_embed_ms = embed_fn(prompts)
    if len(vectors) != len(prompts):
        raise ValueError(f"Expected {len(prompts)} vectors, got {len(vectors)}")

    chunk_vecs = vectors[:n_chunks]
    query_vecs = vectors[n_chunks:]

    # Group chunk vectors by (lang, session_id)
    chunks_by_lang_session: dict[str, dict[str, list[tuple[str, list[float]]]]] = {}
    for (lang, sid, cid), vec in zip(chunk_keys, chunk_vecs, strict=True):
        chunks_by_lang_session.setdefault(lang, {}).setdefault(sid, []).append((cid, vec))

    query_rows: list[dict[str, Any]] = []
    for query, q_vec in zip(corpus.queries, query_vecs, strict=True):
        lang_sessions = chunks_by_lang_session.get(query.lang, {})
        session_scores: dict[str, float] = {}
        best_chunks: dict[str, str] = {}
        for sid, chunk_list in lang_sessions.items():
            best_cid = ""
            best_cos = -2.0
            for cid, c_vec in chunk_list:
                cos = dot(q_vec, c_vec)
                if cos > best_cos:
                    best_cos = cos
                    best_cid = cid
            session_scores[sid] = round(best_cos, 6)
            best_chunks[sid] = best_cid

        query_rows.append(
            {
                "type": "query_result",
                "modelId": candidate.id,
                "queryId": query.id,
                "lang": query.lang,
                "category": query.category,
                "relevantSessions": list(query.relevant_sessions),
                "hardNegatives": list(query.hard_negatives),
                "sessionScores": session_scores,
                "bestChunkBySession": best_chunks,
            }
        )

    meta = {
        "type": "run_meta",
        "modelId": candidate.id,
        "displayName": candidate.display_name,
        "runtimeFamily": candidate.runtime_family,
        "quantization": candidate.quantization,
        "sizeBytes": candidate.size_bytes,
        "sha256": candidate.sha256,
        "revision": candidate.revision,
        "embeddingDimensions": candidate.embedding_dimensions,
        "passageTokens": candidate.passage_tokens,
        "corpusSha256": corpus.sha256_by_file,
        "totalChunks": n_chunks,
        "totalQueries": len(corpus.queries),
        "loadMs": round(load_ms, 2),
        "meanEmbedMs": round(mean_embed_ms, 2),
    }
    return meta, query_rows


def write_model_results(
    path: Path,
    meta: dict[str, Any],
    query_rows: Sequence[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for row in query_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_model_results(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        if rec.get("type") == "run_meta":
            meta = rec
        elif rec.get("type") == "query_result":
            rows.append(rec)
    if meta is None:
        raise ValueError(f"{path}: missing run_meta header record")
    return meta, rows


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------


def _fmt_mb(size_bytes: int) -> str:
    return f"{size_bytes / 1_000_000:.1f} MB"


def build_summary_markdown(
    candidates: Sequence[SearchCandidate],
    results_by_model: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
    corpus: SearchCorpus,
) -> str:
    """Render reproducible summary.md covering retrieval, cross-runtime parity, and TAUxDELTA."""
    languages = corpus.languages()
    lines: list[str] = [
        "# Search Retrieval Benchmark Summary — EmbeddingGemma 2 Calibration",
        "",
        "> **Guardrail**: Host CPU benchmark only. Does not modify production catalogs",
        "> (`catalog/search.yaml`), app models, or `SearchFusion` constants. Host timings are",
        "> relative ranking signals only, not Android phone latency or memory proof.",
        "> **Policy status**: Gemma Prohibited Use Policy review remains **OPEN**",
        "> (`catalog/search.yaml:L6-L10`).",
        "",
        "## Corpus & Configuration",
        "",
        f"- **Sessions**: {len(corpus.sessions)} ({sum(len(s.chunks) for s in corpus.sessions)} chunks)",
        (
            f"- **Queries**: {len(corpus.queries)} "
            f"({sum(1 for q in corpus.queries if q.relevant_sessions)} positive paraphrase + "
            f"{sum(1 for q in corpus.queries if not q.relevant_sessions)} off-topic hard-negative)"
        ),
        f"- **Languages**: {', '.join(languages)}",
        (
            f"- **Prompting**: production `EmbeddingPrompt` (`task: search result | query: ...`, "
            f"`title: ... | text: ...`), `fit_prompt(max_tokens={PASSAGE_TOKENS})`, "
            f"Matryoshka `{EMBEDDING_DIMENSIONS}`-d slice + L2 normalize"
        ),
    ]
    for fname, digest in sorted(corpus.sha256_by_file.items()):
        lines.append(f"- **SHA-256 (`{fname}`)**: `{digest}`")

    lines.extend(
        [
            "",
            "## Aggregate Retrieval Quality (All Languages)",
            "",
            "| Model | Runtime | Quant | Size | NDCG@10 | MRR@10 | Recall@1 | Recall@3 | Rel Cos | Hard-Neg Cos | Sep (Rel-HN) | Off-Topic Max | Host ms/input |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    ordered_ids = [c.id for c in candidates if c.id in results_by_model]
    for cid in ordered_ids:
        meta, rows = results_by_model[cid]
        m = summarize_language_metrics(rows)
        lines.append(
            f"| `{cid}` | {meta['runtimeFamily']} | {meta['quantization']} | "
            f"{_fmt_mb(meta['sizeBytes'])} | {m['ndcg10']:.4f} | {m['mrr10']:.4f} | "
            f"{m['recall1']:.3f} | {m['recall3']:.3f} | {m['relCosMean']:.3f} | "
            f"{m['hardNegCosMean']:.3f} | {m['separationHardNeg']:+.3f} | "
            f"{m['offTopicMaxCosMean']:.3f} | {meta['meanEmbedMs']:.1f} |"
        )

    # Per-language breakdown
    lines.extend(
        [
            "",
            "## Per-Language Retrieval Breakdown",
            "",
            "| Lang | Model | Pos Q | Off-Topic Q | NDCG@10 | MRR@10 | Recall@1 | Recall@3 | Rel Cos | Hard-Neg Cos | Sep (Rel-HN) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lang in languages:
        for cid in ordered_ids:
            _, rows = results_by_model[cid]
            lang_rows = [r for r in rows if r["lang"] == lang]
            if not lang_rows:
                continue
            m = summarize_language_metrics(lang_rows)
            lines.append(
                f"| `{lang}` | `{cid}` | {m['positiveQueries']} | {m['offTopicQueries']} | "
                f"{m['ndcg10']:.4f} | {m['mrr10']:.4f} | {m['recall1']:.3f} | "
                f"{m['recall3']:.3f} | {m['relCosMean']:.3f} | {m['hardNegCosMean']:.3f} | "
                f"{m['separationHardNeg']:+.3f} |"
            )

    # Cross-runtime agreement against LiteRT-LM reference (and Q8_0 vs Q4_K_M)
    lines.extend(
        [
            "",
            "## Cross-Runtime Agreement (vs 0.05 Cosine Tolerance & 0.90 Spearman Floor)",
            "",
            "| Comparison | Pairs | Cos Δ Mean | Cos Δ p95 | Cos Δ Max | <= 0.05? | Spearman Mean | Spearman Min | Top-1 Agree | Top-3 Set Agree |",
            "| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    pairs_to_compare: list[tuple[str, str]] = []
    if "embeddinggemma-2-litert-int4" in results_by_model:
        for cid in ordered_ids:
            if cid != "embeddinggemma-2-litert-int4":
                pairs_to_compare.append(("embeddinggemma-2-litert-int4", cid))
    if (
        "embeddinggemma-2-gguf-q8_0" in results_by_model
        and "embeddinggemma-2-gguf-q4km" in results_by_model
    ):
        pairs_to_compare.append(("embeddinggemma-2-gguf-q8_0", "embeddinggemma-2-gguf-q4km"))

    for ref_id, cand_id in pairs_to_compare:
        cmp_res = compare_runtimes(results_by_model[ref_id][1], results_by_model[cand_id][1])
        tol_mark = "PASS" if cmp_res["withinSpikeTolerance"] else "EXCEEDS"
        lines.append(
            f"| `{ref_id}` vs `{cand_id}` | {cmp_res['pairsCompared']} | "
            f"{cmp_res['cosineDeltaMean']:.4f} | {cmp_res['cosineDeltaP95']:.4f} | "
            f"{cmp_res['cosineDeltaMax']:.4f} | {tol_mark} | {cmp_res['spearmanMean']:.4f} | "
            f"{cmp_res['spearmanMin']:.4f} | {cmp_res['top1Agreement']:.1%} | "
            f"{cmp_res['top3SetAgreement']:.1%} |"
        )

    # SearchFusion.TAU x DELTA calibration sweep per runtime
    lines.extend(
        [
            "",
            "## `SearchFusion.TAU` × `SearchFusion.DELTA` Calibration Matrix",
            "",
            (
                "Simulated on meaning-only admission (`keyword = []`, `cut = max(TAU, best - DELTA)`, "
                f"`MAX_MEANING_ONLY = {MAX_MEANING_ONLY}`). Current production placeholders are "
                f"`TAU = {PLACEHOLDER_TAU:.2f}` and `DELTA = {PLACEHOLDER_DELTA:.2f}`."
            ),
            "",
        ]
    )

    for cid in ordered_ids:
        _, rows = results_by_model[cid]
        sweep = sweep_fusion_thresholds(rows)
        rec = recommend_fusion_threshold(sweep)
        placeholder = next(
            (
                r
                for r in sweep
                if math.isclose(r["tau"], PLACEHOLDER_TAU)
                and math.isclose(r["delta"], PLACEHOLDER_DELTA)
            ),
            sweep[0],
        )
        lines.extend(
            [
                f"### `{cid}`",
                "",
                (
                    f"- **Placeholder (`TAU={placeholder['tau']:.2f}`, `DELTA={placeholder['delta']:.2f}`)**: "
                    f"Precision `{placeholder['precision']:.3f}`, Recall `{placeholder['recall']:.3f}`, "
                    f"F1 `{placeholder['f1']:.3f}`, Hard-Neg FP `{placeholder['hardNegFpRate']:.1%}`, "
                    f"Off-Topic FP `{placeholder['offTopicFpRate']:.1%}`"
                ),
                (
                    f"- **Recommended candidate (`TAU={rec['tau']:.2f}`, `DELTA={rec['delta']:.2f}`)**: "
                    f"Precision `{rec['precision']:.3f}`, Recall `{rec['recall']:.3f}`, "
                    f"F1 `{rec['f1']:.3f}`, Hard-Neg FP `{rec['hardNegFpRate']:.1%}`, "
                    f"Off-Topic FP `{rec['offTopicFpRate']:.1%}`"
                ),
                "",
                "| TAU | DELTA | Precision | Recall | F1 | Hard-Neg FP Rate | Off-Topic FP Rate | Mean Admitted |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sweep:
            marker = ""
            if math.isclose(r["tau"], PLACEHOLDER_TAU) and math.isclose(
                r["delta"], PLACEHOLDER_DELTA
            ):
                marker = " (placeholder)"
            elif math.isclose(r["tau"], rec["tau"]) and math.isclose(r["delta"], rec["delta"]):
                marker = " (recommended)"
            lines.append(
                f"| {r['tau']:.2f}{marker} | {r['delta']:.2f} | {r['precision']:.3f} | "
                f"{r['recall']:.3f} | {r['f1']:.3f} | {r['hardNegFpRate']:.1%} | "
                f"{r['offTopicFpRate']:.1%} | {r['meanAdmitted']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_search_benchmark(
    *,
    out_dir: Path = DEFAULT_RESULTS_DIR,
    model_ids: Sequence[str] | None = None,
    corpus: str = "all",
    candidates_path: Path = DEFAULT_CANDIDATES_FILE,
    local_models: dict[str, str] | None = None,
    llama_embedding_bin: Path | None = None,
    threads: int | None = None,
    report_only: bool = False,
) -> Path:
    """Run selected search candidates (or rebuild summary.md with --report-only)."""
    loaded_corpus = load_search_corpus(corpus)
    corpus_issues = validate_search_corpus(loaded_corpus)
    if corpus_issues:
        raise ValueError("Invalid search corpus: " + "; ".join(corpus_issues))

    all_candidates = load_candidates(candidates_path)
    cand_issues = validate_candidates(all_candidates)
    if cand_issues:
        raise ValueError("Invalid search candidates: " + "; ".join(cand_issues))

    selected = (
        [c for c in all_candidates if c.id in set(model_ids)] if model_ids else list(all_candidates)
    )
    if not selected:
        raise ValueError(f"No matching candidates for model_ids={model_ids!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    local_map = local_models or {}
    results_by_model: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}

    for cand in selected:
        out_file = out_dir / f"{cand.id}.jsonl"
        if report_only or out_file.is_file():
            if not out_file.is_file():
                continue
            results_by_model[cand.id] = load_model_results(out_file)
            continue

        if cand.id not in local_map:
            raise ValueError(
                f"No local model path provided for {cand.id!r}. "
                f"Pass --local-model {cand.id}=/path/to/{cand.file} (verified by SHA-256)."
            )
        model_path = Path(local_map[cand.id])
        _verify_model_file(cand, model_path)

        if cand.runtime_family == LITERT_LM_RUNTIME:
            meta, rows = evaluate_candidate(
                cand,
                loaded_corpus,
                embed_fn=lambda ps, c=cand, p=model_path: _embed_with_litert_lm(
                    c, p, ps, threads=threads
                ),
            )
        elif cand.runtime_family == LLAMA_CPP_RUNTIME:
            if llama_embedding_bin is None:
                raise ValueError(
                    f"{cand.id}: --llama-embedding-bin is required for llama.cpp candidates"
                )
            meta, rows = evaluate_candidate(
                cand,
                loaded_corpus,
                embed_fn=lambda ps, c=cand, p=model_path, b=llama_embedding_bin: (
                    _embed_with_llama_cpp(c, p, ps, llama_embedding_bin=b, threads=threads)
                ),
            )
        else:
            raise ValueError(f"Unsupported runtimeFamily {cand.runtime_family!r}")

        write_model_results(out_file, meta, rows)
        results_by_model[cand.id] = (meta, rows)

    if not results_by_model:
        raise ValueError(f"No JSONL results found in {out_dir} to build summary.md")

    summary_md = build_summary_markdown(selected, results_by_model, loaded_corpus)
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    return summary_path
