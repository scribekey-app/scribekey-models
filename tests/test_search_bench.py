from __future__ import annotations

import math
from pathlib import Path

import pytest

from scribekey_models.search_bench import (
    ALL_LANGUAGES,
    DEFAULT_CANDIDATES_FILE,
    DEFAULT_RESULTS_DIR,
    EMBEDDING_DIMENSIONS,
    EN_CORPUS_FILE,
    EN_CORPUS_SHA256,
    MULTILINGUAL_CORPUS_FILE,
    MULTILINGUAL_CORPUS_SHA256,
    MULTILINGUAL_LANGUAGES,
    PASSAGE_TOKENS,
    admitted_meaning_only,
    compare_runtimes,
    estimate_prompt_tokens,
    evaluate_candidate,
    file_sha256,
    fit_prompt,
    load_candidates,
    load_model_results,
    load_search_corpus,
    matryoshka_unit_vector,
    mrr_at_k,
    ndcg_at_k,
    passage_prompt,
    query_prompt,
    recall_at_k,
    recommend_fusion_threshold,
    run_search_benchmark,
    spearman_rank_correlation,
    summarize_language_metrics,
    sweep_fusion_thresholds,
    validate_candidates,
    validate_search_corpus,
)


def test_corpus_sha256_pins_and_tamper_rejection(tmp_path: Path) -> None:
    assert file_sha256(EN_CORPUS_FILE) == EN_CORPUS_SHA256
    assert file_sha256(MULTILINGUAL_CORPUS_FILE) == MULTILINGUAL_CORPUS_SHA256

    corpus = load_search_corpus("all")
    assert corpus.languages() == ALL_LANGUAGES
    assert validate_search_corpus(corpus) == []

    # Verify tampering with a pinned corpus fails SHA-256 verification.
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text(EN_CORPUS_FILE.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    from scribekey_models import search_bench

    original = search_bench.EN_CORPUS_FILE
    try:
        search_bench.EN_CORPUS_FILE = tampered
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            load_search_corpus("en", en_path=tampered)
    finally:
        search_bench.EN_CORPUS_FILE = original


def test_corpus_coverage_multi_chunk_and_hard_negatives() -> None:
    corpus = load_search_corpus("all")
    assert set(MULTILINGUAL_LANGUAGES).issubset(set(corpus.languages()))

    for lang in ALL_LANGUAGES:
        lang_sessions = [s for s in corpus.sessions if s.lang == lang]
        lang_queries = [q for q in corpus.queries if q.lang == lang]
        multi_chunk = [s for s in lang_sessions if len(s.chunks) >= 2]
        hard_neg_sessions = [s for s in lang_sessions if s.category == "hard_negative"]
        pos_queries = [q for q in lang_queries if q.relevant_sessions]
        off_topic = [q for q in lang_queries if not q.relevant_sessions]

        assert len(lang_sessions) >= 10, f"{lang}: expected >= 10 sessions"
        assert len(multi_chunk) >= 4, f"{lang}: expected >= 4 multi-chunk sessions"
        assert len(hard_neg_sessions) >= 2, f"{lang}: expected >= 2 hard-negative sessions"
        assert len(pos_queries) >= 6, f"{lang}: expected >= 6 positive queries"
        assert len(off_topic) >= 2, f"{lang}: expected >= 2 off-topic negative queries"

    # Confirm English multi-chunk passages exercise near-256-token budget.
    en_multi_tokens = [
        estimate_prompt_tokens(passage_prompt(s.title, c.text))
        for s in corpus.sessions
        if s.lang == "en" and len(s.chunks) >= 2
        for c in s.chunks
    ]
    assert max(en_multi_tokens) >= 180.0


def test_embedding_prompt_and_fit_parity() -> None:
    assert (
        query_prompt("saving money on servers")
        == "task: search result | query: saving money on servers"
    )
    assert passage_prompt(None, "hello") == "title: none | text: hello"
    assert passage_prompt("   ", "hello") == "title: none | text: hello"
    long_title = "A" * 150
    assert passage_prompt(long_title, "body") == f"title: {'A' * 120} | text: body"

    # Digits cost 1.0 each: budget = 256 - 8 = 248 -> 248 digits fit, 249th is cut.
    digits = "9" * 300
    assert len(fit_prompt(digits, PASSAGE_TOKENS)) == 248

    # ASCII costs 0.34 each: 248 / 0.34 = 729.4 -> 729 chars fit.
    ascii_text = "a" * 800
    assert len(fit_prompt(ascii_text, PASSAGE_TOKENS)) == 729

    # CJK/Cyrillic costs 1.5 each: 248 / 1.5 = 165.3 -> 165 chars fit.
    cjk_text = "中" * 200
    assert len(fit_prompt(cjk_text, PASSAGE_TOKENS)) == 165


def test_matryoshka_unit_vector_parity() -> None:
    raw = [3.0, 4.0] + [0.0] * 766
    unit = matryoshka_unit_vector(raw, dimensions=EMBEDDING_DIMENSIONS)
    assert len(unit) == EMBEDDING_DIMENSIONS
    assert math.isclose(unit[0], 0.6, rel_tol=1e-6)
    assert math.isclose(unit[1], 0.8, rel_tol=1e-6)
    assert math.isclose(math.sqrt(sum(x * x for x in unit)), 1.0, rel_tol=1e-6)

    with pytest.raises(ValueError, match="smaller than requested"):
        matryoshka_unit_vector([1.0, 2.0], dimensions=256)
    with pytest.raises(ValueError, match="zero or non-finite norm"):
        matryoshka_unit_vector([0.0] * 256, dimensions=256)
    with pytest.raises(ValueError, match="non-finite"):
        matryoshka_unit_vector([float("nan")] + [1.0] * 255, dimensions=256)


def test_retrieval_metrics_and_fusion_sweep() -> None:
    ranked = ["s1", "s2", "s3", "s4"]
    assert math.isclose(ndcg_at_k(ranked, {"s1"}, k=10), 1.0)
    assert math.isclose(mrr_at_k(ranked, {"s2"}, k=10), 0.5)
    assert math.isclose(recall_at_k(ranked, {"s1", "s3"}, k=1), 0.5)
    assert math.isclose(recall_at_k(ranked, {"s1", "s3"}, k=3), 1.0)
    assert math.isclose(spearman_rank_correlation([0.9, 0.7, 0.5], [0.85, 0.65, 0.45]), 1.0)
    assert math.isclose(spearman_rank_correlation([0.9, 0.7, 0.5], [0.45, 0.65, 0.85]), -1.0)

    # SearchFusion cut = max(TAU, best - DELTA)
    scores = {"s1": 0.82, "s2": 0.70, "s3": 0.60}
    assert admitted_meaning_only(scores, tau=0.35, delta=0.15) == ["s1", "s2"]
    assert admitted_meaning_only(scores, tau=0.75, delta=0.15) == ["s1"]
    assert admitted_meaning_only({"s1": 0.64, "s2": 0.55}, tau=0.70, delta=0.05) == []

    rows = [
        {
            "queryId": "q1",
            "lang": "en",
            "relevantSessions": ["s1"],
            "hardNegatives": ["s2"],
            "sessionScores": {"s1": 0.82, "s2": 0.62, "s3": 0.50},
        },
        {
            "queryId": "q2",
            "lang": "en",
            "relevantSessions": [],
            "hardNegatives": ["s2"],
            "sessionScores": {"s1": 0.55, "s2": 0.64, "s3": 0.48},
        },
    ]
    summary = summarize_language_metrics(rows)
    assert math.isclose(summary["ndcg10"], 1.0)
    assert math.isclose(summary["separationHardNeg"], 0.82 - 0.63, abs_tol=1e-6)

    sweep = sweep_fusion_thresholds(rows, tau_grid=(0.35, 0.70), delta_grid=(0.05, 0.15))
    rec = recommend_fusion_threshold(sweep)
    assert math.isclose(rec["tau"], 0.70)
    assert math.isclose(rec["precision"], 1.0)
    assert math.isclose(rec["recall"], 1.0)
    assert math.isclose(rec["offTopicFpRate"], 0.0)


def test_candidates_manifest_validation() -> None:
    candidates = load_candidates(DEFAULT_CANDIDATES_FILE)
    assert validate_candidates(candidates) == []
    ids = {c.id for c in candidates}
    assert ids == {
        "embeddinggemma-2-litert-int4",
        "embeddinggemma-2-gguf-q8_0",
        "embeddinggemma-2-gguf-q4km",
    }


def test_evaluate_candidate_with_stub_embedder() -> None:
    corpus = load_search_corpus("en")
    cand = load_candidates(DEFAULT_CANDIDATES_FILE)[0]

    def fake_embed(prompts: list[str]) -> tuple[list[list[float]], float, float]:
        vecs = []
        for idx, _ in enumerate(prompts):
            v = [0.0] * EMBEDDING_DIMENSIONS
            v[idx % EMBEDDING_DIMENSIONS] = 1.0
            vecs.append(v)
        return vecs, 12.5, 1.2

    meta, rows = evaluate_candidate(cand, corpus, embed_fn=fake_embed)
    assert meta["modelId"] == cand.id
    assert meta["totalQueries"] == len([q for q in corpus.queries if q.lang == "en"])
    assert len(rows) == meta["totalQueries"]


def test_committed_results_and_report_only_reproducibility(tmp_path: Path) -> None:
    candidates = load_candidates(DEFAULT_CANDIDATES_FILE)
    for cand in candidates:
        res_file = DEFAULT_RESULTS_DIR / f"{cand.id}.jsonl"
        assert res_file.is_file(), f"Missing committed result file {res_file}"
        meta, rows = load_model_results(res_file)
        assert meta["modelId"] == cand.id
        assert len(rows) == 80
        # Copy into temp dir to test --report-only regeneration
        (tmp_path / res_file.name).write_bytes(res_file.read_bytes())

    rebuilt = run_search_benchmark(out_dir=tmp_path, report_only=True)
    assert rebuilt.read_text(encoding="utf-8") == (DEFAULT_RESULTS_DIR / "summary.md").read_text(
        encoding="utf-8"
    )

    _, litert_rows = load_model_results(DEFAULT_RESULTS_DIR / "embeddinggemma-2-litert-int4.jsonl")
    _, q8_rows = load_model_results(DEFAULT_RESULTS_DIR / "embeddinggemma-2-gguf-q8_0.jsonl")
    cmp = compare_runtimes(litert_rows, q8_rows)
    assert cmp["pairsCompared"] > 0
    assert cmp["spearmanMean"] >= 0.90
    assert cmp["top1Agreement"] >= 0.90
