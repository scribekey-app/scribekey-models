# Search Retrieval Benchmark — EmbeddingGemma 2 Calibration

Deterministic, zero-PII host retrieval benchmark and `SearchFusion` threshold calibration suite
for `embeddinggemma-2-text-270m` across Android LiteRT-LM and macOS GGUF runtimes.

> **Guardrails**:
> - This suite is a discriminating benchmark only. It does **not** modify production catalogs
>   (`catalog/search.yaml`, `generated/`), app models, or `SearchFusion` constants.
> - Host CPU speed numbers are relative ranking signals only, not Android phone latency or memory
>   proof (see `android_qualification_protocol.md` for the 4 GB / 6 GB phone PSS gate).
> - **Gemma Prohibited Use Policy review remains OPEN** (`catalog/search.yaml:L6-L10`).

## What Is Measured

- **Frozen synthetic, zero-PII corpora** (SHA-256 verified on every load):
  - `corpus_en_v1.jsonl`: 36 English dictation & meeting sessions (54 chunks, including multi-chunk
    passages near 256 tokens and hard-negative distractors) and 32 queries (24 low-lexical-overlap
    paraphrases + 8 off-topic unanswerable queries with `relevantSessions: []`).
  - `corpus_multilingual_v1.jsonl`: 60 sessions (84 chunks) and 48 queries across the 6 priority
    non-English ScribeKey languages (`de`, `es`, `fr`, `zh`, `ru`, `ja`; 10 sessions and 8 queries
    per language, scored independently).
- **Pinned artifacts (`candidates.yaml`)**:
  1. `embeddinggemma-2-litert-int4`: Android LiteRT-LM int4 QAT (`164.6 MB`,
     `litert-community/embeddinggemma-2-text-270m-litert-lm@9be6e8b9`)
  2. `embeddinggemma-2-gguf-q8_0`: macOS GGUF Q8_0 (`309.9 MB`,
     `ggml-org/embeddinggemma-2-GGUF@6ea3e3a3`)
  3. `embeddinggemma-2-gguf-q4km`: Candidate 4-bit GGUF Q4_K_M (`181.7 MB`, quantized from
     `ggml-org/embeddinggemma-2-GGUF@6ea3e3a3` BF16 via `llama-quantize` at `llama.cpp` `571cefad`)
- **Production parity**:
  - Prompts: `task: search result | query: ...` and `title: ... | text: ...` (`EmbeddingPrompt.kt`)
  - Truncation: exact `EmbeddingPrompt.fit(prompt, maxTokens = 256)` pessimistic estimator
  - Vector post-processing: Matryoshka leading `256`-d slice + L2 normalization
    (`SearchVector.unit` / `unitVector`)
  - Session pooling: max chunk cosine per session (`SearchFusion.fuse`)

## Key Findings (from `results/summary.md`)

1. **Retrieval ranking across languages**: All three artifacts achieve `1.0000` NDCG@10, MRR@10,
   Recall@1, and Recall@3 across English and all six non-English languages (`de`, `es`, `fr`, `zh`,
   `ru`, `ja`). Cosine separation (`mean(relevant) - mean(hard_negative)`) is strongest in `de`
   (`+0.172` to `+0.189`), `ru` (`+0.162` to `+0.166`), `en` (`+0.156` to `+0.163`), and `es`
   (`+0.147` to `+0.157`), and tightest in `fr` (`+0.112` to `+0.117`), `ja` (`+0.134` to `+0.136`),
   and `zh` (`+0.136` to `+0.139`).
2. **`SearchFusion.TAU` and `SearchFusion.DELTA` calibration**:
   - The current unmeasured placeholders (`TAU = 0.35`, `DELTA = 0.15`) never bind on EmbeddingGemma
     2's dense cosine band (`0.63–0.80`): they admit **100.0%** of off-topic negative queries and
     **58.9%–60.5%** of hard negatives, collapsing meaning-only precision to **0.130–0.134**.
   - Raising `TAU` to **`0.72`** and tightening `DELTA` to **`0.05`** (or `0.08`) is unanimously
     optimal across all three artifacts: it eliminates off-topic false positives (`100% -> 0.0%`),
     cuts hard-negative false positives to `0.0%–1.6%`, preserves `0.983` recall, and raises
     meaning-only F1 from `~0.23` to **`0.967`** (LiteRT-LM) and **`0.992`** (GGUF Q8_0 / Q4_K_M).
3. **Cross-runtime agreement & 4-bit GGUF trade-off**:
   - `litert-int4` vs `gguf-q8_0`: mean `|Δcos| = 0.0145`, p95 `0.0320`, max `0.0508` (just above
     the `0.05` spike tolerance on 1,632 pairs), mean Spearman **`0.9416`** (`>= 0.90`), Top-1
     agreement **`92.5%`**.
   - `gguf-q8_0` vs `gguf-q4km`: mean `|Δcos| = 0.0112`, p95 `0.0253`, max **`0.0452`** (`<= 0.05`),
     mean Spearman **`0.9578`**, Top-1 agreement **`95.0%`**, while cutting GGUF size by **41.4%**
     (`181.7 MB` vs `309.9 MB`). Against LiteRT-LM, `gguf-q4km` reaches max `|Δcos| = 0.0637` and
     Spearman mean `0.9213`.

## Reproduce

### Regenerate `results/summary.md` from committed JSONL outputs (no models needed)

```bash
scribekey-models searchbench --report-only
# or:
python bench/search/run.py --report-only
```

### Run live against verified local model files

```bash
uv venv /tmp/search-bench-venv --python 3.12
uv pip install --python /tmp/search-bench-venv/bin/python -r bench/search/requirements.txt

# Delete bench/search/results/*.jsonl to force a fresh run, then:
/tmp/search-bench-venv/bin/python bench/search/run.py \
  --local-model embeddinggemma-2-litert-int4=/path/to/embeddinggemma-2-text-270m.litertlm \
  --local-model embeddinggemma-2-gguf-q8_0=/path/to/embeddinggemma-2-Q8_0.gguf \
  --local-model embeddinggemma-2-gguf-q4km=/path/to/embeddinggemma-2-Q4_K_M.gguf \
  --llama-embedding-bin /path/to/llama-embedding \
  --out bench/search/results
```

To build `embeddinggemma-2-Q4_K_M.gguf` from `ggml-org/embeddinggemma-2-GGUF@6ea3e3a3`:

```bash
llama-quantize embeddinggemma-2-BF16.gguf embeddinggemma-2-Q4_K_M.gguf Q4_K_M
```

## Android Qualification Protocol

See [`android_qualification_protocol.md`](android_qualification_protocol.md) for the physical
4 GB and 6 GB Android device PSS profiling steps and pass/fail memory ceilings at 256-token
passages.
