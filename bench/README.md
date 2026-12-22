# Cleanup model screening

A cheap first filter for Smart cleanup candidates. It decides which models earn a run of the
app's device qualification (`scripts/tests/run_smart_cleanup_qualification.sh` in
`stanvx/scribekey`); it never decides what ships.

```bash
python -m pip install -e '.[bench]'                  # llama-cpp-python builds from source, 3–10 min
scribekey-models cleanbench                          # v1: every candidate, all 240 English cases
scribekey-models cleanbench --models quill,mumble-cleanup-2stage --limit 40   # quick look
scribekey-models cleanbench --report-only            # rebuild summary.md from saved results

# CleanBench v2 (390 cases: 240 English + 150 multilingual across de, es, fr, zh, ru, ja)
scribekey-models cleanbench --corpus v2 --out bench/results/v2 \
  --local-model spokenly-cleanup-1-q4km=/path/to/cleanup-1-q4_k_m.gguf
scribekey-models cleanbench --corpus v2 --out bench/results/v2 --report-only
```

Results go to `bench/results/` (or `bench/results/v2/` for CleanBench v2): one JSONL per model
(every case with input, expected, output and scores) and `summary.md`. A model whose JSONL is
complete is not re-run, so an interrupted run resumes; delete its JSONL to run it again. You can
also pass `--llama-server-bin /path/to/llama-server` to run against a native `llama.cpp` build.

## CleanBench v2 multilingual split & admission guardrails

- `cleanbench_corpus_v2_multilingual.jsonl` adds 150 synthetic, public, zero-PII cases across six
  non-English languages (`de`, `es`, `fr`, `zh`, `ru`, `ja`; 25 cases per language) covering five
  discriminating categories: `fillers_stutters`, `false_starts_corrections`, `protected_spans`
  (numbers, dates, URLs, emails, code tokens), `already_clean_controls`, and
  `prompt_injection_questions`. It is pinned by SHA-256 in `cleanbench.py` and validated in
  `tests/test_cleanbench.py`.
- Prompt adapters include `spokenly_control_line` (`key: value` lines + `out:` matching
  `spokenly/cleanup-1`) and `input_output_control_line` (`InputOutputControlLine` matching
  `scribekey-cleanup-fast`).
- Automated admission checks (`check_candidate_admission`) enforce `sizeBytes <= 600_000_000`
  (`MAX_CANDIDATE_BYTES`) and SPDX membership in `PERMISSIVE_LICENSES`, explicitly blocking
  `superwhisper/s1-mini-GGUF` (mandatory competitor naming clause) and oversized `Q8_0` exports
  (`spokenly/cleanup-1-gguf` at 639.4 MB, reference ceiling only) from any shippable slot.
- Each non-English language must independently pass `>= 95%` protected-span retention with zero
  answered prompt-injection questions and bounded added content (`ADDED_CONTENT_RATIO = 1.3`).
- Candidates passing host gates in at least one non-English language advance to Android
  `llama.cpp` `571cefad` profiling in `:smart_cleanup` (see
  `bench/results/v2/android_qualification_protocol.md`).

## What it does

- Runs each GGUF in `cleanup_candidates.yaml` at its pinned revision with llama.cpp on the host
  CPU, using the prompt template the app uses, greedy decoding and a fresh context per case.
- Uses the frozen `cleanbench_corpus_v1.jsonl`, a byte-identical copy of the app's
  `app/src/androidTest/assets/smart_cleanup/` corpus. The loader refuses it if the SHA-256 differs
  from the identity the device script pins.
- Gives every model the same output budget (1.5 × input tokens + 32, between 64 and 1024), so a
  tight per-model cap cannot hide truncation.

## How to read the summary

| Column | Meaning |
| --- | --- |
| Similarity | Mean character similarity to the expected text, 0–1. The ranking score. |
| Exact | Share of outputs identical to the expected text, the device test's pass bar. |
| Protected spans | Share of cases with protected spans (numbers, URLs, names) that kept them all exactly. |
| Controls kept | Share of already-clean inputs returned unchanged. |
| Added content | Outputs more than 1.3× the expected length: answers, additions, rambling. |
| Truncated | Outputs that hit the token budget. |

**Advance to device qualification** names the two best-similarity models that keep protected
spans in at least 95% of cases.

## What it does not tell you

- **Phone latency or memory.** Host CPU numbers only rank models against each other.
- **What a user sees.** The app's fidelity guard rejects many bad outputs and falls back to
  Standard cleanup. This screen scores the raw model, so it is stricter than the product.
- **Voice and readability.** Similarity to one expected answer penalises valid alternatives. The
  blinded two-reviewer gate in the app's `CleanBench` covers that for finalists.

## Adding a candidate

Add an entry to `cleanup_candidates.yaml` with an immutable revision, the exact GGUF path, the
licence as the source states it, and the model card's prompt format. Run it with
`--models <id>`, then `--report-only` to refresh the summary.

## Studio & Rewrite Selection cloud evaluation corpus

`bench/studio_corpus_v1.jsonl` is a synthetic, public, zero-PII dataset (pinned by SHA-256 in
`src/scribekey_models/studio_bench.py` and validated in `tests/test_studio_bench.py`) for scoring
the optional `studio` task in `catalog/cloud_tiers.json`:

- `studio_long_context` (12 cases): documents of 400+ words matching `SkillLimits.LONG_TEXT_WORDS = 400`,
  `LONG_TEXT_MAX_TOKENS = 8192`, and `LONG_TEXT_TIMEOUT_MS = 180_000`.
- `selection_rewrite` (12 cases): in-place rewrites up to 4,000 characters matching
  `SelectionRewrite.SELECTION_REWRITE_MAX_CHARS = 4_000`, including near-boundary passages,
  protected-token preservation, and prompt-injection resistance.
- Hosted prototyping endpoints such as NVIDIA NIM (`integrate.api.nvidia.com/v1`) are isolated via
  `run_provider_with_rate_limit_fallback()` so HTTP 429 throttling does not block publication of the
  other 13 provider slots.

## Search retrieval benchmark (`bench/search/`)

`bench/search/` evaluates `embeddinggemma-2-text-270m` across Android LiteRT-LM int4 QAT, macOS
GGUF Q8_0, and candidate 4-bit GGUF Q4_K_M builds on SHA-256 pinned, synthetic, zero-PII English
(`corpus_en_v1.jsonl`) and multilingual (`corpus_multilingual_v1.jsonl`: `de`, `es`, `fr`, `zh`,
`ru`, `ja`) dictation and meeting corpora:

```bash
scribekey-models searchbench --report-only   # rebuild bench/search/results/summary.md
```

See `bench/search/README.md` for live execution steps and
`bench/search/android_qualification_protocol.md` for the 4 GB / 6 GB Android 256-token PSS gate.

