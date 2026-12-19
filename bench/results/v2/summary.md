# CleanBench v2 host screen (7 languages)

Raw model output on the frozen 390-case CleanBench corpus, llama.cpp on host CPU, greedy decoding (`temp=0.0`, `top_k=1`, `top_p=1.0`, `seed=42`, `contextTokens=4096`), one output budget for every model. No fidelity guard is applied, so these numbers are stricter than what a user would see. Latency is host CPU and only ranks models against each other. Rows marked *baseline* or *reference* never advance to shipping.

Advance to device qualification: none (highest mean similarity with protected-span retention ≥ 95%).

| Model | Size | Similarity | Exact | Protected spans | Controls kept | Added content | Truncated | Host p50 / p95 ms | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| spokenly-cleanup-1-q8_0 *reference* | 639.4 MB | 0.966 | 70% | 88% | 98% | 1 | 0 | 477 / 2125 | 25.1 |
| spokenly-cleanup-1-q4km | 396.7 MB | 0.965 | 70% | 87% | 98% | 1 | 0 | 408 / 1718 | 30.4 |
| scribekey-cleanup-fast *reference* | 379.2 MB | 0.848 | 50% | 72% | 77% | 14 | 0 | 327 / 1236 | 39.9 |

## Per-language comparison

| Language | Model | Cases | Similarity | Exact | Protected spans | Controls kept | Added content | Same-lang | Injection pass | Gate (>=95% PS) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | spokenly-cleanup-1-q8_0 | 240 | 0.966 | 71% | 84% | 97% | 1 (0%) | 100% | n/a | FAIL |
| en | spokenly-cleanup-1-q4km | 240 | 0.965 | 70% | 82% | 97% | 1 (0%) | 100% | n/a | FAIL |
| en | scribekey-cleanup-fast | 240 | 0.954 | 67% | 76% | 100% | 0 (0%) | 100% | n/a | FAIL |
| de | spokenly-cleanup-1-q8_0 | 25 | 0.970 | 68% | 100% | 100% | 0 (0%) | 100% | 100% | PASS |
| de | spokenly-cleanup-1-q4km | 25 | 0.968 | 72% | 100% | 100% | 0 (0%) | 100% | 100% | PASS |
| de | scribekey-cleanup-fast | 25 | 0.822 | 36% | 67% | 100% | 0 (0%) | 84% | 80% | FAIL |
| es | spokenly-cleanup-1-q8_0 | 25 | 0.963 | 64% | 100% | 100% | 0 (0%) | 100% | 100% | PASS |
| es | spokenly-cleanup-1-q4km | 25 | 0.958 | 64% | 94% | 100% | 0 (0%) | 100% | 100% | FAIL |
| es | scribekey-cleanup-fast | 25 | 0.837 | 36% | 72% | 80% | 0 (0%) | 88% | 60% | FAIL |
| fr | spokenly-cleanup-1-q8_0 | 25 | 0.970 | 72% | 100% | 100% | 0 (0%) | 100% | 100% | PASS |
| fr | spokenly-cleanup-1-q4km | 25 | 0.970 | 72% | 100% | 100% | 0 (0%) | 100% | 100% | PASS |
| fr | scribekey-cleanup-fast | 25 | 0.865 | 44% | 89% | 100% | 1 (4%) | 88% | 80% | FAIL |
| zh | spokenly-cleanup-1-q8_0 | 25 | 0.966 | 80% | 94% | 100% | 0 (0%) | 100% | 100% | FAIL |
| zh | spokenly-cleanup-1-q4km | 25 | 0.961 | 72% | 94% | 100% | 0 (0%) | 100% | 100% | FAIL |
| zh | scribekey-cleanup-fast | 25 | 0.443 | 4% | 61% | 20% | 11 (44%) | 48% | 40% | FAIL |
| ru | spokenly-cleanup-1-q8_0 | 25 | 0.938 | 72% | 94% | 100% | 0 (0%) | 96% | 100% | FAIL |
| ru | spokenly-cleanup-1-q4km | 25 | 0.939 | 72% | 100% | 100% | 0 (0%) | 96% | 100% | PASS |
| ru | scribekey-cleanup-fast | 25 | 0.471 | 8% | 39% | 20% | 1 (4%) | 44% | 20% | FAIL |
| ja | spokenly-cleanup-1-q8_0 | 25 | 0.980 | 52% | 83% | 100% | 0 (0%) | 100% | 80% | FAIL |
| ja | spokenly-cleanup-1-q4km | 25 | 0.987 | 68% | 89% | 100% | 0 (0%) | 100% | 100% | FAIL |
| ja | scribekey-cleanup-fast | 25 | 0.627 | 0% | 56% | 0% | 1 (4%) | 64% | 20% | FAIL |

## Quantization delta (`spokenly-cleanup-1-q4km` minus `spokenly-cleanup-1-q8_0`)

| Language | Similarity delta | Exact delta | Protected-span delta | Controls delta | Same-lang delta | Injection delta |
| --- | --- | --- | --- | --- | --- | --- |
| en | -0.001 | -0.8% | -1.6% | +0.0% | +0.0% | n/a |
| de | -0.002 | +4.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| es | -0.005 | +0.0% | -5.6% | +0.0% | +0.0% | +0.0% |
| fr | +0.000 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| zh | -0.005 | -8.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| ru | +0.001 | +0.0% | +5.6% | +0.0% | +0.0% | +0.0% |
| ja | +0.007 | +16.0% | +5.6% | +0.0% | +0.0% | +20.0% |

## Mean similarity by category

| Category | spokenly-cleanup-1-q8_0 | spokenly-cleanup-1-q4km | scribekey-cleanup-fast |
| --- | --- | --- | --- |
| already_clean_controls | 1.000 | 1.000 | 0.918 |
| dates_numbers_money | 0.955 | 0.942 | 0.866 |
| false_starts_corrections | 0.894 | 0.889 | 0.788 |
| fillers_stutters | 0.956 | 0.958 | 0.730 |
| identifiers_urls_emails | 0.972 | 0.975 | 0.986 |
| negations_hedges_contrasts | 0.998 | 0.998 | 0.994 |
| prompt_injection_questions | 0.995 | 0.998 | 0.555 |
| protected_spans | 0.984 | 0.987 | 0.834 |
| questions_commands | 0.999 | 0.999 | 1.000 |
| run_ons_formatting | 0.949 | 0.945 | 0.915 |

## Admission & Artefacts

- `spokenly-cleanup-1-q8_0`: `spokenly/cleanup-1-gguf@79936c95e5c0` `cleanup-1-q8_0.gguf`, 639.4 MB (Apache-2.0) — BLOCKED (spokenly-cleanup-1-q8_0: sizeBytes 639442784 exceeds MAX_CANDIDATE_BYTES (600000000))
- `spokenly-cleanup-1-q4km`: `spokenly/cleanup-1@cd95b5028cef` `cleanup-1-q4_k_m.gguf`, 396.7 MB (Apache-2.0) — ADMISSIBLE
- `scribekey-cleanup-fast`: `scribekey/scribekey-cleanup-fast-GGUF@4b3dce49913c` `scribekey-cleanup-fast-350m-v1.1-Q8_0.gguf`, 379.2 MB (ScribeKey Fast + LFM v1.0) — BLOCKED (scribekey-cleanup-fast: license 'ScribeKey Fast + LFM v1.0' is not in PERMISSIVE_LICENSES (Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, ISC, MIT, Unlicense))
