# Host `OnlineRecognizer` Streaming Hotwords Benchmark

- **Generated at**: `2026-12-22T11:44:39Z`
- **sherpa-onnx**: `2.0.2` (`num_threads=1`, `provider=cpu`, `hotwords_score=1.5`)
- **Host**: `Linux x86_64` (`Intel(R) Xeon(R) CPU @ 2.30GHz`)
- **Dataset**: `340` Piper entity clips (`290` entity-bearing + `50` control) + `20` silence/room-tone clips (>= 3 s)

> **Note:** Host CPU latency is a relative screening signal for comparing decoding methods
> and hotword list sizes, not a substitute for Android 4 GB and 6 GB phone budgets.

## Summary Table

| Model | Chunk | Method | Hotwords | Chunk Med / p95 / Max (ms) | RTF (RTFx) | Entity Recall | Control WER (Δ vs greedy) | Silence Halluc. (HW / Any) | Repeat HW (Same-Frame) | Repeat Word | Status |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `greedy_search` | 0 | 384.1 / 415.7 / 604.5 | 0.786 (1.3x) | 33.33% (195/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `modified_beam_search` | 0 | 449.5 / 489.1 / 896.5 | 0.906 (1.1x) | 34.87% (204/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `modified_beam_search` | 20 | 451.0 / 495.9 / 738.8 | 0.912 (1.1x) | 54.87% (321/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `modified_beam_search` | 100 | 453.2 / 496.5 / 706.2 | 0.915 (1.1x) | 54.19% (317/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.29% | PASS |
| `nemotron-en-0.6b` | 560 ms | `greedy_search` | 0 | 405.1 / 442.0 / 672.5 | 0.834 (1.2x) | 48.03% (281/585) | 0.54% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-en-0.6b` | 560 ms | `modified_beam_search` | 0 | 427.9 / 467.8 / 780.3 | 0.878 (1.1x) | 48.72% (285/585) | 0.36% (-0.18 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-en-0.6b` | 560 ms | `modified_beam_search` | 20 | 428.1 / 462.8 / 769.2 | 0.878 (1.1x) | 60.51% (354/585) | 0.36% (-0.18 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-en-0.6b` | 560 ms | `modified_beam_search` | 100 | 429.4 / 465.3 / 709.1 | 0.879 (1.1x) | 60.34% (353/585) | 0.36% (-0.18 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `zipformer-en-live` | 320 ms | `greedy_search` | 0 | 39.3 / 41.8 / 80.2 | 0.151 (6.6x) | 37.61% (220/585) | 1.96% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.29% | PASS |
| `zipformer-en-live` | 320 ms | `modified_beam_search` | 0 | 41.0 / 43.4 / 86.8 | 0.158 (6.3x) | 39.32% (230/585) | 1.96% (+0.00 pp) | 0/20 (10/20) | 0.00% (0, sf=0) | 0.29% | PASS |
| `zipformer-en-live` | 320 ms | `modified_beam_search` | 20 | 41.1 / 44.7 / 81.3 | 0.159 (6.3x) | 54.19% (317/585) | 1.96% (+0.00 pp) | 0/20 (10/20) | 0.00% (0, sf=0) | 0.29% | PASS |
| `zipformer-en-live` | 320 ms | `modified_beam_search` | 100 | 40.8 / 43.0 / 77.6 | 0.157 (6.4x) | 53.33% (312/585) | 1.96% (+0.00 pp) | 0/20 (10/20) | 0.00% (0, sf=0) | 0.29% | PASS |

## Guardrail Thresholds

- **Chunk latency**: FAIL if `p95 chunk decode time > chunk duration` (560 ms for Nemotron, 320 ms for Zipformer).
- **Silence hallucinations**: FAIL if any of the 20 silence / room-tone clips emits a listed hotword.
- **Repeated hotwords**: FAIL if consecutive repeated spoken hotword clips exceed the model's `greedy_search` baseline.
