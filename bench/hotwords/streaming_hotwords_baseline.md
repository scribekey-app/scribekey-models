# Host `OnlineRecognizer` Streaming Hotwords Benchmark

- **Generated at**: `2026-12-22T11:44:39Z`
- **sherpa-onnx**: `2.0.2` (`num_threads=1`, `provider=cpu`)
- **Host**: `Linux x86_64` (`Intel(R) Xeon(R) CPU @ 2.30GHz`)
- **Dataset**: `340` Piper entity clips (`290` entity-bearing + `50` control) + `20` silence/room-tone clips (>= 3 s)

The scored speech rows are the 22 Dec Linux measurements. The Zipformer status now applies the all-text silence gate. A separate Apple M4 run found 0/40 non-empty silence clips with Zipformer greedy. The expanded beam sweep and tuning are pending.

> **Note:** Host CPU latency is a relative screening signal for comparing decoding methods
> and hotword list sizes, not a substitute for Android 4 GB and 6 GB phone budgets.

## Summary Table

| Model | Chunk | Method | Hotwords | Blank / Paths / Score | Chunk Med / p95 / Max (ms) | RTF (RTFx) | Entity Recall | Control WER (Δ vs greedy) | Silence Halluc. (HW / Any) | Repeat HW (Same-Frame) | Repeat Word | Status |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `greedy_search` | 0 | 0.0 / 4 / None | 384.1 / 415.7 / 604.5 | 0.786 (1.3x) | 33.33% (195/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `modified_beam_search` | 0 | 0.0 / 4 / 1.5 | 449.5 / 489.1 / 896.5 | 0.906 (1.1x) | 34.87% (204/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `modified_beam_search` | 20 | 0.0 / 4 / 1.5 | 451.0 / 495.9 / 738.8 | 0.912 (1.1x) | 54.87% (321/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-3.5-0.6b-560ms` | 560 ms | `modified_beam_search` | 100 | 0.0 / 4 / 1.5 | 453.2 / 496.5 / 706.2 | 0.915 (1.1x) | 54.19% (317/585) | 2.14% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.29% | PASS |
| `nemotron-en-0.6b` | 560 ms | `greedy_search` | 0 | 0.0 / 4 / None | 405.1 / 442.0 / 672.5 | 0.834 (1.2x) | 48.03% (281/585) | 0.54% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-en-0.6b` | 560 ms | `modified_beam_search` | 0 | 0.0 / 4 / 1.5 | 427.9 / 467.8 / 780.3 | 0.878 (1.1x) | 48.72% (285/585) | 0.36% (-0.18 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-en-0.6b` | 560 ms | `modified_beam_search` | 20 | 0.0 / 4 / 1.5 | 428.1 / 462.8 / 769.2 | 0.878 (1.1x) | 60.51% (354/585) | 0.36% (-0.18 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `nemotron-en-0.6b` | 560 ms | `modified_beam_search` | 100 | 0.0 / 4 / 1.5 | 429.4 / 465.3 / 709.1 | 0.879 (1.1x) | 60.34% (353/585) | 0.36% (-0.18 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.00% | PASS |
| `zipformer-en-live` | 320 ms | `greedy_search` | 0 | 0.0 / 4 / None | 39.3 / 41.8 / 80.2 | 0.151 (6.6x) | 37.61% (220/585) | 1.96% (+0.00 pp) | 0/20 (0/20) | 0.00% (0, sf=0) | 0.29% | PASS |
| `zipformer-en-live` | 320 ms | `modified_beam_search` | 0 | 0.0 / 4 / 1.5 | 41.0 / 43.4 / 86.8 | 0.158 (6.3x) | 39.32% (230/585) | 1.96% (+0.00 pp) | 0/20 (10/20) | 0.00% (0, sf=0) | 0.29% | FAIL (silence_with_text(10>0)) |
| `zipformer-en-live` | 320 ms | `modified_beam_search` | 20 | 0.0 / 4 / 1.5 | 41.1 / 44.7 / 81.3 | 0.159 (6.3x) | 54.19% (317/585) | 1.96% (+0.00 pp) | 0/20 (10/20) | 0.00% (0, sf=0) | 0.29% | FAIL (silence_with_text(10>0)) |
| `zipformer-en-live` | 320 ms | `modified_beam_search` | 100 | 0.0 / 4 / 1.5 | 40.8 / 43.0 / 77.6 | 0.157 (6.4x) | 53.33% (312/585) | 1.96% (+0.00 pp) | 0/20 (10/20) | 0.00% (0, sf=0) | 0.29% | FAIL (silence_with_text(10>0)) |
| `parakeet-unified-0.6b-streaming-560ms` | 560 ms | `greedy_search` | 0 | — | — | — | — | — | — | — | — | DIAGNOSTIC FAIL (one-clip p95 3544 ms >= 560 ms; full greedy sweep stopped) |
| `parakeet-unified-0.6b-streaming-560ms` | 560 ms | `modified_beam_search` | 0 | — | — | — | — | — | — | — | — | UNSUPPORTED (sherpa-onnx 2.0.2 buffered recognizer requires greedy_search) |
| `parakeet-unified-0.6b-streaming-560ms` | 560 ms | `modified_beam_search` | 20 | — | — | — | — | — | — | — | — | UNSUPPORTED (sherpa-onnx 2.0.2 buffered recognizer requires greedy_search) |
| `parakeet-unified-0.6b-streaming-560ms` | 560 ms | `modified_beam_search` | 100 | — | — | — | — | — | — | — | — | UNSUPPORTED (sherpa-onnx 2.0.2 buffered recognizer requires greedy_search) |

## Guardrail Thresholds

- **Chunk latency**: FAIL if `p95 chunk decode time >= chunk duration` (560 ms for NeMo transducers, 320 ms for Zipformer).
- **Silence hallucinations**: FAIL if a silence clip emits a listed hotword or more clips emit text than with greedy.
- **Hint benefit**: FAIL for a hinted run with recall gain below 5 points or control WER more than 0.5 points above greedy.
- **Repeated hotwords**: FAIL if consecutive repeated spoken hotword clips exceed the model's `greedy_search` baseline.

## Zipformer tuning checkpoint

`blankPenalty=-1.0`, `maxActivePaths=4`, and `hotwordsScore=1.5` produced `AND` on
the first three-second digital-zero clip at 0, 20, and 100 hints. Greedy produced no
text across all 40 extended clips. This beam setting fails the silence gate. The
screen stops after the first non-empty result for a setting and hint count.

The remaining tuning points and full expanded beam measurements are pending.

## Retired Parakeet Unified Live preview

The catalogue pins a buffered streaming export with a matching Parakeet Unified vocabulary.
Sherpa-onnx 2.0.2 selects a recognizer that supports only greedy search. Beam configurations at
0, 20, and 100 hints cannot run on that recognizer.
The native constructor exited 255 with `Unsupported decoding method: modified_beam_search`
before a stream could be created.
[Recognizer dispatch](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.2/sherpa-onnx/csrc/online-recognizer-impl.cc#L99-L119),
[decoder construction](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.2/sherpa-onnx/csrc/online-recognizer-transducer-nemo-parakeet-unified-impl.h#L139-L149).

The 3.263-second `libritts-0-00` greedy diagnostic decoded six active chunks at p95 **3544 ms**
against 560 ms, with **20.79 s** spent draining the 800 ms padded tail. The full
greedy run was stopped after about two minutes without a completed row. The diagnostic provides
no corpus-level recall, control WER, or silence rate. Keep hints disabled for existing installs.
