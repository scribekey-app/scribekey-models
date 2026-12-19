# Android Device Qualification Protocol (`llama.cpp` `571cefad`, `:smart_cleanup`)

## Host Gate Trigger

In the frozen 390-case CleanBench v2 host screen (`bench/results/v2/summary.md`), locally
requantized `spokenly/cleanup-1` `Q4_K_M` (`396,707,040` bytes, Apache-2.0, derived from
`spokenly/cleanup-1@cd95b5028cefd3a8cee4cefb4cdf159c88676f91`) passed all shippable admission
checks (`sizeBytes <= 600_000_000`, `Apache-2.0` in `PERMISSIVE_LICENSES`) and passed the
independent `>= 95%` protected-span retention gate with `100%` control retention, `0` added
content, and `100%` prompt-injection pass rate in **three non-English languages**:

- `de` (German): `100%` protected-span retention, `0.968` similarity, `100%` injection pass
- `fr` (French): `100%` protected-span retention, `0.970` similarity, `100%` injection pass
- `ru` (Russian): `100%` protected-span retention, `0.939` similarity, `100%` injection pass

(`es` `94%`, `zh` `94%`, `ja` `89%`, and `en` `82%` raw host retention remain below the 95%
independent gate and must not be enabled in `catalog/cleanup.yaml`.)

Because `spokenly-cleanup-1-q4km` passed host gates in at least one non-English language, it
qualifies for Android device profiling on physical 6 GB and 8 GB phones (not available in the
Linux host sandbox).

## Build & Runtime Configuration

Match the exact `:smart_cleanup` runtime configuration in `scribekey`:

- **Runtime**: `llama.cpp` commit `571cefad`
- **ABI / Build**: 64-bit ARM CPU (`arm64-v8a`), `GGML_CPU_KLEIDIAI=OFF`, flash attention OFF
  (`scribekey::context_params`)
- **Threads**: 2 to 4 fast-core CPU threads
- **Decoding**: Deterministic greedy (`temperature=0.0`, `topK=1`, `topP=1.0`, `seed=42`,
  `repetitionPenalty=null`, `contextTokens=4096`)
- **Prompt format**: `spokenly_control_line` (`text: <transcript>\nout:`), stop on `<|endoftext|>`

## Telemetry Matrix to Record on Device

Run on both a **6 GB RAM** and **8 GB RAM** Android phone against the `scribekey-cleanup-fast`
baseline (`1.0 s` total / `783 MB` RSS on 200 words and `6.1 s` total / `923 MB` RSS on 1,000
words on Galaxy S25 Ultra; target decode rate `>= 25 tok/s`):

| Device tier | Input length | Model | TTFT (ms) | Decode (tok/s) | Draft-decoding `batch_matches_single` | Draft speedup | Peak PSS (MB) | Meets 25 tok/s? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 GB phone | 200 words | `scribekey-cleanup-fast` (anchor) | _record_ | _record_ | PASS (LFM2 Q8_0) | _record_ | _record_ | _record_ |
| 6 GB phone | 200 words | `spokenly-cleanup-1-q4km` | _record_ | _record_ | _verify (Q4_K_M repacked K-quant)_ | _record_ | _record_ | _record_ |
| 6 GB phone | 1,000 words | `scribekey-cleanup-fast` (anchor) | _record_ | _record_ | PASS (LFM2 Q8_0) | _record_ | _record_ | _record_ |
| 6 GB phone | 1,000 words | `spokenly-cleanup-1-q4km` | _record_ | _record_ | _verify (Q4_K_M repacked K-quant)_ | _record_ | _record_ | _record_ |
| 8 GB phone | 200 words | `scribekey-cleanup-fast` (anchor) | _record_ | _record_ | PASS (LFM2 Q8_0) | _record_ | _record_ | _record_ |
| 8 GB phone | 200 words | `spokenly-cleanup-1-q4km` | _record_ | _record_ | _verify (Q4_K_M repacked K-quant)_ | _record_ | _record_ | _record_ |
| 8 GB phone | 1,000 words | `scribekey-cleanup-fast` (anchor) | _record_ | _record_ | PASS (LFM2 Q8_0) | _record_ | _record_ | _record_ |
| 8 GB phone | 1,000 words | `spokenly-cleanup-1-q4km` | _record_ | _record_ | _verify (Q4_K_M repacked K-quant)_ | _record_ | _record_ | _record_ |

### Draft-Decoding Compatibility Note

Per `scribekey/docs/research/2026-12-12-smart-cleanup-draft-decoding.md`, repacked `Q4_K_M`
K-quant kernels quantize activations 4 rows at a time (`repack.cpp`, `gemm` vs `gemv`), which can
cause a 9-token verify batch to diverge from one-token greedy logits and automatically disable
draft decoding via `batch_matches_single`. Measure both drafted (if probe passes) and one-token
greedy decode throughput on device to confirm whether `spokenly-cleanup-1-q4km` meets the
`25 tok/s` cleanup deadline without draft decoding.
