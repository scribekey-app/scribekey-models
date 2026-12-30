# Android Device Qualification Protocol — EmbeddingGemma 2 (`LiteRtLmRuntime`, 256-Token Passages)

## Purpose & Scope

The `litert-community/embeddinggemma-2-text-270m-litert-lm` model card reports **334 MB** resident
CPU memory on a Samsung Galaxy S26 Ultra at **128-token** input, leaving **256-token** passage
memory on 4 GB and 6 GB Android phones unmeasured. Because of this gap,
`catalog/search.yaml` currently gates `embeddinggemma-2-text-270m` at `minDeviceMemoryGb: 6` and
`experimental: true`.

This protocol defines the repeatable on-device Android profiling run required to measure cold/warm
load time, per-chunk latency, throughput, and peak PSS memory at `passageTokens: 256` before
lowering `minDeviceMemoryGb` to `4` or graduating Search by meaning from experimental status.

> **Governance note**: Passing device memory and latency ceilings is necessary but not sufficient
> for graduation. The Gemma Prohibited Use Policy review (`catalog/search.yaml:L6-L10`) remains
> **OPEN** and requires owner sign-off independently of this qualification run.

## Production Runtime Alignment

Match the exact Android wiring in `scribekey`:

- **Catalog constraints** (`app/src/main/java/app/scribekey/search/SearchModelCatalog.kt:L49-L76`):
  - `bundleFileName`: `embeddinggemma-2-text-270m.litertlm` (`.litertlm` suffix required)
  - `runtimeFamily`: `litert-lm`
  - `backends`: `[cpu]`
  - `supportedAbis`: `[arm64-v8a, x86_64]` (64-bit process only)
  - `embeddingDimensions`: `256`, `normalizeEmbeddings`: `true`, `passageTokens`: `256`
- **Runtime configuration** (`app/src/main/java/app/scribekey/search/TextEmbedder.kt:L160-L206`):
  - `EmbeddingEngineConfig(backend = Backend.CPU(threadCount = 2), maxInputLength = 256)`
  - `EmbeddingOptions(normalize = true, outputSize = 256)`
  - Idle unload timer: `IDLE_UNLOAD_MILLIS = 60_000L` (model runs in the main app process and
    must explicitly `unload()` before audio recording starts).
- **Prompting & truncation** (`shared/src/commonMain/kotlin/app/scribekey/search/EmbeddingPrompt.kt`):
  - Query: `task: search result | query: <text>`
  - Passage: `title: <trimmed[:120] or none> | text: <text>`
  - Fitted via `EmbeddingPrompt.fit(prompt, maxTokens = 256)`.

## Target Device Tiers & Pass/Fail Memory Ceilings

Run the identical workload on at least one physical **4 GB RAM** (`arm64-v8a`, Android API >= 28)
and one physical **6 GB RAM** (`arm64-v8a`, Android API >= 28) device.

| Device tier | Total RAM | Baseline Idle App PSS | Peak PSS Ceiling (Embedding Active) | Post-Unload PSS Ceiling (after `unload()`) | LMK / OOM Tolerance | Query Latency Ceiling (p95) | Backfill Chunk Latency Ceiling (p95, 256 tok) |
| --- | ---: | --- | ---: | ---: | :---: | ---: | ---: |
| **4 GB target** | 4 GB | Record before load | **<= 550 MB** total app PSS (**<= 400 MB** incremental delta over idle) | Within **+40 MB** of baseline idle within 5 s of `unload()` | **0** LMK kills / OOMs | **<= 350 ms** | **<= 600 ms** |
| **6 GB target** | 6 GB | Record before load | **<= 700 MB** total app PSS (**<= 450 MB** incremental delta over idle) | Within **+40 MB** of baseline idle within 5 s of `unload()` | **0** LMK kills / OOMs | **<= 250 ms** | **<= 450 ms** |

### Pass / Fail Eligibility Rules

- **Eligible for `minDeviceMemoryGb: 4`**: The 4 GB device passes **all** ceilings above across
  both the 256-token passage backfill sweep and the recording-transition `unload()` stress check,
  with zero `lowmemorykiller` kills and `peak_pss <= 550 MB` (`delta_pss <= 400 MB`).
- **Keep `minDeviceMemoryGb: 6`**: If the 4 GB device exceeds `550 MB` total PSS, exceeds `400 MB`
  incremental PSS, fails to reclaim memory within `+40 MB` after `unload()`, or triggers LMK
  eviction during background indexing, `minDeviceMemoryGb` MUST remain `6`.

## Step-by-Step Profiling Procedure

### 1. Prepare Device & Verify Artifact Pin

1. Ensure the device is at room temperature, battery > 50%, screen unlocked, and background apps
   closed.
2. Verify the installed `.litertlm` file on device matches the pinned catalog artifact:
   - Revision: `9be6e8b90982095dc05c2bd162e4b954ee4dbac7`
   - Size: `164,626,432` bytes
   - SHA-256: `2d079ee2f6f066b1f368e8d7c819f55214eaef1d0513b312321901f30ab286fb`
3. Cold-launch ScribeKey, wait 15 seconds on the library screen (do **not** open Search yet), and
   record baseline idle PSS:

```bash
adb shell dumpsys meminfo app.scribekey | grep -E "TOTAL PSS|Native Heap|Dalvik Heap|Graphics|Private Dirty|Unknown"
```

### 2. Measure Cold Load & Warm Load Time

1. Open Search by meaning (triggers `OnDemandTextEmbedder.preload()` with `LiteRtLmRuntime` on
   `Backend.CPU(threadCount = 2)` and `maxInputLength = 256`).
2. Record **cold load time (ms)** from `EmbeddingEngine.initialize()` start to completion (first
   run after clearing `SearchModel.cacheDirectory`).
3. Trigger `unload()`, wait 5 seconds, re-open Search (with XNNPACK cache warm), and record
   **warm load time (ms)**.

### 3. Measure 256-Token Passage Throughput & Peak PSS

1. Prepare a 50-passage test batch drawn from `bench/search/corpus_en_v1.jsonl` multi-chunk
   sessions (each passage formatted with `EmbeddingPrompt.passage` and padded/selected to
   220–256 tokens after `EmbeddingPrompt.fit(..., 256)`).
2. Start a 250 ms PSS sampler in a separate shell while running sequential `embed()` calls on all
   50 passages (plus 10 short queries formatted with `EmbeddingPrompt.query`):

```bash
# Run in a background terminal while the 50-passage backfill runs on device
while true; do
  ts=$(date +%H:%M:%S.%3N)
  pss=$(adb shell dumpsys meminfo app.scribekey | awk '/TOTAL PSS:/ {print $3}')
  native=$(adb shell dumpsys meminfo app.scribekey | awk '/Native Heap / {print $3; exit}')
  echo "$ts total_pss_kb=$pss native_pss_kb=$native"
  sleep 0.25
done | tee /tmp/search_pss_trace.log
```

3. Record:
   - **Per-chunk latency (ms)**: p50, p95, and max across the 50 passages at 256 tokens.
   - **Throughput (chunks/sec)** and **Query latency (ms)** (p50, p95 across 10 queries).
   - **Peak TOTAL PSS (MB)** and **Peak Native Heap PSS (MB)** from `/tmp/search_pss_trace.log`.
   - **Incremental PSS delta (MB)**: `Peak TOTAL PSS - Baseline Idle PSS`.

### 4. Verify Recording-Transition `unload()` Reclamation

1. Immediately after the 50-passage run completes, start a recording (which calls
   `OnDemandTextEmbedder.unload()` so ASR and EmbeddingGemma 2 never stay resident together).
2. Wait 5 seconds, sample `dumpsys meminfo app.scribekey`, and verify PSS returns within `+40 MB`
   of baseline idle (confirming `EmbeddingEngine.close()` releases native XNNPACK buffers).
3. Check `adb logcat -d | grep -iE "lowmemorykiller|OutOfMemoryError|lmkd"` for zero memory kills.

## Telemetry Recording Table

Fill this table with measured physical device runs before proposing any change to
`minDeviceMemoryGb` in `catalog/search.yaml`:

| Device Model & SoC | RAM Tier | API | Baseline Idle PSS (MB) | Cold Load (ms) | Warm Load (ms) | Query p50 / p95 (ms) | 256-tok Chunk p50 / p95 (ms) | Chunks / sec | Peak TOTAL PSS (MB) | Peak Native PSS (MB) | Incremental PSS Delta (MB) | Post-Unload PSS (MB) | LMK Kills | Pass? |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| _4 GB device TBD_ | 4 GB | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| _6 GB device TBD_ | 6 GB | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
