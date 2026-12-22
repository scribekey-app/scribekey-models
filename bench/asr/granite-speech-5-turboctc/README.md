# Granite Speech 5.0 470M TurboCTC, 2026-12-22

**Decision: a candidate for Japanese and for German, French, Spanish and English on mid-range
phones. Not a replacement for the English or European Flagship default.** Nothing in the catalogue
changes yet. Adding it needs a ScribeKey-hosted copy of the packaged files and a phone timing.

Model: `ibm-granite/granite-speech-5.0-470m-turboctc` (Apache-2.0, multilingual release of
2026-10-21), run as the community int8 ONNX export
`qwertz92/granite-speech-5.0-470m-turboctc-multilingual-onnx@208430c2` (551 MB).

## Against the English default (`parakeet-unified-0.6b`)

Same clips, scoring and hints as `../cohere-transcribe-2/`. `results/summary.json` has the intervals.

| Set | WER default | WER Granite | Names default | Names Granite |
|---|---|---|---|---|
| FLEURS en (647) | 4.21 | 4.48 | 84.99 | 84.53 |
| LibriSpeech other (150) | 2.74 | 2.35 | | |
| Entity set (340), no Dictionary | 15.70 | 14.73 | 48.38 | 44.96 |
| Entity set, default with Dictionary | 10.46 | 14.73 | 66.67 | 44.96 |

No word error difference is outside its 95% interval without a Dictionary. Granite writes 3.4
points fewer names (interval -6.1 to -0.7), and 21.7 fewer than the default with a Dictionary:
a CTC model takes no hotwords in sherpa-onnx.

## Against the catalogue's grades, FLEURS

| Language | Granite | `canary-180m` (Plus tier) | Best in catalogue |
|---|---|---|---|
| en | 4.48 | 5.66 | 4.18 `parakeet-unified-0.6b` |
| de | 5.59 | 7.99 | 5.55 `parakeet-ultra-0.6b` |
| es | 4.74 | 6.50 | 3.52 `parakeet-ultra-0.6b` |
| fr | 7.15 | 8.55 | 6.18 `parakeet-ultra-0.6b` |
| it | 4.19 | | 3.07 `parakeet-ultra-0.6b` |
| pt | 8.15 | | 4.86 `parakeet-ultra-0.6b` |
| ja (CER) | 4.68 | | 7.78 `sensevoice-small` |

## Loading it in the app

`export_sherpa.py` puts the log-mel front end into the graph, so stock sherpa-onnx 2.0.2 loads the
result as `omnilingual_asr_ctc`, the app's existing `omnilingual_ctc` config. On LibriSpeech 146 of
150 transcripts are identical to the ONNX Runtime run; WER is 2.31 against 2.35. The packaged
`model.int8.onnx` has SHA-256
`55533aaea944ab1e389192be19ed5336d7f11de7e44cb2c92fe6b5adcdb177c4` (torch export, so a rebuild may
differ in bytes).

## Qualification update (2026-12-22)

See `DECISION_MEMO.md` for the full Go/No-Go qualification scorecard. Summary of new evidence built
from ScribeKey's own reproducible export of pinned upstream
`ibm-granite/granite-speech-5.0-470m-turboctc@b8e0718e5b6d70b2e079add8a07c7689c95b89f1` (Apache-2.0):

- **Reproducible ScribeKey export** (`results/export_manifest.json`, `requirements-export.lock`):
  `model.int8.onnx` (552,522,021 B, SHA-256 `85c438fdff67d81fb81bc173d825deb5c21bd64304f2ea084ba79989c47cc814`)
  and `tokens.txt` (201,976 B, SHA-256 `edbfbcc94c24133b3681b8366bdf18ff900e9c75a59ea7d6faecb42509f435a7`).
  `check_sherpa.py` parity on LibriSpeech `test-other` (150 clips): **3.12% WER** (`sherpa-onnx 2.0.2`)
  vs **3.19% WER** (raw ORT), 129/150 identical (`results/sherpa_parity.json`).
- **Clean-host CPU speed** (`results/host_speed.json`, load average verified `< 2.0` before & after):
  2 threads **0.1031 RTF** (`9.70x` real-time, load `0.76 -> 1.262`), 4 threads **0.0567 RTF**
  (`17.64x` real-time, load `0.763 -> 1.496`), peak RSS `1356 MB`.
- **Silence & babble stress tests** (`results/hallucination.json`): **0.0% content hallucination** on
  silence (0/9) and babble (0/10) vs `sensevoice-small` (66.7%/60.0%) and `canary-180m` (0%/50.0%,
  609-word runaway `"T T T..."` loops). **Action required**: stock `sherpa-onnx 2.0.2` emits literal
  `<|nospeech|>` on 18/19 clips; strip `<|nospeech|>` before user-facing promotion.
- **Public conversational Japanese & JA-EN mixed-script** (`results/japanese_eval.json`,
  `reazonspeech_test`): Conversational JA **10.56% CER** vs `26.03%` (`sensevoice-small`); JA-EN
  mixed-script **9.99% CER** vs `23.23%`, with **71.76%** vs **0.00%** embedded English word recall.

## Still pending physical hardware

- Physical Android 6 GB (Plus tier) and 8 GB (Flagship tier) `SherpaThreadBenchmarkTest` PSS & RTF.
- macOS 3-pass quiet `apple/SpeechRun/sherpa/catalogue.sh` `ledger_phys_footprint_peak` (ADR 0066).
- Stripping `<|nospeech|>` special tokens on silence/babble before production catalog promotion.

## Reproduce

Python 3.12 with locked toolchain in `requirements-export.lock` (`sherpa-onnx==2.0.2`,
`transformers==5.27.1`, `torch==2.16.0+cpu`, `torchaudio==2.11.1+cpu`, `onnx==1.24.0`,
`onnxruntime==1.32.0`, `jiwer`, `whisper-normalizer`, `soundfile`, `numpy`, `pyarrow`,
`huggingface_hub`, `pyyaml`). Clip sets come from `../cohere-transcribe-2/`.

```bash
python export_pipeline.py <work_dir> <package> --manifest results/export_manifest.json
python run.py libri_other <data> <out> <work_dir>/ort_model
python check_sherpa.py <package> libri_other <data> <out>
python bench_host_speed.py <package> <data> libri_other results/host_speed.json --threads 2 4
python bench_hallucination.py <package> results/hallucination.json
python bench_japanese.py <package> results/japanese_eval.json
python fleurs.py <work_dir>/ort_model results/fleurs.json de fr es it pt ja
```
