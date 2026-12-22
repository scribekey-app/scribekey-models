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

## Not verified

- No phone run: neither timing nor memory, and the package has not been loaded by the app.
- Speed on the host: other work held the load average between 8 and 60, so no figure is reported.
- Memory: peak footprint was about 1.5 GB in the Python harness. The catalogue's Mac figure for
  `canary-180m` is 1.1 GB, measured differently.
- Japanese was not tried with real users' audio or with mixed Japanese and English.

## Reproduce

Python 3.12 with `sherpa-onnx==2.0.2`, `onnxruntime`, `onnx`, `torch`, `torchaudio`,
`tokenizers<0.23`, `jiwer`, `whisper-normalizer`, `soundfile`, `numpy`, `pyarrow`,
`huggingface_hub`, `pyyaml`. Clip sets come from `../cohere-transcribe-2/`.

```bash
python run.py <set> <data> <out> <model>          # then ../cohere-transcribe-2/score.py
python fleurs.py <model> results/fleurs.json de fr es it pt ja
python export_sherpa.py <model> <package>
python check_sherpa.py <package> libri_other <data> <out>
```
