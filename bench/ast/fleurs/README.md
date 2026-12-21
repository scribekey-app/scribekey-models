# Speech translation (AST) on FLEURS

Every `translationPairs` entry in `catalog/speech.yaml` must be backed by a passing measurement in
`bench/ast/fleurs/results/<model-id>.json`. `scribekey-models validate` fails any model that
declares a source or target outside `languageCodes`, maps a language to itself, or declares a pair
that is missing from or fails the committed AST benchmark for its shipped export and pinned
`sherpa-onnx` version.

## Method

- **Dataset**: Public `google/fleurs` test splits (`en_us`, `de_de`, `es_419`, `fr_fr`), aligned by
  FLEURS utterance `id` using `raw_transcription` (cased and punctuated) as reference text.
- **Model & runtime**: The exact ONNX export pinned in `catalog/speech.yaml`, verified by SHA-256
  and run on pinned `sherpa-onnx==2.0.2` with distinct `src_lang` and `tgt_lang`.
- **Audio preprocessing & segmentation**: Matches `bench/asr/fleurs/measure.py` and ScribeKey's
  `SherpaOnnxTranscriptionProvider` — each clip is scaled to a 0.5 peak and segmented at ScribeKey's
  30-second Canary boundary (`quietest_cut` within the final 3 seconds of each 30-second window).
- **30-second boundary check (`chunked30s`)**: Individual FLEURS test clips rarely exceed 30 seconds
  (0 clips in `en_us`). To test translation quality across Canary's 30-second boundary, consecutive
  aligned clips are concatenated with 0.5 s silence gaps into deterministic >35 s utterances and
  decoded through the same 30-second segmenter.
- **Metrics**: Corpus BLEU (`sacrebleu`), chrF++ (`sacrebleu`, `word_order=2`), COMET
  (`Unbabel/wmt22-comet-da`, 0–100 scale), and real-time factor (`decodeSeconds / audioSeconds`).

## Pass thresholds

A translation pair is eligible for `catalog/speech.yaml` only when all of the following hold:

| Metric | Threshold |
| --- | --- |
| BLEU | `>= 18.0` |
| chrF++ | `>= 45.0` |
| COMET | `>= 70.0` |
| Real-time factor (`decode / audio`) | `<= 0.5` |
| 30 s chunked BLEU | `>= 15.0` |
| 30 s chunked chrF++ | `>= 45.0` |
| 30 s chunked COMET | `>= 60.0` (sentence-level `wmt22-comet-da` scores ~10–18 points lower on concatenated multi-sentence utterances) |

## Run

```bash
uv run --python 3.12 --with-requirements bench/ast/fleurs/requirements.txt \
    bench/ast/fleurs/measure.py canary-180m 'en->de' 'en->es' 'en->fr' 'de->en' 'es->en' 'fr->en'
```
