# TinyASR against ScribeKey's small English models, 2027-01-02

Is TinyASR (`dkaraush/tinyasr`, models by Telegram, Apache-2.0) good enough to offer on phones that cannot run
Parakeet, and by which runtime? Results: `results/summary.json` (accuracy), `results/phone.json` (phone).
Nothing here changes the catalogue. After this run ScribeKey took the `en-ru-uk` pack into the app itself, for English
only, live or after speaking, with hints at score 2: see
[A model the app carries](../../../docs/adding-a-model.md#a-model-the-app-carries).

**Yes for final text, through TinyASR's own library.** With a Dictionary it writes 61.4% of names and terms,
against 42.9% for Moonshine v2 Base, which the app recommends on Standard phones and which takes no hints. It is
a 35 MB download (speech detector included) against 141 MB, and peaks at 90 MB on a Galaxy S25 Ultra. Three limits:

- **sherpa-onnx's port loses the reason to add it.** It is greedy only (beam search aborts with "TDT and TinyASR
  models require greedy_search"), so it takes no Dictionary hints, and it matches fewer names than Moonshine Base.
- **Without a Dictionary it is not clearly better than Moonshine Base.** It makes fewer errors on FLEURS and on the
  entity set, ties on LibriSpeech, and ties on names.
- **Live mode is steady but expensive as it comes.** It keeps one fast phone core 29 to 39% busy for as long as
  someone speaks. The app ships a patched one at 13%: see [Live at half the work](#live-at-half-the-work).

## Accuracy

English, the clips and scoring of `../cohere-transcribe-2`. Intervals are 95% over clips. **Bold** differs from
Moonshine v2 Base by a paired interval that excludes zero, in either direction.

| Run | Download | FLEURS WER (647) | LibriSpeech other WER (150) | Entity-set WER (340) | Names matched (585) | In babble, 10 dB: WER / names |
|---|---|---|---|---|---|---|
| Moonshine v2 Base | 141 MB | 12.70 | 9.50 | 20.26 | 42.9 | 29.5 / 31.5 |
| Moonshine v2 Tiny | 44 MB | **17.43** | **14.23** | **24.99** | **34.7** | |
| Parakeet 110M | 458 MB | **6.60** | **5.53** | 21.00 | **33.9** | **26.5** / **20.5** |
| Zipformer English Live | 196 MB | **9.61** | **6.21** | **24.16** | **36.1** | |
| Parakeet Unified | 663 MB | **4.21** | **2.74** | **15.70** | **48.4** | |
| Parakeet Unified + hints | 663 MB | | | **10.46** | **66.7** | |
| TinyASR `en-ru-uk` | 35 MB | **7.38** | 9.39 | **18.12** | 40.0 | **24.2** / 28.4 |
| TinyASR + hints, default score | 35 MB | | | **12.59** | **55.7** | |
| TinyASR + hints, score 2 | 35 MB | | | **11.45** | **61.4** | **17.2** / **51.8** |
| TinyASR + hints, score 3 | 35 MB | | | **12.96** | **64.4** | |
| TinyASR live | 35 MB | **7.30** | 9.35 | **17.89** | **39.5** | |
| TinyASR live + hints, score 2 | 35 MB | | | **11.51** | **61.4** | |
| TinyASR `en-es-it-pt` | 34 MB | **8.35** | | | | |
| TinyASR in sherpa-onnx, int8 | 69 MB | **8.66** | 9.39 | 19.46 | **34.0** | |

- **Hints are safe at score 2.** 30 terms nobody said leave FLEURS at 7.39% (7.38% without) and LibriSpeech at 9.53%
  (9.39%). Two unspoken terms appear over the 340 entity clips; at score 3, seven do.
- **Numbers:** it writes 93.4% of FLEURS's numerals correctly, against 87.2% for Moonshine Base and 90.0% for
  Parakeet Unified. sherpa-onnx's port writes 81.3%.
- **Silence:** none of the 24 non-speech clips produces text, in file or live mode, with or without hints.
- **Live:** of every 100 words on screen, 1.5 to 6 change at an update. In a short dictation almost nothing is
  final until the recording stops. Live is as accurate as a whole file: 7.30% against 7.38% on FLEURS.
- sherpa-onnx's English export comes from the `en-es-it-pt` pack, so its fair twin is that row, not `en-ru-uk`.

Other languages, whole FLEURS test split, WER by `language.py`, against the best number in `../fleurs/results`:

| Language | Pack | TinyASR | Catalogue's best |
|---|---|---|---|
| Arabic | `ar` | 10.60 | 16.27 (Nemotron 3.5, 682 MB) |
| Hindi | `hi-mr-ur` | 8.94 | 9.94 (Nemotron 3.5) |
| Urdu | `hi-mr-ur` | 14.49 | none measured |

## Phone

Galaxy S25 Ultra, 24 FLEURS clips, 259 s, a command-line binary while the phone was in normal use.

| Run | Real time | Wait after stop, median / max | Peak memory |
|---|---|---|---|
| file, 1 thread, fast cores | 71× | 0.13 / 0.45 s | 88 MB |
| file, 2 threads, fast cores | 88× | 0.11 / 0.33 s | 90 MB |
| file, 2 threads, mid cores | 51× | 0.20 / 0.56 s | 89 MB |
| live, 1 thread, fast cores | 39% of a core | 0.06 / 0.21 s | 90 MB |
| live, 1 thread, mid cores | 53% of a core | 0.10 / 0.33 s | 89 MB |

### Live at half the work

The app does not ship the library's live mode as it comes. `live-work.patch` changes its `low_cpu` mode: the full
search stays, and the open sentence is read again at most every 0.96 s. Every fourth FLEURS clip (162), LibriSpeech other
(150), and 20 FLEURS clips on the phone, one thread on a fast core:

| Live mode | Core busy, phone | Wait after stop, median / max | First word, phone | FLEURS WER | LibriSpeech WER | Words changed on screen, per 100 (FLEURS / LibriSpeech) |
|---|---|---|---|---|---|---|
| as it comes | 29% | 0.08 / 0.33 s | 0.42 s | 7.42 | 9.35 | 1.4 / 1.8 |
| `live-work.patch`, shipped | 13% | 0.04 / 0.44 s | 0.44 s | 7.39 | 9.43 | 1.8 / 2.0 |

- The library's own `low_cpu` is cheap too, but it reads again greedily: 7.53% and 9.71%, and about twice the changed
  words.
- The library adds 0.8 s of silence itself at the end. A host that adds its own pays for it twice.
- 29% here and 39% above are the same library on different clips and runs. Compare within one table only.

## Building for Android

Rust 1.100.0 and NDK 27.0.12077973. As a shared library exporting only the C API: arm64-v8a 1.1 MB (550 KB gzipped),
x86_64 1.5 MB, both aligned to 16 KB with `-Wl,-z,max-page-size=16384`.

- **armeabi-v7a fails as the integration guide gives it** ("instruction requires: NEON"). It builds with
  `RUSTFLAGS="-C target-feature=+neon"`. It was not run on a 32-bit phone.
- **Do not export `tinylid`.** The critical finding of the open audit dkaraush/tinyasr#176, a heap overflow, is in
  `tinylid_log_mel`. The audit's other findings that reach us need a crafted model file (pin SHA-256), unlimited
  context (cap the hint list, 30 here) or hours of silence in live mode.
- A Rust panic ends the process (`panic = "abort"`).

## Licence

- The weights are Apache-2.0 from Hugging Face revision `688bb321`. GitHub `82df8aaa` has the same files by SHA-256.
- sherpa-onnx's export says Apache-2.0 on its card but ships the GPL-3.0 text as `LICENSE`. Its source checkpoint is
  byte-identical to today's Apache-2.0 one (`d1e1800a…`), so a mirror has to replace that file.

## Not measured

- People: names come from text-to-speech, and every hint list holds the clip's own terms, which is the best case for
  hints. Score 2 was chosen on the same clips it is reported on.
- Phones with 4 GB, battery, heat, and the rivals on the same phone. Mac speeds were taken on a busy machine, so
  `hostRealTimeFactor` is not comparable between runs.
- Emails, URLs, Australian speakers and meetings.

## Reproduce

Pins: tinyasr `82df8aaa266baacd80f54f80459028dd24e55b31`; `en-ru-uk.tzf.gz` `5215d4e6…`, `silero_vad.onnx.gz`
`4f4fd094…`; sherpa-onnx nightly of 2027-01-02 with `csukuangfj/sherpa-onnx-tiny-asr-zipformer-en-int8@8f42fbdd`.

```bash
# <data> as in ../cohere-transcribe-2, then the two extra sets
python make_sets.py <data>
(cd <tinyasr> && cargo build --release --features c-api)
clang -O2 -I <tinyasr>/include bench.c <tinyasr>/target/release/libtinyasr.a -o bench
python clips.py <data> entities entities.tsv --hints
./bench en-ru-uk.tzf silero_vad.onnx file 1 2 entities.tsv > <runs>/tiny-file+hints2.entities.jsonl
python rivals.py moonshine-v2-base-en <data> <runs> entities libri_other fleurs_en
python sherpa_cli.py <sherpa-onnx-offline> <model> <data> <runs> entities libri_other fleurs_en
python score.py <data> results/summary.json <runs>
```
