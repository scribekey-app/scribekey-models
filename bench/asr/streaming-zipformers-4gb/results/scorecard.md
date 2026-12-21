# Apache-2.0 Streaming Zipformer 4 GB Scorecard

| Candidate | Lang | Metric | Stream Meta | Disk | Raw Err (Empty) | Peak 0.5 Err (Empty) | Peak 0.9 Err (Empty) | Punct @0.5 | Nemotron 3.5 | Delta vs Nem @0.5 | Host Load | Host Peak RSS | Host 1T RTF | 4 GB Android |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zipformer-en-live` (baseline) | `en` | WER | PASS | 179.9 MB | 58.76% (45/100) | 9.88% (0/100) | 9.12% (0/100) | 0.0% | 8.19% | +1.69 pp | 2.20 s | 297.7 MB | 0.135 | Shipped (4 GB) |
| `zipformer-bilingual-zh-en-2023-02-20` | `zh` | CER | PASS | 189.1 MB | 48.46% (0/100) | 46.18% (0/100) | 44.62% (0/100) | 0.0% | 23.01% | +23.17 pp | 2.60 s | 323.4 MB | 0.138 | PENDING |
| `zipformer-bilingual-zh-en-2023-02-20` | `en` | WER | PASS | 189.1 MB | 70.08% (58/100) | 22.48% (1/100) | 21.91% (0/100) | 0.0% | 8.19% | +14.29 pp | 2.60 s | 323.4 MB | 0.138 | PENDING |
| `zipformer-zh-14M-2023-02-23` | `zh` | CER | PASS | 24.2 MB | 24.15% (0/100) | 23.89% (0/100) | 23.75% (0/100) | 0.0% | 23.01% | +0.88 pp | 1.06 s | 117.9 MB | 0.065 | PENDING |
| `zipformer-multi-zh-hans-2023-12-12` | `zh` | CER | PASS | 69.1 MB | 13.90% (0/100) | 13.92% (0/100) | 13.95% (0/100) | 0.0% | 23.01% | -9.09 pp | 4.63 s | 190.4 MB | 0.135 | PENDING |
| `zipformer-zh-int8-2025-06-30` | `zh` | CER | PASS | 159.6 MB | 12.27% (0/100) | 12.30% (0/100) | 12.30% (0/100) | 0.0% | 23.01% | -10.71 pp | 6.26 s | 304.1 MB | 0.221 | PENDING |
| `zipformer-korean-2024-06-16` | `ko` | CER | PASS | 126.3 MB | 60.87% (46/100) | 27.48% (0/100) | 25.17% (0/100) | 88.0% | 9.46% | +18.02 pp | 2.43 s | 239.7 MB | 0.140 | PENDING |
| `zipformer-fr-2023-04-14` | `fr` | WER | PASS | 122.3 MB | 14.95% (0/100) | 14.55% (0/100) | 14.73% (0/100) | 0.0% | 11.83% | +2.72 pp | 1.72 s | 228.4 MB | 0.137 | PENDING |
