# Text reading dictionary

`ppocrv6-tiny/dictionary.txt` lists the 6,904 characters that the RECOGNITION model in
`catalog/photo_text.yaml` can read, one per line, in the order of its output classes. It is
`PostProcess.character_dict` from the model's own `inference.yml`, unchanged. `SOURCE` records that
file, its SHA-256 and its size.

Class 0 is the blank, class 1 is the first line, and a plain space comes after the last line. Split
on `\n` only and never trim a line: one entry is an ideographic space (U+3000).

Derived from [PP-OCRv6_tiny_rec_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx)
(PaddlePaddle, Apache-2.0).
