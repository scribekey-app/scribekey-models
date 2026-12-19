# Hotword vocabularies

`bpe.vocab` files for the NeMo and Zipformer transducer speech models, so sherpa-onnx can turn
Dictionary words into tokens for hotword biasing (`modelingUnit = "bpe"`). The sherpa exports ship
only `tokens.txt`, so each file is built by `scribekey-models bpe-vocab` from the SentencePiece
tokenizer inside the pinned upstream `.nemo` (for NeMo transducers) or `bpe.model` (for icefall
Zipformer), and checked piece by piece against the export's `tokens.txt`. `SOURCE` records the
exact upstream file, SHA-256 and size.

Both offline (segmented) and streaming (cache-aware online) transducers are here.

Derived from upstream tokenizers:
- [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (NVIDIA, CC-BY-4.0)
- [parakeet-unified-en-0.6b](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) (NVIDIA, NVIDIA Open Model License)
- [nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) (NVIDIA, NVIDIA Open Model License)
- [nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (NVIDIA, OpenMDW-1.1)
- [icefall-libri-giga-pruned-transducer-stateless7-streaming-2023-04-04](https://huggingface.co/marcoyang/icefall-libri-giga-pruned-transducer-stateless7-streaming-2023-04-04) (k2-fsa/icefall, Apache-2.0)
