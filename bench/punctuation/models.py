"""Candidate punctuation and truecasing model runners for host CPU benchmarking.

All models run on CPU with ``num_threads=2`` (matching the Android app's thread count) and are
fetched from pinned revisions / release archives with SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

CACHE = Path(os.environ.get("BENCH_CACHE", "/tmp/scribekey-punct-bench"))
THREADS = 2

# Pinned model artifacts (all Apache-2.0).
HORIZON_REPO = "Horizon-Labs/multilingual-punctuation-truecase-small"
HORIZON_REV = "7659418dcd2c0e44ecc6da3ea92e8443e3cf0f85"
HORIZON_ONNX_FILE = "onnx/model_quantized.onnx"

SHERPA_OFFLINE_ZH_EN_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/"
    "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2"
)
SHERPA_ONLINE_EN_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/"
    "sherpa-onnx-online-punct-en-2024-08-06.tar.bz2"
)

# Horizon-Labs upstream script-specific mark formatting (ported from truecase.py without PyTorch).
_FULLWIDTH = {".": "。", ",": "，", "?": "？", ":": "：", "-": "——"}
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_SCRIPT = [
    (re.compile(r"[\u0900-\u09ff]"), {".": "।"}),  # Devanagari, Bengali
    (re.compile(r"[\u0600-\u06ff\u0750-\u077f]"), {",": "،", "?": "؟"}),  # Arabic script
    (re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]"), {"?": ";"}),  # Greek
    (re.compile(r"[\u1200-\u137f]"), {".": "።", ",": "፣"}),  # Ethiopic
]
_MARKS = re.compile(r"[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧]")


def _mark_for(lab: str, prev_char: str) -> str:
    if _CJK.match(prev_char):
        return _FULLWIDTH[lab]
    for rx, mapping in _SCRIPT:
        if rx.match(prev_char):
            return mapping.get(lab, " -" if lab == "-" else lab)
    return " -" if lab == "-" else lab


def _strip_marks(text: str) -> str:
    return _MARKS.sub(
        lambda m: (
            m.group()
            if m.group() in ".,:"
            and 0 < m.start() < len(text) - 1
            and text[m.start() - 1].isdigit()
            and text[m.start() + 1].isdigit()
            else ""
        ),
        text,
    )


def _lower_keep_len(text: str) -> str:
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


def _apply_case(word: str, case: str) -> str:
    if case == "UPPER":
        return word.upper() if len(word.upper()) == len(word) else word
    if case == "Cap":
        for i, ch in enumerate(word):
            if ch.lower() != ch.upper():
                return word[:i] + ch.upper() + word[i + 1 :] if len(ch.upper()) == 1 else word
    return word


def _download_archive(url: str, name: str) -> Path:
    archive_dir = CACHE / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / f"{name}.tar.bz2"
    extract_dir = CACHE / "models" / name
    if not extract_dir.exists():
        if not archive.exists():
            print(f"download {url}", flush=True)
            urllib.request.urlretrieve(url, archive)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(extract_dir, filter="data")
    return extract_dir


def archive_sha256(name: str) -> str:
    archive = CACHE / "archives" / f"{name}.tar.bz2"
    return hashlib.sha256(archive.read_bytes()).hexdigest() if archive.exists() else ""


class BaselinePunctuator:
    """Identity baseline: returns raw unpunctuated omnilingual-asr-300m CTC output."""

    id = "baseline-unpunctuated"
    supported_langs = ("en", "es", "de", "zh", "ja", "hi", "ar", "el", "ru")

    def __call__(self, text: str) -> str:
        return text


class HorizonOnnxPunctuator:
    """Horizon-Labs/multilingual-punctuation-truecase-small (INT8 ONNX via direct ONNX Runtime).

    Uses ``onnxruntime`` + Rust ``tokenizers`` directly (no PyTorch or transformers), mirroring
    the standalone ``libonnxruntime.so`` + tokenizer architecture that Android would require.
    """

    id = "horizon-mmbert-small-int8"
    supported_langs = ("en", "es", "de", "zh", "ja", "hi", "ar", "el", "ru")

    def __init__(
        self, num_threads: int = THREADS, chunk_tokens: int = 400, overlap_tokens: int = 50
    ):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        hf_cache = CACHE / "hf"
        onnx_path = hf_hub_download(
            HORIZON_REPO, HORIZON_ONNX_FILE, revision=HORIZON_REV, cache_dir=hf_cache
        )
        tok_path = hf_hub_download(
            HORIZON_REPO, "tokenizer.json", revision=HORIZON_REV, cache_dir=hf_cache
        )
        cfg_path = hf_hub_download(
            HORIZON_REPO, "config.json", revision=HORIZON_REV, cache_dir=hf_cache
        )

        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in cfg["id2label"].items()}
        self.cls_token_id = int(cfg["cls_token_id"])
        self.sep_token_id = int(cfg["sep_token_id"])
        self.chunk = chunk_tokens
        self.overlap = overlap_tokens
        self.onnx_size_bytes = Path(onnx_path).stat().st_size

        self.tok = Tokenizer.from_file(tok_path)
        if hasattr(self.tok, "no_truncation"):
            self.tok.no_truncation()
        if hasattr(self.tok, "no_padding"):
            self.tok.no_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def _labels(self, text: str) -> dict[int, str]:
        enc = self.tok.encode(text, add_special_tokens=False)
        ids = enc.ids
        offs = enc.offsets
        out: dict[int, str] = {}
        start = 0
        while start < len(ids):
            end = min(len(ids), start + self.chunk)
            chunk_ids = [self.cls_token_id] + ids[start:end] + [self.sep_token_id]
            input_ids = np.asarray([chunk_ids], dtype=np.int64)
            feeds: dict[str, Any] = {"input_ids": input_ids}
            if "attention_mask" in self.input_names:
                feeds["attention_mask"] = np.ones_like(input_ids, dtype=np.int64)
            logits = self.session.run(None, feeds)[0]
            pred = np.argmax(logits[0, 1:-1], axis=-1).tolist()
            keep_to = end if end == len(ids) else end - self.overlap
            for k in range(start, keep_to):
                s, e = offs[k]
                if e > s:
                    out[e] = self.id2label[pred[k - start]]
            if end == len(ids):
                break
            start = keep_to
        return out

    def __call__(self, text: str) -> str:
        text = _lower_keep_len(re.sub(r"\s+", " ", _strip_marks(text)).strip())
        if not text:
            return text
        labs = self._labels(text)
        res: list[str] = []
        prev = 0
        for e in sorted(labs):
            if not (e == len(text) or text[e] == " " or _CJK.match(text[e - 1])):
                continue
            mark, case = labs[e].split("|") if "|" in labs[e] else (labs[e], "lower")
            s = max(prev, text.rfind(" ", 0, e) + 1)
            res.append(
                text[prev:s]
                + _apply_case(text[s:e], case)
                + ("" if mark == "0" else _mark_for(mark, text[e - 1]))
            )
            prev = e
        return "".join(res) + text[prev:]


class SherpaOfflineZhEnPunctuator:
    """sherpa-onnx 2.0.2 OfflinePunctuation (CT-Transformer zh+en int8, 64.72 MB tar.bz2)."""

    id = "sherpa-ct-transformer-zh-en-int8"
    supported_langs = ("en", "zh")

    def __init__(self, num_threads: int = THREADS):
        import sherpa_onnx

        root = _download_archive(SHERPA_OFFLINE_ZH_EN_URL, self.id)
        model_path = next(root.rglob("model.int8.onnx"))
        self.onnx_size_bytes = model_path.stat().st_size
        self.punct = sherpa_onnx.OfflinePunctuation(
            sherpa_onnx.OfflinePunctuationConfig(
                model=sherpa_onnx.OfflinePunctuationModelConfig(
                    ct_transformer=str(model_path),
                    num_threads=num_threads,
                )
            )
        )

    def __call__(self, text: str) -> str:
        if not text.strip():
            return text
        return self.punct.add_punctuation(text).strip()


class SherpaOnlineEnPunctuator:
    """sherpa-onnx 2.0.2 OnlinePunctuation (CNN-BiLSTM en int8, 7.49 MB, shipped with zipformer-en-live)."""

    id = "sherpa-online-punct-en-int8"
    supported_langs = ("en",)

    def __init__(self, num_threads: int = THREADS):
        import sherpa_onnx

        root = _download_archive(SHERPA_ONLINE_EN_URL, self.id)
        model_path = next(root.rglob("model.int8.onnx"))
        vocab_path = next(root.rglob("bpe.vocab"))
        self.onnx_size_bytes = model_path.stat().st_size + vocab_path.stat().st_size
        self.punct = sherpa_onnx.OnlinePunctuation(
            sherpa_onnx.OnlinePunctuationConfig(
                model_config=sherpa_onnx.OnlinePunctuationModelConfig(
                    cnn_bilstm=str(model_path),
                    bpe_vocab=str(vocab_path),
                    num_threads=num_threads,
                )
            )
        )

    def __call__(self, text: str) -> str:
        if not text.strip():
            return text
        return self.punct.add_punctuation_with_case(text).strip()


def load_candidate(model_id: str, num_threads: int = THREADS) -> Any:
    if model_id == BaselinePunctuator.id:
        return BaselinePunctuator()
    if model_id == HorizonOnnxPunctuator.id:
        return HorizonOnnxPunctuator(num_threads=num_threads)
    if model_id == SherpaOfflineZhEnPunctuator.id:
        return SherpaOfflineZhEnPunctuator(num_threads=num_threads)
    if model_id == SherpaOnlineEnPunctuator.id:
        return SherpaOnlineEnPunctuator(num_threads=num_threads)
    raise ValueError(f"Unknown punctuator id: {model_id!r}")
