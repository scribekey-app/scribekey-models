"""Pinned candidate manifest for the 4 GB Android streaming Zipformer benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download


@dataclass(frozen=True)
class CandidateSpec:
    id: str
    role: str  # "baseline" or "candidate"
    repo: str
    revision: str
    license_id: str
    languages: tuple[str, ...]
    encoder: str
    decoder: str
    joiner: str
    tokens: str
    notes: str = ""

    @property
    def required_files(self) -> tuple[str, ...]:
        return (self.encoder, self.decoder, self.joiner, self.tokens)


CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        id="zipformer-bilingual-zh-en-2023-02-20",
        role="candidate",
        repo="csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
        revision="98590b7ed6443e77b714204da2757d75e1a642f4",
        license_id="Apache-2.0",
        languages=("zh", "en"),
        encoder="encoder-epoch-99-avg-1.int8.onnx",
        decoder="decoder-epoch-99-avg-1.int8.onnx",
        joiner="joiner-epoch-99-avg-1.int8.onnx",
        tokens="tokens.txt",
        notes="Bilingual Mandarin + English streaming Zipformer (INT8).",
    ),
    CandidateSpec(
        id="zipformer-zh-14M-2023-02-23",
        role="candidate",
        repo="csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23",
        revision="204ad334e2e683fd295359930cc16fc0432a23ac",
        license_id="Apache-2.0",
        languages=("zh",),
        encoder="encoder-epoch-99-avg-1.int8.onnx",
        decoder="decoder-epoch-99-avg-1.int8.onnx",
        joiner="joiner-epoch-99-avg-1.int8.onnx",
        tokens="tokens.txt",
        notes="Compact 14M-parameter Mandarin streaming Zipformer (INT8).",
    ),
    CandidateSpec(
        id="zipformer-multi-zh-hans-2023-12-12",
        role="candidate",
        repo="k2-fsa/sherpa-onnx-streaming-zipformer-multi-zh-hans-2023-12-12",
        revision="ac54a23c9d106dfbd178be831329fabe261bac58",
        license_id="Apache-2.0",
        languages=("zh",),
        encoder="encoder-epoch-20-avg-1-chunk-16-left-128.int8.onnx",
        decoder="decoder-epoch-20-avg-1-chunk-16-left-128.int8.onnx",
        joiner="joiner-epoch-20-avg-1-chunk-16-left-128.int8.onnx",
        tokens="tokens.txt",
        notes="Multi-domain Simplified Chinese streaming Zipformer (INT8, chunk 16 / left 128).",
    ),
    CandidateSpec(
        id="zipformer-zh-int8-2025-06-30",
        role="candidate",
        repo="csukuangfj/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30",
        revision="a65c41b60ff6b0a4da38b0e64eabf038861c2318",
        license_id="Apache-2.0",
        languages=("zh",),
        encoder="encoder.int8.onnx",
        decoder="decoder.onnx",
        joiner="joiner.int8.onnx",
        tokens="tokens.txt",
        notes="2025 Mandarin streaming Zipformer; ships FP32 decoder.onnx (5.2 MB) with INT8 encoder/joiner.",
    ),
    CandidateSpec(
        id="zipformer-korean-2024-06-16",
        role="candidate",
        repo="k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16",
        revision="84fd200583460a3adb7f68b8dd6a740359a775ff",
        license_id="Apache-2.0",
        languages=("ko",),
        encoder="encoder-epoch-99-avg-1.int8.onnx",
        decoder="decoder-epoch-99-avg-1.int8.onnx",
        joiner="joiner-epoch-99-avg-1.int8.onnx",
        tokens="tokens.txt",
        notes="Korean streaming Zipformer (INT8).",
    ),
    CandidateSpec(
        id="zipformer-fr-2023-04-14",
        role="candidate",
        repo="shaojieli/sherpa-onnx-streaming-zipformer-fr-2023-04-14",
        revision="3db9565d9633758d6b87b9a7b3dc09ebfb6b2c73",
        license_id="Apache-2.0",
        languages=("fr",),
        encoder="encoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
        decoder="decoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
        joiner="joiner-epoch-29-avg-9-with-averaged-model.int8.onnx",
        tokens="tokens.txt",
        notes="French streaming Zipformer (INT8).",
    ),
)

BASELINE_ZIPFORMER_EN_LIVE = CandidateSpec(
    id="zipformer-en-live",
    role="baseline",
    repo="csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-21",
    revision="9a65b6ea94c311ca770c2bf895b30f456a22d703",
    license_id="Apache-2.0",
    languages=("en",),
    encoder="encoder-epoch-99-avg-1.int8.onnx",
    decoder="decoder-epoch-99-avg-1.int8.onnx",
    joiner="joiner-epoch-99-avg-1.int8.onnx",
    tokens="tokens.txt",
    notes="Shipped 4 GB English live baseline (catalog/speech.yaml).",
)

ALL_MODELS: dict[str, CandidateSpec] = {
    spec.id: spec for spec in (BASELINE_ZIPFORMER_EN_LIVE, *CANDIDATES)
}

# Catalog FLEURS baselines from catalog/speech.yaml (commit 5c981bb) and PR #120 (commit ef05bbc).
NEMOTRON_35_CATALOG_ACCURACY: dict[str, tuple[str, float]] = {
    "en": ("wer", 8.19),
    "zh": ("cer", 23.01),
    "ko": ("cer", 9.46),
    "fr": ("wer", 11.83),
}

ZIPFORMER_EN_LIVE_BASELINE = {
    "catalogFullEn05Wer": 9.63,
    "pr120EnRawWer": 58.76,
    "pr120EnRawEmpty": 45,
    "pr120En05Wer": 9.88,
    "pr120En05Empty": 0,
    "pr120En09Wer": 9.12,
    "pr120En09Empty": 0,
    "pr120HostPeakRssMb": 287.0,
    "pr120HostLoadS": 2.30,
    "pr120HostRtf1T": 0.138,
}


def download_candidate(spec: CandidateSpec, cache_dir: Path) -> Path:
    """Download pinned files for a candidate into cache_dir/models/<id>/."""
    out_dir = cache_dir / "models" / spec.id
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in spec.required_files:
        dst = out_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            continue
        hf_hub_download(
            repo_id=spec.repo,
            filename=fname,
            revision=spec.revision,
            local_dir=out_dir,
            cache_dir=cache_dir / "hf",
        )
    return out_dir


def disk_bytes_for_candidate(spec: CandidateSpec, model_dir: Path) -> int:
    return sum((model_dir / fname).stat().st_size for fname in spec.required_files)
