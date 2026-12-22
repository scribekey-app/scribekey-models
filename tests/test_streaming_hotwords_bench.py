from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOTWORDS_DIR = ROOT / "bench" / "hotwords"
BPE_VOCAB_DIR = ROOT / "assets" / "bpe-vocab"


def _load_bench():
    spec = importlib.util.spec_from_file_location(
        "streaming_hotwords_bench", HOTWORDS_DIR / "streaming_hotwords_bench.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench()


def test_production_constants_match_scribekey() -> None:
    assert bench.LIVE_SHERPA_NUM_THREADS == 1
    assert bench.SAMPLE_RATE == 16_000
    assert bench.ONLINE_TAIL_PADDING_MS == 800
    assert bench.HOTWORDS_SCORE == pytest.approx(1.5)
    assert bench.MAX_SPEECH_HOTWORDS == 100
    assert bench.DEFAULT_MODELS == (
        "nemotron-3.5-0.6b-560ms",
        "nemotron-en-0.6b",
        "zipformer-en-live",
        "parakeet-unified-0.6b-streaming-560ms",
    )
    assert bench.DEFAULT_HOTWORD_COUNTS == (0, 20, 100)


def test_resolve_chunk_ms_from_catalog() -> None:
    catalog = bench.load_catalog_models()
    assert bench.resolve_chunk_ms(catalog["nemotron-3.5-0.6b-560ms"]) == 560
    assert bench.resolve_chunk_ms(catalog["nemotron-en-0.6b"]) == 560
    assert bench.resolve_chunk_ms(catalog["zipformer-en-live"]) == 320
    preview = "parakeet-unified-0.6b-streaming-560ms"
    assert bench.resolve_chunk_ms(catalog[preview]) == 560
    assert bench.bpe_vocab_path_for_model(preview).parent.name == "parakeet-unified-0.6b"


def test_vocabulary_matches_tokens_mirrors_kotlin() -> None:
    # NeMo layout: trailing <blk>
    vocab = "<unk>\t0.0\n▁hello\t-1.2\n▁world\t-2.3\n"
    tokens = "<unk> 0\n▁hello 1\n▁world 2\n<blk> 3\n"
    assert bench.vocabulary_matches_tokens(vocab, tokens)

    # Mismatched order must fail
    bad_tokens = "<unk> 0\n▁world 1\n▁hello 2\n<blk> 3\n"
    assert not bench.vocabulary_matches_tokens(vocab, bad_tokens)

    # Icefall Zipformer layout: leading <blk> + trailing #0, #1 disambiguation symbols
    zf_vocab = "<blk>\t0.0\n<sos/eos>\t0.0\n<unk>\t0.0\n▁THE\t-3.4\n"
    zf_tokens = "<blk> 0\n<sos/eos> 1\n<unk> 2\n▁THE 3\n#0 4\n#1 5\n"
    assert bench.vocabulary_matches_tokens(zf_vocab, zf_tokens)

    # Empty vocabulary must fail
    assert not bench.vocabulary_matches_tokens("", tokens)


def test_bundled_bpe_vocabs_exist_for_all_live_models() -> None:
    for model_id in bench.DEFAULT_MODELS:
        vocab_path = bench.bpe_vocab_path_for_model(model_id, BPE_VOCAB_DIR)
        assert vocab_path.is_file(), f"Missing bundled bpe.vocab for {model_id}"
        lines = [line for line in vocab_path.read_text(encoding="utf-8").splitlines() if line]
        assert len(lines) >= 500


def test_speech_hotwords_formatting_dedup_cap_and_zipformer_uppercase() -> None:
    hints = ["Kubernetes", "kubernetes", "CI/CD", "CI CD", "  Terraform  ", ""]
    assert bench.speech_hotwords(hints) == "Kubernetes/CI CD/Terraform"
    assert bench.speech_hotwords(hints, uppercase=True) == "KUBERNETES/CI CD/TERRAFORM"

    many = [f"word{i}" for i in range(150)]
    formatted = bench.speech_hotwords(many)
    assert len(formatted.split("/")) == bench.MAX_SPEECH_HOTWORDS


def test_select_hotwords_is_deterministic_and_includes_target_terms() -> None:
    h20_a = bench.select_hotwords_for_clip("libritts-0-00", ["Saoirse"], 20)
    h20_b = bench.select_hotwords_for_clip("libritts-0-00", ["Saoirse"], 20)
    assert h20_a == h20_b
    assert len(h20_a) == 20
    assert h20_a[0] == "Saoirse"

    h100 = bench.select_hotwords_for_clip("libritts-0-00", ["Saoirse"], 100)
    assert len(h100) == 100
    assert "Saoirse" in h100
    assert bench.select_hotwords_for_clip("libritts-0-00", ["Saoirse"], 0) == []


def test_entity_recall_and_repetition_detectors() -> None:
    assert (
        bench.count_entity_hits("Deploy Kubernetes with Terraform", ["Kubernetes", "Terraform"])
        == 2
    )
    assert bench.count_entity_hits("DEPLOY KUBERNETES", ["Kubernetes", "Terraform"]) == 1

    assert bench.detect_repeated_phrases(
        "Deploy Kubernetes Kubernetes cluster", "Deploy Kubernetes cluster", ["Kubernetes"]
    ) == ["Kubernetes"]
    assert (
        bench.detect_repeated_phrases(
            "Deploy Kubernetes cluster", "Deploy Kubernetes cluster", ["Kubernetes"]
        )
        == []
    )
    assert bench.detect_repeated_words("the the dog", "the dog") == ["the"]

    # Same-frame repeat mirroring HotwordRepeats.kt (80 ms frame grid)
    tokens = [" Deploy", " Ku", "ber", "netes", " Ku", "ber", "netes"]
    timestamps = [0.16, 0.32, 0.32, 0.32, 0.32, 0.32, 0.32]
    assert bench.detect_same_frame_hotword_repeats(tokens, timestamps, "Kubernetes", 0.08) == 1


def test_summarize_condition_flags_regressions_and_baseline_diff() -> None:
    greedy_entities = [
        {
            "split": "entity",
            "id": "v0-00",
            "seconds": 3.0,
            "ref": "Deploy Kubernetes now",
            "terms": ["Kubernetes"],
            "hyp": "Deploy cubernetes now",
            "chunkDecodeMs": [100.0, 110.0],
            "activeChunkDecodeMs": [100.0, 110.0],
            "totalDecodeSeconds": 0.3,
            "entityHits": 0,
            "unsaidHotwordInsertions": 0,
            "repeatedHotwords": [],
            "repeatedWords": [],
            "sameFrameHotwordRepeats": 0,
        },
        {
            "split": "entity",
            "id": "v0-58",
            "seconds": 3.0,
            "ref": "Let's grab a cup of tea",
            "terms": [],
            "hyp": "Let's grab a cup of tea",
            "chunkDecodeMs": [100.0, 120.0],
            "activeChunkDecodeMs": [100.0, 120.0],
            "totalDecodeSeconds": 0.3,
            "entityHits": 0,
            "unsaidHotwordInsertions": 0,
            "repeatedHotwords": [],
            "repeatedWords": [],
            "sameFrameHotwordRepeats": 0,
        },
    ]
    clean_silence = [
        {
            "split": "silence",
            "id": "silence-zero-3s-0",
            "seconds": 3.0,
            "hyp": "",
            "chunkDecodeMs": [80.0],
            "activeChunkDecodeMs": [80.0],
            "totalDecodeSeconds": 0.1,
            "hallucinatedHotwords": [],
        }
    ]
    greedy = bench.summarize_condition(
        model_id="nemotron-en-0.6b",
        chunk_ms=560,
        decoding_method="greedy_search",
        hotword_count=0,
        entity_rows=greedy_entities,
        silence_rows=clean_silence,
    )
    assert greedy["status"] == "PASS"
    assert greedy["controlWerPercent"] == 0.0
    assert greedy["entityRecallPercent"] == 0.0

    # Include both silence checks: any listed word and excess non-empty clips.
    bad_entities = [
        {
            **greedy_entities[0],
            "hyp": "Deploy Kubernetes Kubernetes now",
            "activeChunkDecodeMs": [600.0, 620.0],
            "entityHits": 1,
            "repeatedHotwords": ["Kubernetes"],
        },
        greedy_entities[1],
    ]
    bad_silence = [
        {
            **clean_silence[0],
            "hyp": "Kubernetes",
            "hallucinatedHotwords": ["Kubernetes"],
        }
    ]
    beam = bench.summarize_condition(
        model_id="nemotron-en-0.6b",
        chunk_ms=560,
        decoding_method="modified_beam_search",
        hotword_count=20,
        entity_rows=bad_entities,
        silence_rows=bad_silence,
        greedy_baseline=greedy,
    )
    assert beam["status"] == "FAIL"
    assert len(beam["flags"]) == 4
    assert "silence_with_text(1>0)" in beam["flags"]
    assert beam["entityRecallPercent"] == 100.0
    assert beam["silenceHotwordClips"] == 1
    assert beam["repeatedHotwordClips"] == 1

    diff = bench.diff_against_baseline(
        {"generatedAt": "now", "results": [beam]},
        {"generatedAt": "prev", "results": [{**beam, "silenceHotwordClips": 0}]},
    )
    assert diff["entries"][0]["silenceHotwordClipsDelta"] == 1


def test_cli_exits_nonzero_on_missing_artifact_or_mismatched_vocab(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    vocab_dir = tmp_path / "vocab"

    # 1. Missing model artifacts with --no-download -> exit code 1
    rc_missing = bench.main(
        [
            "--models",
            "zipformer-en-live",
            "--models-dir",
            str(models_dir),
            "--bpe-vocab-dir",
            str(vocab_dir),
            "--no-download",
            "--verify-only",
        ]
    )
    assert rc_missing != 0

    # 2. Create fake artifacts with mismatched bpe.vocab vs tokens.txt -> exit code 1
    model_dir = models_dir / "zipformer-en-live"
    model_dir.mkdir(parents=True)
    for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
        (model_dir / fname).write_bytes(b"fake")
    (model_dir / "tokens.txt").write_text("<blk> 0\n<unk> 1\n▁HELLO 2\n", encoding="utf-8")

    bad_vocab = vocab_dir / "zipformer-en-live" / "bpe.vocab"
    bad_vocab.parent.mkdir(parents=True)
    bad_vocab.write_text("<blk>\t0.0\n<unk>\t0.0\n▁WRONG\t-1.0\n", encoding="utf-8")

    # Point to a minimal catalog whose file sizes/hashes match our dummy files
    import hashlib

    def _entry(name: str) -> dict[str, object]:
        p = model_dir / name
        data = p.read_bytes()
        return {
            "name": name,
            "downloadUrl": "https://example.invalid/" + name,
            "sizeBytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    fake_catalog = tmp_path / "speech.yaml"
    fake_catalog.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "zipformer-en-live",
                        "sherpaConfig": {"type": "zipformer_transducer"},
                        "provenance": {"exportVariant": "INT8"},
                        "files": [
                            _entry("encoder.int8.onnx"),
                            _entry("decoder.int8.onnx"),
                            _entry("joiner.int8.onnx"),
                            _entry("tokens.txt"),
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    rc_mismatch = bench.main(
        [
            "--models",
            "zipformer-en-live",
            "--catalog",
            str(fake_catalog),
            "--models-dir",
            str(models_dir),
            "--bpe-vocab-dir",
            str(vocab_dir),
            "--no-download",
            "--verify-only",
        ]
    )
    assert rc_mismatch != 0

    # Fix vocab to match tokens.txt -> verify-only exits 0
    bad_vocab.write_text("<blk>\t0.0\n<unk>\t0.0\n▁HELLO\t-1.0\n", encoding="utf-8")
    rc_ok = bench.main(
        [
            "--models",
            "zipformer-en-live",
            "--catalog",
            str(fake_catalog),
            "--models-dir",
            str(models_dir),
            "--bpe-vocab-dir",
            str(vocab_dir),
            "--no-download",
            "--verify-only",
        ]
    )
    assert rc_ok == 0


def test_buffered_preview_reports_beam_as_unsupported(tmp_path: Path) -> None:
    result = bench.main(
        [
            "--models",
            "parakeet-unified-0.6b-streaming-560ms",
            "--conditions",
            "modified_beam_search:20",
            "--report-only",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert result == 0
    row = json.loads((tmp_path / "summary.json").read_text())["results"][0]
    assert row["status"] == "UNSUPPORTED"
    assert "entityRecallPercent" not in row


def test_saved_baseline_report_covers_all_models_and_sweep_points() -> None:
    baseline_json = HOTWORDS_DIR / "streaming_hotwords_baseline.json"
    baseline_md = HOTWORDS_DIR / "streaming_hotwords_baseline.md"
    assert baseline_json.is_file()
    assert baseline_md.is_file()

    data = json.loads(baseline_json.read_text(encoding="utf-8"))
    assert data["config"]["numThreads"] == 1
    assert data["config"]["hotwordsScore"] == pytest.approx(1.5)
    assert data["dataset"]["entityClips"] == 340
    assert data["dataset"]["controlClips"] == 50
    assert data["dataset"]["silenceClips"] == 20
    assert data["appleM4SilenceScreen"][0]["silenceClips"] == 40
    assert data["appleM4SilenceScreen"][0]["silenceNonEmptyClips"] == 0

    keys = {(r["model"], r["decodingMethod"], r["hotwordCount"]) for r in data["results"]}
    expected = {
        (model, method, hw)
        for model in bench.DEFAULT_MODELS
        for method, hw in (
            ("greedy_search", 0),
            ("modified_beam_search", 0),
            ("modified_beam_search", 20),
            ("modified_beam_search", 100),
        )
    }
    assert keys == expected
