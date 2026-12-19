import io
import tarfile
from pathlib import Path

import pytest

from scribekey_models.bpe_vocab import (
    check_against_tokens,
    extract_bpe_model,
    extract_tokenizer,
    render_vocab,
    speech_model,
)


def _nemo(path: Path, compression: str) -> str:
    """A .nemo-shaped tar: config and tokenizer first, then a weights member."""
    mode = "w:gz" if compression == "gz" else "w"
    with tarfile.open(path, mode) as archive:
        for name, data in [
            ("./model_config.yaml", b"cfg"),
            ("./abc_tokenizer.model", b"TOKENIZER"),
            ("./model_weights.ckpt", b"W" * 4096),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path.as_uri()


@pytest.mark.parametrize("compression", ["plain", "gz"])
def test_extracts_the_tokenizer_from_plain_and_gzipped_nemo(tmp_path: Path, compression) -> None:
    assert extract_tokenizer(_nemo(tmp_path / "m.nemo", compression)) == b"TOKENIZER"


def test_stops_streaming_when_the_tokenizer_is_not_near_the_start(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found in the first"):
        extract_tokenizer(_nemo(tmp_path / "m.nemo", "plain"), cap=10)


def test_extracts_direct_bpe_model(tmp_path: Path) -> None:
    model_path = tmp_path / "bpe.model"
    model_path.write_bytes(b"BPE_PROTO")
    assert extract_bpe_model(model_path.as_uri()) == b"BPE_PROTO"
    with pytest.raises(ValueError, match="exceeded"):
        extract_bpe_model(model_path.as_uri(), cap=4)


def test_vocab_must_match_tokens_txt_apart_from_the_blank() -> None:
    vocab = [("<unk>", 0.0), ("▁s", -1.0), ("er", -2.0)]

    check_against_tokens(vocab, "<unk> 0\n▁s 1\ner 2\n<blk> 3\n")
    with pytest.raises(ValueError, match="do not match"):
        check_against_tokens(vocab, "<unk> 0\ner 1\n▁s 2\n<blk> 3\n")


def test_vocab_matches_icefall_zipformer_tokens_with_leading_blank_and_disambiguation() -> None:
    vocab = [("<blk>", 0.0), ("<sos/eos>", 0.0), ("<unk>", 0.0), ("▁THE", -3.4)]

    check_against_tokens(vocab, "<blk> 0\n<sos/eos> 1\n<unk> 2\n▁THE 3\n#0 4\n#1 5\n")
    with pytest.raises(ValueError, match="do not match"):
        check_against_tokens(vocab, "<blk> 0\n<unk> 1\n<sos/eos> 2\n▁THE 3\n#0 4\n")


def test_vocab_uses_the_sherpa_export_format() -> None:
    assert render_vocab([("<unk>", 0.0), ("▁s", -1.0)]) == "<unk>\t0.0\n▁s\t-1.0\n"


def test_only_nemo_and_zipformer_transducers_take_hotwords() -> None:
    assert speech_model("parakeet-0.6b-v3")["sherpaConfig"]["type"] == "nemo_transducer"
    assert speech_model("nemotron-en-0.6b")["sherpaConfig"]["type"] == "nemo_transducer"
    assert speech_model("nemotron-3.5-0.6b-560ms")["sherpaConfig"]["type"] == "nemo_transducer"
    assert speech_model("zipformer-en-live")["sherpaConfig"]["type"] == "zipformer_transducer"
    with pytest.raises(ValueError, match="not a NeMo or Zipformer transducer"):
        speech_model("parakeet-110m")
