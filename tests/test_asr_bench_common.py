"""Unit tests for the shared bench/asr/_common package."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import types
from functools import partial
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ASR_ROOT = REPO_ROOT / "bench" / "asr"
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common import audio as common_audio
from _common import fleurs as common_fleurs
from _common import io as common_io
from _common import runner as common_runner
from _common import scoring as common_scoring

# ---------------------------------------------------------------------------
# Package isolation & compatibility
# ---------------------------------------------------------------------------


def test_common_init_is_empty() -> None:
    init_path = ASR_ROOT / "_common" / "__init__.py"
    assert init_path.exists()
    assert init_path.read_text(encoding="utf-8") == ""


def test_common_io_is_stdlib_only_in_fresh_subprocess() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(ASR_ROOT)!r}); "
        "import _common.io; "
        "loaded = set(sys.modules); "
        "forbidden = {'numpy', 'soundfile', 'pyarrow', 'huggingface_hub', 'sherpa_onnx', 'jiwer'}; "
        "assert not (loaded & forbidden), loaded & forbidden"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_common_fleurs_keeps_pyarrow_and_huggingface_hub_lazy() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(ASR_ROOT)!r}); "
        "import _common.fleurs; "
        "loaded = set(sys.modules); "
        "forbidden = {'pyarrow', 'pyarrow.parquet', 'huggingface_hub', 'sherpa_onnx'}; "
        "assert not (loaded & forbidden), loaded & forbidden"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_no_collision_with_zipformer_common() -> None:
    zipformer_dir = ASR_ROOT / "zipformer"
    assert (zipformer_dir / "common.py").exists()
    assert (ASR_ROOT / "_common" / "audio.py").exists()
    assert Path(common_audio.__file__).resolve().parent == (ASR_ROOT / "_common").resolve()


def test_fleurs_measure_reexports_expected_symbols() -> None:
    tree = ast.parse((ASR_ROOT / "fleurs" / "measure.py").read_text(encoding="utf-8"))
    defined_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_names.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
    for required in ("FLEURS", "CER", "segments", "entry", "fetch_model"):
        assert required in defined_names, f"measure.py missing export {required}"


# ---------------------------------------------------------------------------
# _common.io
# ---------------------------------------------------------------------------


def test_sha256_file_matches_hashlib_across_chunks(tmp_path: Path) -> None:
    payload = b"scribekey-asr-bench-" * 100_000  # ~2 MB (> 1 MiB chunk size)
    p = tmp_path / "blob.bin"
    p.write_bytes(payload)
    assert common_io.sha256_file(p) == hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# _common.audio
# ---------------------------------------------------------------------------


def test_audio_constants() -> None:
    assert common_audio.RATE == 16000
    assert common_audio.PEAK_LEVEL == 0.5
    assert common_audio.MAX_SEGMENT_SECONDS == 30
    assert common_audio.QUIET_SEARCH_SECONDS == 3
    assert common_audio.QUIET_FRAMES_PER_SECOND == 20
    assert common_audio.ONLINE_FEED_MS == 100
    assert common_audio.ONLINE_TAIL_PADDING_MS == 800


def test_quietest_cut_finds_silent_frame_in_tail_window() -> None:
    frame = common_audio.RATE // common_audio.QUIET_FRAMES_PER_SECOND  # 800 samples
    # 10 seconds of loud signal, with one quiet frame 10 frames before the end.
    audio = [1.0] * (10 * common_audio.RATE)
    quiet_start = len(audio) - 10 * frame
    for i in range(quiet_start, quiet_start + frame):
        audio[i] = 0.0
    cut = common_audio.quietest_cut(audio)
    assert cut == quiet_start + frame // 2


def test_quietest_cut_short_clip_returns_len() -> None:
    short = [0.1] * 100
    assert common_audio.quietest_cut(short) == 100


def test_segments_splits_over_ceiling_and_preserves_samples() -> None:
    audio = [0.2] * (common_audio.RATE * 5)
    parts = common_audio.segments(audio, ceiling_seconds=2)
    assert len(parts) >= 3
    assert sum(len(p) for p in parts) == len(audio)
    assert all(len(p) <= common_audio.RATE * 2 for p in parts)


def test_scale_audio_raw_and_peak() -> None:
    audio = [0.0, 0.25, -0.1]
    assert common_audio.scale_audio(audio, "raw") is audio
    scaled = common_audio.scale_audio(audio, "0.5")
    assert max(abs(x) for x in scaled) == pytest.approx(0.5, abs=1e-6)
    scaled_float = common_audio.scale_audio(audio, 0.9)
    assert max(abs(x) for x in scaled_float) == pytest.approx(0.9, abs=1e-6)


class _FakeOfflineStream:
    def __init__(self) -> None:
        self.options: dict[str, str] = {}
        self.waveforms: list[tuple[int, object]] = []
        self.result = types.SimpleNamespace(text="")

    def set_option(self, k: str, v: str) -> None:
        self.options[k] = v

    def accept_waveform(self, rate: int, part: object) -> None:
        self.waveforms.append((rate, part))


class _FakeOfflineRecognizer:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.streams: list[_FakeOfflineStream] = []

    def create_stream(self) -> _FakeOfflineStream:
        s = _FakeOfflineStream()
        self.streams.append(s)
        return s

    def decode_stream(self, stream: _FakeOfflineStream) -> None:
        stream.result.text = self._outputs.pop(0)


def test_decode_offline_segments_and_hotwords() -> None:
    audio = [0.1] * (common_audio.RATE * 2)
    parts = common_audio.segments(audio, ceiling_seconds=1)
    outputs = ["  hello ", "", *([" world  "] * (len(parts) - 2))]
    rec = _FakeOfflineRecognizer(outputs)
    text = common_audio.decode_offline(
        rec,
        audio,
        ceiling_seconds=1,
        stream_hotwords=["ScribeKey", "a,b"],
    )
    assert text == " ".join(["hello", *(["world"] * (len(parts) - 2))])
    assert len(rec.streams) == len(parts)
    for s in rec.streams:
        assert s.options["hotwords"] == "ScribeKey,a b"
        assert s.waveforms[0][0] == common_audio.RATE


class _FakeOnlineStream:
    def __init__(self) -> None:
        self.chunks: list[tuple[int, int]] = []
        self.finished = False
        self.pending = 0

    def accept_waveform(self, rate: int, part: object) -> None:
        self.chunks.append((rate, len(part)))  # type: ignore[arg-type]
        self.pending += 1

    def input_finished(self) -> None:
        self.finished = True
        self.pending += 1


class _FakeOnlineRecognizer:
    def __init__(self, text: str) -> None:
        self._text = text
        self.decode_calls = 0
        self.stream: _FakeOnlineStream | None = None

    def create_stream(self) -> _FakeOnlineStream:
        self.stream = _FakeOnlineStream()
        return self.stream

    def is_ready(self, stream: _FakeOnlineStream) -> bool:
        return stream.pending > 0

    def decode_stream(self, stream: _FakeOnlineStream) -> None:
        stream.pending -= 1
        self.decode_calls += 1

    def get_result(self, stream: _FakeOnlineStream) -> str:
        return self._text


def test_decode_streaming_feeds_chunks_and_tail_padding() -> None:
    rec = _FakeOnlineRecognizer("  live transcript  ")
    audio = [0.0] * (common_audio.RATE // 2)  # 500 ms -> 5 chunks of 100 ms + 1 tail of 800 ms
    assert common_audio.decode_streaming(rec, audio) == "live transcript"
    assert rec.stream is not None
    assert rec.stream.finished is True
    assert rec.stream.chunks == [(16000, 1600)] * 5 + [(16000, 12800)]
    assert rec.decode_calls == 7


def test_load_wav_16k_validates_sample_rate_and_mono(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _FakeStereo:
        ndim = 2

        def mean(self, axis: int) -> list[float]:
            assert axis == 1
            return [0.25, 0.5]

    fake_sf = types.ModuleType("soundfile")
    fake_sf.read = lambda path, dtype="float32": (_FakeStereo(), 16000)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    assert common_audio.load_wav_16k(tmp_path / "ok.wav", mono=True) == [0.25, 0.5]

    fake_sf.read = lambda path, dtype="float32": ([0.1], 8000)  # type: ignore[attr-defined]
    with pytest.raises(AssertionError, match="16000"):
        common_audio.load_wav_16k(tmp_path / "bad.wav")


# ---------------------------------------------------------------------------
# _common.fleurs
# ---------------------------------------------------------------------------


def test_fleurs_constants() -> None:
    assert common_fleurs.FLEURS["en"] == "en_us"
    assert common_fleurs.FLEURS["yue"] == "yue_hant_hk"
    assert common_fleurs.FLEURS["zh"] == "cmn_hans_cn"
    assert common_fleurs.CER_LANGS == {"zh", "yue", "ja", "ko", "th", "km", "lo", "my"}


def test_load_fleurs_test_stride_peak_and_delete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parquet_file = tmp_path / "0000.parquet"
    parquet_file.write_bytes(b"fake")

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda *a, **kw: str(parquet_file)  # type: ignore[attr-defined]

    table_rows = [
        {
            "path": f"/clips/clip_{i}.wav",
            "audio": {"bytes": b"wav", "path": f"clip_{i}.wav"},
            "transcription": f"ref {i}",
        }
        for i in range(6)
    ]

    class _FakeTable:
        def to_pylist(self) -> list[dict]:
            return table_rows

    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.read_table = lambda path, columns=None: _FakeTable()  # type: ignore[attr-defined]
    fake_pa = types.ModuleType("pyarrow")
    fake_pa.parquet = fake_pq  # type: ignore[attr-defined]

    fake_sf = types.ModuleType("soundfile")
    fake_sf.read = lambda buf, dtype="float32": ([0.1, -0.25], 16000)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)

    rows = common_fleurs.load_fleurs_test(
        "en", tmp_path, max_clips=3, peak_level=0.5, delete_parquet=True
    )
    assert len(rows) == 3
    assert [cid for cid, _, _ in rows] == ["clip_0", "clip_2", "clip_5"]
    assert max(abs(x) for x in rows[0][1]) == pytest.approx(0.5, abs=1e-6)
    assert not parquet_file.exists()


def test_ensure_profile_wav_returns_existing_without_downloads(tmp_path: Path) -> None:
    wav = tmp_path / "existing.wav"
    wav.write_bytes(b"RIFF")
    assert common_fleurs.ensure_profile_wav(wav, tmp_path) == wav


# ---------------------------------------------------------------------------
# _common.scoring
# ---------------------------------------------------------------------------


def test_key_and_spans_entity_matching() -> None:
    assert common_scoring.key("Zigbee2MQTT!") == "zigbee2mqtt"
    assert common_scoring.key("Café") == "cafe"
    s = common_scoring.spans("Using Zigbee 2 MQTT on Kubernetes")
    assert "zigbee2mqtt" in s
    assert "kubernetes" in s


def test_hint_list_is_deterministic_and_exact_count() -> None:
    dictionary = [f"term_{i}" for i in range(50)]
    row = {"id": "clip-42", "terms": ["term_1", "term_2"]}
    h1 = common_scoring.hint_list(row, dictionary)
    h2 = common_scoring.hint_list(row, dictionary)
    assert h1 == h2
    assert len(h1) == common_scoring.HINTS_COUNT
    assert h1[:2] == ["term_1", "term_2"]
    assert len(set(h1)) == common_scoring.HINTS_COUNT


def test_has_repetition_loop() -> None:
    assert not common_scoring.has_repetition_loop("")
    assert not common_scoring.has_repetition_loop("<sil> /sil")
    assert not common_scoring.has_repetition_loop("The quick brown fox jumps over the lazy dog.")
    assert common_scoring.has_repetition_loop("aaaaaa")
    assert common_scoring.has_repetition_loop("abcabcabcabc")
    assert common_scoring.has_repetition_loop("the the the the the")
    assert common_scoring.has_repetition_loop("你好你好你好你好")


def test_has_language_tag_leak_base_and_extra_config() -> None:
    assert not common_scoring.has_language_tag_leak("")
    assert not common_scoring.has_language_tag_leak("Hello world, 1234.")
    assert common_scoring.has_language_tag_leak("language English. Hello")
    assert common_scoring.has_language_tag_leak("<|endoftext|>")
    assert common_scoring.has_language_tag_leak("<sil>")
    assert common_scoring.has_language_tag_leak("Cantonese: 你好")
    assert common_scoring.has_language_tag_leak("Chinese：你好")

    # Default detector does NOT flag Rumble-specific tokens or extra languages.
    assert not common_scoring.has_language_tag_leak("Total is <digits> 42")
    assert not common_scoring.has_language_tag_leak("Polish: cześć")

    # Rumble-configured detector DOES flag them.
    rumble_detector = partial(
        common_scoring.has_language_tag_leak,
        extra_tokens=("<digits>", "<nodigits>", "<asr_text>"),
        extra_languages=("vietnamese", "thai", "hindi", "polish", "greek"),
    )
    assert rumble_detector("Total is <digits> 42")
    assert rumble_detector("<nodigits>")
    assert rumble_detector("<asr_text> hello")
    assert rumble_detector("Polish: cześć")
    assert rumble_detector("Vietnamese：xin chào")
    assert not rumble_detector("Clean Polish transcript without header.")


def test_score_language_with_mocked_jiwer_and_normalizers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_jiwer = types.ModuleType("jiwer")
    fake_jiwer.wer = lambda refs, hyps: 0.125  # type: ignore[attr-defined]
    fake_jiwer.cer = lambda refs, hyps: 0.05  # type: ignore[attr-defined]

    fake_wn = types.ModuleType("whisper_normalizer")
    fake_basic = types.ModuleType("whisper_normalizer.basic")
    fake_en = types.ModuleType("whisper_normalizer.english")
    fake_basic.BasicTextNormalizer = lambda: lambda s: s.lower().strip()  # type: ignore[attr-defined]
    fake_en.EnglishTextNormalizer = lambda: lambda s: s.lower().strip()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "jiwer", fake_jiwer)
    monkeypatch.setitem(sys.modules, "whisper_normalizer", fake_wn)
    monkeypatch.setitem(sys.modules, "whisper_normalizer.basic", fake_basic)
    monkeypatch.setitem(sys.modules, "whisper_normalizer.english", fake_en)
    common_scoring._normalizers.cache_clear()

    res_en = common_scoring.score_language("en", ["Hello, world!", "Test."], ["Hello, world!", ""])
    assert res_en["metric"] == "wer"
    assert res_en["errorPercent"] == 12.5
    assert res_en["scoredClips"] == 2
    assert res_en["emptyClips"] == 1
    assert res_en["emptyClipRate"] == 50.0
    assert "sampleTranscripts" not in res_en

    res_zh = common_scoring.score_language("zh", ["你好。"], ["你好。"], include_samples=True)
    assert res_zh["metric"] == "cer"
    assert res_zh["errorPercent"] == 5.0
    assert res_zh["sampleTranscripts"] == ["你好。"]
    common_scoring._normalizers.cache_clear()


# ---------------------------------------------------------------------------
# _common.runner
# ---------------------------------------------------------------------------


def test_rss_helpers_return_positive_values_on_linux() -> None:
    assert common_runner.current_rss_mb() >= 0.0
    assert common_runner.peak_rss_mb(prefer_vmhwm=True) > 0.0
    assert common_runner.peak_rss_mb(prefer_vmhwm=False) > 0.0


def test_add_common_args_sets_expected_defaults(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    common_runner.add_common_args(
        parser,
        default_models_dir=tmp_path / "models",
        default_cache_dir=tmp_path / "cache",
        default_out_dir=tmp_path / "out",
        default_threads=4,
    )
    args = parser.parse_args([])
    assert args.model is None
    assert args.models_dir == tmp_path / "models"
    assert args.cache_dir == tmp_path / "cache"
    assert args.out_dir == tmp_path / "out"
    assert args.threads == 4


def test_run_host_profile_subprocess_parses_json() -> None:
    cmd = [sys.executable, "-c", 'import json; print(json.dumps({"model": "m", "rtf": 0.25}))']
    assert common_runner.run_host_profile_subprocess(cmd) == {"model": "m", "rtf": 0.25}


def test_profile_host_single_streaming_and_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_sf = types.ModuleType("soundfile")
    fake_sf.read = lambda path, dtype="float32": ([0.2] * 16000, 16000)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)

    row_stream = common_runner.profile_host_single(
        lambda: (_FakeOnlineRecognizer("stream hello"), "streaming"),
        tmp_path / "clip.wav",
        repeats=2,
        base_fields={"model": "zipformer", "mode": "streaming", "threads": 1},
        disk_bytes=10 * 1024 * 1024,
        include_disk_bytes=True,
    )
    assert row_stream["diskBytes"] == 10 * 1024 * 1024
    assert row_stream["diskMb"] == 10.0
    assert row_stream["clipSeconds"] == 1.0
    assert row_stream["sampleTranscriptPreview"] == "stream hello"

    row_off = common_runner.profile_host_single(
        lambda: (_FakeOfflineRecognizer(["off 1", "off 2"]), "offline"),
        tmp_path / "clip.wav",
        repeats=2,
        base_fields={"model": "offline-m", "mode": "offline", "threads": 2},
        disk_bytes=5 * 1024 * 1024,
        include_disk_bytes=False,
    )
    assert "diskBytes" not in row_off
    assert row_off["diskMb"] == 5.0
    assert row_off["sampleTranscriptPreview"] == "off 2"


def test_run_fleurs_writes_jsonl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        common_runner,
        "load_fleurs_test",
        lambda lang, cache_dir, *, max_clips=0, peak_level=None: [
            ("c1", [0.1] * 16000, "hello"),
            ("c2", [0.1] * 16000, "world"),
        ],
    )
    rec = _FakeOfflineRecognizer(["warmup", "hello", "world"])
    args = argparse.Namespace(
        model="demo",
        models_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out",
        threads=2,
        languages=["en"],
        max_clips=-1,
        force=True,
    )
    common_runner.run_fleurs(
        args,
        supported_langs={"demo": ["en"]},
        build_recognizer=lambda model, models_dir, language="", threads=2: rec,
        resolve_max_clips=lambda n, lang: 25 if n < 0 else n,
    )
    out_file = tmp_path / "out" / "fleurs" / "demo.en.jsonl"
    assert out_file.exists()
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["c1", "c2"]
    assert [r["hyp"] for r in rows] == ["hello", "world"]
