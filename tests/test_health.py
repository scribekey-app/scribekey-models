import datetime
import json
import threading
import time
from pathlib import Path

import pytest

import scribekey_models.health as health_module
from scribekey_models.cli import _parser
from scribekey_models.health import (
    DEFAULT_MAX_WORKERS,
    SourceMetadata,
    _sha256_from_headers,
    check_channel_sources,
    load_channel_targets,
    probe_source_metadata,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def test_stable_targets_include_primary_and_fallback_sources_in_order(tmp_path: Path) -> None:
    _write_distribution(tmp_path)

    release_id, targets = load_channel_targets(tmp_path)

    assert release_id == "2026.09.1"
    speech_sources = [target for target in targets if target.model_id == "speech-model"]
    assert [target.url for target in speech_sources] == [
        "https://official.example/model.onnx",
        "https://mirror.example/model.onnx",
        "https://recovery.example/model.onnx",
    ]
    assert [target.source_index for target in speech_sources] == [0, 1, 2]
    assert all(target.expected_size_bytes == 4 for target in speech_sources)
    assert all(target.expected_sha256 == SHA_A for target in speech_sources)
    assert {target.catalog for target in targets} == {"speech", "cleanup", "diarization"}


def test_health_target_loading_fails_closed_for_empty_published_catalog(tmp_path: Path) -> None:
    _write_distribution(tmp_path)
    release_dir = tmp_path / "generated" / "releases" / "2026.09.1"
    _write_json(release_dir / "model_catalog.json", {"models": []})

    import pytest

    with pytest.raises(ValueError, match="speech catalog contains no model artifact sources"):
        load_channel_targets(tmp_path)


def test_health_report_flags_size_and_checksum_mismatches(tmp_path: Path) -> None:
    _write_distribution(tmp_path)

    def probe(url: str, _timeout: float) -> SourceMetadata:
        if "mirror.example" in url:
            return SourceMetadata(200, 5, SHA_A)
        if "recovery.example" in url:
            return SourceMetadata(200, 4, SHA_B)
        return SourceMetadata(200, 4 if "model.onnx" in url else 8, SHA_A)

    report = check_channel_sources(
        tmp_path,
        probe=probe,
        now=datetime.datetime(2026, 9, 16, tzinfo=datetime.UTC),
    )

    assert not report.healthy
    assert len(report.failures) == 2
    assert "size mismatch" in report.failures[0].reason
    assert "SHA-256 mismatch" in report.failures[1].reason
    assert not report.failures[1].checksum_verified
    assert report.incident_marker == "<!-- scribekey-model-source-health:stable:2026.09.1 -->"
    assert report.incident_marker in report.incident_body()
    assert "Distribution channel: `stable`" in report.incident_body()


def test_health_report_rejects_empty_success_response(tmp_path: Path) -> None:
    _write_distribution(tmp_path)

    report = check_channel_sources(
        tmp_path,
        probe=lambda _url, _timeout: SourceMetadata(204, None, None),
    )

    assert not report.healthy
    assert all("unexpected HTTP status 204" in failure.reason for failure in report.failures)


def test_health_report_records_malformed_source_as_failure(tmp_path: Path) -> None:
    _write_distribution(tmp_path)

    def malformed_probe(_url: str, _timeout: float) -> SourceMetadata:
        raise ValueError("invalid URL")

    report = check_channel_sources(tmp_path, probe=malformed_probe)

    assert not report.healthy
    assert all("source unavailable: invalid URL" in failure.reason for failure in report.failures)


def test_incident_identity_is_stable_when_failure_details_change(tmp_path: Path) -> None:
    _write_distribution(tmp_path)

    first = check_channel_sources(
        tmp_path,
        probe=lambda _url, _timeout: SourceMetadata(503, None, None),
        now=datetime.datetime(2026, 9, 16, tzinfo=datetime.UTC),
    )
    second = check_channel_sources(
        tmp_path,
        probe=lambda _url, _timeout: SourceMetadata(200, 99, None),
        now=datetime.datetime(2026, 9, 17, tzinfo=datetime.UTC),
    )

    assert first.incident_key == second.incident_key
    assert first.incident_title == second.incident_title


def test_provider_checksum_headers_support_hugging_face_and_digest() -> None:
    assert _sha256_from_headers({"X-Linked-Etag": f'"{SHA_A}"'}) == SHA_A
    assert (
        _sha256_from_headers({"Digest": "sha-256=qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqo="})
        == SHA_A
    )
    assert _sha256_from_headers({"ETag": SHA_B}) is None


def test_probe_falls_back_to_range_get_when_head_is_unsupported(monkeypatch) -> None:
    range_calls: list[str] = []
    monkeypatch.setattr(
        health_module,
        "_request_without_redirects",
        lambda _url, _timeout: (405, {"Content-Length": "123"}),
    )

    def range_probe(url: str, _timeout: float):
        range_calls.append(url)
        return 206, {"Content-Range": "bytes 0-0/4", "X-Checksum-Sha256": SHA_A}

    monkeypatch.setattr(health_module, "_range_probe", range_probe)

    metadata = probe_source_metadata("https://mirror.example/model.onnx", 5.0)

    assert range_calls == ["https://mirror.example/model.onnx"]
    assert metadata == SourceMetadata(206, 4, SHA_A)


def _write_distribution(root: Path) -> None:
    channel_dir = root / "generated" / "channels"
    release_dir = root / "generated" / "releases" / "2026.09.1"
    channel_dir.mkdir(parents=True)
    release_dir.mkdir(parents=True)
    _write_json(
        channel_dir / "stable.json",
        {
            "releaseId": "2026.09.1",
            "catalogs": {
                "speech": {"path": "../releases/2026.09.1/model_catalog.json"},
                "cleanup": {"path": "../releases/2026.09.1/cleanup_model_catalog.json"},
                "diarization": {"path": "../releases/2026.09.1/speaker_diarization_manifest.json"},
            },
        },
    )
    _write_json(
        release_dir / "model_catalog.json",
        {
            "models": [
                {
                    "id": "speech-model",
                    "files": [
                        {
                            "name": "model.onnx",
                            "downloadUrl": "https://official.example/model.onnx",
                            "downloadUrls": [
                                "https://mirror.example/model.onnx",
                                "https://recovery.example/model.onnx",
                            ],
                            "sizeBytes": 4,
                            "sha256": SHA_A,
                        }
                    ],
                }
            ]
        },
    )
    _write_json(
        release_dir / "cleanup_model_catalog.json",
        {
            "production": {
                "modelId": "cleanup-model",
                "bundleFileName": "cleanup.gguf",
                "downloadUrl": "https://official.example/cleanup.gguf",
                "sizeBytes": 8,
                "sha256": SHA_A,
            }
        },
    )
    _write_json(
        release_dir / "speaker_diarization_manifest.json",
        {
            "models": [
                {
                    "role": "SEGMENTATION",
                    "fileName": "segmentation.onnx",
                    "downloadUrl": "https://official.example/segmentation.onnx",
                    "sizeBytes": 8,
                    "sha256": SHA_A,
                }
            ]
        },
    )


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fast(version: str | None, repository: str = "scribekey/scribekey-cleanup-fast-GGUF") -> dict:
    model = {
        "modelId": "scribekey-cleanup-fast",
        "provenance": {"exportRepository": repository},
        "bundleFileName": "scribekey-cleanup-fast-350m-v1.1-Q8_0.gguf",
        "downloadUrl": f"https://huggingface.co/{repository}/resolve/{'a' * 40}/scribekey-cleanup-fast-350m-v1.1-Q8_0.gguf",
        "sizeBytes": 4,
        "sha256": SHA_A,
    }
    if version is not None:
        model["version"] = version
    return model


def test_a_scribekey_model_version_tag_must_serve_the_pinned_bytes() -> None:
    targets = health_module._cleanup_targets(_fast("1.1"))

    assert [target.url for target in targets] == [
        f"https://huggingface.co/scribekey/scribekey-cleanup-fast-GGUF/resolve/{'a' * 40}/scribekey-cleanup-fast-350m-v1.1-Q8_0.gguf",
        "https://huggingface.co/scribekey/scribekey-cleanup-fast-GGUF/resolve/v1.1/scribekey-cleanup-fast-350m-v1.1-Q8_0.gguf",
    ]
    assert [target.source_index for target in targets] == [0, 1]
    assert targets[1].expected_sha256 == SHA_A


def test_no_version_tag_target_without_a_version_or_for_third_party_models() -> None:
    assert len(health_module._cleanup_targets(_fast(None))) == 1
    assert len(health_module._cleanup_targets(_fast("1.1", repository="someone/model-GGUF"))) == 1


def test_notes_sources_are_checked_only_when_the_release_has_them(tmp_path: Path) -> None:
    _write_distribution(tmp_path)
    _, targets = load_channel_targets(tmp_path)
    assert "notes" not in {target.catalog for target in targets}

    channel_path = tmp_path / "generated" / "channels" / "stable.json"
    channel = json.loads(channel_path.read_text(encoding="utf-8"))
    channel["catalogs"]["notes"] = {"path": "../releases/2026.09.1/notes_model_catalog.json"}
    _write_json(channel_path, channel)
    _write_json(
        tmp_path / "generated" / "releases" / "2026.09.1" / "notes_model_catalog.json",
        {
            "schemaVersion": 1,
            "models": [
                {
                    "modelId": "notes-model",
                    "bundleFileName": "notes.gguf",
                    "downloadUrl": "https://official.example/notes.gguf",
                    "sizeBytes": 4,
                    "sha256": SHA_A,
                }
            ],
        },
    )
    _, targets = load_channel_targets(tmp_path)
    notes = [target for target in targets if target.catalog == "notes"]
    assert [(t.model_id, t.file_name, t.url) for t in notes] == [
        ("notes-model", "notes.gguf", "https://official.example/notes.gguf"),
    ]


def test_search_sources_are_checked_only_when_the_release_has_them(tmp_path: Path) -> None:
    _write_distribution(tmp_path)
    _, targets = load_channel_targets(tmp_path)
    assert "search" not in {target.catalog for target in targets}

    channel_path = tmp_path / "generated" / "channels" / "stable.json"
    channel = json.loads(channel_path.read_text(encoding="utf-8"))
    channel["catalogs"]["search"] = {"path": "../releases/2026.09.1/search_model_catalog.json"}
    _write_json(channel_path, channel)
    _write_json(
        tmp_path / "generated" / "releases" / "2026.09.1" / "search_model_catalog.json",
        {
            "schemaVersion": 1,
            "models": [
                {
                    "modelId": "search-model",
                    "bundleFileName": "search.litertlm",
                    "downloadUrl": "https://official.example/search.litertlm",
                    "sizeBytes": 4,
                    "sha256": SHA_A,
                }
            ],
        },
    )
    _, targets = load_channel_targets(tmp_path)
    search = [target for target in targets if target.catalog == "search"]
    assert [(t.model_id, t.file_name, t.url) for t in search] == [
        ("search-model", "search.litertlm", "https://official.example/search.litertlm"),
    ]


def test_check_channel_sources_preserves_target_order_under_staggered_latencies(
    tmp_path: Path,
) -> None:
    _write_distribution(tmp_path)
    _, expected_targets = load_channel_targets(tmp_path)
    delays = {
        target.url: 0.015 * (len(expected_targets) - index)
        for index, target in enumerate(expected_targets)
    }

    def staggered_probe(url: str, _timeout: float) -> SourceMetadata:
        time.sleep(delays[url])
        return SourceMetadata(200, 4 if "model.onnx" in url else 8, SHA_A)

    report = check_channel_sources(tmp_path, max_workers=4, probe=staggered_probe)

    assert report.healthy
    assert [check.target.url for check in report.checks] == [t.url for t in expected_targets]


@pytest.mark.parametrize("invalid_workers", [0, -1, -8])
def test_check_channel_sources_rejects_invalid_max_workers(
    tmp_path: Path,
    invalid_workers: int,
) -> None:
    _write_distribution(tmp_path)

    with pytest.raises(ValueError, match="max_workers must be at least 1"):
        check_channel_sources(
            tmp_path,
            max_workers=invalid_workers,
            probe=lambda _url, _timeout: SourceMetadata(200, 4, SHA_A),
        )


def test_check_channel_sources_isolates_worker_errors(tmp_path: Path) -> None:
    _write_distribution(tmp_path)
    _, expected_targets = load_channel_targets(tmp_path)

    def flaky_probe(url: str, _timeout: float) -> SourceMetadata:
        if "mirror.example" in url:
            raise TimeoutError("timed out")
        return SourceMetadata(200, 4 if "model.onnx" in url else 8, SHA_A)

    report = check_channel_sources(tmp_path, max_workers=4, probe=flaky_probe)

    assert not report.healthy
    assert [check.target.url for check in report.checks] == [t.url for t in expected_targets]
    assert len(report.failures) == 1
    assert report.failures[0].target.url == "https://mirror.example/model.onnx"
    assert "source unavailable: timed out" in report.failures[0].reason
    healthy_urls = [check.target.url for check in report.checks if check.healthy]
    assert len(healthy_urls) == len(expected_targets) - 1


def test_check_channel_sources_runs_probes_concurrently_within_max_workers(
    tmp_path: Path,
) -> None:
    _write_distribution(tmp_path)
    max_workers = 3
    lock = threading.Lock()
    active = 0
    peak = 0
    barrier = threading.Barrier(2, timeout=0.5)

    def tracked_probe(url: str, _timeout: float) -> SourceMetadata:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            time.sleep(0.02)
            return SourceMetadata(200, 4 if "model.onnx" in url else 8, SHA_A)
        finally:
            with lock:
                active -= 1

    report = check_channel_sources(tmp_path, max_workers=max_workers, probe=tracked_probe)

    assert report.healthy
    assert 1 < peak <= max_workers


@pytest.mark.parametrize(
    ("status_code", "location", "expected_range_url"),
    [
        (
            302,
            "https://cdn.example/resolved/model.onnx?sig=1",
            "https://cdn.example/resolved/model.onnx?sig=1",
        ),
        (
            307,
            "/cdn/resolved/model.onnx",
            "https://mirror.example/cdn/resolved/model.onnx",
        ),
        (
            302,
            None,
            "https://mirror.example/org/model.onnx",
        ),
    ],
)
def test_probe_uses_resolved_redirect_location_for_range_probe(
    monkeypatch,
    status_code: int,
    location: str | None,
    expected_range_url: str,
) -> None:
    headers: dict[str, str] = {"X-Linked-Etag": f'"{SHA_A}"'}
    if location is not None:
        headers["Location"] = location
    range_calls: list[str] = []

    monkeypatch.setattr(
        health_module,
        "_request_without_redirects",
        lambda _url, _timeout: (status_code, headers),
    )

    def range_probe(url: str, _timeout: float):
        range_calls.append(url)
        return 206, {"Content-Range": "bytes 0-0/4"}

    monkeypatch.setattr(health_module, "_range_probe", range_probe)

    metadata = probe_source_metadata("https://mirror.example/org/model.onnx", 5.0)

    assert range_calls == [expected_range_url]
    assert metadata == SourceMetadata(206, 4, SHA_A)


def test_health_cli_exposes_max_workers_option() -> None:
    parser = _parser()

    default_args = parser.parse_args(["health"])
    assert default_args.max_workers == DEFAULT_MAX_WORKERS

    custom_args = parser.parse_args(["health", "--max-workers", "4"])
    assert custom_args.max_workers == 4
