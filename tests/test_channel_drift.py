from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scribekey_models.guardrails import ROOT, check_cloud_tiers_channel_drift


def _write_drift_fixture(
    root: Path,
    *,
    generated_retired: dict[str, list[str]],
    pinned_retired: dict[str, list[str]],
    release_id: str = "2026.12.1",
) -> None:
    generated_dir = root / "generated"
    channels_dir = generated_dir / "channels"
    release_dir = generated_dir / "releases" / release_id
    channels_dir.mkdir(parents=True)
    release_dir.mkdir(parents=True)

    generated_tiers = {"schemaVersion": 1, "tasks": {}, "retired": generated_retired}
    pinned_tiers = {"schemaVersion": 1, "tasks": {}, "retired": pinned_retired}

    (generated_dir / "cloud_model_tiers.json").write_text(
        json.dumps(generated_tiers, indent=2) + "\n", encoding="utf-8"
    )
    (release_dir / "cloud_model_tiers.json").write_text(
        json.dumps(pinned_tiers, indent=2) + "\n", encoding="utf-8"
    )
    channel_manifest = {
        "schemaVersion": 1,
        "channel": "stable",
        "sequence": 10,
        "releaseId": release_id,
        "catalogs": {
            "cloudTiers": {
                "filename": "cloud_model_tiers.json",
                "path": f"../releases/{release_id}/cloud_model_tiers.json",
            }
        },
    }
    (channels_dir / "stable.json").write_text(
        json.dumps(channel_manifest, indent=2) + "\n", encoding="utf-8"
    )


def test_channel_drift_clean_when_retired_entries_match(tmp_path: Path) -> None:
    retired = {"openai": ["gpt-4.1-mini"], "foundry": ["MAI-Transcribe-2-Streaming"]}
    _write_drift_fixture(tmp_path, generated_retired=retired, pinned_retired=retired)

    report = check_cloud_tiers_channel_drift(root=tmp_path, channel="stable")
    assert report.channel == "stable"
    assert report.release_id == "2026.12.1"
    assert report.unpromoted_retired == ()
    assert not report.has_unpromoted_retirements
    assert not report.has_other_drift


def test_channel_drift_detects_unpromoted_retired_entries(tmp_path: Path) -> None:
    pinned = {"foundry": ["MAI-Transcribe-2-Streaming"]}
    generated = {
        "foundry": ["MAI-Transcribe-2-Streaming", "gpt-5-mini", "phi-4"],
        "nvidia": ["openai/gpt-oss-20b"],
    }
    _write_drift_fixture(tmp_path, generated_retired=generated, pinned_retired=pinned)

    report = check_cloud_tiers_channel_drift(root=tmp_path, channel="stable")
    assert report.has_unpromoted_retirements
    assert report.unpromoted_retired == (
        ("foundry", "gpt-5-mini"),
        ("foundry", "phi-4"),
        ("nvidia", "openai/gpt-oss-20b"),
    )


def test_cli_check_drift_strict_fails_when_unpromoted_retirements_exist() -> None:
    report = check_cloud_tiers_channel_drift(root=ROOT, channel="stable")
    non_strict = subprocess.run(
        [sys.executable, "-m", "scribekey_models", "check-drift", "--channel", "stable"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert non_strict.returncode == 0

    strict = subprocess.run(
        [
            sys.executable,
            "-m",
            "scribekey_models",
            "check-drift",
            "--channel",
            "stable",
            "--strict",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if report.has_unpromoted_retirements:
        assert strict.returncode == 1
        assert "missing" in strict.stdout
    else:
        assert strict.returncode == 0


def test_channel_drift_raises_when_channel_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        check_cloud_tiers_channel_drift(root=tmp_path, channel="stable")
