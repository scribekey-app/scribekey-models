from __future__ import annotations

import copy
import datetime
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from scribekey_models.catalog import (
    REQUIRED_LLM_PROVIDERS,
    REQUIRED_SPEECH_PROVIDERS,
    validate_cloud_tiers,
    validate_cloud_tiers_coverage,
    validate_cloud_tiers_freshness,
)
from scribekey_models.promotion import build_channel_distribution_manifest, create_release_manifest

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "schemas" / "cloud_tiers.schema.json").read_text(encoding="utf-8"))


def tiers(**overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schemaVersion": 1,
        "version": "2026.10.09",
        "generatedAt": "2026-10-09",
        "tasks": {
            "enhance": {
                "providers": {
                    "openai": {
                        "recommended": "balanced",
                        "tiers": {
                            "balanced": {
                                "model": "gpt-5.6-luna",
                                "score": 0.99,
                                "p50Seconds": 1.1,
                                "usdPer1k": 0.2,
                            },
                            "budget": {
                                "model": "gpt-6-luna",
                                "score": 0.97,
                                "p50Seconds": 1.1,
                                "usdPer1k": 0.1,
                            },
                        },
                    }
                }
            }
        },
    }
    doc.update(overrides)
    return doc


def errors(doc: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(SCHEMA, format_checker=FormatChecker())
    return [e.message for e in validator.iter_errors(doc)]


def test_valid_tiers_pass() -> None:
    assert errors(tiers()) == []
    assert validate_cloud_tiers(tiers()) == []


def test_unknown_provider_and_odd_model_ids_are_rejected() -> None:
    doc = tiers()
    doc["tasks"]["enhance"]["providers"]["evil"] = doc["tasks"]["enhance"]["providers"]["openai"]
    assert errors(doc)
    doc = tiers()
    doc["tasks"]["enhance"]["providers"]["openai"]["tiers"]["budget"]["model"] = "gpt 6; rm -rf"
    assert errors(doc)


def test_recommended_tier_must_exist() -> None:
    doc = tiers()
    doc["tasks"]["enhance"]["providers"]["openai"]["recommended"] = "best"
    assert validate_cloud_tiers(doc) == ["enhance.openai: recommended tier 'best' is missing"]


def test_retired_lists_ids_per_known_provider() -> None:
    assert errors(tiers(retired={"openai": ["gpt-5-nano", "whisper-1"]})) == []
    assert errors(tiers(retired={"foundry": ["MAI-Transcribe-2-Streaming"]})) == []
    scaleway_retired = tiers(retired={"scaleway": ["mistral-nemo-instruct-2407"]})
    assert errors(scaleway_retired) == []
    assert validate_cloud_tiers(scaleway_retired) == []
    assert errors(tiers(retired={"evil": ["gpt-5-nano"]}))
    assert errors(tiers(retired={"openai": ["gpt 5; rm -rf"]}))


def test_a_tier_may_not_name_a_retired_model() -> None:
    doc = tiers(retired={"openai": ["gpt-6-luna"]})
    assert validate_cloud_tiers(doc) == ["enhance.openai.budget: 'gpt-6-luna' is retired"]


def test_shutdowns_are_optional_iso_dates_for_known_providers() -> None:
    dated = tiers(
        retired={"openai": ["whisper-1"]}, shutdowns={"openai": {"whisper-1": "2027-02-26"}}
    )
    assert errors(dated) == []
    assert validate_cloud_tiers(dated) == []
    for bad in ("26 Feb 2027", "2027-02-30", "20270226", None):
        assert errors(tiers(shutdowns={"openai": {"whisper-1": bad}})), bad
    assert errors(tiers(shutdowns={"evil": {"whisper-1": "2027-02-26"}}))


def test_a_dated_model_must_be_retired_because_1_4_reads_only_that_list() -> None:
    doc = tiers(retired={"openai": []}, shutdowns={"openai": {"whisper-1": "2027-02-26"}})
    assert validate_cloud_tiers(doc) == ["shutdowns.openai: 'whisper-1' is missing from retired"]


def test_foundry_takes_no_date_because_requests_name_a_deployment() -> None:
    doc = tiers(retired={"foundry": ["phi-4"]}, shutdowns={"foundry": {"phi-4": "2027-01-17"}})
    assert validate_cloud_tiers(doc) == [
        "shutdowns.foundry: requests name a deployment, so give no date"
    ]


def test_verified_is_optional_per_provider_and_needs_a_date_and_a_record() -> None:
    doc = tiers()
    providers = doc["tasks"]["enhance"]["providers"]
    providers["groq"] = copy.deepcopy(providers["openai"])
    record = "qualifications/cloud/openai/2027-01-05.json"
    providers["openai"]["verified"] = {"date": "2027-01-05", "record": record}
    assert errors(doc) == []
    assert validate_cloud_tiers(doc) == []

    for bad in (
        {"date": "2027-01-05"},
        {"record": record},
        {"date": "yesterday", "record": record},
        {"date": "2027-01-05", "record": "trust me"},
        {"date": "2027-01-05", "record": record, "verdict": "partial"},
    ):
        providers["openai"]["verified"] = bad
        assert errors(doc), bad


def test_release_and_channel_carry_cloud_tiers_only_when_present() -> None:
    common = {"speech_content": "{}\n", "diarization_content": "{}\n", "cleanup_content": "{}\n"}
    without = create_release_manifest("2026.10.1", "x", **common)
    assert "cloudTiers" not in without["catalogs"]
    assert (
        "cloudTiers"
        not in build_channel_distribution_manifest("qa", without, sequence=1)["catalogs"]
    )

    content = json.dumps(tiers(), indent=2) + "\n"
    release = create_release_manifest("2026.10.1", "x", cloud_tiers_content=content, **common)
    assert release["catalogs"]["cloudTiers"]["filename"] == "cloud_model_tiers.json"
    channel = build_channel_distribution_manifest("qa", release, sequence=1)
    assert (
        channel["catalogs"]["cloudTiers"]["path"] == "../releases/2026.10.1/cloud_model_tiers.json"
    )
    assert "cloud-model-tiers" in channel["compatibility"]["supportedConfigFamilies"]


def test_canonical_cloud_tiers_includes_confirmed_retirements() -> None:
    doc = json.loads((ROOT / "catalog" / "cloud_tiers.json").read_text(encoding="utf-8"))
    assert doc["schemaVersion"] == 1
    assert errors(doc) == []
    assert validate_cloud_tiers(doc) == []

    retired = doc["retired"]
    assert {"voxtral-mini-2507", "voxtral-mini-latest"} <= set(retired["mistral"])
    assert {
        "MAI-Transcribe-2-Streaming",
        "gpt-4.1-mini",
        "gpt-5-mini",
        "phi-4",
        "phi-4-mini",
    } <= set(retired["foundry"])
    assert {
        "meta/llama-3.3-70b-instruct",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    } <= set(retired["nvidia"])
    assert {"mistral-nemo-instruct-2407"} <= set(retired["scaleway"])


def test_studio_task_schema_is_optional_and_rejects_unknown_tasks() -> None:
    doc = tiers()
    doc["tasks"]["studio"] = doc["tasks"]["enhance"]
    assert errors(doc) == []

    bad = tiers()
    bad["tasks"]["unknown_task"] = bad["tasks"]["enhance"]
    assert errors(bad)


def test_canonical_cloud_tiers_covers_all_14_slots_fresh_dates_and_late_2026_models() -> None:
    doc = json.loads((ROOT / "catalog" / "cloud_tiers.json").read_text(encoding="utf-8"))
    assert doc["schemaVersion"] == 1
    assert errors(doc) == []
    assert validate_cloud_tiers(doc) == []
    assert validate_cloud_tiers_coverage(doc) == []
    assert validate_cloud_tiers_freshness(doc) == []

    assert set(doc["tasks"]["enhance"]["providers"]) == REQUIRED_LLM_PROVIDERS
    assert set(doc["tasks"]["studio"]["providers"]) == REQUIRED_LLM_PROVIDERS
    assert set(doc["tasks"]["transcription"]["providers"]) == REQUIRED_SPEECH_PROVIDERS

    all_studio_models = {
        tier["model"]
        for entry in doc["tasks"]["studio"]["providers"].values()
        for tier in entry["tiers"].values()
    }
    expected_late_2026 = {
        "gemini-4-hydrogen",
        "gpt-6.1-terra",
        "claude-sonnet-5-5",
        "mistral-small-2603",
        "qwen3.8-flash",
        "z-ai/glm-5.3-flash",
    }
    assert expected_late_2026 <= all_studio_models


def test_coverage_and_freshness_validators_flag_missing_slots_and_stale_dates() -> None:
    minimal = tiers()
    coverage_issues = validate_cloud_tiers_coverage(minimal)
    assert any("studio.openai" in issue for issue in coverage_issues)
    assert any("enhance.mistral" in issue for issue in coverage_issues)
    assert any("transcription.groq" in issue for issue in coverage_issues)

    stale = tiers(generatedAt="2026-12-20")
    stale["tasks"]["enhance"]["providers"]["openai"]["tiers"]["balanced"]["evaluated"] = (
        "2026-10-09"
    )
    stale["tasks"]["enhance"]["providers"]["openai"]["tiers"]["budget"]["evaluated"] = "2026-12-20"
    freshness_issues = validate_cloud_tiers_freshness(
        stale, reference_date=datetime.date(2026, 12, 20), max_age_days=14
    )
    assert any("72 days older than generatedAt" in issue for issue in freshness_issues)


def test_cli_cloud_check_tiers_enforces_freshness_and_warn_on_stale() -> None:
    ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "scribekey_models",
            "cloud",
            "check-tiers",
            "--max-age-days",
            "14",
            "--as-of",
            "2026-12-20",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr

    stale_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "scribekey_models",
            "cloud",
            "check-tiers",
            "--max-age-days",
            "14",
            "--as-of",
            "2027-02-01",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert stale_fail.returncode == 1
    assert "generatedAt" in stale_fail.stdout

    stale_warn = subprocess.run(
        [
            sys.executable,
            "-m",
            "scribekey_models",
            "cloud",
            "check-tiers",
            "--max-age-days",
            "14",
            "--as-of",
            "2027-02-01",
            "--warn-on-stale",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert stale_warn.returncode == 0
    assert "::warning::" in stale_warn.stdout
