from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from scribekey_models import catalog, cloud_refresh
from scribekey_models.cli import main

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/models_dev_snapshot.json").read_text(encoding="utf-8"))


def api_response(snapshot: dict) -> bytes:
    return json.dumps(
        {
            provider: snapshot["providers"][provider]
            for provider in {
                config["modelsDevId"] for config in catalog.CLOUD_PROVIDER_PROTOCOLS.values()
            }
        }
    ).encode("utf-8")


def setup_catalog(tmp_path: Path, monkeypatch, snapshot: dict = FIXTURE) -> tuple[Path, Path]:
    snapshot_path = tmp_path / "catalog/models_dev_snapshot.json"
    generated_dir = tmp_path / "generated"
    snapshot_path.parent.mkdir(parents=True)
    generated_dir.mkdir()
    snapshot_path.write_text(catalog._render_json(snapshot), encoding="utf-8")
    profiles_path = generated_dir / "cloud_models.json"
    profiles_path.write_text(
        catalog._render_json(catalog.generate_cloud_models(snapshot)), encoding="utf-8"
    )
    monkeypatch.setattr(catalog, "CLOUD_MODELS_SNAPSHOT_FILE", snapshot_path)
    monkeypatch.setattr(catalog, "GENERATED_DIR", generated_dir)
    return snapshot_path, profiles_path


def test_unchanged_snapshot_prints_no_change_and_writes_nothing(
    tmp_path, monkeypatch, capsys
) -> None:
    raw = api_response(FIXTURE)
    snapshot = copy.deepcopy(FIXTURE)
    snapshot["source"]["sha256"] = hashlib.sha256(raw).hexdigest()
    snapshot_path, profiles_path = setup_catalog(tmp_path, monkeypatch, snapshot)
    before = snapshot_path.read_bytes(), profiles_path.read_bytes()
    monkeypatch.setattr(cloud_refresh, "fetch_models_dev_api", lambda: raw)
    monkeypatch.setattr(sys, "argv", ["scribekey-models", "cloud", "refresh"])

    main()

    assert capsys.readouterr().out.strip() == "no change"
    assert (snapshot_path.read_bytes(), profiles_path.read_bytes()) == before


def test_added_model_and_profile_field_changes_are_summarized(tmp_path, monkeypatch) -> None:
    snapshot = copy.deepcopy(FIXTURE)
    upstream = json.loads(api_response(snapshot))
    upstream["openai"]["models"]["new-model"] = copy.deepcopy(
        upstream["openai"]["models"]["reason-effort"]
    )
    upstream["openai"]["models"] = dict(reversed(list(upstream["openai"]["models"].items())))
    upstream["openai"]["models"]["reason-effort"]["temperature"] = False
    upstream["openai"]["models"]["reason-effort"]["cost"]["output"] = 2.5
    upstream["openai"]["models"]["reason-effort"]["limit"]["output"] = 101
    upstream["openai"]["models"]["reason-effort"]["reasoning_options"][0]["values"] = ["low"]
    snapshot_path, _ = setup_catalog(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cloud_refresh, "fetch_models_dev_api", lambda: json.dumps(upstream).encode()
    )

    result = cloud_refresh.refresh_cloud_models()

    assert result is not None
    summary, _ = result
    assert "Added models: `new-model`" in summary
    assert "reasoningOff:" in summary
    assert "temperature:" in summary
    assert "price:" in summary
    assert "outputLimit:" in summary
    assert json.loads(snapshot_path.read_text())["providers"]["openai"]["models"]["new-model"]
    generated_text = (catalog.GENERATED_DIR / "cloud_models.json").read_text()
    assert generated_text == catalog._render_cloud_models(json.loads(generated_text))
    generated_models = json.loads(generated_text)["providers"]["openai"]["models"]
    assert list(generated_models) == [
        *catalog.generate_cloud_models(FIXTURE)["providers"]["openai"]["models"],
        "new-model",
    ]


def test_provider_missing_from_the_pinned_snapshot_is_added(tmp_path, monkeypatch) -> None:
    raw = api_response(FIXTURE)
    pinned = copy.deepcopy(FIXTURE)
    snapshot_path, _ = setup_catalog(tmp_path, monkeypatch, pinned)
    del pinned["providers"]["scaleway"]
    snapshot_path.write_text(catalog._render_json(pinned), encoding="utf-8")
    monkeypatch.setattr(cloud_refresh, "fetch_models_dev_api", lambda: raw)

    result = cloud_refresh.refresh_cloud_models()

    assert result is not None
    assert "### scaleway\n- Added models: `reason-effort`" in result[0]
    assert json.loads(snapshot_path.read_text())["providers"]["scaleway"]["models"]


def test_removed_default_model_is_flagged_from_app_registry(tmp_path, monkeypatch) -> None:
    upstream = json.loads(api_response(FIXTURE))
    del upstream["openai"]["models"]["reason-effort"]
    app_dir = tmp_path / "app-checkout"
    registry = app_dir / cloud_refresh.APP_REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_text(
        'id = "openai", defaultModels = listOf(\n    "reason-effort",\n)\n'
        'id = FOUNDRY_PROVIDER_ID, defaultModels = listOf("deployment")\n',
        encoding="utf-8",
    )
    setup_catalog(tmp_path, monkeypatch)
    monkeypatch.setenv("SCRIBEKEY_APP_DIR", str(app_dir))
    monkeypatch.setattr(
        cloud_refresh, "fetch_models_dev_api", lambda: json.dumps(upstream).encode()
    )

    result = cloud_refresh.refresh_cloud_models()

    assert result is not None
    assert "Removed models: `reason-effort`" in result[0]
    assert "Default models missing: `reason-effort`" in result[0]
    assert "Default models missing: `deployment`" in result[0]


def test_size_budget_refuses_both_writes(tmp_path, monkeypatch) -> None:
    upstream = json.loads(api_response(FIXTURE))
    upstream["openai"]["models"]["new-model"] = copy.deepcopy(
        upstream["openai"]["models"]["reason-effort"]
    )
    snapshot_path, profiles_path = setup_catalog(tmp_path, monkeypatch)
    before = snapshot_path.read_bytes(), profiles_path.read_bytes()
    monkeypatch.setattr(catalog, "MAX_CLOUD_MODELS_BYTES", 1)
    monkeypatch.setattr(
        cloud_refresh, "fetch_models_dev_api", lambda: json.dumps(upstream).encode()
    )

    with pytest.raises(ValueError, match="Refusing to write invalid cloud refresh"):
        cloud_refresh.refresh_cloud_models()

    assert (snapshot_path.read_bytes(), profiles_path.read_bytes()) == before


def test_open_pr_dry_run_prints_commands_without_running_them(
    tmp_path, monkeypatch, capsys
) -> None:
    upstream = json.loads(api_response(FIXTURE))
    upstream["openai"]["models"]["new-model"] = copy.deepcopy(
        upstream["openai"]["models"]["reason-effort"]
    )
    setup_catalog(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cloud_refresh, "fetch_models_dev_api", lambda: json.dumps(upstream).encode()
    )
    monkeypatch.setattr(sys, "argv", ["scribekey-models", "cloud", "refresh", "--open-pr"])
    monkeypatch.setattr("scribekey_models.cli.ROOT", tmp_path)
    subprocess_run = Mock()
    monkeypatch.setattr("scribekey_models.cli.subprocess.run", subprocess_run)

    main()

    output = capsys.readouterr().out
    subprocess_run.assert_not_called()
    assert "git switch -c cloud-profiles-refresh-" in output
    assert "git commit --only" in output
    assert "gh pr create --draft" in output
    assert list(tmp_path.glob("cloud-refresh-summary-*.md"))


def test_open_pr_yes_runs_only_the_printed_git_and_gh_commands(tmp_path, monkeypatch) -> None:
    upstream = json.loads(api_response(FIXTURE))
    upstream["openai"]["models"]["new-model"] = copy.deepcopy(
        upstream["openai"]["models"]["reason-effort"]
    )
    setup_catalog(tmp_path, monkeypatch)
    monkeypatch.setattr(
        cloud_refresh, "fetch_models_dev_api", lambda: json.dumps(upstream).encode()
    )
    monkeypatch.setattr(sys, "argv", ["scribekey-models", "cloud", "refresh", "--open-pr", "--yes"])
    monkeypatch.setattr("scribekey_models.cli.ROOT", tmp_path)
    subprocess_run = Mock()
    monkeypatch.setattr("scribekey_models.cli.subprocess.run", subprocess_run)

    main()

    commands = [call.args[0] for call in subprocess_run.call_args_list]
    assert [command[0] for command in commands] == ["git", "git", "git", "gh"]
    assert commands[0][:3] == ["git", "switch", "-c"]
    assert commands[1][1:3] == ["commit", "--only"]
    assert commands[2][1:3] == ["push", "-u"]
    assert commands[3][1:4] == ["pr", "create", "--draft"]
    assert all(
        call.kwargs == {"cwd": tmp_path, "check": True} for call in subprocess_run.call_args_list
    )


def test_rebuilding_the_pinned_snapshot_keeps_every_field_the_generator_reads() -> None:
    pinned = json.loads(catalog.CLOUD_MODELS_SNAPSHOT_FILE.read_text(encoding="utf-8"))

    rebuilt = cloud_refresh.build_snapshot(api_response(pinned), pinned)

    assert rebuilt["providers"] == pinned["providers"]


def test_cloud_refresh_workflow_validates_before_opening_draft_pr() -> None:
    workflow_path = ROOT / ".github/workflows/cloud-refresh.yml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))

    assert workflow["permissions"] == {}
    job = workflow["jobs"]["refresh"]
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}

    steps = job["steps"]
    for step in steps:
        uses = step.get("uses")
        if uses:
            assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", uses), f"Unpinned action: {uses}"

    checkout_steps = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
    assert checkout_steps
    assert all(s.get("with", {}).get("persist-credentials") is False for s in checkout_steps)

    refresh_idx = next(i for i, s in enumerate(steps) if s.get("id") == "refresh")
    validate_idx = next(
        i for i, s in enumerate(steps) if s.get("name") == "Validate refreshed catalogue"
    )
    pr_idx = next(
        i
        for i, s in enumerate(steps)
        if s.get("uses", "").startswith("peter-evans/create-pull-request@")
    )
    assert refresh_idx < validate_idx < pr_idx

    refresh_run = steps[refresh_idx]["run"]
    assert "scribekey-models cloud refresh" in refresh_run
    assert "--open-pr" not in refresh_run
    assert "--yes" not in refresh_run
    assert "catalog/models_dev_snapshot.json" in refresh_run
    assert "generated/cloud_models.json" in refresh_run

    validate_step = steps[validate_idx]
    assert "steps.refresh.outputs.changed == 'true'" in validate_step["if"]
    validate_run = validate_step["run"]
    for expected_cmd in (
        "scribekey-models generate --check",
        "scribekey-models validate",
        "scribekey-models check-drift --channel stable",
        "scribekey-models cloud check-tiers --max-age-days 14 --warn-on-stale",
        "pytest -q",
    ):
        assert expected_cmd in validate_run

    pr_step = steps[pr_idx]
    assert "steps.refresh.outputs.changed == 'true'" in pr_step["if"]
    pr_with = pr_step["with"]
    assert pr_with["draft"] is True
    assert pr_with["token"] == "${{ github.token }}"
    assert pr_with["branch"] == "cloud-profiles-refresh-${{ steps.refresh.outputs.sha8 }}"
    assert pr_with["body-path"].endswith("/cloud-refresh-summary.md")
    add_paths = [line.strip() for line in pr_with["add-paths"].splitlines() if line.strip()]
    assert add_paths == ["catalog/models_dev_snapshot.json", "generated/cloud_models.json"]


def test_cloud_refresh_workflow_scopes_the_app_token_to_its_steps() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/cloud-refresh.yml").read_text(encoding="utf-8")
    )
    assert workflow["permissions"] == {}

    job = workflow["jobs"]["refresh"]
    assert job["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert "env" not in job

    steps = job["steps"]
    by_name = {step.get("name"): step for step in steps if step.get("name")}

    token_step = by_name["Check app checkout token"]
    assert token_step["id"] == "app-token"
    assert token_step["env"] == {
        "SCRIBEKEY_APP_READ_TOKEN": "${{ secrets.SCRIBEKEY_APP_READ_TOKEN }}"
    }
    assert "present=true" in token_step["run"]
    assert "present=false" in token_step["run"]

    checkouts = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]
    assert len(checkouts) == 2
    for checkout in checkouts:
        assert checkout["with"]["persist-credentials"] is False

    app_checkout = by_name["Checkout app provider registry"]
    assert "steps.app-token.outputs.present == 'true'" in app_checkout["if"]
    assert app_checkout["with"]["token"] == "${{ secrets.SCRIBEKEY_APP_READ_TOKEN }}"

    for step in steps:
        if step not in (token_step, app_checkout):
            assert "SCRIBEKEY_APP_READ_TOKEN" not in str(step)


def test_all_workflows_disable_persist_credentials_on_every_checkout() -> None:
    workflows_dir = ROOT / ".github/workflows"
    checkout_count = 0
    for workflow_path in sorted(workflows_dir.glob("*.yml")):
        workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        for job in workflow.get("jobs", {}).values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("actions/checkout@"):
                    checkout_count += 1
                    assert step.get("with", {}).get("persist-credentials") is False, (
                        f"{workflow_path.name} checkout step missing persist-credentials: false"
                    )
    assert checkout_count > 0
