import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/validate.yml").read_text())
JOBS = WORKFLOW["jobs"]


def test_sync_compares_push_endpoints(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    def snapshot(path, content):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content)
        git("add", path)
        return git("write-tree")

    def detect(before, after):
        output = tmp_path / "output"
        output.write_text("")
        subprocess.run(
            ["bash", sender],
            cwd=tmp_path,
            check=True,
            env=dict(os.environ, BEFORE=before, AFTER=after, GITHUB_OUTPUT=str(output)),
        )
        return output.read_text().strip()

    git("init", "-q")
    sender = ".github/detect-website-sync.sh"
    stable = "generated/channels/stable.json"
    initial = snapshot(stable, "10")
    installed = snapshot(sender, (ROOT / sender).read_text())
    qa = snapshot("generated/channels/qa.json", "11")
    edited = snapshot(sender, (ROOT / sender).read_text() + "\n")
    promoted = snapshot(stable, "11")
    tip = snapshot("README.md", "unrelated")

    assert detect(initial, installed) == "sync=true"
    assert detect(installed, qa) == ""
    assert detect(qa, edited) == ""
    assert detect(edited, tip) == "sync=true"
    assert detect(promoted, tip) == ""


def test_only_validated_main_push_can_dispatch():
    validate = JOBS["validate"]
    detect = validate["steps"][-1]
    assert validate["steps"][0]["with"]["fetch-depth"] == 0
    assert detect["if"] == "github.event_name == 'push'"
    assert detect["env"] == {
        "BEFORE": "${{ github.event.before }}",
        "AFTER": "${{ github.event.after }}",
    }
    assert detect["run"] == "bash .github/detect-website-sync.sh"
    assert validate["outputs"]["sync"] == "${{ steps.detect.outputs.sync }}"
    assert detect["id"] == "detect"

    job = JOBS["website-sync"]
    assert job["needs"] == "validate"
    assert job["if"] == (
        "github.event_name == 'push' && github.repository == 'scribekey-app/scribekey-models' "
        "&& github.ref == 'refs/heads/main' && needs.validate.outputs.sync == 'true'"
    )
    assert job["environment"] == "website-sync"
    (step,) = job["steps"]
    assert step["env"] == {"GH_TOKEN": "${{ secrets.WEBSITE_SYNC_TOKEN }}"}
    guard, dispatch = step["run"].splitlines()
    assert guard.startswith(': "${GH_TOKEN:?') and "WEBSITE_SYNC_TOKEN" in guard
    assert dispatch == (
        "gh workflow run docs-sync.yml --repo scribekey-app/scribekey-web --ref main -f models_only=true"
    )


def test_validate_workflow_concurrency():
    concurrency = WORKFLOW["concurrency"]
    assert concurrency == {
        "group": (
            "validate-${{ github.event.pull_request.number && "
            "format('refs/pull/{0}/merge', github.event.pull_request.number) || github.ref }}"
        ),
        "cancel-in-progress": "${{ github.ref != 'refs/heads/main' }}",
    }
