from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scribekey_models import catalog
from scribekey_models.guardrails import validate_channel_and_release_pointers
from scribekey_models.mirror import (
    check_mirror_configuration,
    plan_release_mirror,
)
from scribekey_models.promotion import (
    promote,
)
from scribekey_models.signing import (
    generate_keypair,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_worktree(tmp_path: Path) -> Path:
    """Create a minimal mock repo worktree with canonical catalog, schemas, keys, and generated dirs."""
    root = tmp_path / "repo"
    root.mkdir()

    # Source directories
    catalog_dir = root / "catalog"
    releases_dir = catalog_dir / "releases"
    releases_dir.mkdir(parents=True)
    schemas_dir = root / "schemas"
    schemas_dir.mkdir()
    generated_dir = root / "generated" / "channels"
    generated_dir.mkdir(parents=True)
    keys_dir = root / "keys"
    keys_dir.mkdir()

    # Copy actual repo schemas
    actual_root = Path(__file__).resolve().parents[1]
    for s in actual_root.glob("schemas/*.json"):
        shutil.copyfile(s, schemas_dir / s.name)

    # Generate test signing keys
    priv, pub = generate_keypair()
    from scribekey_models.signing import export_public_key_pem

    (keys_dir / "release-signing.pub").write_text(export_public_key_pem(pub), encoding="utf-8")

    comp_fixture = {
        "minAndroidApiLevel": 28,
        "minAppVersionCode": 10,
        "catalogsSchemaVersion": 1,
        "supportedRuntimeFamilies": ["sherpa-onnx", "gguf", "pyannote"],
        "supportedConfigFamilies": [
            "speech-model-catalog",
            "cleanup-model-catalog",
            "speaker-diarization-manifest",
        ],
    }

    # Release 1 definition
    rel_1 = {
        "schema_version": 1,
        "releaseId": "2026.09.1",
        "createdAt": "2026-09-15T10:00:00Z",
        "description": "First qualified release",
        "catalogs": {
            "speech": {"filename": "model_catalog.json", "sha256": "1" * 64, "sizeBytes": 1000},
            "diarization": {
                "filename": "speaker_diarization_manifest.json",
                "sha256": "2" * 64,
                "sizeBytes": 200,
            },
            "cleanup": {
                "filename": "cleanup_model_catalog.json",
                "sha256": "3" * 64,
                "sizeBytes": 300,
            },
        },
    }
    (releases_dir / "2026.09.1.yaml").write_text(yaml.safe_dump(rel_1), encoding="utf-8")

    # Release 2 definition
    rel_2 = {
        "schema_version": 1,
        "releaseId": "2026.09.2",
        "createdAt": "2026-09-16T10:00:00Z",
        "description": "Second qualified release",
        "catalogs": {
            "speech": {"filename": "model_catalog.json", "sha256": "5" * 64, "sizeBytes": 1100},
            "diarization": {
                "filename": "speaker_diarization_manifest.json",
                "sha256": "6" * 64,
                "sizeBytes": 210,
            },
            "cleanup": {
                "filename": "cleanup_model_catalog.json",
                "sha256": "7" * 64,
                "sizeBytes": 310,
            },
        },
    }
    (releases_dir / "2026.09.2.yaml").write_text(yaml.safe_dump(rel_2), encoding="utf-8")

    # Initial channels.yaml
    channels = {
        "schema_version": 1,
        "channels": {
            "qa": {
                "targetRelease": "2026.09.1",
                "sequence": 1,
                "issuedAt": "2026-09-15T10:00:00Z",
                "compatibility": comp_fixture,
            },
            "stable": {
                "targetRelease": "2026.09.1",
                "sequence": 1,
                "issuedAt": "2026-09-15T10:00:00Z",
                "compatibility": comp_fixture,
            },
        },
    }
    (catalog_dir / "channels.yaml").write_text(yaml.safe_dump(channels), encoding="utf-8")

    # Initial promotion to generate channel files and signatures
    promote(
        "stable", "2026.09.1", sequence=1, compatibility=comp_fixture, private_key=priv, root=root
    )
    promote("qa", "2026.09.1", sequence=1, compatibility=comp_fixture, private_key=priv, root=root)

    return root


def test_promotion_is_idempotent(repo_worktree: Path) -> None:
    # 1. Re-running promote without key on existing release is idempotent no-op
    res1 = promote("stable", "2026.09.1", root=repo_worktree)
    assert res1.updated is False
    assert "already pointing at release '2026.09.1'" in res1.message
    assert res1.sequence == 1

    # 2. Promoting with same key is also an idempotent no-op (no re-signing or timestamp regeneration)
    stable_json_before = (repo_worktree / "generated" / "channels" / "stable.json").read_bytes()
    res2 = promote("stable", "2026.09.1", root=repo_worktree)
    assert res2.updated is False
    assert (
        repo_worktree / "generated" / "channels" / "stable.json"
    ).read_bytes() == stable_json_before


@pytest.mark.parametrize(
    ("description", "notes", "expected_notes"),
    [
        ("Second qualified release", "", "Second qualified release"),
        ("Second qualified release", "Custom promotion notes", "Custom promotion notes"),
        (None, "", None),
    ],
    ids=["release-description", "explicit-notes", "no-description"],
)
def test_promotion_notes_follow_target(
    repo_worktree: Path,
    monkeypatch: pytest.MonkeyPatch,
    description: str | None,
    notes: str,
    expected_notes: str | None,
) -> None:
    release_id = "2026.09.2"
    releases_dir = repo_worktree / "catalog" / "releases"
    release_file = releases_dir / f"{release_id}.yaml"
    release = yaml.safe_load(release_file.read_text(encoding="utf-8"))
    if description is None:
        del release["description"]
    else:
        release["description"] = description
    release["catalogs"]["cloudModels"] = {
        "filename": "cloud_models.json",
        "sha256": "8" * 64,
        "sizeBytes": 400,
    }
    release_file.write_text(yaml.safe_dump(release), encoding="utf-8")

    priv, _ = generate_keypair()
    result = promote("qa", release_id, notes=notes, private_key=priv, root=repo_worktree)
    assert result.updated is True
    assert result.sequence == 2
    manifest_bytes = result.manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    assert manifest.get("notes") == expected_notes

    channels_file = repo_worktree / "catalog" / "channels.yaml"
    channels = yaml.safe_load(channels_file.read_text(encoding="utf-8"))
    assert validate_channel_and_release_pointers(channels, releases_dir) == []
    channel = channels["channels"]["qa"]
    assert channel["notes"] == (expected_notes or "")
    assert channel["compatibility"] == manifest["compatibility"]
    assert "cloud-model-profiles" in channel["compatibility"]["supportedConfigFamilies"]
    assert (
        manifest["catalogs"]["cloudModels"]["path"] == f"../releases/{release_id}/cloud_models.json"
    )

    monkeypatch.setattr(catalog, "CHANNELS_FILE", channels_file)
    monkeypatch.setattr(catalog, "RELEASES_DIR", releases_dir)
    generated = {
        artifact.filename: artifact.content for artifact in catalog.generate_all_artifacts()
    }
    assert generated["channels/qa.json"].encode("utf-8") == manifest_bytes

    assert result.signature_path is not None
    signature_bytes = result.signature_path.read_bytes()
    for sequence in (None, result.sequence):
        retry = promote("qa", release_id, sequence=sequence, private_key=priv, root=repo_worktree)
        assert retry.updated is False
        assert retry.sequence == result.sequence
    assert result.manifest_path.read_bytes() == manifest_bytes
    assert result.signature_path.read_bytes() == signature_bytes


def test_promotion_enforces_monotonic_sequence(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()

    # Attempting to promote with sequence < current sequence (1) must fail
    with pytest.raises(ValueError, match="strictly monotonically increasing"):
        promote("stable", "2026.09.2", sequence=0, private_key=priv, root=repo_worktree)

    # Automatic sequence promotion increments to 2
    res = promote("stable", "2026.09.2", private_key=priv, root=repo_worktree)
    assert res.updated is True
    assert res.sequence == 2

    manifest = json.loads(
        (repo_worktree / "generated" / "channels" / "stable.json").read_text(encoding="utf-8")
    )
    assert manifest["sequence"] == 2
    assert manifest["releaseId"] == "2026.09.2"


def test_promotion_equal_sequence_with_changes_is_rejected(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()

    # 1. Changing target release at same sequence must be rejected
    with pytest.raises(ValueError, match="Cannot modify target release"):
        promote("stable", "2026.09.2", sequence=1, private_key=priv, root=repo_worktree)

    # 2. Changing notes at same sequence must be rejected
    with pytest.raises(ValueError, match="Cannot modify notes"):
        promote(
            "stable",
            "2026.09.1",
            sequence=1,
            notes="Modified notes at same sequence",
            private_key=priv,
            root=repo_worktree,
        )

    # 3. Changing compatibility at same sequence must be rejected
    modified_comp = {
        "minAndroidApiLevel": 30,
        "minAppVersionCode": 10,
        "catalogsSchemaVersion": 1,
        "supportedRuntimeFamilies": ["sherpa-onnx", "gguf", "pyannote"],
        "supportedConfigFamilies": [
            "speech-model-catalog",
            "cleanup-model-catalog",
            "speaker-diarization-manifest",
        ],
    }
    with pytest.raises(ValueError, match="Cannot modify compatibility"):
        promote(
            "stable",
            "2026.09.1",
            sequence=1,
            compatibility=modified_comp,
            private_key=priv,
            root=repo_worktree,
        )


def test_promotion_emergency_rollback_uses_higher_sequence(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()

    # 1. Promote stable to 2026.09.2 (sequence 2)
    res2 = promote("stable", "2026.09.2", private_key=priv, root=repo_worktree)
    assert res2.sequence == 2

    # 2. Emergency rollback to 2026.09.1: must use a NEW HIGHER sequence (sequence 3)
    res_rollback = promote(
        "stable", "2026.09.1", notes="Emergency rollback", private_key=priv, root=repo_worktree
    )
    assert res_rollback.updated is True
    assert res_rollback.sequence == 3

    manifest = json.loads(
        (repo_worktree / "generated" / "channels" / "stable.json").read_text(encoding="utf-8")
    )
    assert manifest["sequence"] == 3
    assert manifest["releaseId"] == "2026.09.1"
    assert (
        manifest["catalogs"]["speech"]["sha256"] == "1" * 64
    )  # points to known-good 2026.09.1 artifact


def test_failed_publish_preserves_previous_stable(repo_worktree: Path) -> None:
    stable_file = repo_worktree / "generated" / "channels" / "stable.json"
    sig_file = repo_worktree / "generated" / "channels" / "stable.json.sig"

    original_manifest = stable_file.read_text(encoding="utf-8")
    original_sig = sig_file.read_text(encoding="utf-8")

    # Attempt promotion with non-existent release definition -> fails before staging commit
    with pytest.raises(FileNotFoundError):
        promote("stable", "non-existent-999", root=repo_worktree)

    # Verify previous stable remains completely untouched
    assert stable_file.read_text(encoding="utf-8") == original_manifest
    assert sig_file.read_text(encoding="utf-8") == original_sig

    # Attempt promotion with an invalid release definition (schema error)
    bad_rel_file = repo_worktree / "catalog" / "releases" / "2026.99.1.yaml"
    bad_rel_file.write_text("invalid: [not a valid release manifest]", encoding="utf-8")
    with pytest.raises(ValueError):
        promote("stable", "2026.99.1", root=repo_worktree)

    # Stable is still preserved
    assert stable_file.read_text(encoding="utf-8") == original_manifest
    assert sig_file.read_text(encoding="utf-8") == original_sig


def test_qa_and_stable_pointer_semantics(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()

    # Promote QA to 2026.09.2 while keeping stable on 2026.09.1
    promote("qa", "2026.09.2", private_key=priv, root=repo_worktree)

    qa_manifest = json.loads(
        (repo_worktree / "generated" / "channels" / "qa.json").read_text(encoding="utf-8")
    )
    stable_manifest = json.loads(
        (repo_worktree / "generated" / "channels" / "stable.json").read_text(encoding="utf-8")
    )

    assert qa_manifest["releaseId"] == "2026.09.2"
    assert stable_manifest["releaseId"] == "2026.09.1"
    # Neither mutates artifact definitions, each references immutable relative release catalog paths
    assert qa_manifest["catalogs"]["speech"]["path"] == "../releases/2026.09.2/model_catalog.json"
    assert (
        stable_manifest["catalogs"]["speech"]["path"] == "../releases/2026.09.1/model_catalog.json"
    )


def test_channel_catalog_paths_are_relative_to_channel_document() -> None:
    """Channel catalog paths MUST be ../releases/<rel_id>/<filename> so relative URI resolution succeeds."""
    stable_path = ROOT / "generated" / "channels" / "stable.json"
    qa_path = ROOT / "generated" / "channels" / "qa.json"

    for chan_path in [stable_path, qa_path]:
        data = json.loads(chan_path.read_text(encoding="utf-8"))
        release_id = data["releaseId"]
        for cat_info in data["catalogs"].values():
            rel_path = cat_info["path"]
            assert rel_path.startswith(f"../releases/{release_id}/"), (
                f"Unexpected path format in {chan_path.name}: {rel_path}"
            )
            # Resolve relative to channel directory
            target_file = (chan_path.parent / rel_path).resolve()
            assert target_file.is_file(), (
                f"Target catalog not found at {target_file} from {chan_path.name}"
            )


@pytest.mark.parametrize("channel", ["qa", "stable"])
def test_channel_compatibility_contract(channel: str) -> None:
    """Verify channel distribution manifests satisfy the exact Android consumer contract."""
    channel_path = ROOT / "generated" / "channels" / f"{channel}.json"
    data = json.loads(channel_path.read_text(encoding="utf-8"))
    release_path = ROOT / "catalog" / "releases" / f"{data['releaseId']}.yaml"
    catalogs = yaml.safe_load(release_path.read_text(encoding="utf-8"))["catalogs"]
    _assert_channel_compatibility(data["compatibility"], catalogs)


def _assert_channel_compatibility(comp: dict, catalogs: dict) -> None:
    assert comp["minAndroidApiLevel"] == 28
    assert comp["minAppVersionCode"] >= 10
    assert comp["catalogsSchemaVersion"] == 1
    runtime_families = ["sherpa-onnx", "gguf", "pyannote"]
    if "search" in catalogs:
        runtime_families.append("litert-lm")
    config_families = [
        "speech-model-catalog",
        "cleanup-model-catalog",
        "speaker-diarization-manifest",
    ]
    if "cloudModels" in catalogs:
        config_families.append("cloud-model-profiles")
    assert comp["supportedRuntimeFamilies"] == runtime_families
    assert comp["supportedConfigFamilies"] == config_families


@pytest.mark.parametrize("target", ["2026.12.1", "qa"])
def test_stable_promotion_and_rollback_rehearsal(
    repo_worktree: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    baseline = "2026.11.1"
    if target == "qa":
        target = catalog.load_channels_data()["channels"]["qa"]["targetRelease"]
    releases_dir = repo_worktree / "catalog" / "releases"
    channels_file = repo_worktree / "catalog" / "channels.yaml"
    for release_id in {baseline, target}:
        release_file = f"{release_id}.yaml"
        shutil.copyfile(ROOT / "catalog" / "releases" / release_file, releases_dir / release_file)

    monkeypatch.setattr(catalog, "CHANNELS_FILE", channels_file)
    monkeypatch.setattr(catalog, "RELEASES_DIR", releases_dir)
    priv, _ = generate_keypair()
    first = promote(
        "stable", baseline, min_app_version_code=22, private_key=priv, root=repo_worktree
    )
    sequence = first.sequence
    for release_id in (target, baseline):
        if target != baseline:
            sequence += 1
        result = promote("stable", release_id, private_key=priv, root=repo_worktree)
        assert result.sequence == sequence
        manifest = _stable_manifest(repo_worktree)
        release = yaml.safe_load((releases_dir / f"{release_id}.yaml").read_text(encoding="utf-8"))
        assert manifest["releaseId"] == release_id
        assert manifest["compatibility"]["minAppVersionCode"] == 22
        _assert_channel_compatibility(manifest["compatibility"], release["catalogs"])
        channels = yaml.safe_load(channels_file.read_text(encoding="utf-8"))
        assert channels["channels"]["stable"]["compatibility"] == manifest["compatibility"]
        assert validate_channel_and_release_pointers(channels, releases_dir) == []
        generated = {
            artifact.filename: artifact.content for artifact in catalog.generate_all_artifacts()
        }
        assert generated["channels/stable.json"] == result.manifest_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("family_key", ["supportedRuntimeFamilies", "supportedConfigFamilies"])
def test_promotion_rejects_unknown_compatibility_family(
    repo_worktree: Path, family_key: str
) -> None:
    priv, _ = generate_keypair()
    before = _stable_manifest(repo_worktree)
    compatibility = before["compatibility"]
    compatibility[family_key] = [*compatibility[family_key], "unknown-family"]
    with pytest.raises(ValueError, match=r"Generated channel manifest.*unknown-family"):
        promote(
            "stable", "2026.09.2", compatibility=compatibility, private_key=priv, root=repo_worktree
        )
    assert _stable_manifest(repo_worktree)["sequence"] == before["sequence"]


def test_production_releases_have_no_unevidenced_recovery_claims() -> None:
    """Ensure production release and channel outputs assert no unevidenced recoveryAssets claims."""
    rel_data = yaml.safe_load(
        (ROOT / "catalog" / "releases" / "2026.09.1.yaml").read_text(encoding="utf-8")
    )
    assert "recoveryAssets" not in rel_data

    stable_data = json.loads(
        (ROOT / "generated" / "channels" / "stable.json").read_text(encoding="utf-8")
    )
    assert "recoveryAssets" not in stable_data

    qa_data = json.loads((ROOT / "generated" / "channels" / "qa.json").read_text(encoding="utf-8"))
    assert "recoveryAssets" not in qa_data


def test_cli_promotion_fails_closed_without_signing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The promote CLI command must fail closed when no signing key is provided."""
    monkeypatch.delenv("MODEL_RELEASE_SIGNING_KEY", raising=False)
    cmd = [
        sys.executable,
        "-c",
        "from scribekey_models.cli import main; main()",
        "promote",
        "--channel",
        "stable",
        "--release",
        "2026.09.1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "Promotion must be signed" in proc.stdout or "Promotion must be signed" in proc.stderr


def test_promotion_update_requires_signing_key(repo_worktree: Path) -> None:
    with pytest.raises(ValueError, match="require a signing key"):
        promote("stable", "2026.09.2", root=repo_worktree)


def test_mirror_plan_generation_bounded() -> None:
    mock_release = {
        "releaseId": "test-rel",
        "recoveryAssets": {
            "clearedModels": [
                {
                    "modelId": "moonshine-v2",
                    "cleared": True,
                    "licenseId": "MIT",
                    "files": [
                        {
                            "name": "model.onnx",
                            "sha256": "a" * 64,
                            "upstreamUrl": "https://huggingface.co/csukuangfj2/sherpa/resolve/d1e6c30921780b8508d04b492dfb3ce8a51605d4/model.onnx",
                        }
                    ],
                }
            ]
        },
    }
    plans = plan_release_mirror(mock_release)
    assert len(plans) == 1
    assert plans[0].model_id == "moonshine-v2"
    assert plans[0].license_id == "MIT"
    assert "d1e6c30921780b8508d04b492dfb3ce8a51605d4" in plans[0].upstream_url

    status = check_mirror_configuration()
    assert status["mode"] == "dry_run"
    assert "No large model weights uploaded" in status["message"]


def _stable_manifest(root: Path) -> dict:
    return json.loads((root / "generated" / "channels" / "stable.json").read_text(encoding="utf-8"))


def test_promotion_min_app_version_code_override_reaches_manifest(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()
    before = _stable_manifest(repo_worktree)["compatibility"]
    res = promote(
        "stable", "2026.09.2", min_app_version_code=22, private_key=priv, root=repo_worktree
    )
    assert res.sequence == 2
    comp = _stable_manifest(repo_worktree)["compatibility"]
    assert comp == {**before, "minAppVersionCode": 22}
    channels = yaml.safe_load(
        (repo_worktree / "catalog" / "channels.yaml").read_text(encoding="utf-8")
    )
    assert channels["channels"]["stable"]["compatibility"]["minAppVersionCode"] == 22


def test_promotion_without_override_keeps_min_app_version_code(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()
    promote("stable", "2026.09.2", private_key=priv, root=repo_worktree)
    assert _stable_manifest(repo_worktree)["compatibility"]["minAppVersionCode"] == 10


def test_promotion_refuses_lowering_min_app_version_code(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()
    promote("stable", "2026.09.2", min_app_version_code=22, private_key=priv, root=repo_worktree)
    with pytest.raises(ValueError, match="Cannot lower minAppVersionCode from 22 to 10"):
        promote(
            "stable", "2026.09.1", min_app_version_code=10, private_key=priv, root=repo_worktree
        )


def test_promotion_override_at_same_sequence_is_rejected(repo_worktree: Path) -> None:
    priv, _ = generate_keypair()
    with pytest.raises(ValueError, match="Cannot modify compatibility"):
        promote(
            "stable",
            "2026.09.1",
            sequence=1,
            min_app_version_code=22,
            private_key=priv,
            root=repo_worktree,
        )


def test_promoting_a_release_with_search_declares_litert_lm(repo_worktree: Path) -> None:
    releases_dir = repo_worktree / "catalog" / "releases"
    release = yaml.safe_load((releases_dir / "2026.09.2.yaml").read_text(encoding="utf-8"))
    release["releaseId"] = "2026.09.3"
    release["catalogs"]["search"] = {
        "filename": "search_model_catalog.json",
        "sha256": "8" * 64,
        "sizeBytes": 400,
    }
    (releases_dir / "2026.09.3.yaml").write_text(yaml.safe_dump(release), encoding="utf-8")
    priv, _ = generate_keypair()

    promote("stable", "2026.09.2", private_key=priv, root=repo_worktree)
    stable = json.loads((repo_worktree / "generated" / "channels" / "stable.json").read_text())
    assert "litert-lm" not in stable["compatibility"]["supportedRuntimeFamilies"]

    result = promote("qa", "2026.09.3", private_key=priv, root=repo_worktree)
    qa = json.loads(result.manifest_path.read_text())
    assert qa["catalogs"]["search"]["path"] == "../releases/2026.09.3/search_model_catalog.json"
    assert qa["compatibility"]["supportedRuntimeFamilies"][-1] == "litert-lm"
    assert qa["compatibility"]["minAppVersionCode"] == 10
    channels = yaml.safe_load(
        (repo_worktree / "catalog" / "channels.yaml").read_text(encoding="utf-8")
    )
    assert channels["channels"]["qa"]["compatibility"] == qa["compatibility"]
    # Re-running the same promotion stays a no-op: channels.yaml records the family it was signed with.
    assert promote("qa", "2026.09.3", private_key=priv, root=repo_worktree).updated is False
