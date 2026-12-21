from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scribekey_models.guardrails import (
    NOTES_PROMPT_HEADROOM_TOKENS,
    PUNCTUATION_FILE_SHA256,
    ROOT,
    _speech_accuracy_issues,
    _speech_translation_pair_issues,
    validate_channel_and_release_pointers,
    validate_identities_and_integrity,
    validate_immutable_source_refs,
    validate_model_configuration,
    validate_model_versions,
    validate_no_executable_payloads,
    validate_notes_catalog,
    validate_redistribution_clearance,
    validate_release_safety,
    validate_search_catalog,
    validate_speech_accuracy,
    validate_speech_mac,
    validate_speech_translation_pairs,
)


def _speech_model(**overrides: object) -> dict:
    return {
        "id": "speech",
        "family": "PARAKEET",
        "sherpaConfig": {"type": "nemo_ctc"},
        "transcriptionMode": "SEGMENTED",
        "diskMb": 1,
        "files": [
            {"name": name, "sizeBytes": 1, "downloadUrl": "https://example.com/model"}
            for name in ("model.onnx", "tokens.txt")
        ],
        **overrides,
    }


def _cleanup_model(**overrides: object) -> dict:
    return {
        "modelId": "cleanup",
        "bundleFileName": "model.gguf",
        "revision": "a" * 40,
        "downloadUrl": f"https://huggingface.co/org/repo/resolve/{'a' * 40}/model.gguf",
        "maxOutputTokens": 256,
        "contextTokens": 4096,
        "deterministicDecoding": True,
        "topK": 1,
        "topP": 1.0,
        "temperature": 0.0,
        "repetitionPenalty": None,
        **overrides,
    }


def _diarization_data() -> dict:
    return {
        "models": [
            {"role": role, "fileName": f"{role}.onnx", "downloadUrl": "https://example.com/model"}
            for role in ("SEGMENTATION", "EMBEDDING")
        ]
    }


@pytest.mark.parametrize(
    ("runtime", "family", "names"),
    [
        (
            "moonshine",
            "MOONSHINE",
            "preprocess.onnx encode.int8.onnx uncached_decode.int8.onnx cached_decode.int8.onnx tokens.txt",
        ),
        ("moonshine_v2", "MOONSHINE", "encoder_model.ort decoder_model_merged.ort tokens.txt"),
        ("nemo_ctc", "PARAKEET", "model.onnx tokens.txt"),
        (
            "nemo_transducer",
            "PARAKEET",
            "encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt",
        ),
        ("whisper", "DISTIL_WHISPER", "encoder.int8.onnx decoder.int8.onnx tokens.txt"),
        ("canary", "CANARY", "encoder.int8.onnx decoder.int8.onnx tokens.txt"),
        ("omnilingual_ctc", "OMNILINGUAL", "model.int8.onnx tokens.txt"),
        (
            "zipformer_transducer",
            "ZIPFORMER",
            "encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt punct-bpe.vocab punct-model.int8.onnx",
        ),
        (
            "qwen3_asr",
            "QWEN3_ASR",
            "conv_frontend.onnx encoder.int8.onnx decoder.int8.onnx tokenizer/merges.txt tokenizer/tokenizer_config.json tokenizer/vocab.json",
        ),
        ("sense_voice", "SENSE_VOICE", "model.int8.onnx tokens.txt"),
    ],
)
def test_runtime_layout_requires_android_consumer_files(runtime, family, names) -> None:
    model = _speech_model(
        family=family,
        sherpaConfig={"type": runtime},
        transcriptionMode="CACHE_AWARE_ONLINE"
        if runtime == "zipformer_transducer"
        else "SEGMENTED",
        files=[
            {
                "name": name,
                "sizeBytes": 1,
                "downloadUrl": "https://example.com/model",
                "sha256": PUNCTUATION_FILE_SHA256.get(name),
            }
            for name in names.split()
        ],
    )
    assert validate_model_configuration({"models": [model]}, {}, _diarization_data()) == []
    removed = model["files"].pop()
    issues = validate_model_configuration({"models": [model]}, {}, _diarization_data())
    assert any(
        "missing required files" in issue.message and removed["name"] in issue.message
        for issue in issues
    )


@pytest.mark.parametrize(("total_bytes", "disk_mb"), [(1048575, 1), (1048576, 1), (1048577, 2)])
def test_speech_disk_size_rounds_up_total_bytes_once(total_bytes, disk_mb) -> None:
    model = _speech_model(diskMb=disk_mb)
    model["files"][0]["sizeBytes"] = total_bytes - 1
    assert validate_model_configuration({"models": [model]}, {}, _diarization_data()) == []
    model["diskMb"] += 1
    issues = validate_model_configuration({"models": [model]}, {}, _diarization_data())
    assert any("diskMb" in issue.message for issue in issues)


@pytest.mark.parametrize(
    "name",
    [
        "../model.onnx",
        "/model.onnx",
        "tokenizer/../model.onnx",
        "./model.onnx",
        "tokenizer//model.onnx",
        "tokenizer\\model.onnx",
        "model\u0000.onnx",
    ],
)
def test_speech_install_path_must_be_safe_and_relative(name) -> None:
    model = _speech_model()
    model["files"][0]["name"] = name
    issues = validate_model_configuration({"models": [model]}, {}, _diarization_data())
    assert any("unsafe install path" in issue.message for issue in issues)


def test_speech_rejects_duplicate_files_family_mismatch_and_invalid_online_runtime() -> None:
    model = _speech_model(family="MOONSHINE", transcriptionMode="CACHE_AWARE_ONLINE")
    model["files"].append(model["files"][0].copy())
    issues = validate_model_configuration({"models": [model]}, {}, _diarization_data())
    assert any("Duplicate install path" in issue.message for issue in issues)
    assert any("family" in issue.message for issue in issues)
    assert any("CACHE_AWARE_ONLINE" in issue.message for issue in issues)


@pytest.mark.parametrize(
    ("repository", "revision"), [("wrong/repo", "a" * 40), ("org/repo", "b" * 40)]
)
def test_speech_provenance_must_match_hugging_face_artifacts(repository, revision) -> None:
    model = _speech_model(provenance={"exportRepository": repository, "exportRevision": revision})
    for file in model["files"]:
        file["downloadUrl"] = f"https://huggingface.co/org/repo/resolve/{'a' * 40}/{file['name']}"
    issues = validate_model_configuration({"models": [model]}, {}, _diarization_data())
    assert any("does not match Hugging Face" in issue.message for issue in issues)
    model["provenance"] = {"exportRepository": "org/repo", "exportRevision": "a" * 40}
    assert validate_model_configuration({"models": [model]}, {}, _diarization_data()) == []


def test_cleanup_rejects_duplicate_ids_revision_mismatch_and_full_context_output() -> None:
    model = _cleanup_model(revision="b" * 40, maxOutputTokens=4096)
    issues = validate_model_configuration(
        {}, {"production": model, "candidates": [model.copy()]}, _diarization_data()
    )
    assert any("Duplicate cleanup model id" in issue.message for issue in issues)
    assert any("does not match Hugging Face" in issue.message for issue in issues)
    assert any("contextTokens must exceed maxOutputTokens" in issue.message for issue in issues)


def test_cleanup_presentation_matches_speech_rules() -> None:
    production = _cleanup_model(
        displayName="Quill",
        bestFor="Light cleanup",
        description="Light cleanup",
        provenance={"exportRepository": "org/other", "exportRevision": "a" * 40},
    )
    candidate = _cleanup_model(modelId="next", displayName="quill", replacementId="missing")

    messages = [
        issue.message
        for issue in validate_model_configuration(
            {}, {"production": production, "candidates": [candidate]}, _diarization_data()
        )
    ]

    assert "Cleanup model 'next' reuses display name of 'cleanup'" in messages
    assert "Cleanup model 'cleanup' repeats description as bestFor" in messages
    assert "Cleanup model 'next' replacementId 'missing' not found in catalogue" in messages
    assert any("does not match Hugging Face provenance" in message for message in messages)


@pytest.mark.parametrize(
    "overrides", [{"topK": 2}, {"topP": 0.9}, {"temperature": 0.1}, {"repetitionPenalty": 1.0}]
)
def test_deterministic_cleanup_requires_greedy_sampling(overrides) -> None:
    model = _cleanup_model(**overrides)
    issues = validate_model_configuration({}, {"production": model}, _diarization_data())
    assert any("deterministicDecoding" in issue.message for issue in issues)
    model["deterministicDecoding"] = False
    assert validate_model_configuration({}, {"production": model}, _diarization_data()) == []


def test_cleanup_and_diarization_install_names_cannot_contain_paths() -> None:
    diarization = _diarization_data()
    diarization["models"][0]["fileName"] = "../model.onnx"
    issues = validate_model_configuration(
        {}, {"production": _cleanup_model(bundleFileName="nested/model.gguf")}, diarization
    )
    assert sum("unsafe install path" in issue.message for issue in issues) == 2


def test_diarization_requires_one_model_for_each_role() -> None:
    diarization = _diarization_data()
    diarization["models"][1]["role"] = "SEGMENTATION"
    issues = validate_model_configuration({}, {}, diarization)
    assert any("exactly one SEGMENTATION" in issue.message for issue in issues)
    assert any("exactly one EMBEDDING" in issue.message for issue in issues)


def test_diarization_hugging_face_source_identity_must_match() -> None:
    diarization = _diarization_data()
    diarization["models"][0].update(
        downloadUrl=f"https://huggingface.co/org/repo/resolve/{'a' * 40}/model.onnx",
        sourceRepository="org/repo",
        sourceRevision="b" * 40,
    )
    issues = validate_model_configuration({}, {}, diarization)
    assert any("does not match Hugging Face" in issue.message for issue in issues)


def test_guardrail_rejects_mutable_ref_in_speech_download_url() -> None:
    speech_data = {
        "models": [
            {
                "id": "bad-model",
                "files": [
                    {
                        "name": "model.onnx",
                        "downloadUrl": "https://huggingface.co/org/repo/resolve/main/model.onnx",
                        "sha256": "a" * 64,
                        "sizeBytes": 100,
                    }
                ],
            }
        ]
    }
    issues = validate_immutable_source_refs(speech_data, {}, {})
    assert any("uses mutable ref 'main'" in issue.message for issue in issues)


def test_guardrail_rejects_non_hex_hf_commit_in_download_url() -> None:
    speech_data = {
        "models": [
            {
                "id": "bad-model",
                "files": [
                    {
                        "name": "model.onnx",
                        "downloadUrl": "https://huggingface.co/org/repo/resolve/v1.0-tag/model.onnx",
                        "sha256": "a" * 64,
                        "sizeBytes": 100,
                    }
                ],
            }
        ]
    }
    issues = validate_immutable_source_refs(speech_data, {}, {})
    assert any("must use a 40-character commit hash" in issue.message for issue in issues)


def test_guardrail_checks_every_fallback_source_for_immutability() -> None:
    speech_data = {
        "models": [
            {
                "id": "fallback-model",
                "files": [
                    {
                        "name": "model.onnx",
                        "downloadUrl": "https://example.com/official/model.onnx",
                        "downloadUrls": ["https://huggingface.co/org/repo/resolve/main/model.onnx"],
                        "sha256": "a" * 64,
                        "sizeBytes": 100,
                    }
                ],
            }
        ]
    }

    issues = validate_immutable_source_refs(speech_data, {}, {})

    assert any("uses mutable ref 'main'" in issue.message for issue in issues)


def test_guardrail_requires_https_for_fallback_sources() -> None:
    speech_data = {
        "models": [
            {
                "id": "fallback-model",
                "files": [
                    {
                        "name": "model.onnx",
                        "downloadUrl": "https://example.com/official/model.onnx",
                        "downloadUrls": ["http://mirror.example/model.onnx"],
                        "sha256": "a" * 64,
                        "sizeBytes": 100,
                    }
                ],
            }
        ]
    }

    issues = validate_immutable_source_refs(speech_data, {}, {})

    assert any("download source must use HTTPS" in issue.message for issue in issues)


def test_guardrail_rejects_mutable_revision_in_cleanup_and_diarization() -> None:
    cleanup_data = {
        "production": {
            "modelId": "cleanup-prod",
            "revision": "main",
            "downloadUrl": "https://example.com/model.gguf",
            "sha256": "a" * 64,
            "sizeBytes": 100,
        }
    }
    diarization_data = {
        "models": [
            {
                "role": "SEGMENTATION",
                "sourceRevision": "master",
                "downloadUrl": "https://example.com/model.onnx",
                "sha256": "a" * 64,
                "sizeBytes": 100,
            }
        ]
    }
    issues = validate_immutable_source_refs({}, cleanup_data, diarization_data)
    assert any("cannot be mutable ref 'main'" in issue.message for issue in issues)
    assert any("cannot be mutable ref 'master'" in issue.message for issue in issues)


def test_guardrail_rejects_invalid_sha256_or_negative_size() -> None:
    speech_data = {
        "models": [
            {
                "id": "bad-sha",
                "files": [
                    {
                        "name": "model.onnx",
                        "downloadUrl": "https://example.com/model.onnx",
                        "sha256": "NOT-A-HEX-STRING",
                        "sizeBytes": -50,
                    }
                ],
            }
        ]
    }
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any("invalid sha256" in issue.message for issue in issues)
    assert any("invalid sizeBytes" in issue.message for issue in issues)


def test_guardrail_rejects_duplicate_model_ids() -> None:
    speech_data = {
        "models": [
            {
                "id": "model-1",
                "files": [{"name": "a", "downloadUrl": "url", "sha256": "a" * 64, "sizeBytes": 10}],
            },
            {
                "id": "model-1",
                "files": [{"name": "b", "downloadUrl": "url", "sha256": "b" * 64, "sizeBytes": 10}],
            },
        ]
    }
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any("Duplicate speech model id: 'model-1'" in issue.message for issue in issues)


def test_guardrail_rejects_invalid_replacement_id() -> None:
    speech_data = {
        "models": [
            {
                "id": "legacy-model",
                "replacementId": "does-not-exist",
                "files": [{"name": "a", "downloadUrl": "url", "sha256": "a" * 64, "sizeBytes": 10}],
            }
        ]
    }
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any("replacementId 'does-not-exist' not found" in issue.message for issue in issues)


def test_guardrail_rejects_model_binary_in_repo(tmp_path: Path) -> None:
    bad_binary = tmp_path / "model.onnx"
    bad_binary.write_bytes(b"\x08\x01\x12\x04test")

    issues = validate_release_safety(tmp_path)
    assert any("Forbidden model binary file" in issue.message for issue in issues)


def test_guardrail_rejects_un_cleared_recovery_assets() -> None:
    release_data = {
        "recoveryAssets": {
            "clearedModels": [
                {
                    "modelId": "proprietary-model",
                    "cleared": False,
                    "licenseId": "Proprietary",
                }
            ]
        }
    }
    issues = validate_redistribution_clearance(release_data)
    assert any("cleared is false" in issue.message for issue in issues)
    assert any(
        "is not in redistribution-cleared permissive licenses" in issue.message for issue in issues
    )


def test_guardrail_rejects_executable_payload_extensions() -> None:
    speech_data = {
        "models": [
            {
                "id": "exploit-model",
                "files": [
                    {
                        "name": "malicious.apk",
                        "downloadUrl": "https://example.com/malicious.apk",
                        "sha256": "a" * 64,
                        "sizeBytes": 100,
                    }
                ],
            }
        ]
    }
    issues = validate_no_executable_payloads(speech_data, {}, {})
    assert any("executable payload 'malicious.apk' (.apk)" in issue.message for issue in issues)


def test_guardrail_rejects_channel_pointing_to_missing_release(tmp_path: Path) -> None:
    base_comp = {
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
    channels_data = {
        "channels": {
            "qa": {
                "targetRelease": "non-existent-release",
                "sequence": 1,
                "issuedAt": "2026-09-15T11:00:00Z",
                "compatibility": dict(base_comp),
            },
            "stable": {
                "targetRelease": "also-missing",
                "sequence": 1,
                "issuedAt": "2026-09-15T11:00:00Z",
                "compatibility": dict(base_comp),
            },
        }
    }
    releases_dir = tmp_path / "releases"
    releases_dir.mkdir()
    issues = validate_channel_and_release_pointers(channels_data, releases_dir, tmp_path)
    assert any("points to non-existent release" in issue.message for issue in issues)


def test_guardrail_rejects_invalid_sequence_and_unknown_runtime_family(tmp_path: Path) -> None:
    rel_file = tmp_path / "releases" / "2026.09.1.yaml"
    rel_file.parent.mkdir(parents=True, exist_ok=True)
    rel_file.write_text("{}", encoding="utf-8")

    channels_data = {
        "channels": {
            "qa": {
                "targetRelease": "2026.09.1",
                "sequence": 0,  # Invalid sequence (< 1)
                "issuedAt": "2026-09-15T11:00:00Z",
                "compatibility": {
                    "minAndroidApiLevel": 28,
                    "minAppVersionCode": 10,
                    "catalogsSchemaVersion": 1,
                    "supportedRuntimeFamilies": ["unknown_runtime"],
                    "supportedConfigFamilies": ["speech-model-catalog"],
                },
            },
            "stable": {
                "targetRelease": "2026.09.1",
                "sequence": 1,
                "issuedAt": "2026-09-15T11:00:00Z",
                "compatibility": {
                    "minAndroidApiLevel": 16,  # Invalid API level (< 21)
                    "minAppVersionCode": 10,
                    "catalogsSchemaVersion": 1,
                    "supportedRuntimeFamilies": ["sherpa-onnx"],
                    "supportedConfigFamilies": ["speech-model-catalog"],
                },
            },
        }
    }
    issues = validate_channel_and_release_pointers(channels_data, tmp_path / "releases", tmp_path)
    assert any("invalid anti-rollback sequence '0'" in issue.message for issue in issues)
    assert any("unknown runtime families" in issue.message for issue in issues)
    assert any("minAndroidApiLevel must be integer >= 21" in issue.message for issue in issues)


def _presented(model_id: str, **overrides: object) -> dict:
    return {
        "id": model_id,
        "displayName": model_id.title(),
        "provenance": {"sourceModel": f"org/{model_id}"},
        "files": [{"name": "a", "downloadUrl": "url", "sha256": "a" * 64, "sizeBytes": 10}],
        **overrides,
    }


def test_guardrail_rejects_legacy_entry_sharing_its_replacements_name() -> None:
    speech_data = {
        "models": [
            _presented(
                "moonshine-base", displayName="Moonshine Base", replacementId="moonshine-v2-base-en"
            ),
            _presented("moonshine-v2-base-en", displayName="moonshine base"),
        ]
    }
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any("reuses display name of 'moonshine-base'" in issue.message for issue in issues)


def test_guardrail_rejects_best_for_that_repeats_the_description() -> None:
    speech_data = {
        "models": [_presented("model", description="Same words.", bestFor="same words.")]
    }
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any("repeats description as bestFor" in issue.message for issue in issues)


def test_guardrail_rejects_best_for_with_a_trailing_full_stop() -> None:
    speech_data = {"models": [_presented("model", description="A model.", bestFor="Best model.")]}
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any("bestFor ends with a full stop" in issue.message for issue in issues)


def test_guardrail_rejects_description_longer_than_two_sentences() -> None:
    speech_data = {"models": [_presented("model", description="One. Two. Three.")]}
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any("description must be one or two sentences" in issue.message for issue in issues)


def test_guardrail_requires_speech_provenance() -> None:
    model = _presented("model")
    model.pop("provenance")
    issues = validate_identities_and_integrity({"models": [model]}, {}, {})
    assert any("is missing provenance" in issue.message for issue in issues)


@pytest.mark.parametrize(
    ("final", "live", "message"),
    [
        ({"counterpartId": "missing"}, {}, "counterpartId 'missing' not found"),
        (
            {"counterpartId": "live"},
            {"transcriptionMode": "CACHE_AWARE_ONLINE"},
            "does not point back",
        ),
        (
            {"counterpartId": "live"},
            {"counterpartId": "final", "transcriptionMode": "SEGMENTED"},
            "uses the same transcription mode",
        ),
        (
            {"counterpartId": "live"},
            {"counterpartId": "final", "transcriptionMode": "CACHE_AWARE_ONLINE", "retired": True},
            "is retired or deprecated",
        ),
    ],
)
def test_guardrail_requires_mutual_cross_mode_counterparts(final, live, message) -> None:
    speech_data = {
        "models": [
            _presented("final", transcriptionMode="SEGMENTED", **final),
            _presented("live", **live),
        ]
    }
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any(message in issue.message for issue in issues)


def test_guardrail_accepts_mutual_live_and_final_counterparts() -> None:
    speech_data = {
        "models": [
            _presented("final", transcriptionMode="SEGMENTED", counterpartId="live"),
            _presented("live", transcriptionMode="CACHE_AWARE_ONLINE", counterpartId="final"),
        ]
    }
    assert validate_identities_and_integrity(speech_data, {}, {}) == []


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"badge": "Experimental"}, "badge and experimental flag disagree"),
        ({"experimental": True}, "badge and experimental flag disagree"),
        (
            {"badge": "Experimental", "experimental": True, "retired": True},
            "is experimental and also retired or deprecated",
        ),
    ],
)
def test_guardrail_keeps_experimental_badge_and_flag_in_step(fields, message) -> None:
    speech_data = {"models": [_presented("model", **fields)]}
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert any(message in issue.message for issue in issues)


def test_guardrail_accepts_an_experimental_model_with_its_badge() -> None:
    speech_data = {"models": [_presented("model", badge="Experimental", experimental=True)]}
    assert validate_identities_and_integrity(speech_data, {}, {}) == []


def _cleanup_with_examples(**overrides: object) -> dict:
    model = {
        "modelId": "quill",
        "revision": "a" * 40,
        "sha256": "b" * 64,
        "sizeBytes": 10,
        "maxInputCharacters": 4000,
        "temperature": 0.0,
        "deterministicDecoding": True,
        "examples": [
            {
                "input": "um hi",
                "output": "Hi.",
                "recordedWith": {
                    "modelRevision": "a" * 40,
                    "runtime": "llama.cpp@" + "c" * 40,
                    "recordedAt": "2026-09-27",
                },
            },
        ],
    }
    model.update(overrides)
    return {"production": model, "candidates": []}


def test_guardrail_accepts_examples_recorded_with_the_current_revision() -> None:
    assert validate_identities_and_integrity({}, _cleanup_with_examples(), {}) == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"revision": "d" * 40}, "re-record it"),
        ({"temperature": 0.7}, "has examples but samples its output"),
        ({"deterministicDecoding": False}, "has examples but samples its output"),
        ({"maxInputCharacters": 2}, "exceeds maxInputCharacters"),
    ],
)
def test_guardrail_rejects_examples_that_would_not_reproduce(overrides, message) -> None:
    issues = validate_identities_and_integrity({}, _cleanup_with_examples(**overrides), {})
    assert any(message in issue.message for issue in issues)


def test_zipformer_is_streaming_only() -> None:
    model = _speech_model(family="ZIPFORMER", sherpaConfig={"type": "zipformer_transducer"})
    issues = validate_model_configuration({"models": [model]}, {}, _diarization_data())
    assert any("must use transcriptionMode CACHE_AWARE_ONLINE" in issue.message for issue in issues)


def test_punctuation_files_are_pinned_by_digest_not_by_host() -> None:
    revision = "a" * 40
    model = _speech_model(
        family="ZIPFORMER",
        sherpaConfig={"type": "zipformer_transducer"},
        transcriptionMode="CACHE_AWARE_ONLINE",
        provenance={"exportRepository": "org/zipformer", "exportRevision": revision},
        files=[
            {
                "name": name,
                "sizeBytes": 1,
                "downloadUrl": f"https://huggingface.co/org/zipformer/resolve/{revision}/{name}",
            }
            for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
        ]
        + [
            {
                "name": name,
                "sizeBytes": 1,
                "sha256": digest,
                "downloadUrl": f"https://huggingface.co/someone/punct/resolve/{'b' * 40}/{name}",
            }
            for name, digest in PUNCTUATION_FILE_SHA256.items()
        ],
    )
    assert validate_model_configuration({"models": [model]}, {}, _diarization_data()) == []
    model["files"][-1]["sha256"] = "0" * 64
    issues = validate_model_configuration({"models": [model]}, {}, _diarization_data())
    assert any("not k2-fsa's English punctuation model" in issue.message for issue in issues)


def _npu_build(soc: str = "SM8750", **overrides: object) -> dict:
    root = f"sherpa-onnx-qnn-{soc}-binary-parakeet-tdt-0.6b-v3-30s-transducer"
    return {
        "soc": soc,
        "runtime": "qnn",
        "windowSeconds": 30,
        "downloadUrl": f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models-qnn-binary-2/{root}.tar.bz2",
        "sizeBytes": 1,
        "sha256": "a" * 64,
        "archiveRoot": root,
        **overrides,
    }


def _npu_messages(model: dict) -> list[str]:
    return [
        issue.message
        for issue in validate_model_configuration({"models": [model]}, {}, {"models": []})
    ]


def test_npu_builds_accept_a_pinned_sherpa_onnx_release() -> None:
    model = _speech_model(
        sherpaConfig={"type": "nemo_transducer"}, npuBuilds=[_npu_build(), _npu_build("SM8650")]
    )
    assert not [m for m in _npu_messages(model) if "NPU" in m]


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (
            _npu_build(
                downloadUrl="https://example.com/sherpa-onnx-qnn-SM8750-binary-parakeet-tdt-0.6b-v3-30s-transducer.tar.bz2"
            ),
            "asr-models-qnn-binary release",
        ),
        (_npu_build(archiveRoot="other"), "does not match its archiveRoot"),
        (
            _npu_build(
                "SM8650",
                archiveRoot="sherpa-onnx-qnn-SM8750-binary-parakeet-tdt-0.6b-v3-30s-transducer",
                downloadUrl=_npu_build()["downloadUrl"],
            ),
            "another chip",
        ),
        (_npu_build(sha256="abc"), "needs a sha256"),
    ],
)
def test_npu_builds_reject_unpinned_or_mismatched_archives(build: dict, expected: str) -> None:
    model = _speech_model(sherpaConfig={"type": "nemo_transducer"}, npuBuilds=[build])
    assert any(expected in message for message in _npu_messages(model))


def test_npu_builds_reject_duplicate_chips_and_live_models() -> None:
    duplicate = _speech_model(
        sherpaConfig={"type": "nemo_transducer"}, npuBuilds=[_npu_build(), _npu_build()]
    )
    assert any("twice" in message for message in _npu_messages(duplicate))
    live = _speech_model(
        sherpaConfig={"type": "nemo_transducer"},
        transcriptionMode="CACHE_AWARE_ONLINE",
        npuBuilds=[_npu_build()],
    )
    assert any("only segmented" in message for message in _npu_messages(live))


def _versioned(
    version: str | None, file_name: str, source: str = "scribekey/scribekey-cleanup-fast", **extra
) -> dict:
    model = {
        "modelId": "fast",
        "provenance": {"sourceModel": source},
        "bundleFileName": file_name,
        **extra,
    }
    if version is not None:
        model["version"] = version
    return model


@pytest.mark.parametrize(
    ("model", "problem"),
    [
        (_versioned("1.1", "fast-350m-v1.1-Q8_0.gguf"), None),
        # v1 shipped as -v1- before versions were recorded.
        (_versioned("1.0", "fast-350m-v1-Q8_0.gguf"), None),
        (_versioned(None, "fast-350m-v1.1-Q8_0.gguf"), "needs a version"),
        (_versioned(None, "fast-350m-v1-Q8_0.gguf", retired=True), None),
        (_versioned("1.1", "fast-350m-v1-Q8_0.gguf"), "must carry -v1.1-"),
        (_versioned("v1.1", "fast-350m-v1.1-Q8_0.gguf"), "not like 1.1"),
        (_versioned(None, "sotto-v6.gguf", source="juanquivilla/sotto"), None),
        (_versioned("6", "sotto.gguf", source="juanquivilla/sotto"), None),
    ],
)
def test_scribekey_models_need_a_version_that_matches_their_file(
    model: dict, problem: str | None
) -> None:
    issues = validate_model_versions({"production": model, "candidates": []})

    assert (len(issues) == 1 and problem in issues[0].message) if problem else issues == []


def test_guardrail_rejects_ranking_claims_in_speech_copy() -> None:
    speech_data = {
        "models": [
            _presented(
                "ranked", description="The most accurate English model.", bestFor="Best English"
            ),
            _presented(
                "timed", description="Shows words as you speak.", bestFor="Offline transcription"
            ),
        ]
    }
    messages = [issue.message for issue in validate_identities_and_integrity(speech_data, {}, {})]
    assert "Speech model 'ranked' bestFor uses unsupported wording: best" in messages
    assert "Speech model 'ranked' description uses unsupported wording: most accurate" in messages
    assert "Speech model 'timed' bestFor uses unsupported wording: offline" in messages


def test_guardrail_accepts_a_measured_comparison_and_plain_copy() -> None:
    speech_data = {
        "models": [
            _presented(
                "ultra",
                description="In ScribeKey's tests it made fewer errors in four languages.",
                bestFor="Fewer errors than Parakeet Multilingual in tests",
            ),
        ]
    }
    issues = validate_identities_and_integrity(speech_data, {}, {})
    assert not any("unsupported wording" in issue.message for issue in issues)


def test_shipped_speech_copy_fits_the_card() -> None:
    import yaml

    models = yaml.safe_load((Path(__file__).parents[1] / "catalog" / "speech.yaml").read_text())[
        "models"
    ]
    for model in models:
        best_for = model["bestFor"]
        assert len(best_for) <= 48, model["id"]
        assert not best_for.endswith((".", "!", "?")), model["id"]
        assert best_for.casefold() != model["description"].casefold(), model["id"]


# Notes models -------------------------------------------------------------------------------


def _notes_model(**overrides: object) -> dict:
    rev = "a" * 40
    return {
        "modelId": "notes",
        "displayName": "Notes",
        "bestFor": "Summaries",
        "description": "Writes a summary.",
        "experimental": True,
        "badge": "Experimental",
        "provenance": {"exportRepository": "org/repo", "exportRevision": rev},
        "revision": rev,
        "bundleFileName": "model.gguf",
        "downloadUrl": f"https://huggingface.co/org/repo/resolve/{rev}/model.gguf",
        "sizeBytes": 1,
        "sha256": "b" * 64,
        "deterministicDecoding": True,
        "topK": 1,
        "topP": 1.0,
        "temperature": 0.0,
        "repetitionPenalty": None,
        "capabilities": ["summary", "action_items", "ask"],
        "pieceTokens": 700,
        "maxInputTokens": 5600,
        "maxOutputTokens": 512,
        "contextTokens": 8192,
        "maxAskPassages": 6,
        "askPassageTokens": 80,
        **overrides,
    }


def _notes_messages(*models: dict) -> list[str]:
    return [issue.message for issue in validate_notes_catalog({"models": list(models)})]


def test_notes_model_as_the_app_uses_it_passes() -> None:
    assert _notes_messages(_notes_model()) == []


def test_notes_rejects_duplicate_ids_and_names() -> None:
    messages = _notes_messages(_notes_model(), _notes_model())
    assert "Duplicate notes model id 'notes'" in messages
    assert "Notes model 'notes' reuses display name of 'notes'" in messages


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"revision": "main"}, "revision must be a 40-character commit hash"),
        ({"sha256": ""}, "invalid sha256"),
        ({"sizeBytes": None}, "invalid sizeBytes"),
        ({"bundleFileName": "../model.gguf"}, "unsafe install path"),
        (
            {"downloadUrl": f"https://huggingface.co/org/repo/resolve/{'c' * 40}/model.gguf"},
            "does not match Hugging Face revision",
        ),
        (
            {"provenance": {"exportRepository": "other/repo", "exportRevision": "a" * 40}},
            "does not match Hugging Face provenance",
        ),
        (
            {"downloadUrl": f"https://huggingface.co/org/repo/resolve/{'a' * 40}/model.so"},
            "executable payload",
        ),
        ({"temperature": 0.7}, "deterministicDecoding requires"),
        ({"badge": ""}, "badge and experimental flag disagree"),
        ({"experimental": False}, "badge and experimental flag disagree"),
        ({"bestFor": "Summaries."}, "bestFor ends with a full stop"),
        ({"pieceTokens": 0}, "pieceTokens must be a positive integer"),
        ({"maxInputTokens": -1}, "maxInputTokens must be a positive integer"),
        ({"maxInputTokens": 699}, "maxInputTokens is smaller than pieceTokens"),
        ({"contextTokens": 700 + 512 + NOTES_PROMPT_HEADROOM_TOKENS - 1}, "exceed contextTokens"),
        ({"maxAskPassages": None}, "offers ask without maxAskPassages and askPassageTokens"),
        ({"askPassageTokens": 2000}, "maxAskPassages x askPassageTokens"),
    ],
)
def test_notes_rejects_each_broken_rule(overrides: dict, expected: str) -> None:
    messages = _notes_messages(_notes_model(**overrides))
    assert any(expected in message for message in messages), messages


def test_notes_without_ask_needs_no_ask_limits() -> None:
    model = _notes_model(capabilities=["summary"], maxAskPassages=None, askPassageTokens=None)
    assert _notes_messages(model) == []


def test_notes_fits_exactly_at_the_context_limit() -> None:
    assert (
        _notes_messages(_notes_model(contextTokens=700 + 512 + NOTES_PROMPT_HEADROOM_TOKENS)) == []
    )


# Search models -------------------------------------------------------------------------------


def _search_model(**overrides: object) -> dict:
    rev = "a" * 40
    return {
        "modelId": "search",
        "displayName": "Search",
        "bestFor": "Search by meaning",
        "description": "Finds sessions by meaning.",
        "experimental": True,
        "badge": "Experimental",
        "provenance": {"exportRepository": "org/repo", "exportRevision": rev},
        "revision": rev,
        "bundleFileName": "model.litertlm",
        "downloadUrl": f"https://huggingface.co/org/repo/resolve/{rev}/model.litertlm",
        "sizeBytes": 1,
        "sha256": "b" * 64,
        "runtimeFamily": "litert-lm",
        **overrides,
    }


def _search_messages(*models: dict) -> list[str]:
    return [issue.message for issue in validate_search_catalog({"models": list(models)})]


def test_search_model_as_the_app_uses_it_passes() -> None:
    assert _search_messages(_search_model()) == []


def test_search_rejects_duplicate_ids_and_names() -> None:
    messages = _search_messages(_search_model(), _search_model())
    assert "Duplicate search model id 'search'" in messages
    assert "Search model 'search' reuses display name of 'search'" in messages


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"bundleFileName": "model.gguf"}, "is not a .litertlm file"),
        (
            {"downloadUrl": "https://huggingface.co/org/repo/resolve/main/model.litertlm"},
            "mutable ref 'main'",
        ),
        (
            {"downloadUrl": "https://huggingface.co/org/repo/resolve/v1.0/model.litertlm"},
            "must use a 40-character commit hash",
        ),
        ({"revision": "main"}, "revision must be a 40-character commit hash"),
        ({"runtimeFamily": "onnx"}, "unknown runtime family 'onnx'"),
        ({"runtimeFamily": "gguf"}, "must use runtime family 'litert-lm'"),
        ({"sha256": ""}, "invalid sha256"),
        ({"sizeBytes": 0}, "invalid sizeBytes"),
        ({"bundleFileName": "../model.litertlm"}, "unsafe install path"),
        (
            {"downloadUrl": f"https://huggingface.co/org/repo/resolve/{'a' * 40}/other.litertlm"},
            "does not end in bundleFileName",
        ),
        (
            {"provenance": {"exportRepository": "other/repo", "exportRevision": "a" * 40}},
            "does not match Hugging Face provenance",
        ),
        ({"badge": ""}, "badge and experimental flag disagree"),
        ({"bestFor": "Search by meaning."}, "bestFor ends with a full stop"),
    ],
)
def test_search_rejects_each_broken_rule(overrides: dict, expected: str) -> None:
    messages = _search_messages(_search_model(**overrides))
    assert any(expected in message for message in messages), messages


def test_litertlm_weights_may_not_be_tracked_in_git() -> None:
    from scribekey_models.guardrails import BINARY_EXTENSIONS, KNOWN_RUNTIME_FAMILIES

    assert ".litertlm" in BINARY_EXTENSIONS
    assert "litert-lm" in KNOWN_RUNTIME_FAMILIES


def test_every_speech_model_needs_measured_accuracy_for_each_listed_fleurs_language(
    tmp_path: Path,
) -> None:
    (tmp_path / "partial.json").write_text('{"languages": {"en": {"errorPercent": 5.0}}}')

    assert [i.message for i in _speech_accuracy_issues({"id": "none"}, tmp_path)] == [
        "Speech model 'none' has no measured accuracy; run bench/asr/fleurs/run_all.sh"
    ]
    # "xx" is not a FLEURS language, so it cannot be measured and is not required.
    partial = {"id": "partial", "languageCodes": ["en", "de", "xx"], "accuracy": {"en": 5.0}}
    assert [i.message for i in _speech_accuracy_issues(partial, tmp_path)] == [
        "Speech model 'partial' lists languages with no measured accuracy: de"
    ]


def test_accuracy_must_equal_the_committed_bench_result(tmp_path: Path) -> None:
    (tmp_path / "ours.json").write_text('{"languages": {"en": {"errorPercent": 6.2}}}')

    assert _speech_accuracy_issues({"id": "ours", "accuracy": {"en": 6.2}}, tmp_path) == []
    assert [
        i.message
        for i in _speech_accuracy_issues({"id": "ours", "accuracy": {"en": 4.0}}, tmp_path)
    ] == ["Speech model 'ours' accuracy.en 4.0 does not match bench/asr/fleurs/results/ours.json"]
    assert [
        i.message
        for i in _speech_accuracy_issues({"id": "gone", "accuracy": {"en": 4.0}}, tmp_path)
    ] == ["Speech model 'gone' accuracy.en 4.0 does not match bench/asr/fleurs/results/gone.json"]


def test_every_catalogue_speech_model_is_measured() -> None:
    models = yaml.safe_load((ROOT / "catalog/speech.yaml").read_text())["models"]

    assert [i.message for i in validate_speech_accuracy({"models": models})] == []


def test_a_mac_peak_measured_on_another_sherpa_onnx_is_stale() -> None:
    fresh = {"id": "ours", "mac": {"peakFootprintMb": 2100, "sherpaOnnx": "2.0.2"}}
    stale = {"id": "old", "mac": {"peakFootprintMb": 2100, "sherpaOnnx": "1.13.8"}}
    unmeasured = {"id": "new"}

    assert validate_speech_mac({"models": [fresh, unmeasured]}, pinned="2.0.2") == []
    assert [i.message for i in validate_speech_mac({"models": [stale]}, pinned="2.0.2")] == [
        (
            "Speech model 'old' mac.peakFootprintMb was measured on sherpa-onnx 1.13.8, not 2.0.2; "
            "re-run scribekey's apple/SpeechRun/sherpa/catalogue.sh"
        )
    ]


def test_the_catalogues_mac_peaks_are_at_the_pinned_sherpa_onnx() -> None:
    models = yaml.safe_load((ROOT / "catalog/speech.yaml").read_text())["models"]

    assert [i.message for i in validate_speech_mac({"models": models})] == []
    assert sum(1 for model in models if model.get("mac")) == 18


def _ast_bench_payload(
    *,
    export: str = "org/canary@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    sherpa_onnx: str = "2.0.2",
    passed: bool = True,
    bleu: float = 28.0,
    chrf_pp: float = 55.0,
    comet: float = 80.0,
    rtf: float = 0.2,
    chunked_bleu: float = 25.0,
    chunked_chrf_pp: float = 52.0,
    chunked_comet: float = 76.0,
) -> str:
    import json

    return json.dumps(
        {
            "model": "canary-180m",
            "export": export,
            "sherpaOnnx": sherpa_onnx,
            "thresholds": {
                "minBleu": 18.0,
                "minChrfPp": 45.0,
                "minComet": 70.0,
                "maxRtf": 0.5,
                "minChunkedBleu": 15.0,
                "minChunkedChrfPp": 45.0,
                "minChunkedComet": 60.0,
            },
            "pairs": {
                "en->de": {
                    "src": "en",
                    "tgt": "de",
                    "bleu": bleu,
                    "chrfPp": chrf_pp,
                    "comet": comet,
                    "realTimeFactor": rtf,
                    "chunked30s": {
                        "bleu": chunked_bleu,
                        "chrfPp": chunked_chrf_pp,
                        "comet": chunked_comet,
                    },
                    "passed": passed,
                }
            },
        }
    )


def _canary_model(**overrides: object) -> dict:
    return {
        "id": "canary-180m",
        "languageCodes": ["en", "de", "es", "fr"],
        "provenance": {
            "exportRepository": "org/canary",
            "exportRevision": "a" * 40,
        },
        "translationPairs": {"en": ["de"]},
        **overrides,
    }


def test_translation_pairs_guardrail_accepts_verified_passing_pairs(tmp_path: Path) -> None:
    (tmp_path / "canary-180m.json").write_text(_ast_bench_payload(), encoding="utf-8")
    assert _speech_translation_pair_issues(_canary_model(), results_dir=tmp_path) == []
    assert (
        validate_speech_translation_pairs(
            {"models": [{"id": "asr-only", "languageCodes": ["en"]}]}, results_dir=tmp_path
        )
        == []
    )


def test_translation_pairs_guardrail_rejects_unknown_languages_and_self_pairs(
    tmp_path: Path,
) -> None:
    (tmp_path / "canary-180m.json").write_text(_ast_bench_payload(), encoding="utf-8")

    missing_langs = _canary_model(languageCodes=[])
    assert any(
        "without languageCodes" in i.message
        for i in _speech_translation_pair_issues(missing_langs, results_dir=tmp_path)
    )

    bad_pairs = _canary_model(translationPairs={"it": ["de"], "en": ["en", "pt"]})
    messages = [i.message for i in _speech_translation_pair_issues(bad_pairs, results_dir=tmp_path)]
    assert any("source 'it' is not in languageCodes" in m for m in messages)
    assert any("maps 'en' to itself" in m for m in messages)
    assert any("target 'pt' for source 'en' is not in languageCodes" in m for m in messages)


def test_translation_pairs_guardrail_requires_matching_passing_benchmark(tmp_path: Path) -> None:
    # Missing benchmark file
    messages = [
        i.message for i in _speech_translation_pair_issues(_canary_model(), results_dir=tmp_path)
    ]
    assert any("without a committed AST benchmark" in m for m in messages)

    # Stale export and runtime
    (tmp_path / "canary-180m.json").write_text(
        _ast_bench_payload(export="org/canary@old", sherpa_onnx="1.13.8"), encoding="utf-8"
    )
    stale_messages = [
        i.message for i in _speech_translation_pair_issues(_canary_model(), results_dir=tmp_path)
    ]
    assert any("does not match catalogue export" in m for m in stale_messages)
    assert any("measured on sherpa-onnx '1.13.8'" in m for m in stale_messages)

    # Pair missing from benchmark
    (tmp_path / "canary-180m.json").write_text(_ast_bench_payload(), encoding="utf-8")
    missing_pair = _canary_model(translationPairs={"en": ["es"]})
    assert any(
        "'en->es' has no benchmark result" in i.message
        for i in _speech_translation_pair_issues(missing_pair, results_dir=tmp_path)
    )

    # Pair did not pass thresholds
    (tmp_path / "canary-180m.json").write_text(_ast_bench_payload(passed=False), encoding="utf-8")
    assert any(
        "did not pass thresholds" in i.message
        for i in _speech_translation_pair_issues(_canary_model(), results_dir=tmp_path)
    )

    # Pair marked passed=True but violates numeric threshold
    (tmp_path / "canary-180m.json").write_text(
        _ast_bench_payload(passed=True, bleu=10.0), encoding="utf-8"
    )
    assert any(
        "fails recorded thresholds" in i.message
        for i in _speech_translation_pair_issues(_canary_model(), results_dir=tmp_path)
    )
