import json
from pathlib import Path

import pytest

from scribekey_models import catalog
from scribekey_models.catalog import (
    GENERATED_DIR,
    accuracy_grade,
    export_generated,
    generate_all_artifacts,
    generate_cleanup_catalog,
    generate_diarization_manifest,
    generate_notes_catalog,
    generate_search_catalog,
    generate_speech_catalog,
    validate,
)
from scribekey_models.cli import _parser


def test_catalogue_validates_each_release_once(monkeypatch) -> None:
    parsed = []
    load = catalog._load_yaml

    def record_load(path):
        if path.parent == catalog.RELEASES_DIR:
            parsed.append(path)
        return load(path)

    monkeypatch.setattr(catalog, "_load_yaml", record_load)
    assert validate() == []
    assert sorted(parsed) == sorted(catalog.RELEASES_DIR.glob("*.yaml"))


def test_generation_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    export_generated(first)
    export_generated(second)
    assert {
        str(path.relative_to(first)): path.read_bytes()
        for path in first.rglob("*")
        if path.is_file()
    } == {
        str(path.relative_to(second)): path.read_bytes()
        for path in second.rglob("*")
        if path.is_file()
    }


def test_expected_runtime_artifacts_are_generated() -> None:
    filenames = {artifact.filename for artifact in generate_all_artifacts()}
    assert {
        "model_catalog.json",
        "speaker_diarization_manifest.json",
        "cleanup_model_catalog.json",
    }.issubset(filenames)
    assert "channels/qa.json" in filenames
    assert "channels/stable.json" in filenames
    assert "releases/2026.09.1/release.json" in filenames


def test_committed_generated_files_are_current() -> None:
    assert export_generated(GENERATED_DIR, check=True) == []


def test_generate_cli_accepts_consumer_output_directory(tmp_path: Path) -> None:
    args = _parser().parse_args(["generate", "--output-dir", str(tmp_path), "--check"])
    assert args.output_dir == tmp_path
    assert args.check is True


def test_generation_preserves_optional_model_guidance(monkeypatch) -> None:
    data = catalog.load_speech_catalog_data()
    model = data["models"][0]
    model["description"] = "English dictation processed in segments."
    model["bestFor"] = "Short English notes."
    data["models"][1].pop("description", None)
    data["models"][1].pop("bestFor", None)
    monkeypatch.setattr(catalog, "load_speech_catalog_data", lambda: data)

    generated = generate_speech_catalog()["models"]
    assert generated[0]["description"] == model["description"]
    assert generated[0]["bestFor"] == model["bestFor"]
    assert "description" not in generated[1]
    assert "bestFor" not in generated[1]


@pytest.mark.parametrize("content", ["models: [", "models: null", None])
def test_invalid_catalogue_returns_issues_instead_of_crashing(
    tmp_path, monkeypatch, content
) -> None:
    for filename in ("cleanup.yaml", "diarization.yaml"):
        (tmp_path / filename).write_bytes((catalog.CATALOG_DIR / filename).read_bytes())
    if content is not None:
        (tmp_path / "speech.yaml").write_text(content)
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    monkeypatch.setattr(catalog, "CATALOG_DIR", tmp_path)
    monkeypatch.setattr(catalog, "CHANNELS_FILE", tmp_path / "channels.yaml")
    monkeypatch.setattr(catalog, "RELEASES_DIR", tmp_path / "releases")
    issues = validate()
    assert issues
    assert any("speech.yaml" in issue.source for issue in issues)


def test_speech_refresh_keeps_legacy_ids_and_adds_new_runtime_shapes() -> None:
    models = {model["id"]: model for model in generate_speech_catalog()["models"]}

    assert models["moonshine-tiny"]["deprecated"] is True
    assert models["moonshine-tiny"]["replacementId"] == "moonshine-v2-tiny-en"
    assert models["moonshine-base"]["deprecated"] is True
    assert models["moonshine-base"]["replacementId"] == "moonshine-v2-base-en"

    assert models["moonshine-v2-tiny-en"]["sherpaConfig"]["type"] == "moonshine_v2"
    assert models["moonshine-v2-base-en"]["sherpaConfig"]["type"] == "moonshine_v2"
    assert models["omnilingual-asr-300m"]["sherpaConfig"]["type"] == "omnilingual_ctc"
    assert models["qwen3-asr-0.6b"]["sherpaConfig"]["type"] == "qwen3_asr"

    assert all(
        "/resolve/main/" not in file["downloadUrl"]
        for model in models.values()
        for file in model["files"]
    )


def test_speech_metadata_projects_user_facing_guidance_without_changing_ids() -> None:
    models = {model["id"]: model for model in generate_speech_catalog()["models"]}

    assert models["moonshine-v2-tiny-en"]["displayName"] == "Moonshine Tiny"
    assert models["moonshine-v2-tiny-en"]["bestFor"]
    assert models["moonshine-v2-base-en"]["description"]
    assert models["omnilingual-asr-300m"]["displayName"] == "Omnilingual 300M"
    assert models["qwen3-asr-0.6b"]["bestFor"]
    assert models["nemotron-en-0.6b"]["displayName"] == "Nemotron English Live"
    assert models["nemotron-3.5-0.6b-560ms"]["displayName"] == "Nemotron 3.5 Multilingual Live"
    assert set(models) >= {
        "moonshine-v2-tiny-en",
        "moonshine-v2-base-en",
        "omnilingual-asr-300m",
        "parakeet-redux-0.6b",
        "qwen3-asr-0.6b",
        "parakeet-110m",
        "canary-180m",
        "parakeet-0.6b-v3",
        "parakeet-unified-0.6b",
        "nemotron-en-0.6b",
        "nemotron-3.5-0.6b-560ms",
    }


def test_legacy_entries_are_named_apart_from_their_replacements() -> None:
    models = {model["id"]: model for model in generate_speech_catalog()["models"]}

    for model in models.values():
        replacement_id = model.get("replacementId")
        if replacement_id:
            assert model["displayName"] != models[replacement_id]["displayName"]
    assert models["moonshine-base"]["displayName"] == "Moonshine Base v1"
    assert models["moonshine-v2-base-en"]["displayName"] == "Moonshine Base"


def test_every_selectable_model_carries_provenance_and_distinct_guidance() -> None:
    for model in generate_speech_catalog()["models"]:
        assert model.get("provenance"), model["id"]
        assert model["bestFor"] != model["description"], model["id"]


def test_live_and_final_counterparts_and_language_codes_are_projected() -> None:
    models = {model["id"]: model for model in generate_speech_catalog()["models"]}

    assert models["parakeet-unified-0.6b"]["counterpartId"] == "nemotron-en-0.6b"
    assert models["nemotron-en-0.6b"]["counterpartId"] == "parakeet-unified-0.6b"
    assert models["parakeet-0.6b-v3"]["counterpartId"] == "nemotron-3.5-0.6b-560ms"
    assert models["nemotron-3.5-0.6b-560ms"]["counterpartId"] == "parakeet-0.6b-v3"
    assert "counterpartId" not in models["parakeet-ultra-0.6b"]
    assert models["canary-180m"]["languageCodes"] == ["en", "es", "de", "fr"]
    assert models["canary-180m"]["supportsLanguageDetection"] is False
    assert len(models["parakeet-ultra-0.6b"]["languageCodes"]) == 25
    assert (
        models["parakeet-redux-0.6b"]["languageCodes"]
        == models["parakeet-ultra-0.6b"]["languageCodes"]
    )
    assert not models["parakeet-0.6b-v3"].get("deprecated")
    assert models["parakeet-ultra-0.6b"]["outcome"] == "MULTILINGUAL"
    assert "languageCodes" not in models["qwen3-asr-0.6b"]


@pytest.mark.parametrize(
    ("error", "grade"),
    [
        (3.12, "A+"),
        (3.17, "A"),
        (3.99, "A-"),
        (5.04, "B+"),
        (6.3, "B"),
        (9.92, "B-"),
        (10.12, "C+"),
        (12.61, "C"),
        (19.89, "C-"),
        (20.04, "D"),
        (29.94, "D"),
        (30.11, "F"),
    ],
)
def test_accuracy_grades_match_handys_bands(error: float, grade: str) -> None:
    assert accuracy_grade(error) == grade


def test_measured_accuracy_is_projected_with_its_grade_for_every_model(monkeypatch) -> None:
    assert all(model.get("accuracy") for model in generate_speech_catalog()["models"])

    # Fixed numbers, not the live ones: the measure workflow rewrites those on every re-measure.
    data = catalog.load_speech_catalog_data()
    data["models"][0]["accuracy"] = {"en": 4.26, "de": 8.5}
    monkeypatch.setattr(catalog, "load_speech_catalog_data", lambda: data)

    assert generate_speech_catalog()["models"][0]["accuracy"] == {
        "en": {"grade": "A-", "errorPercent": 4.26},
        "de": {"grade": "B-", "errorPercent": 8.5},
    }


def test_experimental_flag_is_projected_for_every_model() -> None:
    models = {model["id"]: model for model in generate_speech_catalog()["models"]}

    experimental = {mid for mid, model in models.items() if model["experimental"]}
    assert experimental == {
        "omnilingual-asr-300m",
        "parakeet-redux-0.6b",
        "qwen3-asr-0.6b",
    }
    assert all(isinstance(model["experimental"], bool) for model in models.values())


def test_cleanup_version_is_projected_beside_its_revision_and_only_when_set() -> None:
    catalog = generate_cleanup_catalog()
    production = catalog["production"]

    assert production["version"] == "1.1"
    assert production["revision"] == "4b3dce49913c15f6341393728b592a220c370efb"
    assert all("version" not in candidate for candidate in catalog["candidates"])


def test_cleanup_examples_are_projected_with_their_recording() -> None:
    examples = generate_cleanup_catalog()["production"]["examples"]

    assert [example["input"] for example in examples] == [
        "um so i was thinking we could uh meet at the cafe at three no actually four",
        "so basically like what i'm trying to say is the client loved it and they want to sign by friday",
        "hey sam the invoice is forty five dollars and it's due on the twenty third of november",
        "can you can you send me the slides from the meeting before lunch tomorrow",
    ]
    assert examples[0]["output"] == "So I was thinking we could meet at the cafe at four."
    assert all(example["recordedWith"]["runtime"].startswith("llama.cpp@") for example in examples)


def test_speech_guidance_is_optional_for_imported_or_custom_models(monkeypatch) -> None:
    speech = catalog.load_speech_catalog_data()
    speech["models"][0].pop("description", None)
    speech["models"][0].pop("bestFor", None)
    monkeypatch.setattr(catalog, "load_speech_catalog_data", lambda: speech)

    model = generate_speech_catalog()["models"][0]
    assert "description" not in model
    assert "bestFor" not in model


def test_runtime_catalogues_preserve_ordered_fallback_sources(monkeypatch) -> None:
    speech = catalog.load_speech_catalog_data()
    speech["models"][0]["files"][0]["downloadUrls"] = [
        "https://mirror.example/model.onnx",
        "https://github.example/model.onnx",
    ]
    monkeypatch.setattr(catalog, "load_speech_catalog_data", lambda: speech)
    assert generate_speech_catalog()["models"][0]["files"][0]["downloadUrls"] == [
        "https://mirror.example/model.onnx",
        "https://github.example/model.onnx",
    ]

    cleanup = catalog.load_cleanup_catalog_data()
    cleanup["production"]["downloadUrls"] = ["https://mirror.example/cleanup.gguf"]
    monkeypatch.setattr(catalog, "load_cleanup_catalog_data", lambda: cleanup)
    assert generate_cleanup_catalog()["production"]["downloadUrls"] == [
        "https://mirror.example/cleanup.gguf"
    ]

    diarization = catalog.load_diarization_catalog_data()
    diarization["models"][0]["downloadUrls"] = ["https://mirror.example/diarization.onnx"]
    monkeypatch.setattr(catalog, "load_diarization_catalog_data", lambda: diarization)
    assert generate_diarization_manifest()["models"][0]["downloadUrls"] == [
        "https://mirror.example/diarization.onnx"
    ]


def test_parakeet_tdt_ships_npu_builds_for_every_supported_snapdragon() -> None:
    models = {model["id"]: model for model in generate_speech_catalog()["models"]}
    for model_id in ("parakeet-0.6b-v3", "parakeet-0.6b-v2"):
        builds = models[model_id]["npuBuilds"]
        assert [build["soc"] for build in builds] == [
            "SM8450",
            "SM8475",
            "SM8550",
            "SM8650",
            "SM8750",
            "SM8850",
        ]
        assert all(build["runtime"] == "qnn" and build["windowSeconds"] == 30 for build in builds)
    assert all(
        "npuBuilds" not in model
        for mid, model in models.items()
        if not mid.startswith("parakeet-0.6b-v")
    )


def _notes_validator():
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    notes = json.loads((catalog.SCHEMA_DIR / "notes.schema.json").read_text())
    generated = json.loads((catalog.SCHEMA_DIR / "notes_model_catalog.schema.json").read_text())
    registry = Registry().with_resource(notes["$id"], Resource.from_contents(notes))
    return Draft202012Validator(generated, registry=registry)


def test_notes_catalogue_projects_the_apps_model_with_its_limits() -> None:
    models = generate_notes_catalog()["models"]
    # Order is the app's preference: the first model a phone can run is the one it uses.
    assert [m["modelId"] for m in models] == ["qwen3.5-2b-q4_k_m", "lfm2.5-1.2b-instruct-q4_k_m"]
    model = models[1]
    assert model["experimental"] is True and model["badge"] == "Experimental"
    assert model["capabilities"] == ["summary", "action_items", "ask"]
    assert (
        model["pieceTokens"],
        model["maxInputTokens"],
        model["maxOutputTokens"],
        model["contextTokens"],
    ) == (
        700,
        5600,
        512,
        8192,
    )
    assert (model["maxAskPassages"], model["askPassageTokens"]) == (6, 80)
    assert list(_notes_validator().iter_errors(generate_notes_catalog())) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"capabilities": ["summary", "translate"]},
        {"capabilities": []},
        {"pieceTokens": 0},
        {"maxInputTokens": 0},
        {"supportedAbis": ["armeabi-v7a"]},
        {"bestFor": "x" * 49},
        {"experimental": None},
    ],
)
def test_notes_schema_rejects_bad_capabilities_limits_and_copy(overrides: dict) -> None:
    document = generate_notes_catalog()
    document["models"][0].update(overrides)
    assert list(_notes_validator().iter_errors(document))


def test_notes_is_optional_in_releases_and_channels() -> None:
    from scribekey_models.promotion import (
        build_channel_distribution_manifest,
        create_release_manifest,
    )

    plain = create_release_manifest(
        "2026.11.9", "x", speech_content="s", diarization_content="d", cleanup_content="c"
    )
    assert "notes" not in plain["catalogs"]
    assert "notes" not in build_channel_distribution_manifest("qa", plain, sequence=1)["catalogs"]

    release = create_release_manifest(
        "2026.11.9",
        "x",
        speech_content="s",
        diarization_content="d",
        cleanup_content="c",
        notes_content="n",
    )
    channel = build_channel_distribution_manifest("qa", release, sequence=1)
    assert list(channel["catalogs"])[-1] == "notes"
    assert channel["catalogs"]["notes"]["path"] == "../releases/2026.11.9/notes_model_catalog.json"
    from jsonschema import Draft202012Validator

    release["createdAt"] = "2026-11-11T00:00:00Z"
    channel["issuedAt"] = "2026-11-11T00:00:00Z"
    for document, schema in (
        (release, "release.schema.json"),
        (channel, "channel_distribution.schema.json"),
    ):
        validator = Draft202012Validator(json.loads((catalog.SCHEMA_DIR / schema).read_text()))
        assert list(validator.iter_errors(document)) == []


def _search_validator():
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    search = json.loads((catalog.SCHEMA_DIR / "search.schema.json").read_text())
    generated = json.loads((catalog.SCHEMA_DIR / "search_model_catalog.schema.json").read_text())
    registry = Registry().with_resource(search["$id"], Resource.from_contents(search))
    return Draft202012Validator(generated, registry=registry)


def test_search_catalogue_is_the_embedding_model_the_app_runs() -> None:
    models = generate_search_catalog()["models"]
    assert [m["modelId"] for m in models] == ["embeddinggemma-2-text-270m"]
    model = models[0]
    assert model["runtimeFamily"] == "litert-lm" and model["backends"] == ["cpu"]
    assert model["supportedAbis"] == ["arm64-v8a", "x86_64"]
    assert (model["embeddingDimensions"], model["normalizeEmbeddings"], model["passageTokens"]) == (
        256,
        True,
        256,
    )
    assert (model["bundleFileName"], model["sizeBytes"]) == (
        "embeddinggemma-2-text-270m.litertlm",
        164626432,
    )
    assert model["experimental"] is True and model["badge"] == "Experimental"
    assert list(_search_validator().iter_errors(generate_search_catalog())) == []


def test_generated_search_catalogue_matches_the_yaml() -> None:
    rendered = json.dumps(generate_search_catalog(), indent=2, ensure_ascii=False) + "\n"
    assert (GENERATED_DIR / "search_model_catalog.json").read_text(encoding="utf-8") == rendered


@pytest.mark.parametrize(
    "overrides",
    [
        {"bundleFileName": "embeddinggemma-2-text-270m.gguf"},
        {"bundleFileName": "embeddinggemma-2-text-270m.tflite"},
        {"runtimeFamily": "gguf"},
        {"runtimeFamily": "onnx"},
        {"backends": ["tpu"]},
        {"embeddingDimensions": 300},
        {"passageTokens": 300},
        {"supportedAbis": ["armeabi-v7a"]},
        {"revision": "main"},
        {"experimental": None},
    ],
)
def test_search_schema_rejects_wrong_files_runtimes_and_shapes(overrides: dict) -> None:
    document = generate_search_catalog()
    document["models"][0].update(overrides)
    assert list(_search_validator().iter_errors(document))


def test_search_is_optional_in_releases_and_channels() -> None:
    from jsonschema import Draft202012Validator

    from scribekey_models.promotion import (
        build_channel_distribution_manifest,
        create_release_manifest,
    )

    plain = create_release_manifest(
        "2026.11.9", "x", speech_content="s", diarization_content="d", cleanup_content="c"
    )
    assert "search" not in plain["catalogs"]
    assert "search" not in build_channel_distribution_manifest("qa", plain, sequence=1)["catalogs"]

    release = create_release_manifest(
        "2026.11.9",
        "x",
        speech_content="s",
        diarization_content="d",
        cleanup_content="c",
        notes_content="n",
        search_content="e",
    )
    channel = build_channel_distribution_manifest("qa", release, sequence=1)
    assert list(channel["catalogs"])[-1] == "search"
    assert (
        channel["catalogs"]["search"]["path"] == "../releases/2026.11.9/search_model_catalog.json"
    )
    release["createdAt"] = "2026-11-12T00:00:00Z"
    channel["issuedAt"] = "2026-11-12T00:00:00Z"
    assert "litert-lm" in channel["compatibility"]["supportedRuntimeFamilies"]
    for document, schema in (
        (release, "release.schema.json"),
        (channel, "channel_distribution.schema.json"),
    ):
        validator = Draft202012Validator(json.loads((catalog.SCHEMA_DIR / schema).read_text()))
        assert list(validator.iter_errors(document)) == []


def test_speech_schema_accepts_valid_translation_pairs_and_rejects_malformed_shapes() -> None:
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(
        json.loads((catalog.SCHEMA_DIR / "speech.schema.json").read_text(encoding="utf-8"))
    )
    base = catalog.load_speech_catalog_data()
    canary = next(m for m in base["models"] if m["id"] == "canary-180m")
    canary["translationPairs"] = {
        "en": ["de", "es", "fr"],
        "de": ["en"],
    }
    assert list(validator.iter_errors(base)) == []

    for bad_value in (
        {},
        {"en": []},
        {"en": ["de", "de"]},
        {"en": [123]},
        {"EN": ["de"]},
        {"en": ["de-DE"]},
        ["en->de"],
    ):
        broken = catalog.load_speech_catalog_data()
        target = next(m for m in broken["models"] if m["id"] == "canary-180m")
        target["translationPairs"] = bad_value
        assert list(validator.iter_errors(broken)), f"Expected schema error for {bad_value!r}"


def test_generate_speech_catalog_projects_translation_pairs_only_when_present(monkeypatch) -> None:
    data = catalog.load_speech_catalog_data()
    canary = next(m for m in data["models"] if m["id"] == "canary-180m")
    canary["translationPairs"] = {"en": ["de", "es"], "de": ["en"]}
    other = next(m for m in data["models"] if m["id"] != "canary-180m")
    other.pop("translationPairs", None)
    monkeypatch.setattr(catalog, "load_speech_catalog_data", lambda: data)

    generated = {m["id"]: m for m in generate_speech_catalog()["models"]}
    assert generated["canary-180m"]["translationPairs"] == {"en": ["de", "es"], "de": ["en"]}
    assert "translationPairs" not in generated[other["id"]]


def test_speaker_facts_stay_out_of_the_manifest() -> None:
    """The Android and Mac readers reject unknown keys, so a new one would break them."""
    source = catalog.load_diarization_catalog_data()
    assert source["description"] and source["attribution"]
    assert all(model["info"]["sourceModel"] for model in source["models"])

    manifest = generate_diarization_manifest()
    assert set(manifest) == {"packageId", "runtime", "models"}
    assert all("info" not in model for model in manifest["models"])
