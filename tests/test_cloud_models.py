from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from scribekey_models.catalog import (
    CLOUD_PROVIDER_PROTOCOLS,
    EXCLUDED_MODEL_TYPES,
    MAX_CLOUD_MODELS_BYTES,
    generate_cloud_models,
    validate_cloud_models,
)
from scribekey_models.promotion import build_channel_distribution_manifest, create_release_manifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads(
    (ROOT / "tests" / "fixtures" / "models_dev_snapshot.json").read_text(encoding="utf-8")
)
SNAPSHOT_SCHEMA = json.loads(
    (ROOT / "schemas" / "models_dev_snapshot.schema.json").read_text(encoding="utf-8")
)
PROFILE_SCHEMA = json.loads(
    (ROOT / "schemas" / "cloud_models.schema.json").read_text(encoding="utf-8")
)


def errors(schema: dict[str, Any], doc: dict[str, Any]) -> list[str]:
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    return [error.message for error in validator.iter_errors(doc)]


def test_trimmed_snapshot_generates_generic_profiles() -> None:
    assert errors(SNAPSHOT_SCHEMA, FIXTURE) == []
    generated = generate_cloud_models(FIXTURE)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []
    assert len(json.dumps(generated).encode("utf-8")) < MAX_CLOUD_MODELS_BYTES
    assert set(generated["providers"]) == {
        "openai",
        "anthropic",
        "gemini",
        "groq",
        "cerebras",
        "openrouter",
        "mistral",
        "alibabacloud",
        "nvidia",
        "foundry",
        "deepinfra",
        "fireworks",
        "together",
        "scaleway",
    }
    assert generated["providers"]["openai"]["models"] == {
        "reason-effort": {
            "text": True,
            "protocol": "openai-chat-completions",
            "tokenField": "max_completion_tokens",
            "temperature": True,
            "price": {"input": 1, "output": 2},
            "outputLimit": 100,
            "reasoningOff": {"reasoning_effort": "none"},
        },
        # Free models price both input and output at zero and stay.
        "free-text": {
            "text": True,
            "protocol": "openai-chat-completions",
            "tokenField": "max_tokens",
            "temperature": True,
            "price": {"input": 0, "output": 0},
            "outputLimit": 256,
        },
    }
    assert generated["providers"]["anthropic"]["models"]["reason-toggle"]["reasoningOff"] == {
        "thinking": {"type": "disabled"}
    }
    assert generated["providers"]["gemini"]["models"]["reason-minimal"]["reasoningOff"] == {
        "reasoning_effort": "minimal"
    }
    assert generated["providers"]["openrouter"]["models"]["reason-low"]["reasoningOff"] == {
        "reasoning": {"effort": "low"}
    }
    assert generated["providers"]["groq"]["models"]["plain"]["temperature"] is False
    assert "reasoningOff" not in generated["providers"]["groq"]["models"]["plain"]
    assert generated["providers"]["alibabacloud"]["models"]["reason-toggle"]["reasoningOff"] == {
        "enable_thinking": False
    }
    assert generated["providers"]["deepinfra"]["models"]["reason-effort"]["reasoningOff"] == {
        "reasoning_effort": "none"
    }
    assert generated["providers"]["fireworks"]["models"]["reason-toggle"]["reasoningOff"] == {
        "reasoning_effort": "none"
    }
    assert generated["providers"]["together"]["models"]["reason-effort"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }
    assert generated["providers"]["scaleway"]["models"]["reason-effort"]["reasoningOff"] == {
        "reasoning_effort": "none"
    }
    # Image output and an input-priced embedding (output 0) are not text generators.
    assert set(generated["providers"]["openai"]["models"]) == {"reason-effort", "free-text"}


def test_unsupported_upstream_shapes_are_profiled_but_not_admitted() -> None:
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["openai"]["models"]["responses"] = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 1, "output": 2},
        "limit": {"output": 100},
        "temperature": False,
        "reasoning": False,
        "provider": {"shape": "responses"},
    }
    generated = generate_cloud_models(snapshot)
    profile = generated["providers"]["openai"]["models"]["responses"]
    assert profile["text"] is False
    assert profile["protocol"] == "openai-responses"
    assert profile["tokenField"] == "max_tokens"
    assert validate_cloud_models(generated) == []


def test_openai_pro_and_codex_models_without_shape_resolve_to_openai_responses() -> None:
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["openai"]["models"].update(
        {
            "gpt-5.4-pro": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 30, "output": 180},
                "limit": {"output": 128000},
                "temperature": False,
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["medium", "high", "xhigh"]}],
            },
            "gpt-5.3-codex": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 1.75, "output": 14},
                "limit": {"output": 128000},
                "temperature": True,
                "reasoning": True,
                "reasoning_options": [
                    {"type": "effort", "values": ["none", "low", "medium", "high", "xhigh"]}
                ],
            },
            "gpt-5.3-codex-spark": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 1.75, "output": 14},
                "limit": {"output": 32000},
                "temperature": False,
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["none", "low"]}],
                "provider": {"npm": "@ai-sdk/openai"},
            },
        }
    )
    snapshot["providers"]["openrouter"]["models"]["openai/gpt-5.3-codex"] = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 1.75, "output": 14},
        "limit": {"output": 128000},
        "temperature": True,
        "reasoning": True,
        "reasoning_options": [{"type": "effort", "values": ["low", "high"]}],
    }

    generated = generate_cloud_models(snapshot)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    openai_models = generated["providers"]["openai"]["models"]
    for model_id in ("gpt-5.4-pro", "gpt-5.3-codex", "gpt-5.3-codex-spark"):
        profile = openai_models[model_id]
        assert profile["protocol"] == "openai-responses"
        assert profile["text"] is False
        assert profile["tokenField"] == "max_tokens"
        assert profile["reasoningOff"] is None

    # OpenRouter serves OpenAI pro/codex models over Chat Completions.
    openrouter_codex = generated["providers"]["openrouter"]["models"]["openai/gpt-5.3-codex"]
    assert openrouter_codex["protocol"] == "openai-chat-completions"
    assert openrouter_codex["text"] is True


def test_explicit_completions_shape_overrides_openai_pro_fallback() -> None:
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["openai"]["models"]["gpt-future-pro"] = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 1, "output": 2},
        "limit": {"output": 100},
        "temperature": True,
        "reasoning": False,
        "provider": {"shape": "completions"},
    }
    generated = generate_cloud_models(snapshot)
    profile = generated["providers"]["openai"]["models"]["gpt-future-pro"]
    assert profile["protocol"] == "openai-chat-completions"
    assert profile["text"] is True


def test_validate_cloud_models_rejects_chat_compatible_openai_pro_or_codex() -> None:
    generated = generate_cloud_models(FIXTURE)
    generated["providers"]["openai"]["models"]["gpt-5.4-pro"] = {
        "text": True,
        "protocol": "openai-chat-completions",
        "tokenField": "max_completion_tokens",
        "outputLimit": 128000,
        "temperature": False,
        "price": {"input": 30, "output": 180},
    }
    generated["providers"]["openai"]["models"]["gpt-5.3-codex"] = {
        "text": False,
        "protocol": "openai-chat-completions",
        "tokenField": "max_tokens",
        "outputLimit": 128000,
        "temperature": True,
        "price": {"input": 1.75, "output": 14},
    }
    problems = validate_cloud_models(generated)
    assert any("openai.gpt-5.4-pro" in problem for problem in problems)
    assert any("openai.gpt-5.3-codex" in problem for problem in problems)


def test_real_generated_cloud_models_marks_openai_pro_and_codex_as_responses_only() -> None:
    generated = generate_cloud_models()
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    openai_models = generated["providers"]["openai"]["models"]
    responses_only = [
        model_id for model_id in openai_models if model_id.endswith("-pro") or "-codex" in model_id
    ]
    assert responses_only
    for model_id in responses_only:
        profile = openai_models[model_id]
        assert profile["protocol"] == "openai-responses"
        assert profile["text"] is False
        assert profile.get("reasoningOff") is None


def test_foundry_openai_responses_only_models_are_excluded_and_third_party_pro_models_stay_usable() -> (
    None
):
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["azure"]["models"].update(
        {
            "gpt-5.4-pro": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 30, "output": 180},
                "limit": {"output": 128000},
                "temperature": False,
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["medium", "high", "xhigh"]}],
            },
            "gpt-5.3-codex": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 1.75, "output": 14},
                "limit": {"output": 128000},
                "temperature": True,
                "reasoning": True,
                "reasoning_options": [
                    {"type": "effort", "values": ["none", "low", "medium", "high", "xhigh"]}
                ],
            },
            "codex-mini": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 1.5, "output": 6},
                "limit": {"output": 100000},
                "temperature": False,
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high"]}],
            },
            "o3-pro": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 20, "output": 80},
                "limit": {"output": 100000},
                "temperature": False,
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high"]}],
            },
            "deepseek-v4-pro": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 1, "output": 2},
                "limit": {"output": 16384},
                "temperature": True,
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["none", "low", "high"]}],
                "provider": {
                    "npm": "@ai-sdk/openai-compatible",
                    "api": "https://${AZURE_RESOURCE_NAME}.services.ai.azure.com/models",
                },
            },
            "kimi-k3.1-pro": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 1, "output": 2},
                "limit": {"output": 16384},
                "temperature": True,
                "reasoning": True,
                "reasoning_options": [],
                "provider": {
                    "npm": "@ai-sdk/openai-compatible",
                    "api": "https://${AZURE_RESOURCE_NAME}.services.ai.azure.com/models",
                },
            },
            "fw-kimi-k3.1-pro": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 1, "output": 2},
                "limit": {"output": 16384},
                "temperature": True,
                "reasoning": True,
                "reasoning_options": [
                    {"type": "toggle"},
                    {"type": "effort", "values": ["low", "medium", "high"]},
                ],
                "provider": {"shape": "completions"},
            },
            "gpt-6-astra": {
                "modalities": {"output": ["text"]},
                "cost": {"input": 5, "output": 20},
                "limit": {"output": 128000},
                "temperature": False,
                "reasoning": True,
                "reasoning_options": [
                    {"type": "effort", "values": ["none", "low", "medium", "high", "xhigh", "max"]}
                ],
            },
        }
    )
    snapshot["providers"]["openai"]["models"]["gpt-6-astra"] = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 5, "output": 20},
        "limit": {"output": 128000},
        "temperature": False,
        "reasoning": True,
        "reasoning_options": [{"type": "effort", "values": ["none", "low", "medium"]}],
    }

    generated = generate_cloud_models(snapshot)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    foundry_models = generated["providers"]["foundry"]["models"]
    for model_id in ("gpt-5.4-pro", "gpt-5.3-codex", "codex-mini", "o3-pro"):
        profile = foundry_models[model_id]
        assert profile["protocol"] == "openai-responses"
        assert profile["text"] is False
        assert profile["tokenField"] == "max_tokens"
        assert profile["reasoningOff"] is None

    for model_id in ("deepseek-v4-pro", "kimi-k3.1-pro", "fw-kimi-k3.1-pro"):
        profile = foundry_models[model_id]
        assert profile["protocol"] == "openai-chat-completions"
        assert profile["text"] is True

    assert foundry_models["gpt-6-astra"]["reasoningOff"] == {"reasoning_effort": "low"}
    assert generated["providers"]["openai"]["models"]["gpt-6-astra"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }


def test_explicit_completions_shape_overrides_foundry_openai_pro_fallback() -> None:
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["azure"]["models"]["gpt-future-pro"] = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 1, "output": 2},
        "limit": {"output": 100},
        "temperature": True,
        "reasoning": False,
        "provider": {"shape": "completions"},
    }
    generated = generate_cloud_models(snapshot)
    profile = generated["providers"]["foundry"]["models"]["gpt-future-pro"]
    assert profile["protocol"] == "openai-chat-completions"
    assert profile["text"] is True


def test_validate_cloud_models_rejects_foundry_responses_only_and_gpt_6_astra_none() -> None:
    generated = generate_cloud_models(FIXTURE)
    generated["providers"]["foundry"]["models"].update(
        {
            "gpt-5.4-pro": {
                "text": True,
                "protocol": "openai-chat-completions",
                "tokenField": "max_completion_tokens",
                "outputLimit": 128000,
                "temperature": False,
                "price": {"input": 30, "output": 180},
            },
            "codex-mini": {
                "text": False,
                "protocol": "openai-chat-completions",
                "tokenField": "max_tokens",
                "outputLimit": 100000,
                "temperature": False,
                "price": {"input": 1.5, "output": 6},
            },
            "deepseek-v4-pro": {
                "text": True,
                "protocol": "openai-chat-completions",
                "tokenField": "max_completion_tokens",
                "outputLimit": 16384,
                "temperature": True,
                "price": {"input": 1, "output": 2},
                "reasoningOff": {"reasoning_effort": "none"},
            },
            "gpt-6-astra": {
                "text": True,
                "protocol": "openai-chat-completions",
                "tokenField": "max_completion_tokens",
                "outputLimit": 128000,
                "temperature": False,
                "price": {"input": 5, "output": 20},
                "reasoningOff": {"reasoning_effort": "none"},
            },
        }
    )
    generated["providers"]["openai"]["models"]["gpt-6-astra"] = {
        "text": True,
        "protocol": "openai-chat-completions",
        "tokenField": "max_completion_tokens",
        "outputLimit": 128000,
        "temperature": False,
        "price": {"input": 5, "output": 20},
        "reasoningOff": {"reasoning_effort": "none"},
    }
    problems = validate_cloud_models(generated)
    assert any("foundry.gpt-5.4-pro" in problem for problem in problems)
    assert any("foundry.codex-mini" in problem for problem in problems)
    assert any("foundry.gpt-6-astra" in problem for problem in problems)
    assert any("openai.gpt-6-astra" in problem for problem in problems)
    assert not any("foundry.deepseek-v4-pro" in problem for problem in problems)


def test_real_generated_cloud_models_filters_foundry_responses_only_and_sets_gpt_6_astra_low() -> (
    None
):
    generated = generate_cloud_models()
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    foundry_models = generated["providers"]["foundry"]["models"]
    expected_responses_only = (
        "gpt-5-codex",
        "gpt-5-pro",
        "gpt-5.1-codex",
        "gpt-5.1-codex-max",
        "gpt-5.1-codex-mini",
        "gpt-5.2-codex",
        "gpt-5.3-codex",
        "gpt-5.4-pro",
    )
    for model_id in expected_responses_only:
        profile = foundry_models[model_id]
        assert profile["protocol"] == "openai-responses"
        assert profile["text"] is False
        assert profile.get("reasoningOff") is None

    for model_id in ("deepseek-v4-pro", "kimi-k3.1-pro", "fw-kimi-k3.1-pro"):
        profile = foundry_models[model_id]
        assert profile["protocol"] == "openai-chat-completions"
        assert profile["text"] is True

    assert foundry_models["gpt-6-astra"]["reasoningOff"] == {"reasoning_effort": "low"}
    assert generated["providers"]["openai"]["models"]["gpt-6-astra"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }


def test_free_nvidia_embedding_and_rerank_models_are_not_profiles() -> None:
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["nvidia"]["models"].update(
        {
            "nvidia/free-embedding": {
                "type": "embedding",
                "modalities": {"output": ["text"]},
                "cost": {"input": 0, "output": 0},
                "limit": {"output": 2048},
            },
            "nvidia/free-rerank": {
                "type": "reranking",
                "modalities": {"output": ["text"]},
                "cost": {"input": 0, "output": 0},
                "limit": {"output": 2048},
            },
        }
    )
    generated = generate_cloud_models(snapshot)
    assert "nvidia/free-embedding" not in generated["providers"]["nvidia"]["models"]
    assert "nvidia/free-rerank" not in generated["providers"]["nvidia"]["models"]


def test_non_chat_types_and_untyped_families_are_excluded_from_generated_profiles() -> None:
    snapshot = deepcopy(FIXTURE)
    base_model = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 1, "output": 2},
        "limit": {"output": 4096},
        "temperature": True,
        "reasoning": False,
    }
    excluded_types = (
        "embedding",
        "reranking",
        "reranker",
        "realtime",
        "transcription",
        "speech",
        "audio",
        "image",
        "video",
    )
    for model_type in excluded_types:
        snapshot["providers"]["openrouter"]["models"][f"vendor/test-{model_type}"] = {
            **base_model,
            "type": model_type,
        }
    snapshot["providers"]["google"]["models"].update(
        {
            "deep-research-preview-04-2026": dict(base_model),
            "deep-research-max-preview-04-2026": dict(base_model),
            "lyria-3-clip-preview": dict(base_model),
            "lyria-3-pro-preview": dict(base_model),
        }
    )
    snapshot["providers"]["openrouter"]["models"].update(
        {
            "google/lyria-3-clip-preview": dict(base_model),
            "google/lyria-4": dict(base_model),
            "openai/gpt-audio": {
                **base_model,
                "type": "chat",
                "modalities": {"output": ["text", "audio"]},
            },
            "openai/gpt-audio-mini": {
                **base_model,
                "type": "chat",
                "modalities": {"output": ["text", "audio"]},
            },
            "perplexity/sonar-deep-research": dict(base_model),
        }
    )
    snapshot["providers"]["nvidia"]["models"]["openai/whisper-large-v3"] = {
        **base_model,
        "type": "transcription",
    }

    generated = generate_cloud_models(snapshot)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    openrouter_models = generated["providers"]["openrouter"]["models"]
    for model_type in excluded_types:
        assert f"vendor/test-{model_type}" not in openrouter_models
    assert "google/lyria-3-clip-preview" not in openrouter_models
    assert "google/lyria-4" not in openrouter_models
    assert openrouter_models["openai/gpt-audio"]["text"] is True
    assert openrouter_models["openai/gpt-audio-mini"]["text"] is True
    assert openrouter_models["perplexity/sonar-deep-research"]["text"] is True

    gemini_models = generated["providers"]["gemini"]["models"]
    for model_id in (
        "deep-research-preview-04-2026",
        "deep-research-max-preview-04-2026",
        "lyria-3-clip-preview",
        "lyria-3-pro-preview",
    ):
        assert model_id not in gemini_models

    assert "openai/whisper-large-v3" not in generated["providers"]["nvidia"]["models"]


def test_validate_cloud_models_rejects_non_chat_families_and_oversized_catalog() -> None:
    generated = generate_cloud_models(FIXTURE)
    text_profile = {
        "text": True,
        "protocol": "openai-chat-completions",
        "tokenField": "max_tokens",
        "outputLimit": 4096,
        "temperature": True,
        "price": {"input": 1, "output": 2},
    }
    generated["providers"]["gemini"]["models"]["deep-research-preview-04-2026"] = dict(text_profile)
    generated["providers"]["gemini"]["models"]["lyria-3-pro-preview"] = dict(text_profile)
    generated["providers"]["openrouter"]["models"]["google/lyria-4"] = dict(text_profile)

    problems = validate_cloud_models(generated)
    assert any("gemini.deep-research-preview-04-2026" in problem for problem in problems)
    assert any("gemini.lyria-3-pro-preview" in problem for problem in problems)
    assert any("openrouter.google/lyria-4" in problem for problem in problems)

    oversized = generate_cloud_models(FIXTURE)
    oversized["providers"]["openrouter"]["models"].update(
        {f"vendor/padded-model-{index:04d}": dict(text_profile) for index in range(1800)}
    )
    size_problems = validate_cloud_models(oversized)
    assert any("generated/cloud_models.json is" in problem for problem in size_problems)


def test_real_snapshot_excludes_all_non_chat_types_and_families() -> None:
    snapshot = json.loads(
        (ROOT / "catalog" / "models_dev_snapshot.json").read_text(encoding="utf-8")
    )
    generated = generate_cloud_models(snapshot)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []
    assert len(json.dumps(generated).encode("utf-8")) < MAX_CLOUD_MODELS_BYTES

    for provider_id, entry in generated["providers"].items():
        for model_id, profile in entry["models"].items():
            if profile.get("text") is not True:
                continue
            bare_id = model_id.rsplit("/", 1)[-1].lower()
            assert not bare_id.startswith(("deep-research-", "lyria-")), f"{provider_id}/{model_id}"

    # Verify every excluded-type model in the real snapshot is omitted from generated profiles.
    for provider_id, entry in generated["providers"].items():
        source_id = CLOUD_PROVIDER_PROTOCOLS[provider_id]["modelsDevId"]
        source_models = snapshot["providers"][source_id]["models"]
        for model_id, source_model in source_models.items():
            if source_model.get("type") in EXCLUDED_MODEL_TYPES:
                profile = entry["models"].get(model_id)
                assert profile is None or profile.get("text") is not True, (
                    f"{provider_id}/{model_id} (type={source_model.get('type')})"
                )

    # Audited non-chat models must not appear with text: true.
    audited_excluded = {
        "gemini": (
            "gemini-3.1-flash-live-preview",
            "gemini-3.5-live-translate-preview",
            "gemini-2.5-flash-image",
            "gemini-3-pro-image",
            "gemini-3.1-flash-image",
            "gemini-3.1-flash-lite-image",
            "deep-research-preview-04-2026",
            "deep-research-max-preview-04-2026",
            "lyria-3-clip-preview",
            "lyria-3-pro-preview",
        ),
        "nvidia": ("openai/whisper-large-v3",),
        "openrouter": (
            "google/gemini-2.5-flash-image",
            "google/gemini-3-pro-image",
            "google/gemini-3-pro-image-preview",
            "google/gemini-3.1-flash-image",
            "google/gemini-3.1-flash-image-preview",
            "google/gemini-3.1-flash-lite-image",
            "google/gemini-nano-banana-2.1",
            "google/gemini-nano-banana-3",
            "google/gemini-omni-1.1-flash",
            "google/gemini-omni-1.2-flash",
            "google/lyria-3-clip-preview",
            "google/lyria-3-pro-preview",
            "google/lyria-4",
            "openai/gpt-5-image",
            "openai/gpt-5-image-mini",
            "openai/gpt-5.4-image-2",
        ),
    }
    for provider_id, model_ids in audited_excluded.items():
        provider_models = generated["providers"][provider_id]["models"]
        for model_id in model_ids:
            profile = provider_models.get(model_id)
            assert profile is None or profile.get("text") is not True, f"{provider_id}/{model_id}"

    # Legitimate chat models remain present with text: true.
    assert generated["providers"]["openrouter"]["models"]["openai/gpt-audio"]["text"] is True
    assert generated["providers"]["openrouter"]["models"]["openai/gpt-audio-mini"]["text"] is True
    assert generated["providers"]["gemini"]["models"]["gemini-2.5-flash"]["text"] is True


def test_nvidia_effort_models_ask_for_their_lowest_effort_and_toggles_still_win() -> None:
    snapshot = deepcopy(FIXTURE)
    reasoning = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 0, "output": 0},
        "limit": {"output": 2048},
        "reasoning": True,
    }
    snapshot["providers"]["nvidia"]["models"].update(
        {
            "vendor/effort-only": {
                **reasoning,
                "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high"]}],
            },
            "vendor/toggle": {**reasoning, "reasoning_options": [{"type": "toggle"}]},
        }
    )
    models = generate_cloud_models(snapshot)["providers"]["nvidia"]["models"]
    assert models["vendor/effort-only"]["reasoningOff"] == {"reasoning_effort": "low"}
    assert models["vendor/toggle"]["reasoningOff"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_foundry_anthropic_route_and_reasoning_token_fields_are_profiled() -> None:
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["azure"]["models"]["claude"] = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 1, "output": 2},
        "limit": {"output": 128},
        "temperature": False,
        "reasoning": True,
        "reasoning_options": [{"type": "effort", "values": ["low", "high"]}],
        "provider": {
            "npm": "@ai-sdk/anthropic",
            "api": "https://${AZURE_RESOURCE_NAME}.services.ai.azure.com/anthropic/v1",
        },
    }
    generated = generate_cloud_models(snapshot)
    profile = generated["providers"]["foundry"]["models"]["claude"]
    assert profile["text"] is True
    assert profile["protocol"] == "anthropic-messages"
    assert profile["tokenField"] == "max_tokens"
    assert profile["baseUrl"].endswith("/anthropic/v1")
    assert profile["reasoningOff"] == {"output_config": {"effort": "low"}}


def test_claude_sonnet_5_5_emits_between_tools_on_anthropic_and_foundry() -> None:
    snapshot = deepcopy(FIXTURE)
    effort_only = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 3, "output": 15},
        "limit": {"output": 64000},
        "temperature": False,
        "reasoning": True,
        "reasoning_options": [{"type": "effort", "values": ["low", "medium", "high", "xhigh"]}],
    }
    toggle_model = {
        **effort_only,
        "reasoning_options": [
            {"type": "toggle"},
            {"type": "effort", "values": ["low", "medium", "high"]},
        ],
    }
    foundry_provider = {
        "npm": "@ai-sdk/anthropic",
        "api": "https://${AZURE_RESOURCE_NAME}.services.ai.azure.com/anthropic/v1",
    }

    snapshot["providers"]["anthropic"]["models"].update(
        {
            "claude-sonnet-5-5": deepcopy(effort_only),
            "claude-sonnet-5-6": deepcopy(effort_only),
            "claude-opus-5-5": deepcopy(effort_only),
            "claude-opus-5-6": deepcopy(effort_only),
            "claude-haiku-5-5": deepcopy(toggle_model),
        }
    )
    snapshot["providers"]["azure"]["models"].update(
        {
            "claude-sonnet-5-5": {**deepcopy(effort_only), "provider": foundry_provider},
            "claude-sonnet-5-6": {**deepcopy(effort_only), "provider": foundry_provider},
            "claude-opus-5-5": {**deepcopy(effort_only), "provider": foundry_provider},
            "claude-opus-5-6": {**deepcopy(effort_only), "provider": foundry_provider},
            "claude-haiku-5-5": {**deepcopy(toggle_model), "provider": foundry_provider},
        }
    )

    generated = generate_cloud_models(snapshot)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    for provider in ("anthropic", "foundry"):
        models = generated["providers"][provider]["models"]
        assert models["claude-sonnet-5-5"]["protocol"] == "anthropic-messages"
        assert models["claude-sonnet-5-5"]["reasoningOff"] == {
            "thinking": {"type": "between_tools"}
        }
        assert models["claude-haiku-5-5"]["reasoningOff"] == {"thinking": {"type": "disabled"}}
        for always_thinking in ("claude-sonnet-5-6", "claude-opus-5-5", "claude-opus-5-6"):
            assert models[always_thinking]["reasoningOff"] == {"output_config": {"effort": "low"}}


def test_claude_sonnet_5_5_probe_rejection_drops_between_tools(tmp_path: Path) -> None:
    snapshot = deepcopy(FIXTURE)
    snapshot["providers"]["anthropic"]["models"]["claude-sonnet-5-5"] = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 3, "output": 15},
        "limit": {"output": 64000},
        "temperature": False,
        "reasoning": True,
        "reasoning_options": [{"type": "effort", "values": ["low", "high"]}],
    }
    provider_dir = tmp_path / "anthropic"
    provider_dir.mkdir()
    (provider_dir / "probe.json").write_text(
        json.dumps({"verifiedAt": "2026-12-22T00:00:00Z", "params": {"thinking": "rejected"}}),
        encoding="utf-8",
    )

    generated = generate_cloud_models(snapshot, tmp_path)
    assert (
        generated["providers"]["anthropic"]["models"]["claude-sonnet-5-5"]["reasoningOff"] is None
    )


def test_real_generated_cloud_models_emits_between_tools_for_claude_sonnet_5_5() -> None:
    generated = generate_cloud_models()
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    for provider in ("anthropic", "foundry"):
        models = generated["providers"][provider]["models"]
        assert models["claude-sonnet-5-5"]["protocol"] == "anthropic-messages"
        assert models["claude-sonnet-5-5"]["reasoningOff"] == {
            "thinking": {"type": "between_tools"}
        }
        for toggle_model in ("claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5"):
            assert models[toggle_model]["reasoningOff"] == {"thinking": {"type": "disabled"}}
        for always_thinking in ("claude-sonnet-5-6", "claude-opus-5-5", "claude-opus-5-6"):
            assert models[always_thinking]["reasoningOff"] == {"output_config": {"effort": "low"}}


def test_reasoning_token_fields_follow_each_provider_shim() -> None:
    generated = generate_cloud_models(FIXTURE)
    expected = {
        "openai": "max_completion_tokens",
        "anthropic": "max_tokens",
        "gemini": "max_tokens",
        "openrouter": "max_tokens",
        "cerebras": "max_tokens",
        "alibabacloud": "max_tokens",
        "nvidia": "max_tokens",
        "deepinfra": "max_tokens",
        "fireworks": "max_tokens",
        "together": "max_tokens",
        "scaleway": "max_tokens",
    }
    for provider, token_field in expected.items():
        model = next(
            profile
            for profile in generated["providers"][provider]["models"].values()
            if profile.get("reasoningOff") is not None
        )
        assert model["tokenField"] == token_field
    actual = generate_cloud_models()
    assert (
        actual["providers"]["foundry"]["models"]["gpt-5-mini"]["tokenField"]
        == "max_completion_tokens"
    )


def test_latest_probe_rejection_drops_parameter_for_provider(tmp_path: Path) -> None:
    provider_dir = tmp_path / "openai"
    provider_dir.mkdir()
    (provider_dir / "older.json").write_text(
        json.dumps(
            {"verifiedAt": "2026-11-01T00:00:00Z", "params": {"reasoning_effort": "accepted"}}
        ),
        encoding="utf-8",
    )
    (provider_dir / "newer.json").write_text(
        json.dumps(
            {
                "verifiedAt": "2026-11-03T00:00:00Z",
                "params": {
                    "reasoning_effort": "rejected",
                    "temperature": "rejected",
                    "max_completion_tokens": "rejected",
                },
            }
        ),
        encoding="utf-8",
    )
    generated = generate_cloud_models(FIXTURE, tmp_path)
    openai = generated["providers"]["openai"]
    assert "reasoningEffortPath" not in openai["protocol"]
    assert "reasoningToggleOff" not in openai["protocol"]
    assert "temperatureField" not in openai["protocol"]
    assert "reasoningTokenField" not in openai["protocol"]
    assert openai["models"]["reason-effort"]["reasoningOff"] is None
    assert openai["models"]["reason-effort"]["temperature"] is False
    assert openai["models"]["reason-effort"]["tokenField"] == "max_tokens"
    assert openai["protocol"]["verifiedParams"] == {
        "reasoning_effort": "rejected",
        "temperature": "rejected",
        "max_completion_tokens": "rejected",
    }


def test_rejected_fallback_token_field_hides_model_when_both_fields_fail(tmp_path: Path) -> None:
    provider_dir = tmp_path / "openai"
    provider_dir.mkdir()
    (provider_dir / "probe.json").write_text(
        json.dumps(
            {
                "verifiedAt": "2026-11-03T00:00:00Z",
                "params": {
                    "max_completion_tokens": "rejected",
                    "max_tokens": "rejected",
                },
            }
        ),
        encoding="utf-8",
    )
    generated = generate_cloud_models(FIXTURE, tmp_path)
    profile = generated["providers"]["openai"]["models"]["reason-effort"]
    assert profile["text"] is False
    assert profile["tokenField"] == "max_tokens"


def test_scaleway_glm_5_3_reasoning_floor_override_and_probe_rejection(tmp_path: Path) -> None:
    generated = generate_cloud_models()
    scaleway_models = generated["providers"]["scaleway"]["models"]
    assert scaleway_models["glm-5.3"]["reasoningOff"] == {"reasoning_effort": "none"}
    assert scaleway_models["gpt-oss-120b"]["reasoningOff"] == {"reasoning_effort": "low"}

    provider_dir = tmp_path / "scaleway"
    provider_dir.mkdir()
    (provider_dir / "probe.json").write_text(
        json.dumps(
            {
                "verifiedAt": "2026-12-22T00:00:00Z",
                "params": {"reasoning_effort": "rejected"},
            }
        ),
        encoding="utf-8",
    )
    rejected = generate_cloud_models(qualifications_dir=tmp_path)
    assert rejected["providers"]["scaleway"]["models"]["glm-5.3"]["reasoningOff"] is None


def test_together_toggle_and_effort_enum_filtering() -> None:
    snapshot = deepcopy(FIXTURE)
    reasoning = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 0.2, "output": 0.8},
        "limit": {"output": 2048},
        "temperature": True,
        "reasoning": True,
    }
    snapshot["providers"]["togetherai"]["models"].update(
        {
            "vendor/toggle-only": {
                **reasoning,
                "reasoning_options": [{"type": "toggle"}],
            },
            "vendor/toggle-and-effort": {
                **reasoning,
                "reasoning_options": [
                    {"type": "toggle"},
                    {"type": "effort", "values": ["high", "max"]},
                ],
            },
            "vendor/effort-none-high": {
                **reasoning,
                "reasoning_options": [{"type": "effort", "values": ["none", "high"]}],
            },
            "vendor/effort-minimal-low": {
                **reasoning,
                "reasoning_options": [{"type": "effort", "values": ["minimal", "low", "high"]}],
            },
            "vendor/effort-disallowed-only": {
                **reasoning,
                "reasoning_options": [{"type": "effort", "values": ["none", "minimal"]}],
            },
        }
    )

    generated = generate_cloud_models(snapshot)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    together = generated["providers"]["together"]
    assert together["protocol"]["reasoningToggleOff"] == {"reasoning": {"enabled": False}}
    models = together["models"]
    assert models["vendor/toggle-only"]["reasoningOff"] == {"reasoning": {"enabled": False}}
    assert models["vendor/toggle-and-effort"]["reasoningOff"] == {"reasoning": {"enabled": False}}
    assert models["vendor/effort-none-high"]["reasoningOff"] == {"reasoning_effort": "high"}
    assert models["vendor/effort-minimal-low"]["reasoningOff"] == {"reasoning_effort": "low"}
    assert models["vendor/effort-disallowed-only"]["reasoningOff"] is None


def test_validate_cloud_models_rejects_disallowed_together_reasoning_effort() -> None:
    generated = generate_cloud_models(FIXTURE)
    base_profile = {
        "text": True,
        "protocol": "openai-chat-completions",
        "tokenField": "max_tokens",
        "outputLimit": 2048,
        "temperature": True,
        "price": {"input": 0.2, "output": 0.8},
    }
    generated["providers"]["together"]["models"]["vendor/bad-none"] = {
        **base_profile,
        "reasoningOff": {"reasoning_effort": "none"},
    }
    generated["providers"]["together"]["models"]["vendor/bad-minimal"] = {
        **base_profile,
        "reasoningOff": {"reasoning_effort": "minimal"},
    }
    generated["providers"]["together"]["models"]["vendor/good-toggle"] = {
        **base_profile,
        "reasoningOff": {"reasoning": {"enabled": False}},
    }

    problems = validate_cloud_models(generated)
    assert any("together.vendor/bad-none" in problem for problem in problems)
    assert any("together.vendor/bad-minimal" in problem for problem in problems)
    assert not any("together.vendor/good-toggle" in problem for problem in problems)


def test_real_generated_cloud_models_together_uses_toggle_and_supported_efforts() -> None:
    generated = generate_cloud_models()
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    together_models = generated["providers"]["together"]["models"]
    for model_id in (
        "Qwen/Qwen3.5-9B",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL",
        "zai-org/GLM-5.2",
    ):
        assert together_models[model_id]["reasoningOff"] == {"reasoning": {"enabled": False}}

    assert together_models["deepseek-ai/DeepSeek-V4.1-Flash"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }
    assert together_models["tencent/Hy4"]["reasoningOff"] == {"reasoning_effort": "high"}
    assert together_models["thinkingmachines/Inkling-2-Small"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }

    for model_id, profile in together_models.items():
        reasoning_off = profile.get("reasoningOff")
        if isinstance(reasoning_off, dict) and "reasoning_effort" in reasoning_off:
            assert reasoning_off["reasoning_effort"] in {"low", "medium", "high", "max"}, model_id


def test_release_and_channel_include_cloud_models_reference() -> None:
    content = json.dumps(generate_cloud_models(FIXTURE), indent=2) + "\n"
    release = create_release_manifest(
        "2026.11.2",
        "cloud profiles",
        speech_content="{}\n",
        diarization_content="{}\n",
        cleanup_content="{}\n",
        cloud_models_content=content,
    )
    assert release["catalogs"]["cloudModels"]["filename"] == "cloud_models.json"
    channel = build_channel_distribution_manifest("qa", release, sequence=1)
    assert channel["catalogs"]["cloudModels"]["path"] == "../releases/2026.11.2/cloud_models.json"
    assert "cloud-model-profiles" in channel["compatibility"]["supportedConfigFamilies"]


def test_fireworks_reasoning_effort_skips_unsupported_values_and_handles_edge_cases() -> None:
    snapshot = deepcopy(FIXTURE)
    reasoning = {
        "modalities": {"output": ["text"]},
        "cost": {"input": 1, "output": 2},
        "limit": {"output": 2048},
        "temperature": True,
        "reasoning": True,
    }
    snapshot["providers"]["fireworks-ai"]["models"].update(
        {
            "accounts/fireworks/models/minimal-and-ultra": {
                **reasoning,
                "reasoning_options": [
                    {"type": "effort", "values": ["minimal", "ultra", "low", "medium", "high"]}
                ],
            },
            "accounts/fireworks/models/unsupported-only": {
                **reasoning,
                "reasoning_options": [{"type": "effort", "values": ["minimal", "ultra"]}],
            },
            "accounts/fireworks/models/adaptive-only": {
                **reasoning,
                "reasoning_options": [{"type": "effort", "values": ["minimal", "adaptive"]}],
            },
            "accounts/fireworks/models/adaptive-and-low": {
                **reasoning,
                "reasoning_options": [{"type": "effort", "values": ["adaptive", "low"]}],
            },
        }
    )

    generated = generate_cloud_models(snapshot)
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []
    assert "allowedReasoningEfforts" not in generated["providers"]["fireworks"]["protocol"]

    fw_models = generated["providers"]["fireworks"]["models"]
    assert fw_models["accounts/fireworks/models/minimal-and-ultra"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }
    assert fw_models["accounts/fireworks/models/unsupported-only"]["reasoningOff"] is None
    assert fw_models["accounts/fireworks/models/adaptive-only"]["reasoningOff"] == {
        "reasoning_effort": "adaptive"
    }
    assert fw_models["accounts/fireworks/models/adaptive-and-low"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }


def test_real_generated_cloud_models_filters_fireworks_inkling_2_mini_to_low() -> None:
    generated = generate_cloud_models()
    assert errors(PROFILE_SCHEMA, generated) == []
    assert validate_cloud_models(generated) == []

    fw_models = generated["providers"]["fireworks"]["models"]
    assert fw_models["accounts/fireworks/models/inkling-2-mini"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }
    assert fw_models["accounts/fireworks/routers/inkling-2-mini-spot"]["reasoningOff"] == {
        "reasoning_effort": "low"
    }
    assert fw_models["accounts/fireworks/models/inkling-2-small"]["reasoningOff"] == {
        "reasoning_effort": "none"
    }


def test_validate_cloud_models_rejects_unsupported_fireworks_reasoning_efforts() -> None:
    generated = generate_cloud_models(FIXTURE)
    base_profile = {
        "text": True,
        "protocol": "openai-chat-completions",
        "tokenField": "max_tokens",
        "outputLimit": 2048,
        "temperature": True,
        "price": {"input": 1, "output": 2},
    }
    generated["providers"]["fireworks"]["models"]["bad-minimal"] = {
        **base_profile,
        "reasoningOff": {"reasoning_effort": "minimal"},
    }
    generated["providers"]["fireworks"]["models"]["bad-ultra"] = {
        **base_profile,
        "reasoningOff": {"reasoning_effort": "ultra"},
    }
    generated["providers"]["fireworks"]["models"]["ok-adaptive"] = {
        **base_profile,
        "reasoningOff": {"reasoning_effort": "adaptive"},
    }
    generated["providers"]["fireworks"]["models"]["ok-none"] = {
        **base_profile,
        "reasoningOff": None,
    }
    # Gemini has no Fireworks effort restriction and still allows minimal.
    assert generated["providers"]["gemini"]["models"]["reason-minimal"]["reasoningOff"] == {
        "reasoning_effort": "minimal"
    }

    problems = validate_cloud_models(generated)
    assert any("fireworks.bad-minimal" in problem for problem in problems)
    assert any("fireworks.bad-ultra" in problem for problem in problems)
    assert not any("fireworks.ok-adaptive" in problem for problem in problems)
    assert not any("fireworks.ok-none" in problem for problem in problems)
    assert not any("gemini.reason-minimal" in problem for problem in problems)
