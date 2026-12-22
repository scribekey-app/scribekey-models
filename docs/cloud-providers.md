# Cloud providers

The cloud model list is generated, not written by hand. `scribekey-models generate` builds each provider's models and their profiles (price, output limit, temperature support and the reasoning floor) from a pinned models.dev snapshot, and folds in probe evidence from `qualifications/cloud/<provider>/`. The only hand-written part is the per-provider protocol table in `src/scribekey_models/catalog.py` (`CLOUD_PROVIDER_PROTOCOLS`), which says how to send a request and turn reasoning off. Do not add rules that name a model. If a model needs different handling, the probe record should show it, and the profile follows.

The reasoning column is the provider's wire form. Each model's own floor comes from its profile: `openai/gpt-oss-120b` on Groq gets `low`, and a model with no reasoning options gets nothing.

| Provider | Endpoint | Auth header | Token field | How reasoning is turned off | Speech preset | Known quirks | Last verified | Record |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| openai | `https://api.openai.com/v1` | `Authorization: Bearer` | `max_completion_tokens` | `reasoning_effort: "none"` (floor per model) | OpenAI (`gpt-transcribe`) | Sends `max_completion_tokens` only for gpt-5, gpt-6 and o* models (fix pending). Speech: no Dictionary keywords sent (UNCONFIRMED field name). Diarize model retires 2027-02-26. | not yet | Partial: the [2026-11-04 API probe](https://github.com/scribekey-app/scribekey-model-research/blob/main/qualifications/cloud/openai/2026-11-04.json) passed; the check on a device is open |
| anthropic | `https://api.anthropic.com/v1` | `x-api-key` plus `anthropic-version: 2023-06-01` | `max_tokens` | `thinking: {type: "disabled"}` where the model has a toggle, otherwise the lowest `output_config.effort` (Sonnet 5.5: `low`) | none | Adaptive thinking is on when `thinking` is unset, and its tokens count toward `max_tokens`. | not yet | Partial: the [2026-11-04 API probe](https://github.com/scribekey-app/scribekey-model-research/blob/main/qualifications/cloud/anthropic/2026-11-04.json) passed; the check on a device is open |
| gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort: "none"` (Gemini 3.8 Flash floor `low` or `minimal`: UNCONFIRMED) | none | OpenAI-compatible endpoint, not `generateContent`. | not yet | |
| groq | `https://api.groq.com/openai/v1` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort: "none"` | Groq (`whisper-large-v3-turbo`) | The 8 s `Retry-After` cap is too short for the audio-hour limit. Speech `prompt` is capped at 500 bytes. | not yet | |
| cerebras | `https://api.cerebras.ai/v1` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort: "none"` | none | qwen-3.8 reasons at high by default. | not yet | |
| openrouter | `https://openrouter.ai/api/v1` | `Authorization: Bearer` | `max_tokens` | `reasoning: {enabled: false}` | none | `max_tokens` with openai/gpt-5.x is UNCONFIRMED. | not yet | Partial: the [2026-11-04 API probe](https://github.com/scribekey-app/scribekey-model-research/blob/main/qualifications/cloud/openrouter/2026-11-04.json) passed; the check on a device is open |
| mistral | `https://api.mistral.ai/v1` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort` where the profile lists effort values (Large has none, so nothing is sent) | Mistral (`voxtral-mini-latest`) | Whether small reasons by default is UNCONFIRMED. `voxtral-mini-latest` aliases a model deprecated 2026-10-31. A 400 from `context_bias` fails the segment. | not yet | |
| alibabacloud | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` | `Authorization: Bearer` | `max_tokens` | `enable_thinking: false` | none | qwen3.8-max thinks by default and is slow; measure first. | not yet | |
| nvidia | `https://integrate.api.nvidia.com/v1` | `Authorization: Bearer` | `max_tokens` | `chat_template_kwargs: {enable_thinking: false}` | none | Nemotron 3.5 thinks by default and can truncate. models.dev prices every model at $0. | not yet | |
| foundry | Per account (`endpointPerAccount`) | `Authorization: Bearer` and `api-key` | `max_completion_tokens` | `reasoning_effort: "none"` (gpt-5-mini floor `minimal`) | Microsoft Foundry (`MAI-Transcribe-2`) | Sends `max_tokens` today, which reasoning models reject (fix pending). Requests name a deployment, which can differ from its model (UNCONFIRMED). Batch requests have no retry. Word timings probably empty (UNCONFIRMED). Dictionary ignored. | not yet | |
| deepinfra | `https://api.deepinfra.com/v1/openai` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort: "none"` | DeepInfra (`openai/whisper-large-v3`) | ZDR by default: RAM-only inference on US bare-metal GPUs with no disk writes and no model training. 200 concurrent requests/model. | not yet | |
| fireworks | `https://api.fireworks.ai/inference/v1` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort: "none"` | Fireworks AI (`whisper-v3-large-turbo`) | ZDR by default for open models. Must use stateless `/chat/completions` only — Fireworks Responses API defaults to `store=True` with 30-day retention and must not be used. | not yet | |
| together | `https://api.together.ai/v1` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort: "none"` | Together AI (`openai/whisper-large-v3`, `nvidia/parakeet-tdt-0.6b-v3`) | ZDR by default. Requires a $5 minimum initial credit. | not yet | |
| scaleway | `https://api.scaleway.ai/v1` | `Authorization: Bearer` | `max_tokens` | `reasoning_effort: "none"` (floor per model: `gpt-oss-120b` gets `low`) | Scaleway (`whisper-large-v3`) | Reasons unless told not to. Scaleway marks `max_tokens` as deprecated in favour of `max_completion_tokens`; its own examples still send it. Whether `max_tokens` also counts the prompt is UNCONFIRMED. | not yet | |

## Not offered as a built-in

- **DeepSeek API (direct).** DeepSeek's privacy policy stores inputs in the PRC for the lifetime of the account with no zero-data-retention option. Users who want DeepSeek open weights (such as `DeepSeek-V4.1-Flash-1214`) can run them at comparable or lower cost on US ZDR built-in presets: DeepInfra, Fireworks AI, or Together AI.
- **OpenCode Zen.** Chat and the model list live at different URLs, so one `baseUrl` cannot serve both. Some ids are Responses-only or Messages-only, and filtering on chat completions is UNCONFIRMED. It resells models ScribeKey already reaches directly and adds a party to the data path, with a 4.6% + $0.31 fee per purchase. Its free models log or train on prompts. Use the Custom preset. (#1655)
- **Hugging Face Inference Providers.** Migrated language-model and speech routing onto OpenRouter on 2026-11-16, duplicating ScribeKey's built-in OpenRouter preset while adding a third hop to the data path, dropping per-request Zero Data Retention (ZDR) flags and EU/US regional routing endpoints, and offering $0 in free monthly credits. Use direct OpenRouter for multi-model routing, or DeepInfra or Scaleway through the Custom preset to remove intermediate hops. Hugging Face PRO and Enterprise users who want consolidated billing can point Custom setup to `https://router.huggingface.co/v1`, with four caveats: (1) manual `:provider` pinning disables automatic OpenRouter failover, while `:fastest` and `:cheapest` work only for language models; (2) Custom setup omits `CloudModelProfiles` reasoning-off toggles, so 59 of 108 cataloged models run with reasoning enabled and risk `RemoteTextResponseLimitException`; (3) speech routing is batch-only (25 MB upload limit, 60 s timeout) with no WebSocket streaming and no `/v1/models` ASR listing; and (4) OpenRouter STT does not guarantee Whisper `avg_logprob` or `no_speech_prob` fields (leaving ScribeKey's silence gate unverified), and DeepInfra ignores the `prompt` field. Revisit only if Hugging Face restores direct privacy and regional controls and verifies three unconfirmed items: router RPM/TPM limits, `fal-ai` and `primeintellect` ASR rates, and authenticated Whisper `verbose_json` responses.
- **Responses-only models**, such as OpenAI's pro and codex models. They need a Responses adapter, which is deferred for lack of eval evidence. Route them through OpenRouter, which serves them over Chat Completions. (#1664)
- **Gemini native `generateContent` models.** The OpenAI-compatible endpoint already serves all of them, so a native adapter adds no models. (#1664)

## Data retention and production-readiness notes

Tier selection and evaluation workflows must respect each provider's data-retention posture and service-level limits. Do not make unverified ZDR claims in in-app copy.

| Provider | Default retention & ZDR posture | Production readiness & benchmark notes |
| --- | --- | --- |
| groq | Self-serve Zero Data Retention (ZDR) available in Groq Data Controls settings. | Speech preset `whisper-large-v3-turbo` ($0.04/hr, 10 s minimum) and `whisper-large-v3` ($0.111/hr). |
| mistral | 30-day default abuse-monitoring retention; ZDR is approval-gated on paid pay-as-you-go stateless APIs. | Speech preset `voxtral-mini-transcribe-latest` (Voxtral Mini Transcribe 3, $0.21/hr); `mistral-small-2603` ($0.15/$0.60 per 1M tokens, 256K context). |
| alibabacloud | Up to 30-day default inference prompt retention; ZDR is enterprise-only (requires approved enterprise account). | Evaluates `qwen3.8-flash`, `qwen3.7-plus`, and `qwen3.7-flash` for `enhance` and `studio` tasks. |
| nvidia | Hosted endpoints at `integrate.api.nvidia.com/v1` are free, rate-limited prototyping endpoints. | Prototype-only limits; production use requires NVIDIA AI Enterprise. Scheduled eval runs isolate HTTP 429 throttling (`run_provider_with_rate_limit_fallback`) so NVIDIA rate limits do not block publication of the other 13 provider slots. |
| foundry | Customer-owned regional Azure deployments inherit the account's Azure compliance boundary. | Speech preset `MAI-Transcribe-2` ($0.10/hr, diarization, 60 languages) alongside GPT deployments (`gpt-6.1-terra`, `gpt-5.6-luna`, `gpt-6-luna`). |

## Cloud tiers coverage and freshness

`catalog/cloud_tiers.json` (`schemaVersion: 1`) publishes measured tiers for all 14 built-in provider slots:

- 10 built-in LLM providers under both `enhance` (short dictation) and `studio` (400+ word Studio documents up to 8,192 output tokens and Rewrite Selection up to 4,000 characters).
- 4 built-in speech presets (`openai`, `groq`, `mistral`, `foundry`) under `transcription`.

Run `scribekey-models cloud check-tiers --max-age-days 14` to verify 14-slot coverage and ensure `generatedAt` and every `evaluated` timestamp remain within the two-week refresh target.

## Retired models and shutdown dates

`retired` in `catalog/cloud_tiers.json` lists models a provider has shut down or said it will. Every app version drops them from its suggestions. `shutdowns` gives the last day, and 1.5.0 and later refuse a request once that day is over in UTC. 1.4 ignores `shutdowns`.

A wrong date blocks a model that still works. A missing date only means the provider answers with its own error. So give a date only when the provider states one for that exact id and it applies to every ScribeKey user.

Checked on 2026-12-22:

| Provider | Source | Dates |
| --- | --- | --- |
| openai | [Deprecations](https://developers.openai.com/api/docs/deprecations) | All dated. `gpt-4o-transcribe-diarize` is not in the list because the app holds its own cutoff for it. |
| anthropic | [Model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) | All dated |
| mistral | [Models, "Deprecated & retired models"](https://docs.mistral.ai/models) | `voxtral-mini-2507` only. The model behind `voxtral-mini-latest` retires on 2027-04-30, but that name is an alias Mistral can move to a newer model. |
| alibabacloud | [Model offline mechanism](https://www.alibabacloud.com/help/en/model-studio/model-depreciation) | All dated. Alibaba says the `qwen-plus` date can still move, so check it in February 2027. `qwen-turbo` went offline in Beijing and Singapore only, and ScribeKey calls Singapore. |
| nvidia | The API's own answer: `integrate.api.nvidia.com` returns 410 with an end-of-life date, no key needed | All dated. Notices on build.nvidia.com can differ, by 13 months for Nemotron 70B. |
| groq | [Deprecations](https://console.groq.com/docs/deprecations) | `distil-whisper-large-v3-en` only. Enterprise customers keep `llama-3.1-8b-instant` and `llama-3.3-70b-versatile`. |
| openrouter | `expiration_date` in the [model list](https://openrouter.ai/api/v1/models) | Three have one. The other four are still served with no date, even where OpenAI's own has passed. |
| gemini | [Deprecations](https://ai.google.dev/gemini-api/docs/deprecations) | None. Google says these endpoints are not shutting down and routes them to newer models. |
| cerebras | [Deprecations](https://inference-docs.cerebras.ai/support/deprecation) | None. Both left Shared Inference, but [Dedicated Inference](https://inference-docs.cerebras.ai/dedicated/overview) still offers them. |
| foundry | [Retirement schedule](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule) | None, enforced by `validate`. Requests name a deployment, and Azure can [upgrade a deployment](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/working-with-models) in place when its model retires. |
| scaleway | [Model lifecycle](https://www.scaleway.com/en/docs/generative-apis/reference-content/model-lifecycle/) | None. The page could not be read, so no date is recorded. |

## How a provider becomes verified

1. In `scribekey-model-research`, run `skmodels cloud probe` for the provider.
2. Commit the record under `qualifications/cloud/<provider>/`. The generator uses the latest record per provider.
3. Run `scribekey-models generate`, then `scribekey-models validate`, and commit the regenerated `generated/cloud_models.json`.
4. Only when the record's `verdict` is `verified`, set the provider's "Last verified" and "Record" cells in the table above, and add `verified: {date, record}` to its entries in `catalog/cloud_tiers.json`. A `partial` record is linked under "Record" and leaves "Last verified" at "not yet".
