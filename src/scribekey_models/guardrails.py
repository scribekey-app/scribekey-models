from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scribekey_models.signing import verify_file

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "catalog"
RELEASES_DIR = CATALOG_DIR / "releases"
CHANNELS_FILE = CATALOG_DIR / "channels.yaml"
GENERATED_DIR = ROOT / "generated"

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
MUTABLE_REFS = {"main", "master", "head", "latest", "trunk", "dev", "develop"}
# A release version ("1.1"): what people call the model. Distinct from the immutable revision
# and from the catalogue release ID.
VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){0,2}$")
SCRIBEKEY_HF_OWNER = "scribekey/"
BINARY_EXTENSIONS = {
    ".onnx",
    ".bin",
    ".safetensors",
    ".pt",
    ".pth",
    ".gguf",
    ".tflite",
    ".litertlm",
    ".ckpt",
    ".tar.gz",
    ".zip",
    ".h5",
}
EXECUTABLE_PAYLOAD_EXTENSIONS = {
    ".apk",
    ".dex",
    ".so",
    ".jar",
    ".class",
    ".sh",
    ".bash",
    ".exe",
    ".elf",
    ".bat",
    ".cmd",
    ".ps1",
    ".dylib",
    ".dll",
}
KNOWN_RUNTIME_FAMILIES = {"sherpa-onnx", "gguf", "pyannote", "litert-lm"}
KNOWN_CONFIG_FAMILIES = {
    "speech-model-catalog",
    "cleanup-model-catalog",
    "speaker-diarization-manifest",
    "cloud-model-profiles",
}
PERMISSIVE_LICENSES = {
    "MIT",
    "Apache-2.0",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "ISC",
    "CC0-1.0",
    "Unlicense",
}
MAX_TRACKED_FILE_BYTES = 2 * 1024 * 1024  # 2MB maximum for any metadata/tooling file
REQUIRED_RUNTIME_FILES: dict[str, tuple[str, ...]] = {
    "moonshine": (
        "preprocess.onnx",
        "encode.int8.onnx",
        "uncached_decode.int8.onnx",
        "cached_decode.int8.onnx",
        "tokens.txt",
    ),
    "moonshine_v2": (
        "encoder_model.ort",
        "decoder_model_merged.ort",
        "tokens.txt",
    ),
    "nemo_ctc": (
        "model.onnx",
        "tokens.txt",
    ),
    "nemo_transducer": (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "tokens.txt",
    ),
    "whisper": (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokens.txt",
    ),
    "canary": (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokens.txt",
    ),
    "omnilingual_ctc": (
        "model.int8.onnx",
        "tokens.txt",
    ),
    # The app punctuates this model's text with sherpa-onnx's English punctuation model, so its
    # two files are part of the install (SherpaPunctuation.kt in the app).
    "zipformer_transducer": (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "tokens.txt",
        "punct-model.int8.onnx",
        "punct-bpe.vocab",
    ),
    "qwen3_asr": (
        "conv_frontend.onnx",
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokenizer/merges.txt",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
    ),
    "sense_voice": (
        "model.int8.onnx",
        "tokens.txt",
    ),
}
RUNTIME_TO_FAMILY: dict[str, str] = {
    "moonshine": "MOONSHINE",
    "moonshine_v2": "MOONSHINE",
    "nemo_ctc": "PARAKEET",
    "nemo_transducer": "PARAKEET",
    "whisper": "DISTIL_WHISPER",
    "canary": "CANARY",
    "omnilingual_ctc": "OMNILINGUAL",
    "qwen3_asr": "QWEN3_ASR",
    "zipformer_transducer": "ZIPFORMER",
    "sense_voice": "SENSE_VOICE",
}
# sherpa-onnx's English punctuation model, as published in k2-fsa's `punctuation-models` release
# (sherpa-onnx-online-punct-en-2024-08-06, Apache-2.0). Upstream ships it only as an archive, so a
# model may fetch these files from any host: the digest, not the URL, says they are those bytes.
PUNCTUATION_FILE_SHA256: dict[str, str] = {
    "punct-model.int8.onnx": "9d611f445fe4a46186080fe161be6059d87d72eb88d3a8cb00c1a06e83a6067e",
    "punct-bpe.vocab": "e118b7ad88c54db562517df49e1cffd4836d166c34fb190fd311d7f34eb238f5",
}
# Runtimes the app drives through sherpa-onnx's online recogniser.
STREAMING_RUNTIMES = frozenset({"nemo_transducer", "zipformer_transducer"})
STREAMING_ONLY_RUNTIMES = frozenset({"zipformer_transducer"})


@dataclass(frozen=True)
class GuardrailIssue:
    source: str
    message: str


def validate_download_url(source: str, url: str, model_id: str) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []
    if not url:
        return [GuardrailIssue(source, f"Model '{model_id}' has empty downloadUrl")]

    if not url.startswith("https://"):
        issues.append(
            GuardrailIssue(source, f"Model '{model_id}' download source must use HTTPS: {url}")
        )

    for ref in MUTABLE_REFS:
        if f"/resolve/{ref}/" in url or f"/{ref}/" in url:
            issues.append(
                GuardrailIssue(
                    source,
                    f"Model '{model_id}' URL uses mutable ref '{ref}': {url}",
                )
            )

    if "huggingface.co" in url and "/resolve/" in url:
        parts = url.split("/resolve/")[1].split("/")
        revision = parts[0]
        if not HEX40_RE.match(revision):
            issues.append(
                GuardrailIssue(
                    source,
                    f"Model '{model_id}' HuggingFace URL must use a 40-character commit hash, got '{revision}'",
                )
            )

    return issues


def validate_immutable_source_refs(
    speech_data: dict[str, Any],
    cleanup_data: dict[str, Any],
    diarization_data: dict[str, Any],
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []

    # Check speech models
    for model in speech_data.get("models", []):
        model_id = model.get("id", "unknown")
        for f in model.get("files", []):
            urls = [f.get("downloadUrl", ""), *f.get("downloadUrls", [])]
            for url in urls:
                issues.extend(validate_download_url("catalog/speech.yaml", url, model_id))
        for build in model.get("npuBuilds", []):
            issues.extend(
                validate_download_url("catalog/speech.yaml", build.get("downloadUrl", ""), model_id)
            )

    # Check cleanup models
    prod = cleanup_data.get("production")
    if prod:
        model_id = prod.get("modelId", "production")
        rev = prod.get("revision", "")
        if rev.lower() in MUTABLE_REFS:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{model_id}' revision cannot be mutable ref '{rev}'",
                )
            )
        urls = [prod.get("downloadUrl", ""), *prod.get("downloadUrls", [])]
        for url in urls:
            issues.extend(validate_download_url("catalog/cleanup.yaml", url, model_id))

    for cand in cleanup_data.get("candidates", []):
        model_id = cand.get("modelId", "candidate")
        rev = cand.get("revision", "")
        if rev.lower() in MUTABLE_REFS:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup candidate '{model_id}' revision cannot be mutable ref '{rev}'",
                )
            )
        urls = [cand.get("downloadUrl", ""), *cand.get("downloadUrls", [])]
        for url in urls:
            issues.extend(validate_download_url("catalog/cleanup.yaml", url, model_id))

    # Check diarization models
    for model in diarization_data.get("models", []):
        role = model.get("role", "unknown")
        rev = model.get("sourceRevision", "")
        if rev.lower() in MUTABLE_REFS:
            issues.append(
                GuardrailIssue(
                    "catalog/diarization.yaml",
                    f"Diarization model '{role}' sourceRevision cannot be mutable ref '{rev}'",
                )
            )
        urls = [model.get("downloadUrl", ""), *model.get("downloadUrls", [])]
        for url in urls:
            issues.extend(validate_download_url("catalog/diarization.yaml", url, role))

    return issues


def validate_identities_and_integrity(
    speech_data: dict[str, Any],
    cleanup_data: dict[str, Any],
    diarization_data: dict[str, Any],
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []

    # Speech IDs and digests
    seen_speech_ids: set[str] = set()
    all_speech_ids: set[str] = set()
    for model in speech_data.get("models", []):
        m_id = model.get("id")
        if not m_id:
            issues.append(GuardrailIssue("catalog/speech.yaml", "Speech model missing id"))
            continue
        if m_id in seen_speech_ids:
            issues.append(
                GuardrailIssue("catalog/speech.yaml", f"Duplicate speech model id: '{m_id}'")
            )
        seen_speech_ids.add(m_id)
        all_speech_ids.add(m_id)

        for f in model.get("files", []):
            sha = f.get("sha256", "")
            if not HEX64_RE.match(sha):
                issues.append(
                    GuardrailIssue("catalog/speech.yaml", f"Model '{m_id}' invalid sha256: '{sha}'")
                )
            size = f.get("sizeBytes")
            if not isinstance(size, int) or size <= 0:
                issues.append(
                    GuardrailIssue(
                        "catalog/speech.yaml", f"Model '{m_id}' invalid sizeBytes: '{size}'"
                    )
                )

    for model in speech_data.get("models", []):
        repl = model.get("replacementId")
        if repl and repl not in all_speech_ids:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Model '{model.get('id')}' replacementId '{repl}' not found in catalogue",
                )
            )

    issues.extend(_validate_speech_presentation(speech_data.get("models", [])))

    # Diarization digests
    for model in diarization_data.get("models", []):
        role = model.get("role", "unknown")
        sha = model.get("sha256", "")
        if not HEX64_RE.match(sha):
            issues.append(
                GuardrailIssue(
                    "catalog/diarization.yaml",
                    f"Diarization model '{role}' invalid sha256: '{sha}'",
                )
            )
        size = model.get("sizeBytes")
        if not isinstance(size, int) or size <= 0:
            issues.append(
                GuardrailIssue(
                    "catalog/diarization.yaml",
                    f"Diarization model '{role}' invalid sizeBytes: '{size}'",
                )
            )

    # Cleanup digests
    all_cleanup = []
    if cleanup_data.get("production"):
        all_cleanup.append(cleanup_data["production"])
    all_cleanup.extend(cleanup_data.get("candidates", []))

    for model in all_cleanup:
        m_id = model.get("modelId", "unknown")
        sha = model.get("sha256", "")
        if not HEX64_RE.match(sha):
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml", f"Cleanup model '{m_id}' invalid sha256: '{sha}'"
                )
            )
        size = model.get("sizeBytes")
        if not isinstance(size, int) or size <= 0:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml", f"Cleanup model '{m_id}' invalid sizeBytes: '{size}'"
                )
            )
        issues.extend(_validate_cleanup_examples(model))

    return issues


def _validate_cleanup_examples(model: dict[str, Any]) -> list[GuardrailIssue]:
    """Recorded examples are shown in the app as what this model does, so they must be reproducible.

    That holds only for deterministic decoding and only for the revision they were recorded with.
    A revision bump that keeps the old examples would show output the new model never produced.
    """
    examples = model.get("examples") or []
    if not examples:
        return []
    m_id = model.get("modelId", "unknown")
    issues: list[GuardrailIssue] = []
    if not model.get("deterministicDecoding", True) or float(model.get("temperature", 0.0)) != 0.0:
        issues.append(
            GuardrailIssue(
                "catalog/cleanup.yaml",
                f"Cleanup model '{m_id}' has examples but samples its output",
            )
        )
    seen_inputs: set[str] = set()
    for example in examples:
        recorded = example.get("recordedWith") or {}
        if recorded.get("modelRevision") != model.get("revision"):
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{m_id}' example was recorded with revision "
                    f"'{recorded.get('modelRevision')}', not '{model.get('revision')}'; re-record it",
                )
            )
        text = str(example.get("input", "")).strip()
        if text in seen_inputs:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml", f"Cleanup model '{m_id}' repeats example '{text}'"
                )
            )
        seen_inputs.add(text)
        if len(text) > int(model.get("maxInputCharacters", 0) or 0):
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{m_id}' example exceeds maxInputCharacters",
                )
            )
    return issues


# Ranking words a speech card cannot back up: no matched benchmark ranks every catalogue model on a
# phone, so "best", "fastest" or "most accurate" is a claim the copy cannot keep. A comparison that
# was measured names what it was measured against ("Fewer errors than Parakeet Multilingual").
# "Offline" is every downloaded model, so as copy for one model it reads as the opposite of Live;
# the app says it once for the whole list. "Low-end" judges the reader's phone; give its RAM.
_SPEECH_COPY_BANNED = re.compile(
    r"\b(best|fastest|faster|quickest|most accurate|more accurate|highest|lowest|ultimate|"
    r"flawless|perfect|offline|low-end|low end)\b",
    re.IGNORECASE,
)


def _speech_copy_claims(text: str) -> list[str]:
    return sorted({match.group(0).casefold() for match in _SPEECH_COPY_BANNED.finditer(text)})


def _validate_speech_presentation(models: list[dict[str, Any]]) -> list[GuardrailIssue]:
    """Checks the facts Android shows side by side, where a clash reads as one model twice.

    A legacy entry that shares its replacement's display name makes Settings say "Moonshine Base"
    for two different downloads, so names are unique. The card shows ``bestFor`` under the name
    and the info sheet shows ``description`` beneath it; the same sentence twice is noise.
    ``bestFor`` is a label, not a sentence, so it has no trailing full stop, while ``description``
    is one or two sentences. The info sheet links each entry's provenance, so it must be present.
    A counterpart is the same job in the other mode (live versus final), so the pairing must be
    mutual and must cross modes, or the app would offer a "live version" that is not live.
    """
    issues: list[GuardrailIssue] = []
    by_id = {m.get("id"): m for m in models if m.get("id")}
    seen_names: dict[str, str] = {}
    for model in models:
        mid = model.get("id", "unknown")
        name = str(model.get("displayName", "")).strip().casefold()
        if name and name in seen_names:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' reuses display name of '{seen_names[name]}'",
                )
            )
        elif name:
            seen_names[name] = mid

        issues.extend(_experimental_issues("catalog/speech.yaml", f"Speech model '{mid}'", model))
        issues.extend(_card_copy_issues("catalog/speech.yaml", f"Speech model '{mid}'", model))
        if not model.get("provenance"):
            issues.append(
                GuardrailIssue("catalog/speech.yaml", f"Speech model '{mid}' is missing provenance")
            )

        counterpart_id = model.get("counterpartId")
        if not counterpart_id:
            continue
        counterpart = by_id.get(counterpart_id)
        if counterpart is None:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' counterpartId '{counterpart_id}' not found in catalogue",
                )
            )
            continue
        if counterpart.get("counterpartId") != mid:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' counterpart '{counterpart_id}' does not point back",
                )
            )
        if counterpart.get("transcriptionMode", "SEGMENTED") == model.get(
            "transcriptionMode", "SEGMENTED"
        ):
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' counterpart '{counterpart_id}' uses the same transcription mode",
                )
            )
        if counterpart.get("retired") or counterpart.get("deprecated"):
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' counterpart '{counterpart_id}' is retired or deprecated",
                )
            )
    return issues


# FLEURS test-split languages (transcribe.cpp scripts/wer/languages.py, canonical spellings). A
# listed language FLEURS has must be measured; one it lacks cannot be, so it is not required.
FLEURS_LANGUAGES = frozenset(
    [
        "af",
        "am",
        "ar",
        "as",
        "ast",
        "az",
        "be",
        "bg",
        "bn",
        "bs",
        "ca",
        "ceb",
        "ckb",
        "cs",
        "cy",
        "da",
        "de",
        "el",
        "en",
        "es",
        "et",
        "fa",
        "fi",
        "fil",
        "fr",
        "ga",
        "gl",
        "gu",
        "ha",
        "he",
        "hi",
        "hr",
        "hu",
        "hy",
        "id",
        "ig",
        "is",
        "it",
        "ja",
        "jv",
        "ka",
        "kk",
        "km",
        "kn",
        "ko",
        "ky",
        "lb",
        "lo",
        "lt",
        "lv",
        "mi",
        "mk",
        "ml",
        "mn",
        "mr",
        "ms",
        "mt",
        "my",
        "nb",
        "ne",
        "nl",
        "pa",
        "pl",
        "ps",
        "pt",
        "ro",
        "ru",
        "sd",
        "sk",
        "sl",
        "sr",
        "sv",
        "sw",
        "ta",
        "te",
        "tg",
        "th",
        "tr",
        "uk",
        "ur",
        "uz",
        "vi",
        "xh",
        "yo",
        "yue",
        "zh",
        "zu",
    ]
)
SPEECH_BENCH_RESULTS = ROOT / "bench/asr/fleurs/results"
SPEECH_TRANSLATION_BENCH_RESULTS = ROOT / "bench/ast/fleurs/results"


# The sherpa-onnx both apps pin (scribekey's build.gradle.kts sherpaOnnxVersion and apple/project.yml). A Mac peak
# measured on another version no longer describes what the app loads; re-run catalogue.sh when either moves.
MAC_SHERPA_ONNX = "2.0.2"


def validate_speech_mac(
    speech_data: dict[str, Any], pinned: str = MAC_SHERPA_ONNX
) -> list[GuardrailIssue]:
    """A Mac peak is measured at the runtime the apps pin, the same staleness rule the grades follow."""
    issues: list[GuardrailIssue] = []
    for model in speech_data.get("models", []):
        mac = model.get("mac")
        if mac and mac.get("sherpaOnnx") != pinned:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{model.get('id', 'unknown')}' mac.peakFootprintMb was measured on sherpa-onnx "
                    f"{mac.get('sherpaOnnx')}, not {pinned}; re-run scribekey's apple/SpeechRun/sherpa/catalogue.sh",
                )
            )
    return issues


# ScribeKey's Hugging Face account, which holds the copies docs/adding-a-model.md asks for.
OWN_COPY_PREFIX = "https://huggingface.co/scribekey/"
# Listed before the rule was enforced. Copy one with `scribekey-models mirror copy <id>` and take it out; add none.
NO_OWN_COPY_YET = frozenset({"distil-small-en", "sensevoice-small", "parakeet-0.6b-v3"})


def file_urls(file: dict[str, Any]) -> list[str]:
    return [file.get("downloadUrl", ""), *(file.get("downloadUrls") or [])]


def validate_speech_own_copies(
    speech_data: dict[str, Any], not_yet: frozenset[str] = NO_OWN_COPY_YET
) -> list[GuardrailIssue]:
    """Every speech model a person can choose also downloads from ScribeKey's account (scribekey#1063)."""
    issues: list[GuardrailIssue] = []
    for model in speech_data.get("models", []):
        if any(model.get(flag) for flag in ("experimental", "retired", "deprecated")):
            continue
        mid = model.get("id", "unknown")
        missing = [
            str(file.get("name"))
            for file in model.get("files", [])
            if not any(url.startswith(OWN_COPY_PREFIX) for url in file_urls(file))
        ]
        if missing and mid not in not_yet:
            message = (
                f"Speech model '{mid}' has no copy in ScribeKey's account for {', '.join(missing)}; "
                f"run `scribekey-models mirror copy {mid}`, or keep it experimental"
            )
        elif not missing and mid in not_yet:
            message = f"Speech model '{mid}' has its copy now; take it out of NO_OWN_COPY_YET"
        else:
            continue
        issues.append(GuardrailIssue("catalog/speech.yaml", message))
    return issues


def validate_speech_translation_pairs(
    speech_data: dict[str, Any],
    results_dir: Path = SPEECH_TRANSLATION_BENCH_RESULTS,
    pinned: str = MAC_SHERPA_ONNX,
) -> list[GuardrailIssue]:
    return [
        issue
        for model in speech_data.get("models", [])
        for issue in _speech_translation_pair_issues(model, results_dir=results_dir, pinned=pinned)
    ]


def _speech_translation_pair_issues(
    model: dict[str, Any],
    results_dir: Path = SPEECH_TRANSLATION_BENCH_RESULTS,
    pinned: str = MAC_SHERPA_ONNX,
) -> list[GuardrailIssue]:
    """Every declared translation pair must stay within languageCodes, avoid self-pairs, and pass
    a committed FLEURS AST benchmark on the shipped export and pinned sherpa-onnx version.
    """
    translation_pairs = model.get("translationPairs")
    if not translation_pairs:
        return []
    mid = model.get("id", "unknown")

    def issue(message: str) -> GuardrailIssue:
        return GuardrailIssue("catalog/speech.yaml", f"Speech model '{mid}' {message}")

    issues: list[GuardrailIssue] = []
    language_codes = set(model.get("languageCodes") or [])
    if not language_codes:
        issues.append(issue("declares translationPairs without languageCodes"))

    declared_pairs: list[tuple[str, str]] = []
    for source, targets in translation_pairs.items():
        if language_codes and source not in language_codes:
            issues.append(issue(f"translationPairs source '{source}' is not in languageCodes"))
        seen_targets: set[str] = set()
        for target in targets:
            if target == source:
                issues.append(issue(f"translationPairs maps '{source}' to itself"))
                continue
            if target in seen_targets:
                issues.append(
                    issue(f"translationPairs repeats target '{target}' for source '{source}'")
                )
                continue
            seen_targets.add(target)
            if language_codes and target not in language_codes:
                issues.append(
                    issue(
                        f"translationPairs target '{target}' for source '{source}' is not in languageCodes"
                    )
                )
            declared_pairs.append((source, target))

    path = results_dir / f"{mid}.json"
    if not path.exists():
        issues.append(
            issue(
                f"declares translationPairs without a committed AST benchmark at bench/ast/fleurs/results/{mid}.json"
            )
        )
        return issues

    try:
        bench = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(
            issue(f"has unreadable AST benchmark bench/ast/fleurs/results/{mid}.json: {exc}")
        )
        return issues

    provenance = model.get("provenance") or {}
    expected_repo = provenance.get("exportRepository")
    expected_rev = provenance.get("exportRevision")
    if expected_repo and expected_rev:
        expected_export = f"{expected_repo}@{expected_rev}"
        if bench.get("export") != expected_export:
            issues.append(
                issue(
                    f"AST benchmark export '{bench.get('export')}' does not match catalogue export '{expected_export}'"
                )
            )
    if bench.get("sherpaOnnx") != pinned:
        issues.append(
            issue(
                f"AST benchmark was measured on sherpa-onnx '{bench.get('sherpaOnnx')}', not '{pinned}'"
            )
        )

    thresholds = bench.get("thresholds") or {}
    measured_pairs = bench.get("pairs") or {}
    for source, target in declared_pairs:
        pair_key = f"{source}->{target}"
        measured = measured_pairs.get(pair_key)
        if not isinstance(measured, dict):
            issues.append(
                issue(
                    f"translationPairs '{pair_key}' has no benchmark result in bench/ast/fleurs/results/{mid}.json"
                )
            )
            continue
        if measured.get("passed") is not True:
            issues.append(
                issue(
                    f"translationPairs '{pair_key}' did not pass thresholds in bench/ast/fleurs/results/{mid}.json"
                )
            )
            continue
        bleu = measured.get("bleu")
        chrf = measured.get("chrfPp")
        comet = measured.get("comet")
        rtf = measured.get("realTimeFactor")
        chunked = measured.get("chunked30s") or {}
        if (
            not isinstance(bleu, (int, float))
            or not isinstance(chrf, (int, float))
            or not isinstance(comet, (int, float))
            or not isinstance(rtf, (int, float))
            or not isinstance(chunked.get("bleu"), (int, float))
            or not isinstance(chunked.get("chrfPp"), (int, float))
            or not isinstance(chunked.get("comet"), (int, float))
        ):
            issues.append(
                issue(
                    f"translationPairs '{pair_key}' is missing required metrics in bench/ast/fleurs/results/{mid}.json"
                )
            )
            continue
        if (
            ("minBleu" in thresholds and bleu < thresholds["minBleu"])
            or ("minChrfPp" in thresholds and chrf < thresholds["minChrfPp"])
            or ("minComet" in thresholds and comet < thresholds["minComet"])
            or ("maxRtf" in thresholds and rtf > thresholds["maxRtf"])
            or ("minChunkedBleu" in thresholds and chunked["bleu"] < thresholds["minChunkedBleu"])
            or (
                "minChunkedChrfPp" in thresholds
                and chunked["chrfPp"] < thresholds["minChunkedChrfPp"]
            )
            or (
                "minChunkedComet" in thresholds and chunked["comet"] < thresholds["minChunkedComet"]
            )
        ):
            issues.append(
                issue(
                    f"translationPairs '{pair_key}' fails recorded thresholds in bench/ast/fleurs/results/{mid}.json"
                )
            )
    return issues


def validate_speech_accuracy(speech_data: dict[str, Any]) -> list[GuardrailIssue]:
    return [
        issue for model in speech_data.get("models", []) for issue in _speech_accuracy_issues(model)
    ]


def _speech_accuracy_issues(
    model: dict[str, Any], results_dir: Path = SPEECH_BENCH_RESULTS
) -> list[GuardrailIssue]:
    """Every speech model carries a grade the app can show, measured by ``bench/asr/fleurs``.

    Each number must equal the committed harness result for that model, so a figure nobody measured
    on the shipped export (a published one included) cannot reach a card.
    """
    mid = model.get("id", "unknown")

    def issue(message: str) -> GuardrailIssue:
        return GuardrailIssue("catalog/speech.yaml", f"Speech model '{mid}' {message}")

    accuracy = model.get("accuracy") or {}
    if not accuracy:
        return [issue("has no measured accuracy; run bench/asr/fleurs/run_all.sh")]
    issues: list[GuardrailIssue] = []
    unmeasured = sorted((set(model.get("languageCodes") or []) & FLEURS_LANGUAGES) - set(accuracy))
    if unmeasured:
        issues.append(issue(f"lists languages with no measured accuracy: {', '.join(unmeasured)}"))
    path = results_dir / f"{mid}.json"
    measured = json.loads(path.read_text())["languages"] if path.exists() else {}
    for language, error in accuracy.items():
        if measured.get(language, {}).get("errorPercent") != error:
            issues.append(
                issue(
                    f"accuracy.{language} {error} does not match bench/asr/fleurs/results/{mid}.json"
                )
            )
    return issues


def _experimental_issues(source: str, label: str, model: dict[str, Any]) -> list[GuardrailIssue]:
    # The badge is copy and ``experimental`` is the gate; Android hides on the flag alone, so
    # a card that says "Experimental" must be one the gate actually hides, and vice versa.
    issues: list[GuardrailIssue] = []
    experimental = bool(model.get("experimental"))
    if (str(model.get("badge", "")).strip().casefold() == "experimental") != experimental:
        issues.append(GuardrailIssue(source, f"{label} badge and experimental flag disagree"))
    if experimental and (model.get("retired") or model.get("deprecated")):
        issues.append(
            GuardrailIssue(source, f"{label} is experimental and also retired or deprecated")
        )
    return issues


def _card_copy_issues(source: str, label: str, model: dict[str, Any]) -> list[GuardrailIssue]:
    """``bestFor`` is a label under the name, ``description`` one or two sentences in the sheet."""
    issues: list[GuardrailIssue] = []
    best_for_text = str(model.get("bestFor", "")).strip()
    description_text = str(model.get("description", "")).strip()
    if best_for_text and best_for_text.casefold() == description_text.casefold():
        issues.append(GuardrailIssue(source, f"{label} repeats description as bestFor"))
    if best_for_text.endswith((".", "!", "?")):
        issues.append(GuardrailIssue(source, f"{label} bestFor ends with a full stop"))
    for field, text in (("bestFor", best_for_text), ("description", description_text)):
        claims = _speech_copy_claims(text)
        if claims:
            issues.append(
                GuardrailIssue(
                    source, f"{label} {field} uses unsupported wording: {', '.join(claims)}"
                )
            )
    if description_text:
        sentences = [part for part in re.split(r"(?<=[.!?])\s+", description_text) if part]
        if len(sentences) > 2:
            issues.append(
                GuardrailIssue(source, f"{label} description must be one or two sentences")
            )
    return issues


def _hugging_face_identity_issues(
    source: str, label: str, model: dict[str, Any]
) -> list[GuardrailIssue]:
    """A GGUF's download URL must name the pinned revision and the repository its provenance names."""
    issues: list[GuardrailIssue] = []
    rev = model.get("revision")
    hf_match = re.match(
        r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/", model.get("downloadUrl", "")
    )
    if not hf_match:
        return issues
    url_repo, url_rev = hf_match.group(1), hf_match.group(2)
    if rev and url_rev != rev:
        issues.append(
            GuardrailIssue(
                source,
                f"{label} download URL does not match Hugging Face revision ({url_rev} vs {rev})",
            )
        )
    provenance = model.get("provenance")
    if isinstance(provenance, dict):
        export_repo = provenance.get("exportRepository")
        export_rev = provenance.get("exportRevision")
        if url_repo != export_repo or url_rev != export_rev:
            issues.append(
                GuardrailIssue(
                    source,
                    f"{label} download URL does not match Hugging Face provenance ({url_repo}@{url_rev} vs {export_repo}@{export_rev})",
                )
            )
    return issues


def _greedy_decoding_issues(source: str, label: str, model: dict[str, Any]) -> list[GuardrailIssue]:
    if model.get("deterministicDecoding") is not True:
        return []
    if (
        model.get("topK") != 1
        or model.get("topP") != 1.0
        or model.get("temperature") != 0.0
        or model.get("repetitionPenalty") is not None
    ):
        return [
            GuardrailIssue(
                source,
                f"{label}: deterministicDecoding requires topK=1, topP=1.0, temperature=0.0, repetitionPenalty=None",
            )
        ]
    return []


def _validate_cleanup_presentation(models: list[dict[str, Any]]) -> list[GuardrailIssue]:
    """The same presentation rules as speech: unique names, distinct guidance, real replacements."""
    issues: list[GuardrailIssue] = []
    ids = {m.get("modelId") for m in models}
    seen_names: dict[str, str] = {}
    for model in models:
        mid = model.get("modelId", "unknown")
        name = str(model.get("displayName", "")).strip().casefold()
        if name and name in seen_names:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{mid}' reuses display name of '{seen_names[name]}'",
                )
            )
        elif name:
            seen_names[name] = mid
        best_for = str(model.get("bestFor", "")).strip().casefold()
        if best_for and best_for == str(model.get("description", "")).strip().casefold():
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml", f"Cleanup model '{mid}' repeats description as bestFor"
                )
            )
        replacement = model.get("replacementId")
        if replacement and replacement not in ids:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{mid}' replacementId '{replacement}' not found in catalogue",
                )
            )
    return issues


def validate_no_executable_payloads(
    speech_data: dict[str, Any],
    cleanup_data: dict[str, Any],
    diarization_data: dict[str, Any],
    releases_data: dict[str, dict[str, Any]] | None = None,
) -> list[GuardrailIssue]:
    """Ensure no model payload is an executable binary or script rejected by Android."""
    issues: list[GuardrailIssue] = []

    def _check(source: str, filename: str, entity_id: str) -> None:
        ext = Path(filename).suffix.lower()
        if ext in EXECUTABLE_PAYLOAD_EXTENSIONS:
            issues.append(
                GuardrailIssue(
                    source,
                    f"Entity '{entity_id}' references executable payload '{filename}' ({ext}) "
                    f"which is rejected by Android runtime guardrails",
                )
            )

    for model in speech_data.get("models", []):
        m_id = model.get("id", "unknown")
        for f in model.get("files", []):
            _check("catalog/speech.yaml", f.get("name", ""), m_id)

    prod = cleanup_data.get("production")
    if prod:
        m_id = prod.get("modelId", "production")
        url = prod.get("downloadUrl", "")
        if url:
            _check("catalog/cleanup.yaml", Path(url).name, m_id)

    for cand in cleanup_data.get("candidates", []):
        m_id = cand.get("modelId", "candidate")
        url = cand.get("downloadUrl", "")
        if url:
            _check("catalog/cleanup.yaml", Path(url).name, m_id)

    for model in diarization_data.get("models", []):
        role = model.get("role", "unknown")
        url = model.get("downloadUrl", "")
        if url:
            _check("catalog/diarization.yaml", Path(url).name, role)

    if releases_data:
        for rel_id, rel_data in releases_data.items():
            recovery = rel_data.get("recoveryAssets", {})
            for model in recovery.get("clearedModels", []):
                m_id = model.get("modelId", "unknown")
                for f in model.get("files", []):
                    _check(f"catalog/releases/{rel_id}.yaml", f.get("name", ""), m_id)

    return issues


def validate_release_safety(root: Path = ROOT) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []

    # Excluded directories
    excluded_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "fixtures",
    }

    for path in root.rglob("*"):
        if any(part in excluded_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue

        # Check binary extensions
        if path.suffix.lower() in BINARY_EXTENSIONS:
            issues.append(
                GuardrailIssue(
                    str(path.relative_to(root)),
                    f"Forbidden model binary file tracked in repo: {path.name}",
                )
            )

        # Check file size limit
        try:
            stat = path.stat()
            if stat.st_size > MAX_TRACKED_FILE_BYTES:
                issues.append(
                    GuardrailIssue(
                        str(path.relative_to(root)),
                        f"File exceeds maximum allowed size ({stat.st_size} > {MAX_TRACKED_FILE_BYTES} bytes)",
                    )
                )
        except OSError:
            pass

        # Check for accidentally committed secrets or tokens (only in non-code text/config files)
        if path.suffix in {".yaml", ".yml", ".json", ".md", ".txt", ".toml", ".env", ".key"}:
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
                pem_markers = [
                    "-----" + "BEGIN " + "PRIVATE KEY-----",
                    "-----" + "BEGIN " + "OPENSSH PRIVATE KEY-----",
                    "-----" + "BEGIN " + "EC PRIVATE KEY-----",
                    "-----" + "BEGIN " + "RSA PRIVATE KEY-----",
                ]
                if any(marker in content for marker in pem_markers):
                    issues.append(
                        GuardrailIssue(
                            str(path.relative_to(root)),
                            "Private signing key found in file! Private keys must only live in CI secrets.",
                        )
                    )
                # Detect HuggingFace user tokens: hf_ followed by 34 alphanumeric chars
                if re.search(r"\bhf_[A-Za-z0-9]{34}\b", content):
                    issues.append(
                        GuardrailIssue(
                            str(path.relative_to(root)),
                            "Potential Hugging Face authentication token found! Tokens must not be committed.",
                        )
                    )
                # Detect GitHub PATs: ghp_ followed by 36 alphanumeric chars
                if re.search(r"\bghp_[A-Za-z0-9]{36}\b", content):
                    issues.append(
                        GuardrailIssue(
                            str(path.relative_to(root)),
                            "Potential GitHub Personal Access Token found! Tokens must not be committed.",
                        )
                    )
            except (OSError, UnicodeDecodeError):
                continue

    return issues


def validate_redistribution_clearance(release_data: dict[str, Any]) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []
    recovery = release_data.get("recoveryAssets")
    if not recovery:
        return issues

    for item in recovery.get("clearedModels", []):
        model_id = item.get("modelId", "unknown")
        if not item.get("cleared"):
            issues.append(
                GuardrailIssue(
                    "recoveryAssets",
                    f"Model '{model_id}' is listed in recoveryAssets but cleared is false",
                )
            )
        lic = item.get("licenseId", "")
        if lic not in PERMISSIVE_LICENSES:
            issues.append(
                GuardrailIssue(
                    "recoveryAssets",
                    f"Model '{model_id}' license '{lic}' is not in redistribution-cleared permissive licenses ({', '.join(sorted(PERMISSIVE_LICENSES))})",
                )
            )

        for f in item.get("files", []):
            fname = f.get("name", "")
            sha = f.get("sha256", "")
            if not HEX64_RE.match(sha):
                issues.append(
                    GuardrailIssue(
                        "recoveryAssets",
                        f"Model '{model_id}' file '{fname}' invalid sha256: '{sha}'",
                    )
                )
            url = f.get("upstreamUrl", "")
            issues.extend(validate_download_url("recoveryAssets", url, f"{model_id}:{fname}"))

    return issues


def validate_release_snapshot_integrity(
    release_id: str,
    release_data: dict[str, Any],
    generated_dir: Path = GENERATED_DIR,
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []
    release_dir = generated_dir / "releases" / release_id
    for catalog_name, declared in release_data.get("catalogs", {}).items():
        filename = declared.get("filename")
        if not filename:
            issues.append(GuardrailIssue(catalog_name, "Release catalogue is missing filename"))
            continue
        snapshot = release_dir / str(filename)
        if not snapshot.is_file():
            issues.append(
                GuardrailIssue(catalog_name, f"Immutable release snapshot is missing: {snapshot}")
            )
            continue
        content = snapshot.read_bytes()
        actual_sha256 = hashlib.sha256(content).hexdigest()
        actual_size = len(content)
        if actual_sha256 != declared.get("sha256"):
            issues.append(
                GuardrailIssue(
                    catalog_name,
                    f"Immutable release snapshot digest changed for {filename}",
                )
            )
        if actual_size != declared.get("sizeBytes"):
            issues.append(
                GuardrailIssue(
                    catalog_name,
                    f"Immutable release snapshot size changed for {filename}",
                )
            )
    return issues


def validate_channel_and_release_pointers(
    channels_data: dict[str, Any],
    releases_dir: Path = RELEASES_DIR,
    generated_dir: Path = GENERATED_DIR,
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []

    channels = channels_data.get("channels", {})
    for chan_name in ["qa", "stable"]:
        chan = channels.get(chan_name)
        if not chan:
            issues.append(
                GuardrailIssue(
                    "catalog/channels.yaml", f"Missing channel pointer for '{chan_name}'"
                )
            )
            continue
        rel_id = chan.get("targetRelease")
        if not rel_id:
            issues.append(
                GuardrailIssue(
                    "catalog/channels.yaml", f"Channel '{chan_name}' missing targetRelease"
                )
            )
            continue

        rel_file = releases_dir / f"{rel_id}.yaml"
        if not rel_file.exists():
            issues.append(
                GuardrailIssue(
                    "catalog/channels.yaml",
                    f"Channel '{chan_name}' points to non-existent release definition: {rel_file}",
                )
            )

        seq = chan.get("sequence")
        if seq is None or not isinstance(seq, int) or seq < 1:
            issues.append(
                GuardrailIssue(
                    "catalog/channels.yaml",
                    f"Channel '{chan_name}' has invalid anti-rollback sequence '{seq}' (must be integer >= 1)",
                )
            )

        issued_at = chan.get("issuedAt")
        if not issued_at:
            issues.append(
                GuardrailIssue(
                    "catalog/channels.yaml",
                    f"Channel '{chan_name}' missing required 'issuedAt' timestamp",
                )
            )

        comp = chan.get("compatibility")
        if not comp or not isinstance(comp, dict):
            issues.append(
                GuardrailIssue(
                    "catalog/channels.yaml",
                    f"Channel '{chan_name}' missing required 'compatibility' metadata",
                )
            )
        else:
            api_level = comp.get("minAndroidApiLevel")
            if not isinstance(api_level, int) or api_level < 21:
                issues.append(
                    GuardrailIssue(
                        "catalog/channels.yaml",
                        f"Channel '{chan_name}' compatibility.minAndroidApiLevel must be integer >= 21, got '{api_level}'",
                    )
                )

            app_version = comp.get("minAppVersionCode")
            if not isinstance(app_version, int) or app_version < 1:
                issues.append(
                    GuardrailIssue(
                        "catalog/channels.yaml",
                        f"Channel '{chan_name}' compatibility.minAppVersionCode must be integer >= 1, got '{app_version}'",
                    )
                )

            schema_ver = comp.get("catalogsSchemaVersion")
            if not isinstance(schema_ver, int) or schema_ver < 1:
                issues.append(
                    GuardrailIssue(
                        "catalog/channels.yaml",
                        f"Channel '{chan_name}' compatibility.catalogsSchemaVersion must be integer >= 1, got '{schema_ver}'",
                    )
                )

            families = comp.get("supportedRuntimeFamilies")
            if not isinstance(families, list) or not families:
                issues.append(
                    GuardrailIssue(
                        "catalog/channels.yaml",
                        f"Channel '{chan_name}' compatibility.supportedRuntimeFamilies must be non-empty list",
                    )
                )
            else:
                unknown = set(families) - KNOWN_RUNTIME_FAMILIES
                if unknown:
                    issues.append(
                        GuardrailIssue(
                            "catalog/channels.yaml",
                            f"Channel '{chan_name}' contains unknown runtime families: {unknown} "
                            f"(known: {KNOWN_RUNTIME_FAMILIES})",
                        )
                    )

            configs = comp.get("supportedConfigFamilies")
            if not isinstance(configs, list) or not configs:
                issues.append(
                    GuardrailIssue(
                        "catalog/channels.yaml",
                        f"Channel '{chan_name}' compatibility.supportedConfigFamilies must be non-empty list",
                    )
                )
            else:
                unknown_cfg = set(configs) - KNOWN_CONFIG_FAMILIES
                if unknown_cfg:
                    issues.append(
                        GuardrailIssue(
                            "catalog/channels.yaml",
                            f"Channel '{chan_name}' contains unknown config families: {unknown_cfg} "
                            f"(known: {KNOWN_CONFIG_FAMILIES})",
                        )
                    )

    return issues


def validate_signatures(
    generated_dir: Path = GENERATED_DIR,
    public_key_path: Path = ROOT / "keys" / "release-signing.pub",
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []
    if not public_key_path.exists():
        issues.append(GuardrailIssue("keys/release-signing.pub", "Public key file not found"))
        return issues

    # Validate signatures on channels and releases
    for sig_file in generated_dir.rglob("*.sig"):
        target_name = sig_file.name[:-4] if sig_file.name.endswith(".sig") else sig_file.stem
        target_file = sig_file.with_name(target_name)
        if not target_file.exists():
            issues.append(
                GuardrailIssue(
                    str(sig_file.relative_to(ROOT)),
                    f"Orphaned signature file without target: {target_file.name}",
                )
            )
            continue

        ok, msg = verify_file(target_file, sig_file, public_key=public_key_path)
        if not ok:
            issues.append(
                GuardrailIssue(
                    str(sig_file.relative_to(ROOT)),
                    f"Signature verification failed for {target_file.name}: {msg}",
                )
            )

    return issues


def _is_safe_relative_path(path: str) -> bool:
    if not path or "\0" in path or "\\" in path or path.startswith(("/", "./")):
        return False
    parts = path.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def _is_safe_filename(name: str) -> bool:
    if not name or "\0" in name or "/" in name or "\\" in name:
        return False
    return name not in (".", "..")


# NPU builds are context binaries compiled for one Snapdragon chip by sherpa-onnx's own release job.
# Only an offline Parakeet TDT runs on the NPU through the app's sherpa-onnx bindings.
NPU_RELEASE_URL_RE = re.compile(
    r"^https://github\.com/k2-fsa/sherpa-onnx/releases/download/asr-models-qnn-binary-[0-9]+/([^/]+)$"
)
NPU_RUNTIMES = frozenset({"nemo_transducer"})


def _validate_npu_builds(model: dict[str, Any]) -> list[GuardrailIssue]:
    builds = model.get("npuBuilds") or []
    if not builds:
        return []
    mid = model.get("id", "unknown")
    issues: list[GuardrailIssue] = []
    runtime = model.get("sherpaConfig", {}).get("type")
    if runtime not in NPU_RUNTIMES or model.get("transcriptionMode", "SEGMENTED") != "SEGMENTED":
        issues.append(
            GuardrailIssue(
                "catalog/speech.yaml",
                f"Speech model '{mid}' lists NPU builds but only segmented {sorted(NPU_RUNTIMES)} models run on the NPU",
            )
        )
    seen_socs: set[str] = set()
    for build in builds:
        soc = build.get("soc", "")
        if soc in seen_socs:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml", f"Speech model '{mid}' lists NPU build {soc} twice"
                )
            )
        seen_socs.add(soc)
        match = NPU_RELEASE_URL_RE.match(build.get("downloadUrl", ""))
        if not match:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' NPU build {soc} must come from a sherpa-onnx asr-models-qnn-binary release",
                )
            )
        elif match.group(1) != f"{build.get('archiveRoot')}.tar.bz2":
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' NPU build {soc} archive name does not match its archiveRoot",
                )
            )
        elif f"-{soc}-" not in match.group(1):
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' NPU build {soc} points at an archive for another chip",
                )
            )
        if not HEX64_RE.match(build.get("sha256", "")):
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml", f"Speech model '{mid}' NPU build {soc} needs a sha256"
                )
            )
    return issues


def validate_model_configuration(
    speech_data: dict[str, Any],
    cleanup_data: dict[str, Any],
    diarization_data: dict[str, Any],
) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []

    for model in speech_data.get("models", []):
        issues.extend(_validate_npu_builds(model))

    # 1. Speech model configuration
    for model in speech_data.get("models", []):
        mid = model.get("id", "unknown")
        runtime = model.get("sherpaConfig", {}).get("type")
        family = model.get("family")
        files = model.get("files", [])

        # Runtime layout required files
        if runtime in REQUIRED_RUNTIME_FILES:
            file_names = {f.get("name") for f in files if "name" in f}
            missing = [req for req in REQUIRED_RUNTIME_FILES[runtime] if req not in file_names]
            if missing:
                issues.append(
                    GuardrailIssue(
                        "catalog/speech.yaml",
                        f"Speech model '{mid}' with runtime '{runtime}' is missing required files: {', '.join(missing)}",
                    )
                )

        # Family alignment
        if runtime in RUNTIME_TO_FAMILY and family != RUNTIME_TO_FAMILY[runtime]:
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' family '{family}' does not match expected family '{RUNTIME_TO_FAMILY[runtime]}' for runtime '{runtime}'",
                )
            )

        # CACHE_AWARE_ONLINE support
        if (
            model.get("transcriptionMode") != "CACHE_AWARE_ONLINE"
            and runtime in STREAMING_ONLY_RUNTIMES
        ):
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' with runtime '{runtime}' must use transcriptionMode CACHE_AWARE_ONLINE",
                )
            )
        if (
            model.get("transcriptionMode") == "CACHE_AWARE_ONLINE"
            and runtime not in STREAMING_RUNTIMES
        ):
            issues.append(
                GuardrailIssue(
                    "catalog/speech.yaml",
                    f"Speech model '{mid}' has transcriptionMode CACHE_AWARE_ONLINE which is not supported for runtime '{runtime}'",
                )
            )

        # Total size rounding up to diskMb
        if "diskMb" in model:
            total_bytes = sum(f.get("sizeBytes", 0) for f in files)
            expected_disk_mb = math.ceil(total_bytes / (1024 * 1024))
            if model["diskMb"] != expected_disk_mb:
                issues.append(
                    GuardrailIssue(
                        "catalog/speech.yaml",
                        f"Speech model '{mid}' diskMb {model['diskMb']} does not match expected {expected_disk_mb} MB (totalBytes={total_bytes})",
                    )
                )

        # File path safety and duplicate checks
        seen_names = set()
        for f in files:
            name = f.get("name", "")
            if not _is_safe_relative_path(name):
                issues.append(
                    GuardrailIssue(
                        "catalog/speech.yaml",
                        f"Speech model '{mid}' has unsafe install path '{name}'",
                    )
                )
            if name in seen_names:
                issues.append(
                    GuardrailIssue(
                        "catalog/speech.yaml",
                        f"Speech model '{mid}': Duplicate install path '{name}'",
                    )
                )
            seen_names.add(name)

        for f in files:
            expected = PUNCTUATION_FILE_SHA256.get(f.get("name", ""))
            if expected and f.get("sha256") != expected:
                issues.append(
                    GuardrailIssue(
                        "catalog/speech.yaml",
                        f"Speech model '{mid}' file '{f.get('name')}' is not k2-fsa's English punctuation model",
                    )
                )

        # Provenance matching Hugging Face artifacts
        provenance = model.get("provenance")
        if isinstance(provenance, dict):
            export_repo = provenance.get("exportRepository")
            export_rev = provenance.get("exportRevision")
            for f in files:
                url = f.get("downloadUrl", "")
                if f.get("name") in PUNCTUATION_FILE_SHA256:
                    continue
                hf_match = re.match(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/", url)
                if hf_match:
                    url_repo, url_rev = hf_match.group(1), hf_match.group(2)
                    if (export_repo and url_repo != export_repo) or (
                        export_rev and url_rev != export_rev
                    ):
                        issues.append(
                            GuardrailIssue(
                                "catalog/speech.yaml",
                                f"Speech model '{mid}' file '{f.get('name')}' download URL does not match Hugging Face provenance ({url_repo}@{url_rev} vs {export_repo}@{export_rev})",
                            )
                        )

    # 2. Cleanup model configuration
    cleanup_models: list[dict[str, Any]] = []
    prod_cleanup = cleanup_data.get("production")
    if isinstance(prod_cleanup, dict):
        cleanup_models.append(prod_cleanup)
    for cand in cleanup_data.get("candidates", []):
        if isinstance(cand, dict):
            cleanup_models.append(cand)

    issues.extend(_validate_cleanup_presentation(cleanup_models))

    seen_cleanup_ids = set()
    for cm in cleanup_models:
        cm_id = cm.get("modelId", "unknown")
        if cm_id in seen_cleanup_ids:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Duplicate cleanup model id '{cm_id}'",
                )
            )
        seen_cleanup_ids.add(cm_id)

        bundle_file = cm.get("bundleFileName", "")
        if not _is_safe_filename(bundle_file):
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{cm_id}' has unsafe install path '{bundle_file}'",
                )
            )

        issues.extend(
            _hugging_face_identity_issues("catalog/cleanup.yaml", f"Cleanup model '{cm_id}'", cm)
        )

        ctx_tokens = cm.get("contextTokens")
        max_out_tokens = cm.get("maxOutputTokens")
        if ctx_tokens is not None and max_out_tokens is not None and ctx_tokens <= max_out_tokens:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{cm_id}': contextTokens must exceed maxOutputTokens ({ctx_tokens} <= {max_out_tokens})",
                )
            )

        issues.extend(
            _greedy_decoding_issues("catalog/cleanup.yaml", f"Cleanup model '{cm_id}'", cm)
        )

    # 3. Diarization configuration
    diarization_models = diarization_data.get("models", [])
    roles = [m.get("role") for m in diarization_models]
    seg_count = roles.count("SEGMENTATION")
    emb_count = roles.count("EMBEDDING")
    if seg_count != 1:
        issues.append(
            GuardrailIssue(
                "catalog/diarization.yaml",
                f"Diarization catalog must have exactly one SEGMENTATION model, found {seg_count}",
            )
        )
    if emb_count != 1:
        issues.append(
            GuardrailIssue(
                "catalog/diarization.yaml",
                f"Diarization catalog must have exactly one EMBEDDING model, found {emb_count}",
            )
        )

    for dm in diarization_models:
        file_name = dm.get("fileName", "")
        if not _is_safe_filename(file_name):
            issues.append(
                GuardrailIssue(
                    "catalog/diarization.yaml",
                    f"Diarization model has unsafe install path '{file_name}'",
                )
            )

        src_repo = dm.get("sourceRepository")
        src_rev = dm.get("sourceRevision")
        url = dm.get("downloadUrl", "")
        hf_match = re.match(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/", url)
        if hf_match:
            url_repo, url_rev = hf_match.group(1), hf_match.group(2)
            if (src_repo and url_repo != src_repo) or (src_rev and url_rev != src_rev):
                issues.append(
                    GuardrailIssue(
                        "catalog/diarization.yaml",
                        f"Diarization model download URL does not match Hugging Face source identity ({url_repo}@{url_rev} vs {src_repo}@{src_rev})",
                    )
                )

    issues.extend(validate_model_versions(cleanup_data))
    return issues


def is_scribekey_owned(model: dict[str, Any]) -> bool:
    """ScribeKey publishes the model itself, on the scribekey Hugging Face namespace."""
    provenance = model.get("provenance") or {}
    return any(
        str(provenance.get(key, "")).startswith(SCRIBEKEY_HF_OWNER)
        for key in ("sourceModel", "exportRepository")
    )


def release_version_tag(version: str, file_name: str) -> str | None:
    """The `v<version>` tag a file name carries, or None. v1 shipped as `-v1-`, so `1.0` also matches `v1`."""
    forms = [version, version.removesuffix(".0")] if version.endswith(".0") else [version]
    return next((f"v{form}" for form in forms if f"-v{form}-" in file_name), None)


def validate_model_versions(cleanup_data: dict[str, Any]) -> list[GuardrailIssue]:
    """ScribeKey's own released models need a version that matches their file name; others may have one."""
    issues: list[GuardrailIssue] = []
    models = [cleanup_data["production"]] if cleanup_data.get("production") else []
    models.extend(cleanup_data.get("candidates", []))
    for model in models:
        mid = model.get("modelId", "unknown")
        owned = is_scribekey_owned(model)
        version = model.get("version")
        if version is None:
            if owned and not model.get("retired"):
                issues.append(
                    GuardrailIssue(
                        "catalog/cleanup.yaml", f"ScribeKey model '{mid}' needs a version"
                    )
                )
            continue
        if not isinstance(version, str) or not VERSION_RE.match(version):
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"Cleanup model '{mid}' version '{version}' is not like 1.1",
                )
            )
        elif owned and release_version_tag(version, str(model.get("bundleFileName", ""))) is None:
            issues.append(
                GuardrailIssue(
                    "catalog/cleanup.yaml",
                    f"ScribeKey model '{mid}' file name must carry -v{version}- to match its version",
                )
            )
    return issues


NOTES_SOURCE = "catalog/notes.yaml"
# shortcut: a fixed allowance for the system prompt, instructions and chat template around the
# transcript; measure the app's real prompt tokens per model if a model ever runs close to its context.
NOTES_PROMPT_HEADROOM_TOKENS = 1024


def validate_notes_catalog(notes_data: dict[str, Any]) -> list[GuardrailIssue]:
    """What the schema cannot say about a notes model: identity, pinning and limits that fit together."""
    issues: list[GuardrailIssue] = []
    seen_ids: set[str] = set()
    seen_names: dict[str, str] = {}
    for model in notes_data.get("models", []):
        mid = model.get("modelId", "unknown")
        label = f"Notes model '{mid}'"
        if mid in seen_ids:
            issues.append(GuardrailIssue(NOTES_SOURCE, f"Duplicate notes model id '{mid}'"))
        seen_ids.add(mid)
        name = str(model.get("displayName", "")).strip().casefold()
        if name in seen_names:
            issues.append(
                GuardrailIssue(NOTES_SOURCE, f"{label} reuses display name of '{seen_names[name]}'")
            )
        elif name:
            seen_names[name] = mid

        issues.extend(_single_file_model_issues(NOTES_SOURCE, label, model))
        issues.extend(_greedy_decoding_issues(NOTES_SOURCE, label, model))
        issues.extend(_notes_limit_issues(label, model))
    return issues


def _single_file_model_issues(
    source: str, label: str, model: dict[str, Any]
) -> list[GuardrailIssue]:
    """Pinning, integrity and card copy shared by every catalogue whose entry is one downloaded file."""
    issues: list[GuardrailIssue] = []
    mid = model.get("modelId", "unknown")
    if not HEX40_RE.match(str(model.get("revision", ""))):
        issues.append(
            GuardrailIssue(source, f"{label} revision must be a 40-character commit hash")
        )
    if not HEX64_RE.match(str(model.get("sha256", ""))):
        issues.append(
            GuardrailIssue(source, f"{label} invalid sha256: '{model.get('sha256', '')}'")
        )
    size = model.get("sizeBytes")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        issues.append(GuardrailIssue(source, f"{label} invalid sizeBytes: '{size}'"))
    download_url = str(model.get("downloadUrl", ""))
    if Path(download_url).suffix.lower() in EXECUTABLE_PAYLOAD_EXTENSIONS:
        issues.append(GuardrailIssue(source, f"{label} references an executable payload"))
    bundle = str(model.get("bundleFileName", ""))
    if not _is_safe_filename(bundle):
        issues.append(
            GuardrailIssue(
                source, f"{label} has unsafe install path '{model.get('bundleFileName')}'"
            )
        )
    elif download_url.rsplit("/", 1)[-1] != bundle:
        # The app installs under bundleFileName, so the URL must serve that file, not another one in the repo.
        issues.append(
            GuardrailIssue(
                source, f"{label} download URL does not end in bundleFileName '{bundle}'"
            )
        )
    for url in [download_url, *model.get("downloadUrls", [])]:
        issues.extend(validate_download_url(source, url, mid))
    issues.extend(_hugging_face_identity_issues(source, label, model))
    issues.extend(_experimental_issues(source, label, model))
    issues.extend(_card_copy_issues(source, label, model))
    return issues


def _notes_limit_issues(label: str, model: dict[str, Any]) -> list[GuardrailIssue]:
    issues: list[GuardrailIssue] = []
    limits = (
        "pieceTokens",
        "maxInputTokens",
        "maxOutputTokens",
        "contextTokens",
        "maxAskPassages",
        "askPassageTokens",
    )
    for field in limits:
        value = model.get(field)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            issues.append(
                GuardrailIssue(NOTES_SOURCE, f"{label} {field} must be a positive integer")
            )
    if issues:
        return issues
    piece = model.get("pieceTokens", 0)
    output = model.get("maxOutputTokens", 0)
    context = model.get("contextTokens", 0)
    if model.get("maxInputTokens", 0) < piece:
        issues.append(
            GuardrailIssue(NOTES_SOURCE, f"{label} maxInputTokens is smaller than pieceTokens")
        )
    if piece + output + NOTES_PROMPT_HEADROOM_TOKENS > context:
        issues.append(
            GuardrailIssue(
                NOTES_SOURCE,
                f"{label} pieceTokens + maxOutputTokens + {NOTES_PROMPT_HEADROOM_TOKENS} prompt tokens "
                f"exceed contextTokens ({piece} + {output} + {NOTES_PROMPT_HEADROOM_TOKENS} > {context})",
            )
        )
    if "ask" in model.get("capabilities", []):
        passages, passage_tokens = model.get("maxAskPassages"), model.get("askPassageTokens")
        if passages is None or passage_tokens is None:
            issues.append(
                GuardrailIssue(
                    NOTES_SOURCE, f"{label} offers ask without maxAskPassages and askPassageTokens"
                )
            )
        elif passages * passage_tokens + output + NOTES_PROMPT_HEADROOM_TOKENS > context:
            issues.append(
                GuardrailIssue(
                    NOTES_SOURCE,
                    f"{label} maxAskPassages x askPassageTokens + maxOutputTokens + prompt exceed contextTokens",
                )
            )
    return issues


SEARCH_SOURCE = "catalog/search.yaml"
SEARCH_RUNTIME_FAMILY = "litert-lm"


PHOTO_TEXT_ROLES = ("DETECTION", "RECOGNITION", "ORIENTATION")


def validate_photo_text_catalog(data: dict[str, Any], root: Path) -> list[GuardrailIssue]:
    """Each file is pinned to its upstream commit, and the dictionary is the recogniser's own."""
    source = "catalog/photo_text.yaml"
    problems: list[str] = []
    issues: list[GuardrailIssue] = []

    models = data["models"]
    if sorted(model["role"] for model in models) != sorted(PHOTO_TEXT_ROLES):
        problems.append(f"Photo text needs exactly one model for each of {PHOTO_TEXT_ROLES}")
    names = [model["fileName"] for model in models]
    if len(set(names)) != len(names):
        problems.append("Photo text models must have different file names")
    if len({model["sha256"] for model in models}) != len(models):
        problems.append("Photo text models must be different files")

    for model in models:
        role = model["role"]
        if not _is_safe_filename(model["fileName"]):
            problems.append(
                f"Photo text model '{role}' has unsafe install path '{model['fileName']}'"
            )
        if not model["fileName"].endswith(".onnx"):
            problems.append(f"Photo text model '{role}' is not an .onnx file")
        if model["licenseId"] not in PERMISSIVE_LICENSES:
            problems.append(
                f"Photo text model '{role}' licence '{model['licenseId']}' is not permissive"
            )
        upstream = (
            f"https://huggingface.co/{model['sourceRepository']}/resolve/{model['sourceRevision']}/"
        )
        urls = [model["downloadUrl"], *model.get("downloadUrls", [])]
        if not any(url.startswith(upstream) for url in urls):
            problems.append(f"Photo text model '{role}' has no download from {upstream}")
        for url in urls:
            issues.extend(validate_download_url(source, url, role))

    dictionary = data["dictionary"]
    path = root / dictionary["path"]
    if not path.is_file():
        problems.append(f"Dictionary {dictionary['path']} is missing")
    else:
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != dictionary["sha256"]:
            problems.append(f"Dictionary {dictionary['path']} does not match its sha256")
        if content.count(b"\n") != dictionary["entries"]:
            problems.append(f"Dictionary {dictionary['path']} does not have its declared entries")
        # A new recogniser brings its own characters, so SOURCE must name the pinned one.
        origin = path.with_name("SOURCE")
        recorded = origin.read_text(encoding="utf-8") if origin.is_file() else ""
        for model in models:
            pinned = f"{model['sourceRepository']}@{model['sourceRevision']}/"
            if model["role"] == "RECOGNITION" and not recorded.startswith(pinned):
                problems.append(f"Dictionary {dictionary['path']} was not taken from {pinned}")

    return issues + [GuardrailIssue(source, problem) for problem in problems]


VOICE_ISOLATION_ROLES = ("ENROLL", "CHUNK")
VOICE_ISOLATION_COPY_RE = re.compile(
    r"https://huggingface\.co/scribekey/sherpa-onnx-voxlock-int8/resolve/([0-9a-f]{40})/([^/]+)"
)


def validate_voice_isolation_catalog(data: dict[str, Any]) -> list[GuardrailIssue]:
    """Both files download from one commit of ScribeKey's own copy, or neither downloads yet."""
    problems: list[str] = []
    models = data["models"]
    if sorted(model["role"] for model in models) != sorted(VOICE_ISOLATION_ROLES):
        problems.append(
            f"Voice isolation needs exactly one model for each of {VOICE_ISOLATION_ROLES}"
        )
    if len({model["sha256"] for model in models}) != len(models):
        problems.append("Voice isolation models must be different files")

    commits: set[str | None] = set()
    for model in models:
        role, name, url = model["role"], model["fileName"], model["downloadUrl"]
        if not _is_safe_filename(name) or not name.endswith(".onnx"):
            problems.append(f"Voice isolation model '{role}' has unsafe install path '{name}'")
        if model["licenseId"] not in PERMISSIVE_LICENSES:
            problems.append(
                f"Voice isolation model '{role}' licence '{model['licenseId']}' is not permissive"
            )
        copy = VOICE_ISOLATION_COPY_RE.fullmatch(url) if url is not None else None
        commits.add(copy.group(1) if copy else None)
        if url is not None and (copy is None or copy.group(2) != name):
            problems.append(
                f"Voice isolation model '{role}' must download {name} from a pinned commit of "
                f"ScribeKey's copy, got {url}"
            )
    if len(commits) != 1:
        problems.append(
            "Voice isolation models must both come from one commit, or neither download"
        )

    return [GuardrailIssue("catalog/voice_isolation.yaml", problem) for problem in problems]


def validate_search_catalog(search_data: dict[str, Any]) -> list[GuardrailIssue]:
    """What the schema cannot say about a search model: identity, pinning and the runtime that loads it."""
    issues: list[GuardrailIssue] = []
    seen_ids: set[str] = set()
    seen_names: dict[str, str] = {}
    for model in search_data.get("models", []):
        mid = model.get("modelId", "unknown")
        label = f"Search model '{mid}'"
        if mid in seen_ids:
            issues.append(GuardrailIssue(SEARCH_SOURCE, f"Duplicate search model id '{mid}'"))
        seen_ids.add(mid)
        name = str(model.get("displayName", "")).strip().casefold()
        if name in seen_names:
            issues.append(
                GuardrailIssue(
                    SEARCH_SOURCE, f"{label} reuses display name of '{seen_names[name]}'"
                )
            )
        elif name:
            seen_names[name] = mid

        if not str(model.get("bundleFileName", "")).endswith(".litertlm"):
            issues.append(
                GuardrailIssue(SEARCH_SOURCE, f"{label} bundleFileName is not a .litertlm file")
            )
        family = model.get("runtimeFamily")
        if family not in KNOWN_RUNTIME_FAMILIES:
            issues.append(
                GuardrailIssue(SEARCH_SOURCE, f"{label} has unknown runtime family '{family}'")
            )
        elif family != SEARCH_RUNTIME_FAMILY:
            issues.append(
                GuardrailIssue(
                    SEARCH_SOURCE, f"{label} must use runtime family '{SEARCH_RUNTIME_FAMILY}'"
                )
            )
        issues.extend(_single_file_model_issues(SEARCH_SOURCE, label, model))
    return issues


@dataclass(frozen=True)
class CloudTiersDriftReport:
    channel: str
    release_id: str
    unpromoted_retired: tuple[tuple[str, str], ...]
    has_other_drift: bool

    @property
    def has_unpromoted_retirements(self) -> bool:
        return bool(self.unpromoted_retired)


def _retired_pairs(tiers_payload: dict[str, Any]) -> set[tuple[str, str]]:
    retired = tiers_payload.get("retired")
    if not isinstance(retired, dict):
        return set()
    pairs: set[tuple[str, str]] = set()
    for provider, models in retired.items():
        if not isinstance(provider, str) or not isinstance(models, list):
            continue
        provider_key = provider.strip().lower()
        for model in models:
            if isinstance(model, str) and model.strip():
                pairs.add((provider_key, model.strip()))
    return pairs


def check_cloud_tiers_channel_drift(
    root: Path = ROOT,
    channel: str = "stable",
) -> CloudTiersDriftReport:
    """Compare generated/cloud_model_tiers.json against the cloudTiers release pinned by channel."""
    generated_tiers_path = root / "generated" / "cloud_model_tiers.json"
    channel_manifest_path = root / "generated" / "channels" / f"{channel}.json"
    if not generated_tiers_path.is_file():
        raise FileNotFoundError(f"Generated cloud tiers file not found: {generated_tiers_path}")
    if not channel_manifest_path.is_file():
        raise FileNotFoundError(f"Channel manifest not found: {channel_manifest_path}")

    channel_manifest = json.loads(channel_manifest_path.read_text(encoding="utf-8"))
    release_id = str(channel_manifest.get("releaseId", ""))
    catalogs = channel_manifest["catalogs"]
    pinned_text = None
    pinned_data = {}
    if "cloudTiers" in catalogs:
        cloud_tiers_ref = catalogs["cloudTiers"]
        if not isinstance(cloud_tiers_ref, dict) or not cloud_tiers_ref.get("path"):
            raise ValueError(f"Channel '{channel}' manifest has an invalid cloudTiers reference")
        pinned_tiers_path = (channel_manifest_path.parent / cloud_tiers_ref["path"]).resolve()
        if not pinned_tiers_path.is_file():
            raise FileNotFoundError(
                f"Pinned cloudTiers release file for channel '{channel}' not found: {pinned_tiers_path}"
            )
        pinned_text = pinned_tiers_path.read_text(encoding="utf-8")
        pinned_data = json.loads(pinned_text)

    generated_text = generated_tiers_path.read_text(encoding="utf-8")
    generated_data = json.loads(generated_text)
    unpromoted = tuple(sorted(_retired_pairs(generated_data) - _retired_pairs(pinned_data)))
    return CloudTiersDriftReport(
        channel=channel,
        release_id=release_id,
        unpromoted_retired=unpromoted,
        has_other_drift=generated_text != pinned_text and not unpromoted,
    )
