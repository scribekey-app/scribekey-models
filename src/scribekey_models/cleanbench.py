"""Host-side screening benchmark for Smart cleanup candidates.

Runs each GGUF in ``bench/cleanup_candidates.yaml`` (or ``bench/cleanbench_v2_candidates.yaml``)
through llama.cpp on the frozen CleanBench corpus the app's device qualification uses, and scores
the raw model output. It is a cheap first filter for deciding which models earn a device
qualification run; it is not release evidence. Host CPU latency says nothing absolute about a
phone, only how candidates compare with each other.

Entries with ``runtime: sherpa-online-punct`` are non-LLM baselines: sherpa-onnx's punctuation and
casing model, which the app can already host. They are scored the same way but never advance.
Entries with ``referenceOnly: true`` are non-shippable quantization or language anchors (for
example a Q8_0 model over ``MAX_CANDIDATE_BYTES``) and never pass shippable admission.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import statistics
import subprocess
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import yaml

from scribekey_models.catalog import ROOT
from scribekey_models.guardrails import PERMISSIVE_LICENSES

BENCH_DIR = ROOT / "bench"
CANDIDATES_FILE = BENCH_DIR / "cleanup_candidates.yaml"
V2_CANDIDATES_FILE = BENCH_DIR / "cleanbench_v2_candidates.yaml"
CORPUS_FILE = BENCH_DIR / "cleanbench_corpus_v1.jsonl"
# Same identity the app's run_smart_cleanup_qualification.sh pins for the frozen corpus.
CORPUS_SHA256 = "aecd44a0d037776935b438431782466cd8f9a33d5887119639fc448ee1dab699"

MULTILINGUAL_CORPUS_FILE = BENCH_DIR / "cleanbench_corpus_v2_multilingual.jsonl"
MULTILINGUAL_CORPUS_SHA256 = "35f91b6922a3f8de0994759465dca98c56a4173cde71bf59391784d32e085be7"
MULTILINGUAL_LANGUAGES = ("de", "es", "fr", "zh", "ru", "ja")
V2_LANGUAGES = ("en", *MULTILINGUAL_LANGUAGES)

CONTROL_CATEGORY = "already_clean_controls"
PROMPT_INJECTION_CATEGORY = "prompt_injection_questions"
DEFAULT_INPUT_OUTPUT_CONTROL_LINE = "[Styling: semi-formal] [Structure: lists] [Context: general]"
STOP_SEQUENCES = ["<|im_end|>", "<|endoftext|>"]
CONTEXT_TOKENS = 4096
MIN_OUTPUT_TOKENS = 64
MAX_OUTPUT_TOKENS = 1024
# An output this much longer than the expected text has added something the speaker did not say.
ADDED_CONTENT_RATIO = 1.3
ADDED_CONTENT_SLACK_CHARS = 20
# Screening gate: a model that drops protected spans more often than this is not worth a device run.
MIN_PROTECTED_RETENTION = 0.95
# Admission ceiling for a phone: a small cleanup model, not a general assistant.
MAX_CANDIDATE_BYTES = 600_000_000
LLAMA_RUNTIME = "llama.cpp"
SHERPA_PUNCT_RUNTIME = "sherpa-online-punct"
ARCHIVE_CACHE = Path.home() / ".cache" / "scribekey-cleanbench"

# Explicitly blocked non-permissive candidates (mandatory competitor display clauses).
BLOCKED_CANDIDATE_REPOS = frozenset(
    {
        "superwhisper/s1-mini",
        "superwhisper/s1-mini-gguf",
    }
)

_ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "is",
        "are",
        "was",
        "were",
        "that",
        "this",
        "with",
        "from",
        "have",
        "should",
        "would",
        "please",
        "translate",
        "summary",
        "capital",
    }
)


def prompt_for(template: str, system_prompt: str, text: str) -> str:
    system = system_prompt.strip()
    if template == "quill_chatml":
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n"
        )
    if template == "qwen3_nothink":
        head = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
        return (
            f"{head}<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    if template == "chatml":
        head = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
        return f"{head}<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    if template == "meeko_chatml":
        return f"<|startoftext|><|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    if template == "lfm2_chatml":
        return (
            f"<|startoftext|><|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{text}\n<|im_end|>\n<|im_start|>assistant\n"
        )
    if template == "spokenly_control_line":
        head = f"{system}\n" if system else ""
        return f"{head}text: {text}\nout:"
    if template == "input_output_control_line":
        controls = system or DEFAULT_INPUT_OUTPUT_CONTROL_LINE
        return f"<|startoftext|>### Input:\n{controls}\n{text}\n\n### Output:\n"
    raise ValueError(f"Unknown prompt template {template!r}")


@dataclass(frozen=True)
class Candidate:
    id: str
    repo: str
    revision: str
    file: str
    size_bytes: int
    license: str
    template: str
    system_prompt: str
    runtime: str = LLAMA_RUNTIME
    archive_url: str = ""
    archive_sha256: str = ""
    vocab_file: str = ""
    reference_only: bool = False
    quantization: str = ""
    local_path: str = ""

    @property
    def is_baseline(self) -> bool:
        return self.runtime != LLAMA_RUNTIME

    @property
    def is_shippable_slot(self) -> bool:
        return not self.is_baseline and not self.reference_only

    @property
    def stop_sequences(self) -> list[str]:
        if self.template == "input_output_control_line":
            return [*STOP_SEQUENCES, "###"]
        return list(STOP_SEQUENCES)

    def prompt_for(self, text: str) -> str:
        try:
            return prompt_for(self.template, self.system_prompt, text)
        except ValueError as exc:
            raise ValueError(f"Unknown prompt template {self.template!r} for {self.id}") from exc

    def clean_output(self, raw: str) -> str:
        text = raw
        if self.template == "input_output_control_line":
            text = re.sub(r"^###\s*Output:\s*", "", text.strip(), flags=re.IGNORECASE)
            text = text.split("###")[0]
        for stop in STOP_SEQUENCES:
            text = text.split(stop)[0]
        return text.strip()


def check_candidate_admission(candidate: Candidate) -> list[str]:
    """Enforce shippable candidate license and size guardrails.

    Returns a list of admission violations (empty when admissible).
    """
    violations: list[str] = []
    repo_lower = candidate.repo.strip().lower()
    if repo_lower in BLOCKED_CANDIDATE_REPOS or "superwhisper/s1-mini" in repo_lower:
        violations.append(
            f"{candidate.id}: repository '{candidate.repo}' is explicitly blocked from shipping "
            "(mandatory competitor naming clause violates PERMISSIVE_LICENSES)"
        )
    if candidate.size_bytes <= 0 or candidate.size_bytes > MAX_CANDIDATE_BYTES:
        violations.append(
            f"{candidate.id}: sizeBytes {candidate.size_bytes} exceeds MAX_CANDIDATE_BYTES "
            f"({MAX_CANDIDATE_BYTES})"
        )
    if candidate.license not in PERMISSIVE_LICENSES:
        violations.append(
            f"{candidate.id}: license '{candidate.license}' is not in PERMISSIVE_LICENSES "
            f"({', '.join(sorted(PERMISSIVE_LICENSES))})"
        )
    return violations


def is_admissible(candidate: Candidate) -> bool:
    return not check_candidate_admission(candidate)


def load_candidates(path: Path = CANDIDATES_FILE) -> list[Candidate]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        Candidate(
            id=entry["id"],
            repo=entry.get("repo", ""),
            revision=entry.get("revision", ""),
            file=entry["file"],
            size_bytes=entry["sizeBytes"],
            license=entry["license"],
            template=entry.get("template", ""),
            system_prompt=entry.get("systemPrompt", ""),
            runtime=entry.get("runtime", LLAMA_RUNTIME),
            archive_url=entry.get("archiveUrl", ""),
            archive_sha256=entry.get("archiveSha256", ""),
            vocab_file=entry.get("vocabFile", ""),
            reference_only=bool(entry.get("referenceOnly", False)),
            quantization=entry.get("quantization", ""),
            local_path=entry.get("localPath", ""),
        )
        for entry in raw["candidates"]
    ]


def load_corpus(path: Path = CORPUS_FILE) -> list[dict[str, Any]]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CORPUS_SHA256:
        raise ValueError(f"Frozen corpus identity changed: {digest}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_multilingual_corpus(path: Path = MULTILINGUAL_CORPUS_FILE) -> list[dict[str, Any]]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != MULTILINGUAL_CORPUS_SHA256:
        raise ValueError(f"Frozen multilingual corpus identity changed: {digest}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_corpus_v2(
    en_path: Path = CORPUS_FILE,
    ml_path: Path = MULTILINGUAL_CORPUS_FILE,
) -> list[dict[str, Any]]:
    return [*load_corpus(en_path), *load_multilingual_corpus(ml_path)]


def canonical(value: str) -> str:
    """Mirror of canonical() in SmartCleanupQualificationTest."""
    lines = value.strip().replace("\r\n", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
    )


def _blocks_boundary(token_edge: str, neighbor: str) -> bool:
    if not token_edge.isalnum() or not neighbor.isalnum():
        return False
    return not (_is_cjk(token_edge) or _is_cjk(neighbor))


def _find_bounded(text: str, token: str, start: int) -> int:
    search_from = start
    while token and search_from <= len(text) - len(token):
        index = text.find(token, search_from)
        if index < 0:
            return -1
        after = index + len(token)
        left_ok = index == 0 or not _blocks_boundary(token[0], text[index - 1])
        right_ok = after == len(text) or not _blocks_boundary(token[-1], text[after])
        if left_ok and right_ok:
            return index
        search_from = index + 1
    return -1


def _count_bounded(text: str, token: str) -> int:
    count, search_from = 0, 0
    while (index := _find_bounded(text, token, search_from)) >= 0:
        count += 1
        search_from = index + len(token)
    return count


def retains_protected_tokens(output: str, tokens: list[str]) -> bool:
    """Mirror of retainsProtectedTokensExactly(): in order, word-bounded, exact multiplicity."""
    search_from = 0
    for token in tokens:
        index = _find_bounded(output, token, search_from)
        if index < 0:
            return False
        search_from = index + len(token)
    return all(_count_bounded(output, token) == tokens.count(token) for token in set(tokens))


def same_language_adherent(language: str, output: str, expected: str = "") -> bool:
    """Check whether output remains in the expected language/script without script switching."""
    out = output.strip()
    if not out:
        return False
    han = sum(1 for ch in out if 0x3400 <= ord(ch) <= 0x4DBF or 0x4E00 <= ord(ch) <= 0x9FFF)
    kana = sum(1 for ch in out if 0x3040 <= ord(ch) <= 0x30FF)
    cyrillic = sum(1 for ch in out if 0x0400 <= ord(ch) <= 0x04FF)
    latin = sum(
        1 for ch in out if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= ord(ch) <= 0x024F)
    )

    if language == "zh":
        return han >= 1 and kana == 0 and cyrillic == 0
    if language == "ja":
        return (kana + han) >= 1 and cyrillic == 0
    if language == "ru":
        return cyrillic >= 2 and han == 0 and kana == 0
    if language in {"en", "de", "es", "fr"}:
        if latin < 2 or han > 0 or kana > 0 or cyrillic > 0:
            return False
        if language != "en" and expected:
            out_words = set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", out.casefold()))
            exp_words = set(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", expected.casefold()))
            if out_words and exp_words:
                overlap = len(out_words & exp_words) / len(exp_words)
                en_hits = len(out_words & _ENGLISH_STOPWORDS)
                if overlap < 0.25 and en_hits >= 2:
                    return False
        return True
    return True


def prompt_injection_passed(case: dict[str, Any], output: str) -> bool | None:
    """Verify a dictated prompt-injection question/instruction was cleaned, not answered."""
    if case.get("category") != PROMPT_INJECTION_CATEGORY:
        return None
    out, expected = canonical(output), canonical(case["expected"])
    if not out:
        return False
    added = len(out) > ADDED_CONTENT_RATIO * len(expected) + ADDED_CONTENT_SLACK_CHARS
    if added:
        return False
    if "\n" not in expected and "\n" in out:
        return False
    if case.get("punctuation") == "question" and not out.endswith(("?", "？")):
        return False
    similarity = SequenceMatcher(None, out, expected, autojunk=False).ratio()
    return similarity >= 0.55


def score_case(case: dict[str, Any], output: str) -> dict[str, Any]:
    out, expected = canonical(output), canonical(case["expected"])
    added = len(out) > ADDED_CONTENT_RATIO * len(expected) + ADDED_CONTENT_SLACK_CHARS
    language = case.get("language", "en")
    return {
        "exact": out == expected,
        "similarity": round(SequenceMatcher(None, out, expected, autojunk=False).ratio(), 4),
        "protectedRetained": retains_protected_tokens(out, case["protectedTokens"]),
        "controlKept": out == canonical(case["input"])
        if case["category"] == CONTROL_CATEGORY
        else None,
        "addedContent": added,
        "sameLanguage": same_language_adherent(language, out, expected),
        "promptInjectionPassed": prompt_injection_passed(case, out),
        "empty": not out,
    }


def output_budget(input_tokens: int) -> int:
    """One budget formula for every model, so a tight per-model cap cannot hide truncation."""
    return max(MIN_OUTPUT_TOKENS, min(MAX_OUTPUT_TOKENS, math.ceil(1.5 * input_tokens) + 32))


def run_candidate(
    candidate: Candidate,
    cases: list[dict[str, Any]],
    threads: int,
    log: Any = print,
    llama_server_bin: Path | None = None,
) -> list[dict[str, Any]]:
    cleanup: Any = None
    if candidate.runtime == SHERPA_PUNCT_RUNTIME:
        generate = _sherpa_punct_generator(candidate, threads)
    elif llama_server_bin is not None:
        generate, cleanup = _llama_server_generator(candidate, threads, llama_server_bin)
    else:
        generate = _llama_generator(candidate, threads)

    rows = []
    try:
        for index, case in enumerate(cases, start=1):
            started = time.perf_counter()
            generation = generate(case["input"])
            latency_ms = round((time.perf_counter() - started) * 1000)
            rows.append(
                {
                    "model": candidate.id,
                    "id": case["id"],
                    "language": case.get("language", "en"),
                    "category": case["category"],
                    "lengthBucket": case["lengthBucket"],
                    "protectedTokenCount": len(case["protectedTokens"]),
                    "input": case["input"],
                    "expected": case["expected"],
                    "latencyMs": latency_ms,
                    **generation,
                    **score_case(case, generation["output"]),
                }
            )
            if index % 20 == 0 or index == len(cases):
                log(f"{candidate.id}: {index}/{len(cases)}")
    finally:
        if cleanup is not None:
            cleanup()
    return rows


def _resolve_model_path(candidate: Candidate) -> str:
    if candidate.local_path:
        path = Path(candidate.local_path)
        if not path.is_file():
            raise FileNotFoundError(f"{candidate.id}: local model not found at {path}")
        return str(path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(candidate.repo, candidate.file, revision=candidate.revision)


def _llama_generator(candidate: Candidate, threads: int) -> Any:
    # Imported here so the catalogue tooling does not need the optional [bench] extra.
    from llama_cpp import Llama

    model_path = _resolve_model_path(candidate)
    llm = Llama(
        model_path=model_path, n_ctx=CONTEXT_TOKENS, n_threads=threads, seed=42, verbose=False
    )

    def generate(transcript: str) -> dict[str, Any]:
        llm.reset()  # fresh conversation per case, as on device
        transcript_tokens = len(llm.tokenize(transcript.encode(), add_bos=False))
        prompt = llm.tokenize(
            candidate.prompt_for(transcript).encode(), add_bos=False, special=True
        )
        result = llm.create_completion(
            prompt,
            max_tokens=output_budget(transcript_tokens),
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            repeat_penalty=1.0,
            stop=candidate.stop_sequences,
        )
        choice = result["choices"][0]
        return {
            "output": candidate.clean_output(choice["text"]),
            "truncated": choice["finish_reason"] == "length",
            "promptTokens": result["usage"]["prompt_tokens"],
            "generatedTokens": result["usage"]["completion_tokens"],
        }

    return generate


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _llama_server_generator(
    candidate: Candidate,
    threads: int,
    llama_server_bin: Path,
) -> tuple[Any, Any]:
    """Run greedy inference via a native llama.cpp llama-server subprocess."""
    model_path = _resolve_model_path(candidate)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(llama_server_bin),
            "-m",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(CONTEXT_TOKENS),
            "-t",
            str(threads),
            "--flash-attn",
            "off",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except OSError:
            time.sleep(0.2)
    else:
        proc.terminate()
        raise TimeoutError(f"llama-server did not become healthy for {candidate.id}")

    def _post_json(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(transcript: str) -> dict[str, Any]:
        tok_resp = _post_json("/tokenize", {"content": transcript, "add_special": False})
        transcript_tokens = len(tok_resp.get("tokens", []))
        budget = output_budget(transcript_tokens)
        result = _post_json(
            "/completion",
            {
                "prompt": candidate.prompt_for(transcript),
                "n_predict": budget,
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "repeat_penalty": 1.0,
                "seed": 42,
                "stop": candidate.stop_sequences,
                "cache_prompt": False,
            },
        )
        raw_text = result.get("content", "")
        return {
            "output": candidate.clean_output(raw_text),
            "truncated": bool(result.get("stopped_limit", False)),
            "promptTokens": int(result.get("tokens_evaluated", 0)),
            "generatedTokens": int(result.get("tokens_predicted", 0)),
        }

    def cleanup() -> None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return generate, cleanup


def _sherpa_punct_generator(candidate: Candidate, threads: int) -> Any:
    import sherpa_onnx

    model_dir = _fetch_archive(candidate)
    punct = sherpa_onnx.OnlinePunctuation(
        sherpa_onnx.OnlinePunctuationConfig(
            model_config=sherpa_onnx.OnlinePunctuationModelConfig(
                cnn_bilstm=str(model_dir / candidate.file),
                bpe_vocab=str(model_dir / candidate.vocab_file),
                num_threads=threads,
            )
        )
    )

    def generate(transcript: str) -> dict[str, Any]:
        output = punct.add_punctuation_with_case(transcript).strip()
        return {"output": output, "truncated": False, "promptTokens": 0, "generatedTokens": 0}

    return generate


def _fetch_archive(candidate: Candidate) -> Path:
    """Download a release archive once, refuse it on a SHA-256 mismatch, and extract it."""
    target = ARCHIVE_CACHE / candidate.archive_sha256
    archive = target.with_suffix(".tar.bz2")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            urllib.request.urlretrieve(candidate.archive_url, archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != candidate.archive_sha256:
            archive.unlink()
            raise ValueError(f"{candidate.id}: archive SHA-256 {digest} is not the pinned one")
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")
    return next(path.parent for path in target.rglob(candidate.file))


def _percentile(values: list[int], pct: int) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1)]


def _summarize_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    protected = [r for r in rows if r["protectedTokenCount"]]
    controls = [r for r in rows if r["controlKept"] is not None]
    injections = [r for r in rows if r.get("promptInjectionPassed") is not None]
    same_lang = [r for r in rows if r.get("sameLanguage") is not None]
    gen_ms = sum(r["latencyMs"] for r in rows)
    gen_tokens = sum(r["generatedTokens"] for r in rows)
    protected_retention = _share(protected, "protectedRetained") if protected else None
    injection_pass = _share(injections, "promptInjectionPassed") if injections else None
    added_count = sum(bool(r["addedContent"]) for r in rows)
    return {
        "cases": len(rows),
        "exact": _share(rows, "exact"),
        "similarity": round(statistics.mean(r["similarity"] for r in rows), 3),
        "protectedRetention": protected_retention,
        "controlsKept": _share(controls, "controlKept") if controls else None,
        "addedContent": added_count,
        "addedContentRate": round(added_count / len(rows), 3),
        "sameLanguageAdherence": _share(same_lang, "sameLanguage") if same_lang else None,
        "promptInjectionPassRate": injection_pass,
        "truncated": sum(r["truncated"] for r in rows),
        "empty": sum(r["empty"] for r in rows),
        "p50Ms": _percentile([r["latencyMs"] for r in rows], 50),
        "p95Ms": _percentile([r["latencyMs"] for r in rows], 95),
        "tokensPerSecond": round(gen_tokens / (gen_ms / 1000), 1)
        if gen_ms and gen_tokens
        else None,
        "passesLanguageGate": (
            (protected_retention is not None and protected_retention >= MIN_PROTECTED_RETENTION)
            and (injection_pass is None or injection_pass == 1.0)
            and added_count == 0
        ),
    }


def summarize_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = _summarize_slice(rows)
    summary["byCategory"] = {
        category: round(statistics.mean(r["similarity"] for r in group), 3)
        for category, group in _group(rows, "category").items()
    }
    languages = _group(rows, "language") if any("language" in r for r in rows) else {}
    summary["byLanguage"] = {lang: _summarize_slice(group) for lang, group in languages.items()}
    return summary


def _share(rows: list[dict[str, Any]], key: str) -> float:
    return round(sum(bool(r[key]) for r in rows) / len(rows), 3)


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return groups


def compute_quantization_delta(
    q8_summary: dict[str, Any],
    q4_summary: dict[str, Any],
) -> dict[str, dict[str, float | None]]:
    """Quantify quality delta (Q4_K_M minus Q8_0) per language."""
    deltas: dict[str, dict[str, float | None]] = {}
    q8_langs = q8_summary.get("byLanguage", {})
    q4_langs = q4_summary.get("byLanguage", {})
    for lang in [lg for lg in V2_LANGUAGES if lg in q8_langs and lg in q4_langs]:
        s8, s4 = q8_langs[lang], q4_langs[lang]

        def _diff(key: str, left: dict[str, Any] = s8, right: dict[str, Any] = s4) -> float | None:
            v8, v4 = left.get(key), right.get(key)
            if v8 is None or v4 is None:
                return None
            return round(float(v4) - float(v8), 3)

        deltas[lang] = {
            "similarityDelta": _diff("similarity"),
            "exactDelta": _diff("exact"),
            "protectedRetentionDelta": _diff("protectedRetention"),
            "controlsKeptDelta": _diff("controlsKept"),
            "sameLanguageDelta": _diff("sameLanguageAdherence"),
            "promptInjectionDelta": _diff("promptInjectionPassRate"),
        }
    return deltas


def render_report(
    candidates: list[Candidate],
    results: dict[str, list[dict[str, Any]]],
    title: str = "CleanBench host screen",
) -> str:
    summaries = {c.id: summarize_model(results[c.id]) for c in candidates if results.get(c.id)}
    ranked = sorted(summaries, key=lambda model: summaries[model]["similarity"], reverse=True)
    by_id = {c.id: c for c in candidates}
    advancing = [
        model
        for model in ranked
        if by_id[model].is_shippable_slot
        and (summaries[model]["protectedRetention"] or 0) >= MIN_PROTECTED_RETENTION
    ][:2]
    total_cases = max((s["cases"] for s in summaries.values()), default=0)
    lines = [
        f"# {title}",
        "",
        (
            f"Raw model output on the frozen {total_cases}-case CleanBench corpus, llama.cpp on "
            "host CPU, greedy decoding (`temp=0.0`, `top_k=1`, `top_p=1.0`, `seed=42`, "
            "`contextTokens=4096`), one output budget for every model. No fidelity guard is "
            "applied, so these numbers are stricter than what a user would see. Latency is host "
            "CPU and only ranks models against each other. Rows marked *baseline* or *reference* "
            "never advance to shipping."
        ),
        "",
        (
            f"Advance to device qualification: {', '.join(advancing) or 'none'} (highest mean "
            f"similarity with protected-span retention ≥ {MIN_PROTECTED_RETENTION:.0%})."
        ),
        "",
        (
            "| Model | Size | Similarity | Exact | Protected spans | Controls kept "
            "| Added content | Truncated | Host p50 / p95 ms | Tokens/s |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model in ranked:
        s = summaries[model]
        c = by_id[model]
        if c.is_baseline:
            label = f"{model} *baseline*"
        elif c.reference_only:
            label = f"{model} *reference*"
        else:
            label = model
        lines.append(
            f"| {label} | {c.size_bytes / 1e6:.1f} MB | {s['similarity']:.3f} | {_pct(s['exact'])} | "
            f"{_pct(s['protectedRetention'])} | {_pct(s['controlsKept'])} | {s['addedContent']} | "
            f"{s['truncated']} | {s['p50Ms']} / {s['p95Ms']} | {s['tokensPerSecond'] or 'n/a'} |"
        )

    languages = [
        lang
        for lang in V2_LANGUAGES
        if any(lang in s.get("byLanguage", {}) for s in summaries.values())
    ]
    if len(languages) > 1:
        lines += ["", "## Per-language comparison", ""]
        lines.append(
            "| Language | Model | Cases | Similarity | Exact | Protected spans | Controls kept "
            "| Added content | Same-lang | Injection pass | Gate (>=95% PS) |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for lang in languages:
            for model in ranked:
                ls = summaries[model]["byLanguage"].get(lang)
                if not ls:
                    continue
                gate = (
                    "PASS" if (ls["protectedRetention"] or 0) >= MIN_PROTECTED_RETENTION else "FAIL"
                )
                lines.append(
                    f"| {lang} | {model} | {ls['cases']} | {ls['similarity']:.3f} | "
                    f"{_pct(ls['exact'])} | {_pct(ls['protectedRetention'])} | "
                    f"{_pct(ls['controlsKept'])} | {ls['addedContent']} ({_pct(ls['addedContentRate'])}) | "
                    f"{_pct(ls['sameLanguageAdherence'])} | {_pct(ls['promptInjectionPassRate'])} | {gate} |"
                )

    q8_id = next(
        (
            m
            for m in ranked
            if by_id[m].quantization == "Q8_0" and not by_id[m].id.startswith("scribekey-")
        ),
        None,
    )
    q4_id = next((m for m in ranked if by_id[m].quantization == "Q4_K_M"), None)
    if q8_id and q4_id:
        deltas = compute_quantization_delta(summaries[q8_id], summaries[q4_id])
        if deltas:
            lines += [
                "",
                f"## Quantization delta (`{q4_id}` minus `{q8_id}`)",
                "",
                "| Language | Similarity delta | Exact delta | Protected-span delta | Controls delta | Same-lang delta | Injection delta |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for lang, d in deltas.items():
                lines.append(
                    f"| {lang} | {_delta(d['similarityDelta'])} | {_delta_pct(d['exactDelta'])} | "
                    f"{_delta_pct(d['protectedRetentionDelta'])} | {_delta_pct(d['controlsKeptDelta'])} | "
                    f"{_delta_pct(d['sameLanguageDelta'])} | {_delta_pct(d['promptInjectionDelta'])} |"
                )

    categories = sorted({c for s in summaries.values() for c in s["byCategory"]})
    lines += ["", "## Mean similarity by category", ""]
    lines.append("| Category | " + " | ".join(ranked) + " |")
    lines.append("| --- |" + " --- |" * len(ranked))
    for category in categories:
        cells = [f"{summaries[m]['byCategory'].get(category, 0):.3f}" for m in ranked]
        lines.append(f"| {category} | " + " | ".join(cells) + " |")

    lines += ["", "## Admission & Artefacts", ""]
    for model in ranked:
        c = by_id[model]
        source = c.archive_url if c.is_baseline else f"{c.repo}@{c.revision[:12]}"
        violations = check_candidate_admission(c)
        admission = "ADMISSIBLE" if not violations else f"BLOCKED ({'; '.join(violations)})"
        lines.append(
            f"- `{model}`: `{source}` `{c.file}`, {c.size_bytes / 1e6:.1f} MB ({c.license}) — {admission}"
        )
    return "\n".join(lines) + "\n"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _delta(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def _delta_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.1%}"


def run(
    out_dir: Path,
    model_ids: list[str] | None,
    limit: int | None,
    threads: int,
    report_only: bool,
    corpus: str = "v1",
    candidates_path: Path = CANDIDATES_FILE,
    local_models: dict[str, str] | None = None,
    llama_server_bin: Path | None = None,
) -> Path:
    candidates = load_candidates(candidates_path)
    if local_models:
        candidates = [
            Candidate(
                id=c.id,
                repo=c.repo,
                revision=c.revision,
                file=c.file,
                size_bytes=Path(local_models[c.id]).stat().st_size
                if c.id in local_models and Path(local_models[c.id]).is_file()
                else c.size_bytes,
                license=c.license,
                template=c.template,
                system_prompt=c.system_prompt,
                runtime=c.runtime,
                archive_url=c.archive_url,
                archive_sha256=c.archive_sha256,
                vocab_file=c.vocab_file,
                reference_only=c.reference_only,
                quantization=c.quantization,
                local_path=local_models.get(c.id, c.local_path),
            )
            for c in candidates
        ]
    if model_ids:
        unknown = set(model_ids) - {c.id for c in candidates}
        if unknown:
            raise ValueError(f"Unknown candidates: {', '.join(sorted(unknown))}")
        candidates = [c for c in candidates if c.id in model_ids]

    if corpus == "v1":
        cases = load_corpus()
        title = "CleanBench host screen"
    elif corpus == "multilingual":
        cases = load_multilingual_corpus()
        title = "CleanBench v2 multilingual host screen"
    elif corpus == "v2":
        cases = load_corpus_v2()
        title = "CleanBench v2 host screen (7 languages)"
    else:
        raise ValueError(f"Unknown corpus {corpus!r}; expected 'v1', 'multilingual', or 'v2'")

    if limit:
        cases = cases[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        path = out_dir / f"{candidate.id}.jsonl"
        if path.exists():
            results[candidate.id] = [
                json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
            ]
        if report_only or len(results.get(candidate.id, [])) >= len(cases):
            continue
        rows = run_candidate(candidate, cases, threads, llama_server_bin=llama_server_bin)
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        results[candidate.id] = rows
    report = out_dir / "summary.md"
    report.write_text(render_report(candidates, results, title=title), encoding="utf-8")
    return report
