"""Run the EmbeddingGemma 2 search retrieval benchmark from bench/search/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scribekey_models.search_bench import (
    DEFAULT_CANDIDATES_FILE,
    DEFAULT_RESULTS_DIR,
    run_search_benchmark,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python bench/search/run.py",
        description="Run or summarize the EmbeddingGemma 2 search retrieval benchmark.",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated candidate IDs from bench/search/candidates.yaml (default: all)",
    )
    parser.add_argument(
        "--corpus",
        choices=["en", "multilingual", "all"],
        default="all",
        help="Corpus split to evaluate (default: all = en + de/es/fr/zh/ru/ja)",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=DEFAULT_CANDIDATES_FILE,
        help="Path to candidates YAML manifest",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for per-model JSONL outputs and summary.md",
    )
    parser.add_argument(
        "--local-model",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="Map a candidate ID to a local verified model file (repeatable)",
    )
    parser.add_argument(
        "--llama-embedding-bin",
        type=Path,
        default=None,
        help="Path to native llama.cpp llama-embedding binary",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override CPU thread count for embedding runtimes",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild summary.md from existing JSONL outputs without loading any model",
    )
    args = parser.parse_args(argv)

    local_models: dict[str, str] = {}
    for spec in args.local_model:
        if "=" not in spec:
            parser.error(f"--local-model expects ID=PATH, got {spec!r}")
        model_id, path = spec.split("=", 1)
        local_models[model_id] = path

    summary_path = run_search_benchmark(
        out_dir=args.out,
        model_ids=args.models.split(",") if args.models else None,
        corpus=args.corpus,
        candidates_path=args.candidates,
        local_models=local_models or None,
        llama_embedding_bin=args.llama_embedding_bin,
        threads=args.threads,
        report_only=args.report_only,
    )
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
