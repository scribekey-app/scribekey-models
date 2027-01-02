from __future__ import annotations

import argparse
import datetime
import json
import os
import shlex
import subprocess
from pathlib import Path

import yaml

from scribekey_models import cloud_refresh
from scribekey_models.bpe_vocab import build as build_bpe_vocab
from scribekey_models.catalog import (
    CATALOG_DIR,
    CLOUD_TIERS_MAX_AGE_DAYS,
    GENERATED_DIR,
    ROOT,
    export_generated,
    generate_cleanup_catalog,
    generate_cloud_models,
    generate_cloud_tiers,
    generate_diarization_manifest,
    generate_notes_catalog,
    generate_search_catalog,
    generate_speech_catalog,
    load_cloud_tiers_data,
    load_speech_catalog_data,
    validate,
    validate_cloud_tiers,
    validate_cloud_tiers_coverage,
    validate_cloud_tiers_freshness,
)
from scribekey_models.cleanbench import BENCH_DIR, CANDIDATES_FILE, V2_CANDIDATES_FILE
from scribekey_models.cleanbench import run as run_cleanbench
from scribekey_models.guardrails import check_cloud_tiers_channel_drift
from scribekey_models.health import DEFAULT_MAX_WORKERS, check_channel_sources, write_report
from scribekey_models.mirror import copy_model, copy_status
from scribekey_models.promotion import (
    create_release_manifest,
    promote,
)
from scribekey_models.search_bench import (
    DEFAULT_CANDIDATES_FILE as SEARCH_CANDIDATES_FILE,
)
from scribekey_models.search_bench import (
    DEFAULT_RESULTS_DIR as SEARCH_RESULTS_DIR,
)
from scribekey_models.search_bench import run_search_benchmark
from scribekey_models.signing import (
    DEFAULT_KEY_ID,
    export_private_key_pem,
    export_public_key_pem,
    generate_keypair,
    load_private_key,
    load_public_key,
    sign_file,
    verify_file,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scribekey-models")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    subparsers.add_parser(
        "validate",
        help="Validate catalogues, channels, releases, signatures, and guardrails",
    )

    # check-drift
    drift_cmd = subparsers.add_parser(
        "check-drift",
        help="Check for unpromoted retired models between generated/cloud_model_tiers.json and a channel",
    )
    drift_cmd.add_argument(
        "--channel",
        choices=["qa", "stable"],
        default="stable",
        help="Published channel manifest to compare against (default: stable)",
    )
    drift_cmd.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when unpromoted retired models are detected",
    )

    # generate
    generate = subparsers.add_parser(
        "generate",
        help="Generate runtime catalogues and channel distribution metadata",
    )
    generate.add_argument(
        "--check",
        action="store_true",
        help="Fail if generated files are stale",
    )
    generate.add_argument(
        "--output-dir",
        type=Path,
        default=GENERATED_DIR,
        help="Directory to write or check runtime catalogues",
    )

    # release
    release_cmd = subparsers.add_parser("release", help="Manage model releases")
    release_subs = release_cmd.add_subparsers(dest="release_command", required=True)
    rel_create = release_subs.add_parser("create", help="Create an immutable release definition")
    rel_create.add_argument("--id", required=True, help="Release ID (e.g. 2026.09.1)")
    rel_create.add_argument("--description", default="", help="Description of release")

    # promote
    promote_cmd = subparsers.add_parser("promote", help="Promote a release to QA or stable channel")
    promote_cmd.add_argument(
        "--channel",
        choices=["qa", "stable"],
        required=True,
        help="Distribution channel to update",
    )
    promote_cmd.add_argument("--release", required=True, help="Release ID to promote")
    promote_cmd.add_argument(
        "--sequence",
        type=int,
        default=None,
        help="Explicit monotonic sequence number (auto-increments if omitted)",
    )
    promote_cmd.add_argument("--notes", default="", help="Optional promotion notes")
    promote_cmd.add_argument(
        "--min-app-version-code",
        type=int,
        default=None,
        help="Set compatibility.minAppVersionCode (cannot lower the channel's current value)",
    )
    promote_cmd.add_argument("--key", default=None, help="Private signing key (string)")
    promote_cmd.add_argument(
        "--key-env",
        default=None,
        help="Environment variable containing private signing key",
    )
    promote_cmd.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Path to file containing private signing key",
    )
    promote_cmd.add_argument(
        "--key-id",
        default=DEFAULT_KEY_ID,
        help="Key identifier to attach to signature",
    )

    # sign
    sign_cmd = subparsers.add_parser("sign", help="Sign distribution metadata")
    sign_cmd.add_argument("--target", type=Path, required=True, help="File or directory to sign")
    sign_cmd.add_argument("--key", default=None, help="Private signing key (string)")
    sign_cmd.add_argument(
        "--key-env",
        default=None,
        help="Environment variable containing private signing key",
    )
    sign_cmd.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Path to file containing private signing key",
    )
    sign_cmd.add_argument(
        "--key-id",
        default=DEFAULT_KEY_ID,
        help="Key identifier to attach to signature",
    )

    # verify
    verify_cmd = subparsers.add_parser("verify", help="Verify detached signature")
    verify_cmd.add_argument("--target", type=Path, required=True, help="Target file to verify")
    verify_cmd.add_argument(
        "--sig-file",
        type=Path,
        default=None,
        help="Signature file (defaults to <target>.sig)",
    )
    verify_cmd.add_argument(
        "--public-key",
        type=Path,
        default=None,
        help="Path to public key file",
    )

    # keygen
    keygen_cmd = subparsers.add_parser(
        "keygen", help="Generate a P-256 ECDSA keypair for release signing"
    )
    keygen_cmd.add_argument(
        "--out-public", type=Path, default=None, help="Path to write public key PEM"
    )
    keygen_cmd.add_argument(
        "--out-private", type=Path, default=None, help="Path to write private key PEM"
    )

    # mirror
    mirror_cmd = subparsers.add_parser(
        "mirror", help="Keep ScribeKey's own copies of the speech models it lists"
    )
    mirror_subs = mirror_cmd.add_subparsers(dest="mirror_command", required=True)
    mirror_subs.add_parser("check", help="List each speech model and whether ScribeKey has a copy")
    m_copy = mirror_subs.add_parser(
        "copy", help="Publish an unchanged copy of one model and list it in speech.yaml"
    )
    m_copy.add_argument("model", help="Speech model ID (e.g. parakeet-ultra-0.6b)")
    m_copy.add_argument(
        "--also-credit",
        default="",
        help="Who else the source model's card credits, as Markdown for the copy's page",
    )

    # cloud
    cloud_cmd = subparsers.add_parser("cloud", help="Manage cloud model profiles")
    cloud_subs = cloud_cmd.add_subparsers(dest="cloud_command", required=True)
    cloud_refresh_cmd = cloud_subs.add_parser("refresh", help="Refresh profiles from models.dev")
    cloud_refresh_cmd.add_argument(
        "--open-pr",
        action="store_true",
        help="Write a PR summary and print draft PR commands",
    )
    cloud_refresh_cmd.add_argument(
        "--yes",
        action="store_true",
        help="Run the printed git and gh commands (requires --open-pr)",
    )
    cloud_check_tiers_cmd = cloud_subs.add_parser(
        "check-tiers",
        help="Check cloud_tiers.json 14-slot provider coverage and 14-day freshness",
    )
    cloud_check_tiers_cmd.add_argument(
        "--max-age-days",
        type=int,
        default=CLOUD_TIERS_MAX_AGE_DAYS,
        help="Maximum allowed age in days for generatedAt and evaluated timestamps",
    )
    cloud_check_tiers_cmd.add_argument(
        "--as-of",
        default=None,
        help="Reference ISO date (YYYY-MM-DD) for age checks; defaults to today (UTC)",
    )
    cloud_check_tiers_cmd.add_argument(
        "--warn-on-stale",
        action="store_true",
        help="Emit warnings instead of failing when wall-clock freshness exceeds --max-age-days",
    )

    # health
    health_cmd = subparsers.add_parser(
        "health",
        help="Check the published channel's configured model artifact sources",
    )
    health_cmd.add_argument(
        "--channel",
        choices=["qa", "stable"],
        default="stable",
        help="Published channel to inspect",
    )
    health_cmd.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Per-source network timeout in seconds",
    )
    health_cmd.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Maximum number of concurrent source probes",
    )
    health_cmd.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path for the machine-readable JSON report",
    )

    # cleanbench
    cleanbench_cmd = subparsers.add_parser(
        "cleanbench",
        help="Screen cleanup GGUFs on the frozen CleanBench corpus with llama.cpp (needs [bench])",
    )
    cleanbench_cmd.add_argument(
        "--models",
        default=None,
        help="Comma-separated candidate IDs from bench/cleanup_candidates.yaml (default: all)",
    )
    cleanbench_cmd.add_argument(
        "--out",
        type=Path,
        default=BENCH_DIR / "results",
        help="Directory for per-model JSONL and summary.md; finished models are not re-run",
    )
    cleanbench_cmd.add_argument("--limit", type=int, default=None, help="Only the first N cases")
    cleanbench_cmd.add_argument("--threads", type=int, default=4, help="llama.cpp CPU threads")
    cleanbench_cmd.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild summary.md from existing results without running any model",
    )
    cleanbench_cmd.add_argument(
        "--corpus",
        choices=["v1", "multilingual", "v2"],
        default="v1",
        help="Corpus split: v1 (240 en), multilingual (150 de/es/fr/zh/ru/ja), or v2 (390 all)",
    )
    cleanbench_cmd.add_argument(
        "--candidates",
        type=Path,
        default=None,
        help="Candidates YAML path (defaults to cleanup_candidates.yaml for v1 or cleanbench_v2_candidates.yaml for v2/multilingual)",
    )
    cleanbench_cmd.add_argument(
        "--local-model",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="Override a candidate's GGUF with a local file path (repeatable)",
    )
    cleanbench_cmd.add_argument(
        "--llama-server-bin",
        type=Path,
        default=None,
        help="Optional path to a native llama.cpp llama-server binary (uses llama-cpp-python if omitted)",
    )

    # searchbench
    searchbench_cmd = subparsers.add_parser(
        "searchbench",
        help="Evaluate search embedding models on frozen English & multilingual corpora",
    )
    searchbench_cmd.add_argument(
        "--models",
        default=None,
        help="Comma-separated candidate IDs from bench/search/candidates.yaml (default: all)",
    )
    searchbench_cmd.add_argument(
        "--corpus",
        choices=["en", "multilingual", "all"],
        default="all",
        help="Corpus split: en, multilingual (de/es/fr/zh/ru/ja), or all",
    )
    searchbench_cmd.add_argument(
        "--candidates",
        type=Path,
        default=SEARCH_CANDIDATES_FILE,
        help="Path to search candidates YAML manifest",
    )
    searchbench_cmd.add_argument(
        "--out",
        type=Path,
        default=SEARCH_RESULTS_DIR,
        help="Directory for per-model JSONL outputs and summary.md",
    )
    searchbench_cmd.add_argument(
        "--local-model",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="Map a candidate ID to a local verified model file (repeatable)",
    )
    searchbench_cmd.add_argument(
        "--llama-embedding-bin",
        type=Path,
        default=None,
        help="Path to native llama.cpp llama-embedding binary",
    )
    searchbench_cmd.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override CPU thread count for embedding runtimes",
    )
    searchbench_cmd.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild summary.md from existing JSONL results without loading any model",
    )

    # bpe-vocab
    bpe_cmd = subparsers.add_parser(
        "bpe-vocab",
        help="Build the hotwords bpe.vocab for a NeMo or Zipformer transducer",
    )
    bpe_cmd.add_argument("--model", required=True, help="Speech model id in catalog/speech.yaml")
    bpe_cmd.add_argument(
        "--upstream-revision", required=True, help="Immutable commit of the upstream repo"
    )
    bpe_cmd.add_argument(
        "--upstream-repo",
        default=None,
        help="Hugging Face repo (owner/name); defaults to provenance.sourceModel",
    )
    bpe_source = bpe_cmd.add_mutually_exclusive_group(required=True)
    bpe_source.add_argument("--nemo-file", default=None, help="The .nemo file in that repo")
    bpe_source.add_argument(
        "--bpe-model", default=None, help="The SentencePiece bpe.model in that repo"
    )
    bpe_cmd.add_argument("--out", type=Path, default=ROOT / "assets" / "bpe-vocab")

    return parser


def _resolve_private_key(args: argparse.Namespace):
    if args.key or args.key_env or args.key_file:
        return load_private_key(args.key, env_var=args.key_env, file_path=args.key_file)
    if "MODEL_RELEASE_SIGNING_KEY" in os.environ:
        return load_private_key(env_var="MODEL_RELEASE_SIGNING_KEY")
    return None


def _git_source_identity(root: Path) -> tuple[str, str]:
    try:
        completed = subprocess.run(
            ["git", "show", "-s", "--format=%H%n%cI", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        commit, timestamp = completed.stdout.strip().splitlines()
        created_at = datetime.datetime.fromisoformat(timestamp).astimezone(datetime.UTC)
        return commit, created_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    except (subprocess.SubprocessError, ValueError, OSError):
        now = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return "0" * 40, now


def main() -> None:
    args = _parser().parse_args()

    if args.command == "cloud" and args.cloud_command == "refresh":
        if args.yes and not args.open_pr:
            print("Error: --yes requires --open-pr")
            raise SystemExit(2)
        try:
            result = cloud_refresh.refresh_cloud_models()
        except (KeyError, OSError, TypeError, ValueError) as exc:
            print(f"Error: {exc}")
            raise SystemExit(1) from exc
        if result is None:
            print("no change")
            return

        summary, sha256 = result
        print(summary, end="")
        if args.open_pr:
            summary_file = f"cloud-refresh-summary-{sha256[:8]}.md"
            (ROOT / summary_file).write_text(summary, encoding="utf-8")
            branch = f"cloud-profiles-refresh-{sha256[:8]}"
            commands = [
                ["git", "switch", "-c", branch],
                [
                    "git",
                    "commit",
                    "--only",
                    "-m",
                    "Refresh cloud model profiles",
                    "--",
                    "catalog/models_dev_snapshot.json",
                    "generated/cloud_models.json",
                ],
                ["git", "push", "-u", "origin", branch],
                [
                    "gh",
                    "pr",
                    "create",
                    "--draft",
                    "--title",
                    "Refresh cloud model profiles",
                    "--body-file",
                    summary_file,
                ],
            ]
            print(f"Summary written to {summary_file}")
            for command in commands:
                print(shlex.join(command))
            if args.yes:
                try:
                    for command in commands:
                        subprocess.run(command, cwd=ROOT, check=True)
                except subprocess.CalledProcessError as exc:
                    print(
                        f"Error: command failed with exit status {exc.returncode}: {shlex.join(exc.cmd)}"
                    )
                    raise SystemExit(exc.returncode) from exc
                except OSError as exc:
                    print(f"Error: could not run {command[0]}: {exc}")
                    raise SystemExit(1) from exc
        return

    if args.command == "cloud" and args.cloud_command == "check-tiers":
        tiers_data = load_cloud_tiers_data()
        if tiers_data is None:
            print("Error: catalog/cloud_tiers.json is missing")
            raise SystemExit(1)
        try:
            as_of = (
                datetime.date.fromisoformat(args.as_of)
                if args.as_of
                else datetime.datetime.now(datetime.UTC).date()
            )
        except ValueError as exc:
            print(f"Error: invalid --as-of date: {exc}")
            raise SystemExit(2) from exc

        hard_issues = [
            *validate_cloud_tiers(tiers_data),
            *validate_cloud_tiers_coverage(tiers_data),
            *validate_cloud_tiers_freshness(tiers_data, max_age_days=args.max_age_days),
        ]
        stale_issues = [
            msg
            for msg in validate_cloud_tiers_freshness(
                tiers_data, reference_date=as_of, max_age_days=args.max_age_days
            )
            if msg not in hard_issues
        ]
        for problem in hard_issues:
            print(f"catalog/cloud_tiers.json: {problem}")
        for problem in stale_issues:
            prefix = "::warning::" if args.warn_on_stale else ""
            print(f"{prefix}catalog/cloud_tiers.json: {problem}")
        if hard_issues or (stale_issues and not args.warn_on_stale):
            raise SystemExit(1)
        print(
            f"Cloud tiers coverage and freshness check passed "
            f"(as of {as_of.isoformat()}, max age {args.max_age_days} days)"
        )
        return

    if args.command == "generate":
        drift = export_generated(args.output_dir, check=args.check)
        if drift:
            for message in drift:
                print(message)
            raise SystemExit(1)
        print("Generated catalogues are current" if args.check else "Generated runtime catalogues")
        return

    if args.command == "release" and args.release_command == "create":
        root = Path.cwd()
        rel_file = root / "catalog" / "releases" / f"{args.id}.yaml"
        release_dir = root / "generated" / "releases" / args.id
        if rel_file.exists():
            print(f"Error: Release '{args.id}' already exists at {rel_file}")
            raise SystemExit(1)
        if release_dir.exists():
            print(f"Error: Immutable release snapshot already exists at {release_dir}")
            raise SystemExit(1)

        speech_str = json.dumps(generate_speech_catalog(), indent=2, ensure_ascii=False) + "\n"
        diarization_str = (
            json.dumps(generate_diarization_manifest(), indent=2, ensure_ascii=False) + "\n"
        )
        cleanup_str = json.dumps(generate_cleanup_catalog(), indent=2, ensure_ascii=False) + "\n"
        cloud_tiers = generate_cloud_tiers()
        cloud_tiers_str = (
            json.dumps(cloud_tiers, indent=2, ensure_ascii=False) + "\n"
            if cloud_tiers is not None
            else None
        )
        cloud_models_str = (
            json.dumps(generate_cloud_models(), separators=(",", ":"), ensure_ascii=False) + "\n"
        )
        notes_str = json.dumps(generate_notes_catalog(), indent=2, ensure_ascii=False) + "\n"
        search_str = json.dumps(generate_search_catalog(), indent=2, ensure_ascii=False) + "\n"
        git_commit, _ = _git_source_identity(root)

        manifest = create_release_manifest(
            args.id,
            args.description or f"Release {args.id}",
            speech_content=speech_str,
            diarization_content=diarization_str,
            cleanup_content=cleanup_str,
            cloud_tiers_content=cloud_tiers_str,
            cloud_models_content=cloud_models_str,
            notes_content=notes_str,
            search_content=search_str,
            git_commit=git_commit,
        )
        rel_file.parent.mkdir(parents=True, exist_ok=True)
        rel_file.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        release_dir.mkdir(parents=True, exist_ok=False)
        (release_dir / "model_catalog.json").write_text(speech_str, encoding="utf-8")
        (release_dir / "speaker_diarization_manifest.json").write_text(
            diarization_str,
            encoding="utf-8",
        )
        (release_dir / "cleanup_model_catalog.json").write_text(cleanup_str, encoding="utf-8")
        if cloud_tiers_str is not None:
            (release_dir / "cloud_model_tiers.json").write_text(cloud_tiers_str, encoding="utf-8")
        (release_dir / "cloud_models.json").write_text(cloud_models_str, encoding="utf-8")
        (release_dir / "notes_model_catalog.json").write_text(notes_str, encoding="utf-8")
        (release_dir / "search_model_catalog.json").write_text(search_str, encoding="utf-8")
        export_generated()
        print(f"Created release '{args.id}' at {rel_file}")
        return

    if args.command == "promote":
        priv_key = _resolve_private_key(args)
        if priv_key is None:
            print(
                "Error: Promotion must be signed. Pass --key, --key-env, --key-file, "
                "or set MODEL_RELEASE_SIGNING_KEY."
            )
            raise SystemExit(1)
        result = promote(
            args.channel,
            args.release,
            sequence=args.sequence,
            notes=args.notes,
            min_app_version_code=args.min_app_version_code,
            private_key=priv_key,
            key_id=args.key_id,
        )
        print(result.message)
        if result.signature_path:
            print(f"Signed: {result.signature_path}")
        return

    if args.command == "sign":
        priv_key = _resolve_private_key(args)
        if priv_key is None:
            print(
                "Error: No signing key provided. Pass --key, --key-env, --key-file, or set MODEL_RELEASE_SIGNING_KEY."
            )
            raise SystemExit(1)

        target = args.target
        targets = [target] if target.is_file() else list(target.rglob("*.json"))
        for t in targets:
            sig = sign_file(t, priv_key, key_id=args.key_id)
            print(f"Signed {t.name} -> {sig.name}")
        return

    if args.command == "verify":
        pub = load_public_key(args.public_key)
        ok, msg = verify_file(args.target, args.sig_file, public_key=pub)
        if not ok:
            print(f"Verification failed: {msg}")
            raise SystemExit(1)
        print(f"Verification succeeded for {args.target}")
        return

    if args.command == "keygen":
        priv, pub = generate_keypair()
        priv_pem = export_private_key_pem(priv)
        pub_pem = export_public_key_pem(pub)
        if args.out_public:
            args.out_public.parent.mkdir(parents=True, exist_ok=True)
            args.out_public.write_text(pub_pem, encoding="utf-8")
            print(f"Public key written to {args.out_public}")
        else:
            print("Public Key:")
            print(pub_pem)
        if args.out_private:
            args.out_private.parent.mkdir(parents=True, exist_ok=True)
            args.out_private.write_text(priv_pem, encoding="utf-8")
            print(f"Private key written to {args.out_private}")
        else:
            print("Private Key (Store as MODEL_RELEASE_SIGNING_KEY secret):")
            print(priv_pem)
        return

    if args.command == "mirror":
        models = {model["id"]: model for model in load_speech_catalog_data()["models"]}
        if args.mirror_command == "check":
            for model_id, model in models.items():
                print(f"{model_id}: {copy_status(model)}")
            return
        if args.model not in models:
            print(f"Error: no speech model '{args.model}' in catalog/speech.yaml")
            raise SystemExit(1)
        page = copy_model(
            models[args.model], CATALOG_DIR / "speech.yaml", also_credit=args.also_credit
        )
        print(f"Copied to {page}")
        print("Listed in catalog/speech.yaml. Run `scribekey-models generate`, then `validate`.")
        return

    if args.command == "health":
        report = check_channel_sources(
            ROOT,
            channel=args.channel,
            timeout_seconds=args.timeout,
            max_workers=args.max_workers,
        )
        if args.report:
            write_report(report, args.report)
        verified_checksums = sum(check.checksum_verified for check in report.checks)
        print(
            f"Checked {len(report.checks)} sources for {report.channel}/{report.release_id}; "
            f"provider checksum metadata verified for {verified_checksums}."
        )
        if not report.healthy:
            for check in report.failures:
                print(f"{check.target.model_id}:{check.target.file_name}: {check.reason}")
            raise SystemExit(1)
        print("All configured model sources are healthy")
        return

    if args.command == "bpe-vocab":
        target = build_bpe_vocab(
            args.model,
            args.upstream_revision,
            args.nemo_file,
            args.out,
            bpe_model=args.bpe_model,
            upstream_repo=args.upstream_repo,
        )
        print(f"Wrote {target}")
        return

    if args.command == "cleanbench":
        local_models: dict[str, str] = {}
        for spec in args.local_model:
            if "=" not in spec:
                print(f"Error: --local-model expects ID=PATH, got {spec!r}")
                raise SystemExit(2)
            model_id, path = spec.split("=", 1)
            local_models[model_id] = path
        candidates_path = args.candidates or (
            V2_CANDIDATES_FILE if args.corpus in {"v2", "multilingual"} else CANDIDATES_FILE
        )
        report = run_cleanbench(
            out_dir=args.out,
            model_ids=args.models.split(",") if args.models else None,
            limit=args.limit,
            threads=args.threads,
            report_only=args.report_only,
            corpus=args.corpus,
            candidates_path=candidates_path,
            local_models=local_models or None,
            llama_server_bin=args.llama_server_bin,
        )
        print(f"Wrote {report}")
        return

    if args.command == "searchbench":
        local_models: dict[str, str] = {}
        for spec in args.local_model:
            if "=" not in spec:
                print(f"Error: --local-model expects ID=PATH, got {spec!r}")
                raise SystemExit(2)
            model_id, path = spec.split("=", 1)
            local_models[model_id] = path
        report = run_search_benchmark(
            out_dir=args.out,
            model_ids=args.models.split(",") if args.models else None,
            corpus=args.corpus,
            candidates_path=args.candidates,
            local_models=local_models or None,
            llama_embedding_bin=args.llama_embedding_bin,
            threads=args.threads,
            report_only=args.report_only,
        )
        print(f"Wrote {report}")
        return

    if args.command == "check-drift":
        report = check_cloud_tiers_channel_drift(ROOT, channel=args.channel)
        if report.has_unpromoted_retirements:
            formatted = ", ".join(
                f"{provider}/{model}" for provider, model in report.unpromoted_retired
            )
            message = (
                f"Channel '{report.channel}' (release {report.release_id}) is missing "
                f"{len(report.unpromoted_retired)} retired model(s) present in "
                f"generated/cloud_model_tiers.json: {formatted}"
            )
            print(message)
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::warning title=Unpromoted retired cloud models::{message}")
            summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
            if summary_path:
                with Path(summary_path).open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"### Unpromoted retired cloud models (`{report.channel}` @ `{report.release_id}`)\n\n"
                    )
                    handle.writelines(
                        f"- `{provider}/{model}`\n" for provider, model in report.unpromoted_retired
                    )
                    handle.write("\n")
            if args.strict:
                raise SystemExit(1)
            return
        if report.has_other_drift:
            print(
                f"Channel '{report.channel}' (release {report.release_id}) cloud_model_tiers.json "
                "differs from generated/cloud_model_tiers.json (no new retired entries)"
            )
            return
        print(
            f"Channel '{report.channel}' (release {report.release_id}) cloud_model_tiers.json "
            "is in sync with generated/cloud_model_tiers.json"
        )
        return

    issues = validate()
    if issues:
        for issue in issues:
            print(f"{issue.source}: {issue.message}")
        raise SystemExit(1)
    print("Catalogue validation passed")
