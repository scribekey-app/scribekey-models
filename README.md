# ScribeKey Models

Open model catalogue and distribution tooling for ScribeKey-compatible on-device models.

This repository serves as the public release authority for model metadata consumed by ScribeKey on Android. It contains schemas, canonical model metadata, deterministic runtime catalogues, channel promotion records, and detached cryptographic signatures.

Large model weights remain strictly outside Git history.

## Repository Layout

```text
catalog/      Canonical human-edited model metadata (speech, cleanup, notes, search, diarization, photo text, voice isolation, releases, channels)
schemas/      JSON schemas for canonical inputs, generated catalogues, and signatures
generated/    Deterministic runtime catalogues and signed channel manifests
keys/         Release signing public keys (release-signing.pub)
src/          Validation, guardrail, promotion, and signing tooling
tests/        Unit, reproducibility, and guardrail tests
docs/         Operator guide, compatibility contracts, and contribution notes
```

## Developer & Operator Quickstart

Install locked development dependencies with `uv`:

```bash
uv sync --locked --extra dev
```

Run test suite, lint, and format checks:

```bash
uv run --locked --extra dev pytest -q
uv run --locked --extra dev ruff check src tests bench tools
uv run --locked --extra dev ruff format --check src tests bench tools
```

Generate runtime catalogues:

```bash
scribekey-models generate
```

Check whether committed generated files are current:

```bash
scribekey-models generate --check
```

Validate canonical metadata, schemas, guardrails, and signatures:

```bash
scribekey-models validate
```

Promote a release to QA or stable channel (fails closed without signing key):

```bash
scribekey-models promote --channel qa --release 2026.09.1 --key-env MODEL_RELEASE_SIGNING_KEY
```

List which speech models also download from ScribeKey's own account, or copy one there
([why and how](docs/adding-a-model.md#our-own-copy)):

```bash
scribekey-models mirror check
scribekey-models mirror copy parakeet-ultra-0.6b
```

## Trust Contract & Promotion Flow

- **Detached Signatures**: Generated channels carry detached P-256 / `SHA256withECDSA` signatures over the exact published bytes.
- **Anti-Rollback Sequence**: Every channel manifest contains a strictly monotonically increasing integer sequence. Emergency rollbacks increment the sequence number while pointing to an older immutable release snapshot.
- **Relative Path Resolution**: Channel manifests point to release snapshots via relative paths (`../releases/<release-id>/<filename>`), preserving deterministic resolution.
- **Reviewable PR Publication Boundary**: Production promotions run via GitHub Actions (`workflow_dispatch`), generating a reviewable PR. Merging the PR into `main` is the atomic publication boundary. Auto-merge is disabled.
- **Failure Safety**: Promotion runs in isolated staging; failures leave the previous stable release intact.

See [docs/operator-guide.md](docs/operator-guide.md) for full operator flow and required CI secrets.
See [docs/compatibility.md](docs/compatibility.md) for consumer runtime compatibility details.
