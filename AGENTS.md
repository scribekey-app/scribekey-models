# ScribeKey Models

- Follow the [catalogue-change skill](.agents/skills/catalogue-change/SKILL.md) for catalogue, schema, release, and promotion changes.
- Edit canonical catalogue inputs in `catalog/` and regenerate derived files. Keep published release snapshots immutable. Let the authorized promotion workflow write signed channel manifests.
- Follow the [operator guide](docs/operator-guide.md) for production releases. The release owner approves signing and publication. Use throwaway keys and temporary fixtures to test promotion locally.
- Run `ruff check src tests bench tools` and `ruff format --check src tests bench tools` (alongside `pytest -q`, `scribekey-models generate --check`, `scribekey-models validate`, `scribekey-models check-drift --channel stable`, and `scribekey-models cloud check-tiers --max-age-days 14 --warn-on-stale`) to match CI checks.
- Run `find .github/workflows -maxdepth 1 \( -name '*.yml' -o -name '*.yaml' \) ! -name '*.lock.yml' -exec actionlint {} +` after editing workflows to match CI's pinned `actionlint` check.
