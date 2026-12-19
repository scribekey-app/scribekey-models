#!/usr/bin/env bash
set -euo pipefail

stable=$(git diff --name-only "$BEFORE" "$AFTER" -- generated/channels/stable.json)
# Reconcile the already published channel when this sender first lands on main.
installed=$(git diff --name-only --diff-filter=A "$BEFORE" "$AFTER" -- "$0")
if [[ -n "$stable" || -n "$installed" ]]; then
  echo "sync=true" >> "$GITHUB_OUTPUT"
fi
