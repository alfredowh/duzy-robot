#!/usr/bin/env bash
# OPTIONAL hard check for the architecture folder: refuses a commit when the ADR index is stale or a tracked file is in no part.
# It is never installed automatically. Install it in the project's hooks path, one of:
#   a) project hooks folder:   mkdir -p .githooks && cp architecture/tools/pre-commit-snippet.sh .githooks/pre-commit
#                              git config core.hooksPath .githooks
#   b) existing pre-commit:    add the line   bash architecture/tools/pre-commit-snippet.sh   to it
#   c) plain git:              cp architecture/tools/pre-commit-snippet.sh .git/hooks/pre-commit
# Remove the hook (delete the file or the line) to turn it off. Escape for one commit: ARCH_SKIP=1 git commit ...
# Env: ARCH_DIR (default architecture, relative to the repo root).
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then sed -n '2,9p' "$0"; exit 0; fi
[ "${ARCH_SKIP:-}" = "1" ] && exit 0
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
if [ -z "${ARCH_DIR:-}" ] && [ ! -d "$ROOT/architecture" ] && [ -d "$ROOT/docs/03_architecture" ]; then ARCH_DIR=docs/03_architecture; fi  # ADR-015 layout
ARCH="$ROOT/${ARCH_DIR:-architecture}"
[ -d "$ARCH/tools" ] || exit 0
fail=0
if git diff --cached --name-only | grep -q "^${ARCH_DIR:-architecture}/adr/"; then
  python3 "$ARCH/tools/adr-index.py" --check || { echo "pre-commit: regenerate with: python3 ${ARCH_DIR:-architecture}/tools/adr-index.py and stage adr/INDEX.md" >&2; fail=1; }
fi
python3 "$ARCH/tools/check-inventory.py" || { echo "pre-commit: a tracked file is in no part inventory (architecture/parts/NN-*/README.md)" >&2; fail=1; }
exit $fail
