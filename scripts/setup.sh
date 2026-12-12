#!/usr/bin/env bash
# Build every Python environment in the repo, each in its own folder's .venv (no uv workspace, nothing shared):
#   - each git submodule that is a Python project: `uv sync --all-extras`, unless .gitmodules marks it
#     `uv-sync = false` (reference-only submodules such as code/cell/forgisx-december-docs)
#   - every other folder with a pyproject.toml in this repo (code/<topic>/, experiments/<name>/):
#     `uv sync --locked`, from its own uv.lock
# Safe to re-run.
#
#   scripts/setup.sh                  # everything
#   PYTHON=3.11 scripts/setup.sh      # submodules on another Python (default 3.10)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
python="${PYTHON:-3.10}"
cd "$root"

git submodule update --init

# Submodules belong upstream: nothing here may show up as a change in them. Their uv.lock and .venv are
# covered by their own .gitignore when it has them; what it doesn't cover goes in the clone's local exclude.
git config -f .gitmodules --get-regexp '^submodule\..*\.path$' | while read -r key sm; do
  name="${key#submodule.}"; name="${name%.path}"
  if [ "$(git config -f .gitmodules --get "submodule.$name.uv-sync" || true)" = "false" ]; then
    echo "== $sm: reference only (uv-sync = false), skipped"
    continue
  fi
  if [ ! -f "$sm/pyproject.toml" ]; then
    echo "== $sm: not a Python project, skipped"
    continue
  fi
  echo "== $sm (submodule)"
  (
    cd "$sm"
    exclude="$(git rev-parse --path-format=absolute --git-path info/exclude)"
    mkdir -p "$(dirname "$exclude")"
    for f in .venv/ uv.lock .python-version; do
      grep -qxF "$f" "$exclude" 2>/dev/null || echo "$f" >> "$exclude"
    done
    [ -f .python-version ] || uv python pin -q "$python"
    uv sync --all-extras
  )
  [ -z "$(git -C "$sm" status --porcelain)" ] || echo "   note: $sm has changes: git -C $sm status"
done

# Our own projects: every tracked pyproject.toml (git ls-files doesn't list files inside submodules).
git ls-files -- 'pyproject.toml' '*/pyproject.toml' | while read -r p; do
  d="$(dirname "$p")"
  echo "== $d"
  (cd "$d" && uv sync --locked)
done
echo "done"
