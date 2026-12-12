#!/usr/bin/env bash
# Give a folder its own isolated uv environment: its own pyproject.toml, uv.lock, .python-version and .venv
# (never a uv workspace: nothing is shared between folders). The cell API comes from the submodule
# code/cell/forgisx-cell-api as an editable path dependency, so all folders see the same cell API code.
#
#   scripts/new-env.sh <folder> [python-version]      (python defaults to 3.10)
#   scripts/new-env.sh code/perception                # a shared code topic
#   scripts/new-env.sh experiments/grasp-vla 3.11     # a throwaway experiment (also gets a main.py)
#
# Then, in that folder: uv add <package>, uv run <script>. Commit pyproject.toml, uv.lock, .python-version.
set -euo pipefail

folder="${1:?usage: scripts/new-env.sh <folder> [python-version]}"
python="${2:-3.10}"
root="$(cd "$(dirname "$0")/.." && pwd)"
cellapi="$root/code/cell/forgisx-cell-api"

mkdir -p "$root/$folder"
dir="$(cd "$root/$folder" && pwd)"
case "$dir" in "$root"/*) ;; *) echo "$folder: must be inside the repo" >&2; exit 1 ;; esac
[ -e "$dir/pyproject.toml" ] && { echo "$folder already has a pyproject.toml" >&2; exit 1; }
[ -f "$cellapi/pyproject.toml" ] || { echo "the cell API submodule is empty: run  git submodule update --init" >&2; exit 1; }

name="$(basename "$dir" | tr 'A-Z_' 'a-z-')"
uv init --bare --app --no-workspace --vcs none --python "$python" --name "$name" "$dir"
cd "$dir"
uv python pin -q "$python"
rel="$(realpath --relative-to="$dir" "$cellapi")"
[[ "$rel" == */* ]] || rel="./$rel"           # a bare name would be read as a package name
uv add --no-workspace --editable "$rel[images]"

if [[ "$dir" == "$root/experiments/"* && ! -e main.py ]]; then
  cat > main.py <<'PY'
"""Connects to the cell and prints what it has. Moves nothing.

    uv run --env-file ~/.config/forgis/cell.env main.py
"""
import os
import pathlib

from cell_api import Cell


def cell_address() -> str:
    """CELL_HOST if set, else host: from configs/cell.yaml (the one place the address is written)."""
    if os.environ.get("CELL_HOST"):
        return os.environ["CELL_HOST"]
    for folder in pathlib.Path(__file__).resolve().parents:
        config = folder / "configs" / "cell.yaml"
        if config.exists():
            for line in config.read_text().splitlines():
                if line.startswith("host:"):
                    return line.split(":", 1)[1].split("#")[0].strip()
    raise SystemExit("no cell address: set CELL_HOST or add host: to configs/cell.yaml")


cell = Cell(cell_address(), os.environ["CELL_TOKEN"])
caps = cell.capabilities()
print(caps["robot"], caps["joint_names"])
print(cell.state()["mode"])
PY
fi

echo
echo "$folder ready ($(.venv/bin/python --version)): cd $folder && uv add <package> / uv run <script>"
