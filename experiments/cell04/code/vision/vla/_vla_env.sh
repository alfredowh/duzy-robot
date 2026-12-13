#!/usr/bin/env bash
# Shared helpers of the GR00T VLA package (KIT-ADR-010 am.2). Sourced by the scripts that run ON the Brev instance; never run alone.
#
# GR00T_LINE = n1.6 (default) | n1.5 | n1.7. The default is the newest line that needs NO Hugging Face token: N1.6 and N1.5 ship their Eagle backbone inside
# the repo (vendored config, tokenizer and processor; the weights are in the base checkpoint) and their base checkpoints are not gated. N1.7 loads the gated
# nvidia/Cosmos-Reason2-2B and needs a token of an account that accepted its licence. Facts: README "GR00T line", sources in _research/2026-12-12-gr00t-finetune/.
#   line  tag             base model               style of the data/model config                      env
#   n1.6  n1.6.1-release  nvidia/GR00T-N1.6-3B     modality config .py (register_modality_config)      uv sync --python 3.12   (n1.6.1 = n1.6 + pyproject/Dockerfile fixes)
#   n1.5  n1.5-release    nvidia/GR00T-N1.5-3B     data_config CLASS (module:Class) + modality.json    uv venv 3.10 + pip install -e .[base] + flash-attn 2.7.1.post4
#   n1.7  n1.7-release    nvidia/GR00T-N1.7-3B     modality config .py                                 uv sync --python 3.12   (HF token required)
# Layout on the instance (VLA_ROOT defaults to $HOME/vla; the instance user is `shadeform`, not ubuntu - checked with brev exec 2026-12-12):
#   $VLA_ROOT/Isaac-GR00T-<line>  repo at the pinned tag, with its environment (.venv)
#   $VLA_ROOT/data                the prepare_dataset.py output (train/, heldout/, split.json), copied from the laptop (the same for every line)
#   $VLA_ROOT/ckpt/<line>         fine-tune checkpoints (checkpoint-<step>/)      $VLA_ROOT/logs  every log     $VLA_ROOT/eval  eval results
# Env overrides: VLA_ROOT, GR00T_LINE, GR00T_TAG, DATA_DIR, BASE_MODEL. --dry-run prints each command and runs none.
set -uo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLA_ROOT="${VLA_ROOT:-$HOME/vla}"
GR00T_LINE="${GR00T_LINE:-n1.6}"
case "$GR00T_LINE" in
  n1.6) _TAG=n1.6.1-release; _BASE=nvidia/GR00T-N1.6-3B; NEEDS_HF_TOKEN=0; STYLE=cfgpy; PYVER=3.12 ;;
  n1.5) _TAG=n1.5-release;   _BASE=nvidia/GR00T-N1.5-3B; NEEDS_HF_TOKEN=0; STYLE=dataclass; PYVER=3.10 ;;
  n1.7) _TAG=n1.7-release;   _BASE=nvidia/GR00T-N1.7-3B; NEEDS_HF_TOKEN=1; STYLE=cfgpy; PYVER=3.12 ;;
  *) echo "MISSING/ERROR: GR00T_LINE must be n1.6, n1.5 or n1.7 (got '$GR00T_LINE')" >&2; return 2 2>/dev/null || exit 2 ;;
esac
GR00T_TAG="${GR00T_TAG:-$_TAG}"
BASE_MODEL="${BASE_MODEL:-$_BASE}"
REPO="$VLA_ROOT/Isaac-GR00T-$GR00T_LINE"
CKPT_DIR="$VLA_ROOT/ckpt/$GR00T_LINE"
LOG_DIR="$VLA_ROOT/logs"
EVAL_DIR="$VLA_ROOT/eval"
CONFIG_PY="$PKG/cell04_gr00t_config.py"                     # n1.6, n1.7
DATA_CONFIG_N15="cell04_n15_data_config:Cell04DataConfig"   # n1.5 (module on PYTHONPATH=$PKG)
EMBODIMENT="${EMBODIMENT:-NEW_EMBODIMENT}"                  # n1.5 takes the lower-case value new_embodiment
[ "$GR00T_LINE" = n1.5 ] && EMBODIMENT=new_embodiment
PORT="${PORT:-5555}"
DRY=0
export PATH="$HOME/.local/bin:$PATH"

# python in the line's environment: `gpy <args>` runs inside $REPO (uv-managed for n1.6/n1.7, a plain venv for n1.5)
gpy() { if [ "$GR00T_LINE" = n1.5 ]; then PYTHONPATH="$PKG${PYTHONPATH:+:$PYTHONPATH}" "$REPO/.venv/bin/python" "$@"; else uv run python "$@"; fi; }

say() { echo "[$(basename "${0:-vla}")] $*"; }
die() { echo "MISSING/ERROR: $*" >&2; exit 2; }
run() { echo "+ $*"; if [ "$DRY" = 1 ]; then return 0; fi; "$@" || { rc=$?; echo "FAILED rc=$rc: $*" >&2; exit "$rc"; }; }

# the dataset folder: $DATA_DIR, $VLA_ROOT/data, or one level down (brev copy may nest the folder)
find_data() {
  local c
  for c in "${DATA_DIR:-}" "$VLA_ROOT/data" "$VLA_ROOT/data/gr00t-c02" "$VLA_ROOT/data/"*/; do
    [ -n "$c" ] && [ -d "$c/train" ] && [ -d "$c/heldout" ] && [ -f "$c/split.json" ] && { echo "${c%/}"; return 0; }
  done
  return 1
}

latest_ckpt() { ls -d "$CKPT_DIR"/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2-; }

# GR00T statistics (the loader asserts meta/stats.json; relative actions need meta/relative_stats.json). n1.6/n1.7: stats_cli.py registers our config and calls the
# repo's generate_stats / generate_rel_stats (n1.6's stats.py has no --modality-config-path). n1.5 computes meta/stats.json itself when it loads a dataset. Rerun after a horizon change.
make_stats() {  # <dataset folder>
  if [ "$GR00T_LINE" = n1.5 ]; then say "n1.5 computes meta/stats.json when the dataset is first loaded"; return 0; fi
  ( cd "$REPO" && run uv run python "$PKG/stats_cli.py" --dataset-path "$1" --config "$CONFIG_PY" )
}
