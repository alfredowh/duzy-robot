#!/usr/bin/env bash
# Stage 20: episodes -> LeRobot dataset for ACT (local-only/datasets/lerobot-c02), via act/episodes_to_lerobot.py (extract, then lerobot).
#   ./20_to_lerobot.sh [--dry-run] [--cams "cam2"|"cam1 cam2"] [--outcomes "success"] [--use-cell-datasets]
# extract needs ~/venvs/cell (mcap); lerobot needs lerobot[dataset] (~/venvs/hack, or run this step on the Brev instance).
# --use-cell-datasets: the organisers' `cell-datasets` converter; its command line is NOT verified here, so you give it: CELL_DATASETS_CMD='...'
#   (docs: https://cell-api.readthedocs.io/en/latest/datasets/). Time (estimate): minutes per 10 episodes (JPEG resize + write).
STAGE=20_to_lerobot
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
CAMS="cam2"; OUTCOMES="success"; USE_CD=0
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --cams) CAMS="$2"; shift ;; --outcomes) OUTCOMES="$2"; shift ;; --use-cell-datasets) USE_CD=1 ;; esac; shift; done
INTER="$DATASETS_DIR/c02-intermediate"; OUT="$DATASETS_DIR/lerobot-c02"

if [ ! -d "$EPISODES_DIR" ] || ! ls "$EPISODES_DIR"/*/uploaded.json >/dev/null 2>&1; then
  miss "complete episodes in $EPISODES_DIR" "run ./10_fetch_episodes.sh (needs the team key from the organisers)"
fi
if [ "$USE_CD" = 1 ]; then
  command -v cell-datasets >/dev/null 2>&1 || miss "the cell-datasets command" "pip install cell-api[datasets] in ~/venvs/hack (see the docs link in this script), or drop --use-cell-datasets"
  [ -n "${CELL_DATASETS_CMD:-}" ] || miss "the cell-datasets command line (unverified here)" "read https://cell-api.readthedocs.io/en/latest/datasets/ and export CELL_DATASETS_CMD='cell-datasets ... --out $OUT'"
  [ -z "${CELL_DATASETS_CMD:-}" ] || { say "using the organisers' converter"; run bash -c "$CELL_DATASETS_CMD"; }
  finish
fi
need_venv_module cell mcap "episode reading"
need_venv_module hack lerobot "LeRobot dataset write (or run the lerobot half on the Brev instance)"
run mkdir -p "$DATASETS_DIR"
# shellcheck disable=SC2086
run "$(venv_py cell)" "$VISION/act/episodes_to_lerobot.py" extract --episodes "$EPISODES_DIR" --out "$INTER" --outcomes $OUTCOMES --cameras cam1 cam2
# shellcheck disable=SC2086
run "$(venv_py hack)" "$VISION/act/episodes_to_lerobot.py" lerobot --intermediate "$INTER" --out "$OUT" --cams $CAMS --images
say "next: 42_train_act.sh (copies $OUT to Brev)"
finish
