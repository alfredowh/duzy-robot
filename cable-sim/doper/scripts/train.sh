#!/usr/bin/env bash
# Train one DOPER plug model.
# Usage: scripts/train.sh <sfp|sc> <epochs> [extra doper.train flags...]
# Output: work/runs/<label>/ (best.pth, logs). The seed is fixed at 42.
# DATA=<coco root> and RUN=<run name> override the data (work/data/<label>) and the
# run directory (work/runs/<label>). Later flags override earlier ones (e.g. --lr).
# lr 5e-4 without AMP as in upstream doper/recipes/train_example.yaml. The CLI default
# (lr 2e-3 with AMP) diverged at epoch 9 (non-finite loss in every later batch).
# Each batch of 32 holds 22 rendered plugs, 4 empty-holder negatives and
# 6 plug composites on the simulated cell (work/backgrounds, split by board pose).
set -euo pipefail
cd "$(dirname "$0")/.."
DOPER=$PWD
label=$1 epochs=$2
shift 2
data=${DATA:-$DOPER/work/data/$label}
bg=$DOPER/work/backgrounds
cd upstream
python -m doper.train \
    --data-root "$data" --keypoints-3d "$data/keypoints_3d.json" --num-keypoints 48 \
    --work-dir "$DOPER/work/runs/${RUN:-$label}" --epochs "$epochs" --seed 42 \
    --batch-size 32 --num-workers 6 --lr 5e-4 --no-amp \
    --background --background-dir "$bg" --background-splits-json "$bg/splits.json" \
    --positive-per-batch 22 --negative-per-batch 4 --composite-per-batch 6 \
    --background-blur-sigma-max 1.5 \
    "$@"
