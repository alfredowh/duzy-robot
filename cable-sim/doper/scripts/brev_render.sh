#!/usr/bin/env bash
# Render the train and val splits for both plugs on the Brev VM.
# Usage (from ~/doper): nohup scripts/brev_render.sh [n_train] [n_val] > render.log 2>&1 &
# The seeds differ for each plug and split, so no render repeats.
set -euo pipefail
cd "$(dirname "$0")/.."
n_train=${1:-2000} n_val=${2:-150}
export DOPER_BLENDER=$PWD/blender/blender
source .venv/bin/activate
rm -rf work/data/sfp/vmtest
render() {
    local label=$1 seed=$2
    scripts/render.sh "$label" train "$n_train" 4 "$seed" > "work/render_${label}_train.log" 2>&1
    scripts/render.sh "$label" val "$n_val" 4 $((seed + 1)) > "work/render_${label}_val.log" 2>&1
    echo "$label render done: $(ls work/data/$label/train/images | wc -l) train, $(ls work/data/$label/val/images | wc -l) val"
}
mkdir -p work
date
render sfp 1000 &
render sc 2000 &
wait
date
