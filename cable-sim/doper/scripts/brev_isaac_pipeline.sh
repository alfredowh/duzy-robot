#!/usr/bin/env bash
# Generate Isaac Sim Replicator data for one plug and fine-tune its DOPER model (Brev H200).
# Usage, on the VM from ~/doper:
#   nohup scripts/brev_isaac_pipeline.sh <SFP|SC> > work/isaac_<label>.log 2>&1 &
# Inputs on the VM: ~/cell (cable_cell.usda, cable_station.usdc, assets/, textures/),
# work/objects/<label>, work/backgrounds, work/runs/<label>/best.pth (the start weights),
# the DOPER venv (.venv, scripts/brev_setup.sh) and the Isaac Sim venv (installed if missing).
# Settings (environment variables, defaults in brackets):
#   TRAIN_FRAMES [30000]  VAL_FRAMES [600]  ENVS [16]  TILE [1024]  SUBFRAMES [2]
#   PARALLEL [2] generator processes at the same time   FX ["0.7 0.85 1.0 1.2 1.45"]
#   JPEG_QUALITY [95]  EPOCHS [10]  LR [2.5e-4]  INIT [work/runs/<label>/best.pth]  SKIP_GEN [0]  SKIP_TRAIN [0]
# Output: work/isaac_data/<label>/{train,val}, work/runs/isaac_<label>/best.pth and
# work/runs_isaac_<label>.tar (+ .sha256). Finished chunks are kept, so a rerun resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
DOPER=$PWD
LABEL=${1^^}
l=${LABEL,,}
[[ $LABEL == SFP || $LABEL == SC ]] || { echo "Label must be SFP or SC"; exit 2; }
TRAIN_FRAMES=${TRAIN_FRAMES:-30000}
VAL_FRAMES=${VAL_FRAMES:-600}
ENVS=${ENVS:-16}
TILE=${TILE:-1024}
SUBFRAMES=${SUBFRAMES:-2}
PARALLEL=${PARALLEL:-2}
read -r -a FX <<< "${FX:-0.7 0.85 1.0 1.2 1.45}"
JPEG_QUALITY=${JPEG_QUALITY:-95}
EPOCHS=${EPOCHS:-10}
LR=${LR:-2.5e-4}
INIT=${INIT:-$DOPER/work/runs/$l/best.pth}
CELL=${CELL:-$HOME/cell}
ISAAC_ENV=${ISAAC_ENV:-$HOME/isaac/env}
DATA=$DOPER/work/isaac_data/$l
export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES
seed_base=$([[ $LABEL == SFP ]] && echo 5000 || echo 7000)
echo "== $(date -u) pipeline $LABEL: $TRAIN_FRAMES train + $VAL_FRAMES val images, $ENVS envs, tile $TILE"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h / | tail -1

if [[ ! -x $ISAAC_ENV/bin/python ]]; then
    echo "== Installing Isaac Sim 6.2.0"
    uv venv -q -p 3.12 "$ISAAC_ENV"
    UV_LINK_MODE=hardlink uv pip install -p "$ISAAC_ENV/bin/python" "isaacsim[all,extscache]==6.2.0.0" \
        --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
fi

generate() {  # split frames seed fx prefix
    local split=$1 frames=$2 seed=$3 fx=$4 prefix=$5
    local done=$DATA/$split/annotations_${prefix%_}.json
    if [[ -s $done ]]; then echo "chunk $split/$prefix exists"; return 0; fi
    "$ISAAC_ENV/bin/python" isaac/generate.py --label "$LABEL" --out "$DATA" --split "$split" \
        --frames "$frames" --envs "$ENVS" --tile "$TILE" --subframes "$SUBFRAMES" --seed "$seed" \
        --fx-scale "$fx" --prefix "$prefix" --jpeg-quality "$JPEG_QUALITY" --check 40 --stage "$CELL/cable_cell.usda" \
        --textures "$CELL/textures" "$DOPER/work/backgrounds/images" \
        > "$DOPER/work/gen_${l}_${split}_${prefix%_}.log" 2>&1
    grep -h "^DONE" "$DOPER/work/gen_${l}_${split}_${prefix%_}.log"
}

if [[ ${SKIP_GEN:-0} != 1 ]]; then
    echo "== $(date -u) generating"
    t0=$(date +%s)
    n=${#FX[@]}
    per=$(( (TRAIN_FRAMES + n - 1) / n ))
    jobs_run=0
    for k in "${!FX[@]}"; do
        generate train "$per" $((seed_base + k)) "${FX[$k]}" "c${k}_" &
        jobs_run=$((jobs_run + 1))
        if (( jobs_run >= PARALLEL )); then wait -n; jobs_run=$((jobs_run - 1)); fi
    done
    wait
    generate val "$VAL_FRAMES" $((seed_base + 99)) 1.0 "v0_"
    "$ISAAC_ENV/bin/python" isaac/merge_coco.py "$DATA/train"
    "$ISAAC_ENV/bin/python" isaac/merge_coco.py "$DATA/val"
    "$ISAAC_ENV/bin/python" isaac/fix_visibility.py "$DATA/train" "$DATA/val"
    cp "$DATA/train/keypoints_3d.json" "$DATA/keypoints_3d.json"
    t1=$(date +%s)
    echo "== generation took $(( (t1 - t0) / 60 )) min"
    du -sh "$DATA"
    df -h / | tail -1
fi

if [[ ${SKIP_TRAIN:-0} != 1 ]]; then
    echo "== $(date -u) fine-tuning from $INIT"
    [[ -s $INIT ]] || { echo "Missing $INIT"; exit 3; }
    source .venv/bin/activate
    unset PYTHONPATH
    # Keep only best.pth and last.pth (no epoch_*.pth: the disk is small).
    DATA=$DATA RUN=isaac_$l scripts/train.sh "$l" "$EPOCHS" --init-from "$INIT" --lr "$LR" \
        --save-interval 100000 > "work/train_isaac_$l.log" 2>&1
    grep "val epoch" "work/train_isaac_$l.log" | tail -n 3 | cut -c1-160
    git -C upstream rev-parse HEAD > work/upstream_revision.txt
    tar --exclude='*/last.pth' --exclude='*/epoch_*.pth' -cf "work/runs_isaac_$l.tar" \
        -C work "runs/isaac_$l" upstream_revision.txt
    sha256sum "work/runs_isaac_$l.tar" > "work/runs_isaac_$l.tar.sha256"
fi
echo "== $(date -u) Pipeline $LABEL finished"
