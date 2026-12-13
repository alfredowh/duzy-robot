#!/usr/bin/env bash
# Train one plug model alone on this VM, from scratch, and pack the result.
# Usage (from ~/doper): nohup scripts/brev_train_one.sh <sfp|sc> [epochs] > work/train_one.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
label=$1 epochs=${2:-60}
source .venv/bin/activate
git -C upstream rev-parse HEAD > work/upstream_revision.txt
date
rm -rf "work/runs/$label.diverged"
[[ -d work/runs/$label ]] && mv "work/runs/$label" "work/runs/$label.diverged"
[[ -f work/train_$label.log ]] && mv "work/train_$label.log" "work/train_$label.diverged.log"
scripts/train.sh "$label" "$epochs" > "work/train_$label.log" 2>&1
date
tar --exclude='*/last.pth' --exclude='*/epoch_*.pth' --exclude='*.diverged' \
    -cf "work/runs_$label.tar" -C work "runs/$label" upstream_revision.txt
sha256sum "work/runs_$label.tar" > "work/runs_$label.sha256"
echo "Training $label finished"
