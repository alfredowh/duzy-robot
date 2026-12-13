#!/usr/bin/env bash
# Train both plug models on the Brev VM after the render finishes.
# Usage (from ~/doper): nohup scripts/brev_train.sh [epochs] > work/train.log 2>&1 &
# Both runs share the one GPU. Results: work/runs/{sfp,sc}/ and work/runs.tar.
set -euo pipefail
cd "$(dirname "$0")/.."
epochs=${1:-60}
source .venv/bin/activate
# Wait for scripts/brev_render.sh (it prints a date at start and at end).
while pgrep -f brev_render.sh >/dev/null; do sleep 60; done
for label in sfp sc; do
    test -s "work/data/$label/train/annotations.json"
    test -s "work/data/$label/val/annotations.json"
done
git -C upstream rev-parse HEAD > work/upstream_revision.txt
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
status=0
scripts/train.sh sfp "$epochs" > work/train_sfp.log 2>&1 &
sfp=$!
scripts/train.sh sc "$epochs" > work/train_sc.log 2>&1 &
sc=$!
wait "$sfp" || status=$?
wait "$sc" || status=$?
date
tar --exclude='*/last.pth' --exclude='*/epoch_*.pth' -cf work/runs.tar -C work runs upstream_revision.txt
sha256sum work/runs.tar > work/runs.sha256
echo "Training finished with status $status"
exit "$status"
