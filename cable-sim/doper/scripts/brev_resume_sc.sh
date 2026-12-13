#!/usr/bin/env bash
# Resume the SC model alone (after scripts/brev_train.sh exits, if it runs on this VM).
# The first SC run hit CUDA OOM when both models shared the GPU (SFP validation spike).
set -euo pipefail
cd "$(dirname "$0")/.."
epochs=${1:-60}
source .venv/bin/activate
while pgrep -f brev_train.sh >/dev/null; do sleep 60; done
date
[[ -f work/train_sc.log ]] && mv work/train_sc.log work/train_sc_oom.log
git -C upstream rev-parse HEAD > work/upstream_revision.txt
scripts/train.sh sc "$epochs" --resume "$PWD/work/runs/sc/last.pth" > work/train_sc.log 2>&1
date
tar --exclude='*/last.pth' --exclude='*/epoch_*.pth' -cf work/runs.tar -C work runs upstream_revision.txt
sha256sum work/runs.tar > work/runs.sha256
echo "SC resume finished"
