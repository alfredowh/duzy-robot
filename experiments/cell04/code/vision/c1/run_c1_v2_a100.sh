#!/usr/bin/env bash
# C1 v2 retrain on the Brev A100 (KIT-ADR-010 am.5 / am.8): three training variants x three seeds, then one eval of every model (and of v1)
# on the same frames. Run in tmux on the box from ~/c1 after the rsync in reports/2026-12-13-c1-v2/report.md ("Reproduce").
#   ~/c1/code/c1/run_c1_v2_a100.sh            -> ~/c1/out/<variant>-s<seed>/, ~/c1/out/eval/, DONE-c1v2 rc=N
set -u -o pipefail
cd ~/c1 && mkdir -p out
PY=~/c1/venv/bin/python
T=code/c1/train_c1.py
D=data
HELD=$D/heldout_ids.txt
COMMON="--heldout $HELD --aug strong --epochs 60"
rc=0
for s in 0 1 2; do
  $PY $T --format bench --data $D/bench-pullout-synth-v1 $COMMON --seed $s --out out/synth-s$s 2>&1 | tee out/log-synth-s$s.txt || rc=1
  $PY $T --format auto --data $D/bench-pullout-synth-v1 $D/bench-pullout-synth-v1-cosmos $COMMON --seed $s --out out/synth-cosmos-s$s \
    2>&1 | tee out/log-synth-cosmos-s$s.txt || rc=1
  $PY $T --format auto --data $D/bench-pullout-synth-v1 $D/bench-pullout-synth-v1-cosmos $D/c1-real-v1-train --oversample-c1 30 $COMMON \
    --seed $s --out out/synth-cosmos-real-s$s 2>&1 | tee out/log-synth-cosmos-real-s$s.txt || rc=1
done
M=""
[ -f $D/c1-v1/c1.onnx ] && M="--model v1=$D/c1-v1"
for v in synth synth-cosmos synth-cosmos-real; do for s in 0 1 2; do M="$M --model $v-s$s=out/$v-s$s"; done; done
$PY code/c1/eval_c1.py $M --set real-heldout=$D/c1-real-v1-heldout --set real-train=$D/c1-real-v1-train \
  --set real-knownmiss=$D/c1-real-v1-knownmiss --set synth-heldout=$D/bench-pullout-synth-v1:$HELD \
  --set cosmos-heldout=$D/bench-pullout-synth-v1-cosmos:$HELD --out out/eval 2>&1 | tee out/log-eval.txt || rc=1
echo "DONE-c1v2 rc=$rc"
