#!/usr/bin/env bash
# Batch after batch of cycle_pull.sh (KIT-ADR-010 am.4: "powtarzaj ... az do skutku"). A batch that is not fully ok ends the loop:
# the cause is fixed, then the loop is started again. Stop by hand: Ctrl-C (the running move gets stop() from its tool).
#   cycle_forever.sh [rounds per batch] [max batches]
set -u
R=${1:-5}; MAX=${2:-20}
for b in $(seq 1 "$MAX"); do
  echo "##### BATCH $b/$MAX ($R rounds) #####"
  out=$(bash code/vision/autorun/cycle_pull.sh "$R" 2>&1 | tee /dev/stderr | grep -E "^CYCLE DONE")
  echo "$out"
  case "$out" in *"ok=$R/$R"*) ;; *) echo "##### LOOP STOPPED after batch $b: $out"; exit 1 ;; esac
done
echo "##### LOOP DONE: $MAX batches"
