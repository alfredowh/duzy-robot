#!/usr/bin/env bash
# cycle_pull.sh with an analysed decision after EVERY operation (KIT-ADR-008 am.5): same motions, same speeds, same poses.
# After each operation code/vision/autorun/op_check.py decides proceed / retry / abort (exit 0 / 10 / 20; anything else = abort) and
# appends to <set>/ops.jsonl; at the end <set>/rounds.md has one row per round and operation.
#   cycle_pull_v2.sh N   (from TASK-realization/, CELL_TOKEN/CELL_HOST in env, Cosmos tunnel on 127.0.0.1:8000, Jetson stream on :8091)
# Differences to cycle_pull.sh (motions unchanged):
# - stills are FRESH frames (op_check grab waits until both cameras delivered 2 frames after the standstill; the old stills were up
#   to ~5 s old and showed the previous pose);
# - the holder check before round 1 and after every put-back is the numeric UPRIGHT column test on cam1 at pre_connector1 (the arm
#   out of view); Cosmos FULL/EMPTY is logged as a warning (it said FULL on a plug lying across the holder);
# - a soft fail at approach1 (offset > 3 mm, frame not at the pose, plug not between the fingers) goes back to pre_connector1 and
#   approaches once more; a second soft fail aborts;
# - after the pull: gripper 10-14 mm + grip_detected AND Cosmos says the holder is EMPTY;
# - after every move: joint error < 0.05 deg vs the taught pose (live) or per replay step (summary.json); force > 1.5x the median of the
#   earlier rounds is a warning.
set -u
N=${1:-5}
PY=~/venvs/cell/bin/python
export PYTHONPATH=$PWD/code/cell/forgisx-cell-api:$PWD/code/cell/tools
PROGRAM=${PROGRAM:-programs/pullplace-reference-j6short}
RUNS=_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs
SET=$RUNS/$(date +%F)-cycle-pull-v2-$(date +%H%M)
REP="$PY -u code/cell/tools/replay.py $PROGRAM --force-limit 1000000 --force-jump 0"
$PY code/vision/board_ref.py "$PROGRAM" || { echo "STOP: board check refused $PROGRAM (KIT-ADR-012 am., team 2026-12-13): nothing was moved"; exit 3; }
RH="$PY -u code/vision/servo/retreat_home.py --program $PROGRAM"
OC="$PY code/vision/autorun/op_check.py"
OPEN="$PY -c \"import os;from cell_api import Cell;c=Cell(os.environ.get('CELL_HOST','192.168.252.29'),os.environ['CELL_TOKEN']);print('open',c.gripper_move(0.1,20))\""
mkdir -p "$SET"; echo "cycle_pull_v2: $N rounds -> $SET"
# KIT-ADR-012 am.1: no motion while a person or an object is in the work area (cam1, fresh frame); wait up to 60 s, then stop
clear() { for i in 1 2 3 4 5 6; do $PY code/vision/autorun/workspace_clear.py --save "$SET/cam1/clear_$1_$i.jpg" && return 0; echo "work area not clear before $1 (try $i)"; sleep 8; done; echo "STOP: work area not clear before $1"; return 1; }
# op <round> <attempt> <label> <op_check args...>  -> prints the decision word, the op_check line goes to the console
op() { local k=$1 a=$2 l=$3; shift 3; $OC "$@" --set "$SET" --round "$k" --attempt "$a" --label "$l" > /dev/null; case $? in 0) echo proceed ;; 10) echo retry ;; *) echo abort ;; esac; }
grab() { $OC grab --set "$SET" --tag "$1" > /dev/null || { echo "FAIL: stills $1"; return 1; }; }
moved() { [ "$(op "$1" "${3:-1}" "$2" after_move --pose "$2" --program "$PROGRAM")" = proceed ] || { echo "ABORT round $1: after_move $2"; return 1; }; }
# holder_check <round> <tag> <op>: fresh cam1 at the hover pose, numeric upright test; a retry looks once more
holder_check() {
  local k=$1 tag=$2 o=$3 d a
  for a in 1 2; do
    grab "${tag}_a$a" || return 1
    d=$(op "$k" "$a" "$tag" "$o" --cam1 "$SET/cam1/${tag}_a$a.jpg")
    [ "$d" = proceed ] && return 0
    [ "$d" = abort ] && break
  done
  echo "ABORT round $k: $o: the plug does not stand upright in the holder (see $SET/cam1/${tag}_a$a.jpg)"; return 1
}

$RH --speed 0.15 --via pre_connector1 || { echo "FAIL: to pre_connector1"; echo "CYCLE DONE ok=0/$N -> $SET (start failed)"; exit 1; }
moved 0 pre_connector1 || { $OC report --set "$SET"; echo "CYCLE DONE ok=0/$N -> $SET (the arm waits at pre_connector1)"; exit 1; }
holder_check 1 r1_0_hover before_round || { $OC report --set "$SET"; echo "CYCLE DONE ok=0/$N -> $SET (the arm waits at pre_connector1)"; exit 1; }
ok=0
for k in $(seq 1 "$N"); do
  echo "=== ROUND $k/$N ==="
  clear approach_r$k || break
  eval "$OPEN" || { echo "FAIL round $k: open"; break; }
  # approach1 with one retry from pre_connector1
  d=abort
  for a in 1 2; do
    $RH --speed 0.15 --via approach1 || { echo "FAIL round $k: approach"; d=fail; break; }
    moved "$k" approach1 "$a" || { d=fail; break; }
    grab "r${k}_1_approach1_a$a" || { d=fail; break; }
    d=$(op "$k" "$a" approach1 after_approach --cam2 "$SET/cam2/r${k}_1_approach1_a$a.jpg")
    echo "after_approach attempt $a: $d"
    [ "$d" = retry ] || break
    # NEW motion (not in cycle_pull.sh): approach1 -> pre_connector1 for the retry; someone at the STOP the first time it runs
    clear approach_r${k}_back || { d=fail; break; }
    $RH --speed 0.15 --via pre_connector1 || { echo "FAIL round $k: back to pre_connector1 for the retry"; d=fail; break; }
    moved "$k" pre_connector1 "$a" || { d=fail; break; }
    clear approach_r${k}_retry || { d=fail; break; }
  done
  [ "$d" = proceed ] || { echo "ABORT round $k: after_approach $d"; break; }
  $REP --from-pose approach1 --to-pose lift_up --yes --speed 0.25 --lin-speed 0.02 --run-dir "$SET/r$k-pull" || { echo "FAIL round $k: pull-out"; break; }
  [ "$(op "$k" 1 "approach1->lift_up" after_move --summary "$SET/r$k-pull/summary.json")" = proceed ] || { echo "ABORT round $k: after_move pull-out"; break; }
  # grasp + pull-out: gripper + holder EMPTY on a fresh cam1 frame; a retry looks once more (the gripper is read again too)
  d=abort
  for a in 1 2; do
    grab "r${k}_2_lift_up_a$a" || break
    d=$(op "$k" "$a" lift_up after_grasp_pull --cam1 "$SET/cam1/r${k}_2_lift_up_a$a.jpg")
    echo "after_grasp_pull attempt $a: $d"
    [ "$d" = retry ] || break
  done
  [ "$d" = proceed ] || { echo "ABORT round $k: after_grasp_pull $d (plug not held or holder not empty)"; break; }
  clear putback_r$k || break
  $RH --speed 0.1 --via pull_out grasp1 || { echo "FAIL round $k: put-back"; break; }
  # open FIRST, then check the move: an abort must never leave the gripper closed on an inserted plug
  eval "$OPEN" || { echo "FAIL round $k: open after put-back"; break; }
  moved "$k" grasp1 || break
  sleep 1
  # leave along the plug axis with a slow JOINT move to pull_out: J5 stays at -2 deg (a vertical move_l from grasp1 crossed J5 = 0,
  # the wrist singularity, and the controller aborted it on 2026-12-13 00:22)
  $RH --speed 0.05 --via pull_out || { echo "FAIL round $k: slow leave to pull_out"; break; }
  moved "$k" pull_out || break
  grab "r${k}_3_put_back" || true            # record only: the gripper hides the holder from cam1 here
  clear return_r$k || break
  $RH --speed 0.15 --via pre_connector1 || { echo "FAIL round $k: back to pre_connector1"; break; }
  moved "$k" pre_connector1 || break
  holder_check "$k" "r${k}_4_after_put_back" after_put_back || break
  ok=$((ok+1)); echo "ROUND $k OK"
done
$OC report --set "$SET" > /dev/null && echo "rounds: $SET/rounds.md"
echo "CYCLE DONE ok=$ok/$N -> $SET (the arm waits at pre_connector1)"
