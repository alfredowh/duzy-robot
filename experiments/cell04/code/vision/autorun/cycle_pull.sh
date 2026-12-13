#!/usr/bin/env bash
# Pull-out / put-back cycle that stays above the holder (KIT-ADR-004 am.8): the arm waits at pre_connector1 between rounds, so no
# J4/J6 turn of ~95 deg near the cable and the plug (owner BB 2026-12-13). Only the first move home -> pre_connector1 turns the wrist.
# Per round: Cosmos K0 (cam1 stream) -> open -> approach1 (stills) -> grasp + pull-out + lift_up (cell episode) -> grip check -> stills
# -> put back (pull_out, grasp1 at 0.1 rad/s) -> open -> slow 40 mm vertical lift -> stills -> pre_connector1.
#   cycle_pull.sh N      (from TASK-realization/, CELL_TOKEN/CELL_HOST in env, Cosmos tunnel on 127.0.0.1:8000)
set -u
N=${1:-5}
PY=~/venvs/cell/bin/python
export PYTHONPATH=$PWD/code/cell/forgisx-cell-api:$PWD/code/cell/tools
PROGRAM=${PROGRAM:-programs/pullplace-reference-j6short}
RUNS=_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs
SET=$RUNS/$(date +%F)-cycle-pull-$(date +%H%M)
REP="$PY -u code/cell/tools/replay.py $PROGRAM --force-limit 1000000 --force-jump 0"
$PY code/vision/board_ref.py "$PROGRAM" || { echo "STOP: board check refused $PROGRAM (KIT-ADR-012 am., team 2026-12-13): nothing was moved"; exit 3; }
RH="$PY -u code/vision/servo/retreat_home.py --program $PROGRAM"
LIFT="env PYTHONPATH=$PYTHONPATH:$PWD/code/vision/servo:$PWD/code/vision $PY -u code/vision/servo/lift_rel.py"
OPEN="$PY -c \"import os;from cell_api import Cell;c=Cell(os.environ.get('CELL_HOST','192.168.252.29'),os.environ['CELL_TOKEN']);print('open',c.gripper_move(0.1,20))\""
mkdir -p "$SET"; echo "cycle_pull: $N rounds -> $SET"
$RH --speed 0.15 --via pre_connector1 || { echo "FAIL: to pre_connector1"; exit 1; }
# KIT-ADR-012 am.1: no motion while a person or an object is in the work area (cam1, fresh frame); wait up to 60 s, then stop
clear() { for i in 1 2 3 4 5 6; do $PY code/vision/autorun/workspace_clear.py --save "$SET/cam1/clear_$1_$i.jpg" && return 0; echo "work area not clear before $1 (try $i)"; sleep 8; done; echo "STOP: work area not clear before $1"; return 1; }
ok=0
for k in $(seq 1 "$N"); do
  echo "=== ROUND $k/$N ==="
  $PY -u code/vision/autorun/stills_stream.py "$SET" "r${k}_0_hover" || { echo "FAIL round $k: stills"; break; }
  K0=$($PY code/vision/supervisor/cosmos_check.py K0 --cam1 "$SET/cam1/r${k}_0_hover.jpg" --endpoint http://127.0.0.1:8000/v1 --log "$SET/supervisor.jsonl" 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['state'] or 'UNSURE', d['votes'])" 2>/dev/null || echo "NO-ANSWER")
  echo "cosmos K0: $K0"
  NUM=$($PY code/vision/solution/runtime/holder_numeric.py "$SET/cam1/r${k}_0_hover.jpg" 2>/dev/null | cut -d' ' -f1)
  echo "numeric holder: $NUM"
  # KIT-ADR-008 am.7: the numeric nearest-reference check decides the holder state; Cosmos is logged as a second opinion
  # (it said EMPTY 5/5 on a frame with the plug clearly in, 2026-12-13 00:45). An empty grasp is still caught by the grip check.
  [ "$NUM" != "FULL" ] && { echo "STOP round $k: numeric says the holder is $NUM (not FULL): put the plug back"; break; }
  case "$K0" in EMPTY*) echo "NOTE round $k: Cosmos says EMPTY, numeric says $NUM: proceeding, grip check guards" ;; esac
  clear approach_r$k || break
  eval "$OPEN" || { echo "FAIL round $k: open"; break; }
  $RH --speed 0.15 --via approach1 || { echo "FAIL round $k: approach"; break; }
  $PY -u code/vision/autorun/stills_stream.py "$SET" "r${k}_1_approach1" || true
  $REP --from-pose approach1 --to-pose lift_up --yes --speed 0.25 --lin-speed 0.02 --run-dir "$SET/r$k-pull" || { echo "FAIL round $k: pull-out"; break; }
  $PY -c "import os,sys,time;from cell_api import Cell;c=Cell(os.environ.get('CELL_HOST','192.168.252.29'),os.environ['CELL_TOKEN'])
for i in range(5):
    try:
        g=c.gripper_state(); break
    except Exception as e:
        print('retry',e); time.sleep(1)
else:
    sys.exit(1)
ok=g['grip_detected'] and 0.010<=g['width']<=0.014;print('HOLDING' if ok else 'NOT HOLDING',round(g['width']*1000,1),'mm');sys.exit(0 if ok else 1)
" || { echo "FAIL round $k: plug not held after pull-out"; break; }
  $PY -u code/vision/autorun/stills_stream.py "$SET" "r${k}_2_lift_up" || true
  clear putback_r$k || break
  $RH --speed 0.1 --via pull_out grasp1 || { echo "FAIL round $k: put-back"; break; }
  eval "$OPEN" || { echo "FAIL round $k: open after put-back"; break; }
  sleep 1
  # leave along the plug axis with a slow JOINT move to pull_out: J5 stays at -2 deg (a vertical move_l from grasp1 crossed J5 = 0,
  # the wrist singularity, and the controller aborted it on 2026-12-13 00:22)
  $RH --speed 0.05 --via pull_out || { echo "FAIL round $k: slow leave to pull_out"; break; }
  $PY -u code/vision/autorun/stills_stream.py "$SET" "r${k}_3_put_back" || true
  clear return_r$k || break
  $RH --speed 0.15 --via pre_connector1 || { echo "FAIL round $k: back to pre_connector1"; break; }
  ok=$((ok+1)); echo "ROUND $k OK"
done
echo "CYCLE DONE ok=$ok/$N -> $SET (the arm waits at pre_connector1)"
