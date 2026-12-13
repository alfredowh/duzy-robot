#!/usr/bin/env bash
# Batch of pull-out + put-back rounds (owner BB 2026-12-13 ~00:20: "kilka rund do home i wyciagaj i odkladaj ... z cosmos i vla oraz pose estimation").
# Per round: Cosmos Reason K0 on the cam1 stream frame (plug in holder?) -> approach1 (stills: pose-benchmark sample) -> grasp + pull-out
# (cell episode) -> grip check -> stills -> put back -> open -> home. Frames from the Jetson stream only (stills_stream.py), never image().
#   batch_pull.sh N [--record-episode]      (from TASK-realization/, CELL_TOKEN/CELL_HOST in env; Cosmos tunnel on 127.0.0.1:8000)
set -u
N=${1:-5}; REC=${2:-}
PY=~/venvs/cell/bin/python
export PYTHONPATH=$PWD/code/cell/forgisx-cell-api:$PWD/code/cell/tools
RUNS=_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs
SET=$RUNS/$(date +%F)-batch-pull-$(date +%H%M)
PROGRAM=${PROGRAM:-programs/pullplace-reference-j6short}   # J6-short: start/home J6 -2 deg (KIT-ADR-004 am.7)
REP="$PY -u code/cell/tools/replay.py $PROGRAM --force-limit 1000000 --force-jump 0"
$PY code/vision/board_ref.py "$PROGRAM" || { echo "STOP: board check refused $PROGRAM (KIT-ADR-012 am., team 2026-12-13): nothing was moved"; exit 3; }
mkdir -p "$SET"; echo "batch_pull: $N rounds -> $SET"
ok=0
for k in $(seq 1 "$N"); do
  echo "=== ROUND $k/$N ==="
  $PY -u code/vision/autorun/stills_stream.py "$SET" "r${k}_0_home" || { echo "FAIL round $k: stills home"; break; }
  K0=$($PY code/vision/supervisor/cosmos_check.py K0 --cam1 "$SET/cam1/r${k}_0_home.jpg" --endpoint http://127.0.0.1:8000/v1 --log "$SET/supervisor.jsonl" 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['state'] or 'UNSURE', d['votes'])" 2>/dev/null || echo "NO-ANSWER")
  echo "cosmos K0: $K0"
  case "$K0" in EMPTY*) echo "STOP round $k: Cosmos says the holder is EMPTY: put the plug back"; break ;; esac
  if [ -n "$REC" ]; then $PY -u code/vision/record/record_episode.py --start "$SET/episode-r$k" --task "c02 pull the SFP plug out of its holder" 2>/dev/null & RECPID=$!; fi
  $REP --to-pose approach1 --yes --speed 0.25 --lin-speed 0.02 --run-dir "$SET/r$k-approach" || { echo "FAIL round $k: approach"; break; }
  $PY -u code/vision/autorun/stills_stream.py "$SET" "r${k}_1_approach1" || true
  $REP --from-pose approach1 --to-pose lift_up --yes --speed 0.25 --lin-speed 0.02 --run-dir "$SET/r$k-pull" || { echo "FAIL round $k: pull-out"; break; }
  if [ -n "$REC" ] && [ -n "${RECPID:-}" ]; then kill -TERM "$RECPID" 2>/dev/null; wait "$RECPID" 2>/dev/null; fi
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
  $PY -u code/vision/servo/retreat_home.py --program $PROGRAM --speed 0.1 --via pull_out grasp1 || { echo "FAIL round $k: put-back"; break; }
  $PY -c "import os;from cell_api import Cell;c=Cell(os.environ.get('CELL_HOST','192.168.252.29'),os.environ['CELL_TOKEN']);print('open',c.gripper_move(0.1,20))" || { echo "FAIL round $k: open"; break; }
  sleep 1
  PYTHONPATH=$PYTHONPATH:$PWD/code/vision/servo:$PWD/code/vision $PY -u code/vision/servo/lift_rel.py 0.04 --speed 0.01 || { echo "FAIL round $k: slow lift after release"; break; }
  $PY -u code/vision/autorun/stills_stream.py "$SET" "r${k}_3_put_back" || true
  $PY -u code/vision/servo/retreat_home.py --program $PROGRAM --speed 0.15 --via pre_connector1 start || { echo "FAIL round $k: home"; break; }
  ok=$((ok+1)); echo "ROUND $k OK"
done
echo "BATCH DONE ok=$ok/$N -> $SET"
