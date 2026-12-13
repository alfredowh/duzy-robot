#!/usr/bin/env bash
# Full C02 end-A pass with the side approach (KIT-ADR-004 am.6): pull plug 1, side approach, vertical descent, insert into
# port 2 (Port A, insert <= 5 mm/s), release/press as taught, retreat back along the side path, home.
# Each replay stage is a cell episode (record_start/record_stop); cam1 + cam2 stills only at standstill.
#   full_side.sh [--dry-run]       (from TASK-realization/, CELL_TOKEN / CELL_HOST in the environment)
set -u
DRY=${1:-}
PY=~/venvs/cell/bin/python
export PYTHONPATH=$PWD/code/cell/forgisx-cell-api:$PWD/code/cell/tools
RUNS=_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs
SET=$RUNS/$(date +%F)-full-side-$(date +%H%M)
REP="$PY -u code/cell/tools/replay.py programs/pullplace-reference --force-limit 1000000 --force-jump 0"
$PY code/vision/board_ref.py programs/pullplace-reference || { echo "STOP: board check refused programs/pullplace-reference (KIT-ADR-012 am., team 2026-12-13): nothing was moved"; exit 3; }
step() { echo "== $*"; }
fail() { echo "FAIL: $*"; exit 1; }
if [ "$DRY" = "--dry-run" ]; then
  $REP --to-pose lift_up --dry-run --speed 0.25 --lin-speed 0.02 | tail -3
  $REP --from-pose lin_pre_insert --to-pose lin_retreat --dry-run --speed 0.15 --lin-speed 0.01 | tail -25
  exit 0
fi
mkdir -p "$SET"; echo "full_side -> $SET"
stills() { $PY -u code/vision/autorun/stills.py "$SET" "$1" || fail "stills $1"; }
step 1 stills start; stills 0_start
step 2 approach; $REP --to-pose approach1 --yes --speed 0.25 --lin-speed 0.02 --run-dir "$SET/s2-approach" || fail approach
stills 1_approach1
step 3 grasp + pull-out; $REP --from-pose approach1 --to-pose lift_up --yes --speed 0.25 --lin-speed 0.02 --run-dir "$SET/s3-pull" || fail pull-out
$PY -c "import os,sys,time;from cell_api import Cell;c=Cell(os.environ.get('CELL_HOST','192.168.252.29'),os.environ['CELL_TOKEN'])
for i in range(5):
    try:
        g=c.gripper_state(); break
    except Exception as e:
        print('retry',e); time.sleep(1)
else:
    sys.exit(1)
ok=g['grip_detected'] and 0.010<=g['width']<=0.014;print('HOLDING' if ok else 'NOT HOLDING',round(g['width']*1000,1),'mm');sys.exit(0 if ok else 1)
" || fail "plug not held after pull-out"
stills 2_lift_up
step 4 side approach; $PY -u code/vision/servo/retreat_home.py --speed 0.15 --via side_w0a_wrist_trade side_w0b_wrist_trade side_w0c_wrist_trade side_w1_retreat side_w1a_reorient side_w1b_reorient side_w2_reorient side_v_above_pre_insert || fail "side approach"
stills 3_above_pre_insert
step 5 vertical descent; $PY -u code/vision/servo/move_l_to.py lin_pre_insert --speed 0.01 || fail "vertical descent"
stills 4_pre_insert
step 6 insert + release; $REP --from-pose lin_pre_insert --to-pose lin_retreat --yes --speed 0.15 --lin-speed 0.01 --run-dir "$SET/s6-insert" || fail "insert"
stills 5_after_insert
step 7 retreat along the side path; $PY -u code/vision/servo/retreat_home.py --speed 0.15 --via side_v_above_pre_insert side_w2_reorient side_w1b_reorient side_w1a_reorient side_w1_retreat side_w0c_wrist_trade side_w0b_wrist_trade side_w0a_wrist_trade pre_connector1 start || fail "retreat"
stills 6_home
echo "FULL SIDE PASS OK -> $SET"
