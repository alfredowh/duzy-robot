#!/usr/bin/env bash
# Repeat the fast pull-out of plug 1 (run 5 start -> lift_up) N times, with put-back into the holder and home between.
# Owner BB 2026-12-12 ~22:40: "powtarzaj ten ruch". Stills (cam1 + cam2) only at standstill. Any failure ends the loop.
#   repeat_pull.sh [--record-episode] N     (CELL_TOKEN / CELL_HOST in the environment; run from TASK-realization/)
# --record-episode: one own episode per run (code/vision/record/record_episode.py: cam1 + cam2 from the Jetson stream, read-only state at 10 Hz)
#   from the start stills to the grip check after lift_up; outcome = the grip check. Written to local-only/episodes_own of the main checkout.
set -u
REC=0
if [ "${1:-}" = "--record-episode" ]; then REC=1; shift; fi
N=${1:-3}
PY=~/venvs/cell/bin/python
export PYTHONPATH=$PWD/code/cell/forgisx-cell-api:$PWD/code/cell/tools
RUNS=_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs
SET=$RUNS/$(date +%F)-repeat-pull-$(date +%H%M)
$PY code/vision/board_ref.py programs/pullplace-reference || { echo "STOP: board check refused programs/pullplace-reference (KIT-ADR-012 am., team 2026-12-13): nothing was moved"; exit 3; }
mkdir -p "$SET"
echo "repeat_pull: $N runs -> $SET"
REC_PID=""; REC_OUT=""
rec_start() {  # rec_start k : background recorder, outcome file written by rec_stop
  [ "$REC" = 1 ] || return 0
  REC_OUT="$SET/episode-$1.outcome"; rm -f "$REC_OUT"
  $PY -u code/vision/record/record_episode.py record --task "c02 pull the SFP plug out of its holder" --outcome-file "$REC_OUT" \
      > "$SET/episode-$1.log" 2>&1 &
  REC_PID=$!
  echo "recording episode $1 (pid $REC_PID, log $SET/episode-$1.log)"
}
rec_stop() {  # rec_stop success|failure : stops the recorder (SIGTERM) and waits for the episode to be written
  [ -n "$REC_PID" ] || return 0
  echo "$1" > "$REC_OUT"
  kill -TERM "$REC_PID" 2>/dev/null; wait "$REC_PID" 2>/dev/null
  tail -n 2 "${REC_OUT%.outcome}.log"
  REC_PID=""
}
trap 'rec_stop failure' EXIT
for k in $(seq 1 "$N"); do
  echo "=== RUN $k/$N ==="
  $PY -u code/vision/autorun/stills.py "$SET" "r${k}_0_start" || { echo "FAIL run $k: stills at start"; exit 1; }
  rec_start "$k"
  $PY -u code/cell/tools/replay.py programs/pullplace-reference --to-pose approach1 --yes --speed 0.25 --lin-speed 0.02 \
      --force-limit 1000000 --force-jump 0 --run-dir "$SET/run-$k-approach" || { echo "FAIL run $k: approach replay"; exit 1; }
  $PY -u code/vision/autorun/stills.py "$SET" "r${k}_0b_approach1" || { echo "FAIL run $k: stills at approach1"; exit 1; }
  $PY -u code/cell/tools/replay.py programs/pullplace-reference --from-pose approach1 --to-pose lift_up --yes --speed 0.25 --lin-speed 0.02 \
      --force-limit 1000000 --force-jump 0 --run-dir "$SET/run-$k-pull" || { echo "FAIL run $k: pull-out replay"; exit 1; }
  $PY -u code/vision/autorun/stills.py "$SET" "r${k}_1_lift_up" || { echo "FAIL run $k: stills at lift_up"; exit 1; }
  $PY -c "import os,sys,time;from cell_api import Cell;c=Cell(os.environ.get('CELL_HOST','192.168.252.29'),os.environ['CELL_TOKEN'])
for i in range(5):
    try:
        g=c.gripper_state(); break
    except Exception as e:
        print('gripper_state retry',i+1,e); time.sleep(1)
else:
    sys.exit(1)
ok=g['grip_detected'] and 0.010<=g['width']<=0.014;print('HOLDING' if ok else 'NOT HOLDING',round(g['width']*1000,1),'mm');sys.exit(0 if ok else 1)
" \
      || { rec_stop failure; echo "FAIL run $k: plug not held after pull-out"; exit 1; }
  rec_stop success
  $PY -u code/vision/servo/retreat_home.py --speed 0.1 --via pull_out grasp1 || { echo "FAIL run $k: put-back"; exit 1; }
  $PY -c "import os;from cell_api import Cell;c=Cell(os.environ.get('CELL_HOST','192.168.252.29'),os.environ['CELL_TOKEN']);print('open',c.gripper_move(0.1,20))" \
      || { echo "FAIL run $k: gripper open"; exit 1; }
  $PY -u code/vision/autorun/stills.py "$SET" "r${k}_2_put_back" || true
  $PY -u code/vision/servo/retreat_home.py --speed 0.15 --via pre_connector1 start || { echo "FAIL run $k: home"; exit 1; }
  echo "RUN $k OK"
done
echo "ALL $N RUNS OK"
