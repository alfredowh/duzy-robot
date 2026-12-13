#!/usr/bin/env bash
# Adaptive pull-out rounds on cell 04 (KIT-ADR-008 am.5, am.6, am.9): look, estimate, correct, act, learn; vision-aligned put-back.
#   cycle_adaptive.sh ROUNDS [--estimator goal_image|c1|c2] [--dry-run] [--backend cell|sim] [other rounds.py options]
#   cycle_adaptive.sh 1 --to-port [--dry-run]   (KIT-ADR-008 am.13: grasp + pull, carry to Port A pre-insert, stop, carry back holding)
# Run from TASK-realization/. Live: CELL_TOKEN (and CELL_HOST) in the environment, Jetson stream on 127.0.0.1:8091, Cosmos tunnel on
# 127.0.0.1:8000. The round logic is code/vision/adaptive/rounds.py (see its docstring); this wrapper sets the python and the paths.
# Python: ~/venvs/ml (cell_api from the repo, numpy, scipy, yaml, cv2, onnxruntime); ADAPTIVE_PY overrides it.
set -u
[ $# -ge 1 ] || { echo "usage: cycle_adaptive.sh ROUNDS [--estimator goal_image|c1|c2] [--dry-run] [...]"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
TASK=$(cd "$HERE/../../.." && pwd)
PY=${ADAPTIVE_PY:-$HOME/venvs/ml/bin/python}
export PYTHONPATH="$TASK/code/cell/forgisx-cell-api:$TASK/code/cell/tools:$TASK/code/vision:$HERE${PYTHONPATH:+:$PYTHONPATH}"
export OP_CHECK_PY=${OP_CHECK_PY:-$PY}
cd "$TASK" || exit 2
# Backend (KIT-ADR-015 am.1): VISION_BACKEND=cell|sim or --backend cell|sim; sim drives the SimCell (SIM_HOST, SIM_PORT 5561, frames on
# SIM_STREAM_PORT 8092; tunnel: ssh -N -L 5561:127.0.0.1:5561 -L 8092:127.0.0.1:8092 vision-servo-l40s) and never sees the real token.
BACKEND=${VISION_BACKEND:-cell}
prev=""
for x in "$@"; do
  case "$x" in --backend=*) BACKEND=${x#--backend=} ;; esac
  [ "$prev" = "--backend" ] && BACKEND=$x
  prev=$x
done
case "$BACKEND" in cell|sim) ;; *) echo "REFUSED: backend '$BACKEND' (cell|sim)"; exit 2 ;; esac
export VISION_BACKEND=$BACKEND
if [ "$BACKEND" = sim ]; then
  unset CELL_TOKEN CELL_HOST CAM_STREAM
  echo "backend sim: SimCell ${SIM_HOST:-127.0.0.1}:${SIM_PORT:-5561}, frames http://${SIM_HOST:-127.0.0.1}:${SIM_STREAM_PORT:-8092}"
else
  case " $* " in
    *" --dry-run "*) ;;
    *) [ -n "${CELL_TOKEN:-}" ] || { echo "REFUSED: CELL_TOKEN is not set (live run)"; exit 3; } ;;
  esac
fi
exec "$PY" -u "$HERE/rounds.py" "$@"
