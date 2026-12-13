#!/usr/bin/env bash
# Offline smoke test of the C02 engine kit: no cell, no sim, no GPU, no token, no network.
#   PY=/path/to/python bash smoke_test.sh
# 1. GATE suites (must be green): guard, board_ref, simgate, cosmos_check (stubbed HTTP), op_check, sc_program.
# 2. dry-run of one full adaptive round with the Port A insert stage on world-1020 (FakeCell, sim goal frames): must end ROUND 1 OK.
# 3. REPORT suites test_adaptive / test_insert_stage: failures listed in known_red.txt are known (red at the source sha too,
#    see README "Tests"); any failure NOT in known_red.txt makes the smoke test fail.
# Runtime state goes to a temp folder (VISION_LOCAL_ONLY), never into the repo.
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
cd "$KIT" || exit 2
export PYTHONPATH="$KIT/code/cell/forgisx-cell-api:$KIT/code/cell/tools:$KIT/code/vision:$KIT/code/vision/adaptive${PYTHONPATH:+:$PYTHONPATH}"
export VISION_LOCAL_ONLY=${VISION_LOCAL_ONLY:-$(mktemp -d)}
unset CELL_TOKEN CELL_HOST NVIDIA_API_KEY HF_TOKEN
T=$VISION_LOCAL_ONLY
echo "kit $KIT; python $("$PY" -c 'import sys; print(sys.executable)'); state $T"
rc=0
echo "=== 1. gate suites"
"$PY" -m pytest -q -p no:cacheprovider code/vision/test_guard.py code/vision/test_board_ref.py code/vision/test_simgate.py \
  code/vision/supervisor/test_cosmos_check.py code/vision/autorun/test_op_check.py code/vision/retarget/test_sc_program.py || rc=1
echo "=== 2. dry-run: one adaptive round + Port A insert, world-1020, FakeCell"
VISION_BACKEND=sim "$PY" -u code/vision/adaptive/rounds.py 1 --dry-run --no-vlm --no-op-check \
  --program programs/pullplace-reference-world-1020 --insert --state-dir "$T/adaptive-dry" --set "$T/run-dry" > "$T/dry.log" 2>&1
tail -2 "$T/dry.log"
grep -q '^ROUND 1 OK' "$T/dry.log" || { echo "dry-run FAILED (log $T/dry.log)"; rc=1; }
echo "=== 3. report suites (known reds in known_red.txt)"
"$PY" -m pytest -q -p no:cacheprovider -rf code/vision/adaptive/test_adaptive.py code/vision/adaptive/test_insert_stage.py > "$T/report.log" 2>&1
tail -1 "$T/report.log"
grep -E '^FAILED' "$T/report.log" | sed -e 's/^FAILED //' -e 's/ - .*//' | sort > "$T/failed.txt"
NEW=$(comm -23 "$T/failed.txt" known_red.txt)
if [ -n "$NEW" ]; then echo "NEW failures (not in known_red.txt):"; echo "$NEW"; rc=1; else echo "no new failures ($(wc -l < "$T/failed.txt") known)"; fi
echo "SMOKE rc=$rc"
exit $rc
