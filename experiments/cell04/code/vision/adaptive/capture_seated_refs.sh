#!/usr/bin/env bash
# Capture cam1/cam2 references with the plug seated in its holder, at pull_out and approach1 (for the vision-aligned put-back,
# KIT-ADR-008 am.9). Waits up to 180 s for a clear work area; open gripper; slow moves; back to pre_connector1.
set -u
export PYTHONPATH=$PWD/code/cell/forgisx-cell-api
PY=~/venvs/cell/bin/python; REF=code/vision/adaptive/refs_seated; RH="$PY -u code/vision/servo/retreat_home.py --program programs/pullplace-reference-j6short"
$PY code/vision/board_ref.py programs/pullplace-reference-j6short || { echo "STOP: board check refused programs/pullplace-reference-j6short (KIT-ADR-012 am., team 2026-12-13): nothing was moved"; exit 3; }
mkdir -p $REF
waitclear() { for i in $(seq 1 30); do $PY code/vision/autorun/workspace_clear.py --save $REF/clear_$1.jpg && return 0; sleep 3; done; echo "STOP: work area not clear before $1"; return 1; }
waitclear start || exit 1
[ "$($PY code/vision/solution/runtime/holder_numeric.py $REF/clear_start.jpg | cut -d' ' -f1)" = "FULL" ] || { echo "STOP: holder not FULL"; exit 1; }
$PY -c "import os;from cell_api import Cell;c=Cell(os.environ['CELL_HOST'],os.environ['CELL_TOKEN']);print('open',c.gripper_move(0.1,20))" || exit 1
$RH --speed 0.1 --via pull_out || exit 1
$PY -u code/vision/autorun/stills_stream.py $REF seated_at_pull_out || exit 1
waitclear approach || exit 1
$RH --speed 0.05 --via approach1 || exit 1
$PY -u code/vision/autorun/stills_stream.py $REF seated_at_approach1 || exit 1
$RH --speed 0.05 --via pull_out pre_connector1 || exit 1
echo "REFS DONE"
