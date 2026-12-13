#!/usr/bin/env bash
# All offline tests of the pipeline. Never touches brev, ssh, the cell or the network. Needs ~/venvs/cell (numpy, cv2, mcap, mcap_ros2).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; rc=0
PY="${FORGIS_VENV_ROOT:-$HOME/venvs}/cell/bin/python"
bash "$HERE/test_stages.sh" || rc=1
"$PY" "$HERE/test_extract_frames.py" || rc=1
"$PY" "$HERE/test_c2_detect.py" || rc=1
python3 "$HERE/test_merge_coco.py" || rc=1
exit $rc
