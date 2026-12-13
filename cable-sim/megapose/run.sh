#!/usr/bin/env bash
# Export the simulation frames, then run and score the upstream model.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
sigma=${BLUR_SIGMA:-0}
[[ $sigma =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "Invalid BLUR_SIGMA" >&2; exit 2; }
export MP_DATA="$(pwd -P)/data"
if [[ $sigma != 0 ]]; then MP_DATA="$MP_DATA/blur-$sigma"; fi
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
py=(.venv/bin/python -I)
if ! "${py[@]}" -c 'import cv2, scipy, numpy; from pxr import Usd' 2>/dev/null; then
    uv pip install --python .venv/bin/python -r requirements.txt
fi
if [[ ${1:-} == --score ]]; then
    shift
    exec "${py[@]}" score.py --data "$MP_DATA" "$@"
fi
"${py[@]}" prepare.py --out "$MP_DATA" --blur "$sigma"
"${py[@]}" score.py --data "$MP_DATA" --check
case ${1:-} in
    --prepare-only) exit 0 ;;
    --bundle)
        # Exclude ground truth, old predictions, weights and simulator files.
        runner=$(pwd -P)
        cd "$MP_DATA"
        tar -czf gpu-inputs.tar.gz --transform='s|^examples/|data/examples/|' \
            examples/*/{camera_data.json,image_rgb.png,inputs/object_data.json,meshes/*/model.ply} \
            -C "$runner" infer.sh
        echo "$MP_DATA/gpu-inputs.tar.gz"
        exit 0 ;;
esac
./infer.sh "$@"
"${py[@]}" score.py --data "$MP_DATA" "$@"
