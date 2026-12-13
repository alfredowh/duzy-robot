#!/usr/bin/env bash
# Render one COCO split for one plug with the DOPER Blender renderer.
# Usage: scripts/render.sh <sfp|sc> <split> <num_images> <num_workers> <seed>
# Output: work/data/<label>/<split>/ (images/, masks/, annotations.json, keypoints_3d.json)
set -euo pipefail
cd "$(dirname "$0")/.."
DOPER=$PWD
label=$1 split=$2 n=$3 workers=$4 seed=$5
obj=$DOPER/work/objects/$label
cfg=$DOPER/configs/render_$label.generated.yaml
sed "s|distractors/PLUG|distractors/$label|" configs/render_plug.yaml > "$cfg"
mkdir -p "$DOPER/work/data/$label"
cd upstream
python rendering/synth_parallel.py --blend-file "$obj/object.blend" --usd "$obj/object.usda" \
    --config "$cfg" --outdir "$DOPER/work/data/$label/$split" \
    --num-images "$n" --num-workers "$workers" --seed "$seed" ${RENDER_EXTRA:-}
cp "$obj/keypoints_3d.json" "$DOPER/work/data/$label/keypoints_3d.json"
