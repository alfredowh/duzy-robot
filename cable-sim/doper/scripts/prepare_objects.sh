#!/usr/bin/env bash
# Prepare the two DOPER objects (SFP and SC plugs) and their distractor sets.
# Run from cable-sim/doper with the DOPER environment active.
# Output: work/objects/<label>/{object.blend,object.usda,keypoints_3d.json,frame.json}
#         work/distractors/<label>/*.{glb,usda}
set -euo pipefail
cd "$(dirname "$0")/.."
DOPER=$PWD
CAD=$DOPER/../Challenge_2_Cable_insertion
BLENDER="${DOPER_BLENDER:-blender}"
NUM_KP=${NUM_KP:-48}
cd upstream

declare -A SRC=(
    [sfp]=$CAD/03_Card_and_connectors/SFP_module_connector/SFP_module_connector.glb
    [sc]=$CAD/03_Card_and_connectors/SC_plug_connector/SC_plug_connector.glb
)

for label in sfp sc; do
    out=$DOPER/work/objects/$label
    mkdir -p "$out"
    # 1. Centre the CAD on its bounding box and write the centred mesh.
    "$BLENDER" --background --factory-startup --python rendering/mesh_setup.py -- \
        --input "${SRC[$label]}" --output "$out/draft.blend" --source-units m \
        --center-geometry --centered-mesh-output "$out/centered.stl" \
        --frame-transform-output "$out/frame.json" > "$out/mesh_setup_draft.log" 2>&1
    # 2. Select hull-anchored keypoints on the centred mesh.
    python -m doper.keypoint_selection --mesh "$out/centered.stl" --source-units m \
        --object-frame aabb_centered --out-json "$out/keypoints.json" \
        --keypoint-prefix KP_object_ --num-keypoints "$NUM_KP" --object-name object \
        --out-report-md "$out/keypoints_report.md"
    # 3. Author the keypoints into the .blend and the USD copy.
    "$BLENDER" --background --factory-startup --python rendering/mesh_setup.py -- \
        --input "${SRC[$label]}" --output "$out/object.blend" --source-units m \
        --center-geometry --keypoints-input "$out/keypoints.json" \
        --usd-output "$out/object.usda" --keypoints-output "$out/keypoints_3d.json" \
        > "$out/mesh_setup.log" 2>&1
    echo "$label ready"
done

# Distractors: the other plug, the NIC, the SC adapter and the holder clamps.
python "$DOPER/scripts/stl_to_usd.py" "$DOPER/work/distractors/common" \
    "$CAD"/02_Board_attachments/*.stl
for label in sfp sc; do
    d=$DOPER/work/distractors/$label
    rm -rf "$d"; mkdir -p "$d"
    cp "$DOPER"/work/distractors/common/*.usda "$d/"
    cp "$CAD"/03_Card_and_connectors/NIC_card/NIC_card.glb "$CAD"/03_Card_and_connectors/SC_port/SC_port.glb "$d/"
done
cp "${SRC[sc]}" "$DOPER/work/distractors/sfp/"
cp "${SRC[sfp]}" "$DOPER/work/distractors/sc/"
echo "Objects ready in $DOPER/work"
