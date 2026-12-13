#!/usr/bin/env bash
# Pull-out benchmark set from Isaac Sim (plan pose-pullout-benchmark P.T4): run ON the Brev / L40S instance, in tmux.
#   FRAMES=660 SEED=11 NAME=bench-pullout-v1 ~/synth/code/vision/synth/make_bench_pullout.sh
# Needs ~/synth with the TASK-realization layout (README "Brev: run it" step 1) and the Isaac Sim 5.1 image. Output:
#   ~/synth/out/$NAME        raw run: meta.json, frames/, cam1/ cam2/ png, *_inst/, bench_labels.jsonl, bench_meta.json, coco/
#   ~/synth/out/$NAME-jpg    the same labels with JPEG (quality $QUALITY) images, frames/ pointing at them (a source of dataset.from_synth_run), coco/
# Prints DONE-bench rc=N at the end. Never touches other containers.
set -u
FRAMES=${FRAMES:-660}
SEED=${SEED:-11}
NAME=${NAME:-bench-pullout-v1}
QUALITY=${QUALITY:-90}
mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,cache/kit,logs,config,data,pkg} ~/synth/out
sudo -n chown -R 1234:1234 ~/docker/isaac-sim ~/synth/out || echo "NO SUDO for chown"
sudo -n chmod -R a+rX ~/synth/code ~/synth/configs ~/synth/programs ~/synth/local-only
docker run --rm --gpus all --network=host -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -u 1234:1234 \
  -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
  -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
  -v ~/synth:/work:rw -e CABLE_SIM_DIR=/work/local-only/team-repo/cable-sim \
  --entrypoint bash nvcr.io/nvidia/isaac-sim:5.1.0 -c \
  "/isaac-sim/python.sh -m pip install --user -q pyyaml scipy opencv-python-headless 2>&1 | tail -2; \
   /isaac-sim/python.sh /work/code/vision/synth/replicator_cell04.py --config /work/code/vision/synth/scene_config.yaml --bench-pullout \
      --frames $FRAMES --seed $SEED --out /work/out/$NAME --resume && \
   /isaac-sim/python.sh /work/code/vision/synth/to_coco.py bench --src /work/out/$NAME --dst /work/out/$NAME-jpg --quality $QUALITY --name $NAME" \
  2>&1 | tee ~/synth/out/$NAME.log
echo "DONE-bench rc=${PIPESTATUS[0]}"
