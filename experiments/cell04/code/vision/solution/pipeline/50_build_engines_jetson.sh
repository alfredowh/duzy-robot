#!/usr/bin/env bash
# Stage 50: ONNX models -> TensorRT FP16 engines ON the Jetson, trtexec INSIDE a TensorRT container, then compare ONNX vs engine on 20 images (1 %).
#   ./50_build_engines_jetson.sh [--dry-run] [--only c1,c2,act] [--cpu-fallback] [--images DIR]
# Facts (read-only look at the Jetson, 2026-12-12): L4T R39.2.1 (JetPack 7.x); the HOST has NO tensorrt python, onnxruntime, trtexec, libnvinfer
# or libcudart; numpy 1.26.4 and cv2 4.11.0 are there; docker and nvidia-ctk are installed but our account is NOT in the docker group, and we do
# not use sudo on the organisers' machine. So engines can only be built after an ORGANISER ACTION: add our user to the docker group, or run the
# container for us. Needs: local-only/solution/JETSON_OK, env TRT_IMAGE (a JetPack 7 TensorRT image that has trtexec, e.g. an NGC l4t-tensorrt
# or Isaac ROS image: the organisers say which one; the tag is NOT verified here), models in local-only/models/{c1,c2,act}/*.onnx.
# --cpu-fallback: no docker, no engines: copies the ONNX files and creates a venv under ~/team04/venv with onnxruntime (pip, venv only, under
# ~/team04; needs a pip route from the Jetson) so infer_server*.py serves "backend": "onnx" on CPU. Engines are tied to the GPU and the TensorRT version.
# Time (estimate): 2-10 min per model. Memory: workspace 1024 MB; check `free -m` (about 5.2 GB available).
STAGE=50_build_engines_jetson
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
ONLY="c1,c2,act"; CPU=0; IMAGES="$LOCAL_ONLY/validation_images"
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --only) ONLY="$2"; shift ;; --cpu-fallback) CPU=1 ;; --images) IMAGES="$2"; shift ;; esac; shift; done
IFS=',' read -r -a WHICH <<<"$ONLY"
FOUND=()
for m in "${WHICH[@]}"; do [ -f "$MODELS_DIR/$m/$m.onnx" ] && FOUND+=("$m"); done
if [ "${#FOUND[@]}" -eq 0 ]; then miss "an ONNX model in $MODELS_DIR/{c1,c2,act}/ (for: $ONLY)" "run the training stage 41 (c1), 40 (c2) or 42 (act) first and bring the model back"; fi
if [ "$CPU" = 1 ]; then
  [ -f "$SOLUTION_DIR/JETSON_OK" ] || miss "the organisers' OK for our processes on the Jetson ($SOLUTION_DIR/JETSON_OK)" "ask the organisers, then echo \"OK from <name> on <date>\" > $SOLUTION_DIR/JETSON_OK"
  run "$SSH" "$JETSON" "mkdir -p $JETSON_DIR/models ~/team04/venv"
  for m in "${FOUND[@]}"; do run "$SCP" -q "$MODELS_DIR/$m/"* "$JETSON:$JETSON_DIR/models/"; done
  run "$SSH" "$JETSON" "python3 -m venv --system-site-packages ~/team04/venv && ~/team04/venv/bin/pip install onnxruntime"
  say "CPU fallback prepared: start the server with ~/team04/venv/bin/python (60_deploy_jetson.sh --python ~/team04/venv/bin/python)"
  finish
fi
need_jetson_ok
[ -n "${TRT_IMAGE:-}" ] || miss "env TRT_IMAGE (a JetPack 7 TensorRT container image with trtexec)" "ask the organisers which image they run on the cell Jetson, then: export TRT_IMAGE=<image:tag>"
TRT_IMAGE="${TRT_IMAGE:-<TRT_IMAGE>}"
run "$SSH" "$JETSON" "mkdir -p $JETSON_DIR/models $JETSON_DIR/logs"
for m in "${FOUND[@]}"; do
  run "$SCP" -q "$MODELS_DIR/$m/"* "$JETSON:$JETSON_DIR/models/"
  # trtexec in the container; ~/team04 mounted as /team04; the GPU through the nvidia runtime
  run "$SSH" "$JETSON" "docker run --rm --runtime nvidia -v \$HOME/team04:/team04 $TRT_IMAGE bash -c 'cd /team04/vision/models && T=\$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec) && nice -n 10 \$T --onnx=$m.onnx --fp16 --memPoolSize=workspace:1024M --saveEngine=$m.engine' 2>&1 | tee $JETSON_DIR/logs/trtexec-$m.log | tail -n 25"
done
say "engines are built; deploy with 60_deploy_jetson.sh, then validate: compare_onnx_engine.py (below, 20 held-out images, 1 %)"
for m in "${FOUND[@]}"; do
  case "$m" in
    c1|c2) run "$(venv_py ml)" "$PIPE_DIR/jetson/compare_onnx_engine.py" --model "$m" --onnx "$MODELS_DIR/$m/$m.onnx" --images "$IMAGES" ;;
    act) say "act: no server route yet; compare act.onnx vs act.engine on 20 recorded observations by hand before any arm motion (act/train_act.py docstring)" ;;
  esac
done
finish
