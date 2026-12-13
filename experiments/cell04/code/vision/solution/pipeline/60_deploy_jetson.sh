#!/usr/bin/env bash
# Stage 60: deploy the inference server (C1 /infer + C2 /detect, one process, port 5591) to the cell 04 Jetson under ~/team04/vision/.
#   ./60_deploy_jetson.sh [--dry-run] [--python PATH] [--container] [--stop|--status]
# Copies c1/jetson/infer_server.py + c1/preprocess.py (C1, unchanged: same file set as c1/jetson/deploy.sh), then this folder's
# jetson/infer_server_c2.py + c2_detect.py, and the models of local-only/models (c1.onnx/.json/.engine, c2.onnx/.json). Writes only under ~/team04/.
# Start modes:
#   default      host python3 (numpy + cv2 only): backend "stub" until a runtime exists on the host (honest: conf 0.0 / detections []), the laptop falls back.
#   --python P   a venv python with onnxruntime (50 --cpu-fallback creates ~/team04/venv): backend "onnx" on CPU.
#   --container  run the server INSIDE the TensorRT container ($TRT_IMAGE, --runtime nvidia, --network host, ~/team04 mounted): backend "tensorrt" / CUDA.
# Needs the organisers' OK marker (and docker access for --container). NOT run yet.
#
# API of the combined server:
#   POST /infer   (C1, unchanged)  {"stage","camera":"cam2","jpeg_b64"} -> {"dx_mm","dy_mm","dz_mm","dyaw_deg","conf","ms","model","backend","stage"}
#   POST /detect  (C2, new)        {"camera":"cam1"|"cam2","jpeg_b64","conf":0.3,"nms":0.45}
#                                  -> {"detections":[{"cls","cls_id","score","box_xyxy":[x1,y1,x2,y2]}],"image_size":[w,h],"ms","model","backend","camera"}
#   GET  /health  -> the C1 fields plus "c2": {"backend","model","classes"}
# Client: code/vision/solution/runtime (c02_run.py) calls both; a stub / empty answer means "fall back to the classical path".
STAGE=60_deploy_jetson
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
PY="python3"; CONT=0; ACTION=deploy
set -- "${REST[@]+"${REST[@]}"}"
while [ $# -gt 0 ]; do case "$1" in --python) PY="$2"; shift ;; --container) CONT=1 ;; --stop) ACTION=stop ;; --status) ACTION=status ;; esac; shift; done
need_jetson_ok
DIR="$JETSON_DIR"
STOP="if [ -f $DIR/server.pid ] && kill -0 \$(cat $DIR/server.pid) 2>/dev/null; then kill \$(cat $DIR/server.pid); sleep 0.5; echo stopped; else echo 'not running'; fi; rm -f $DIR/server.pid; docker rm -f c02-server >/dev/null 2>&1 || true"
case "$ACTION" in
  stop) run "$SSH" "$JETSON" "$STOP"; finish ;;
  status) run "$SSH" "$JETSON" "if [ -f $DIR/server.pid ] && kill -0 \$(cat $DIR/server.pid) 2>/dev/null; then echo RUNNING pid \$(cat $DIR/server.pid); else echo 'NOT RUNNING (host process)'; fi; docker ps --filter name=c02-server --format '{{.Names}} {{.Status}}' 2>/dev/null; tail -n 8 $DIR/logs/infer.log 2>/dev/null"; finish ;;
esac
run "$SSH" "$JETSON" "mkdir -p $DIR/models $DIR/logs"
run "$SCP" -q "$VISION/c1/jetson/infer_server.py" "$VISION/c1/preprocess.py" "$PIPE_DIR/jetson/infer_server_c2.py" "$PIPE_DIR/jetson/c2_detect.py" "$JETSON:~/team04/vision/"
for m in c1 c2; do
  shopt -s nullglob; files=("$MODELS_DIR/$m"/*.onnx "$MODELS_DIR/$m"/*.json "$MODELS_DIR/$m"/*.engine "$MODELS_DIR/$m"/classes.txt); shopt -u nullglob
  if [ "${#files[@]}" -gt 0 ]; then run "$SCP" -q "${files[@]}" "$JETSON:~/team04/vision/models/"; else say "no model files for $m in $MODELS_DIR/$m: that route answers as stub"; fi
done
run "$SSH" "$JETSON" "$STOP"
if [ "$CONT" = 1 ]; then
  [ -n "${TRT_IMAGE:-}" ] || miss "env TRT_IMAGE (JetPack 7 TensorRT container image)" "ask the organisers, then export TRT_IMAGE=<image:tag>"
  run "$SSH" "$JETSON" "docker run -d --name c02-server --runtime nvidia --network host --restart no -v \$HOME/team04:/team04 -e OMP_NUM_THREADS=2 ${TRT_IMAGE:-<TRT_IMAGE>} python3 /team04/vision/infer_server_c2.py --models /team04/vision/models --logdir /team04/vision/logs"
else
  run "$SSH" "$JETSON" "cd $DIR; OMP_NUM_THREADS=2 nohup setsid nice -n 10 $PY infer_server_c2.py >> logs/server.out 2>&1 < /dev/null & echo \$! > $DIR/server.pid; sleep 2; cat $DIR/server.pid; tail -n 4 $DIR/logs/infer.log"
fi
say "check: curl -s http://<jetson wifi ip>:5591/health (backend must not be stub for the real models); stop: $0 --stop"
finish
