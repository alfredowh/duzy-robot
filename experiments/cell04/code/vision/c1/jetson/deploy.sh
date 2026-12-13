#!/usr/bin/env bash
# Deploy / start / stop / status / check of the C1 inference server on the cell 04 Jetson (KIT-ADR-010).
#   ./deploy.sh --check           READ-ONLY versions: nv_tegra_release, tensorrt / onnxruntime / numpy / cv2 imports, free -m, trtexec
#   ./deploy.sh [--model DIR]     copy server (+ preprocess.py, optional model DIR with c1.onnx / c1.json / c1.engine) to ~/team04/vision/ and (re)start it
#   ./deploy.sh --stop | --status
# Writes only under ~/team04/vision/ on the Jetson. No tmux there: nohup + pid file, under nice -n 10. Port 5591.
# NOT RUN yet: the organisers' OK for running our own process on the Jetson is still to be given. Nothing else is touched.
set -euo pipefail
HOST="${JETSON:-cell04-jetson}"
DIR='~/team04/vision'
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C1="$(cd "$HERE/.." && pwd)"

remote_stop='if [ -f '$DIR'/server.pid ] && kill -0 "$(cat '$DIR'/server.pid)" 2>/dev/null; then kill "$(cat '$DIR'/server.pid)"; sleep 0.5; echo stopped; else echo "not running"; fi; rm -f '$DIR'/server.pid'

case "${1:-}" in
  --check)
    ssh "$HOST" 'echo "== nv_tegra_release"; cat /etc/nv_tegra_release 2>&1 | head -2
echo "== python3"; python3 --version
for m in tensorrt onnxruntime numpy cv2 PIL pycuda; do printf "%-12s" "$m"; python3 -c "import $m; print(getattr($m, \"__version__\", \"ok\"))" 2>&1 | tail -1; done
python3 -c "import onnxruntime; print(\"ort providers:\", onnxruntime.get_available_providers())" 2>&1 | tail -1
echo "== trtexec"; ls /usr/src/tensorrt/bin/trtexec 2>&1; which trtexec 2>&1 | head -1
echo "== dpkg"; dpkg -l 2>/dev/null | grep -E "nvinfer|tensorrt" | awk "{print \$2, \$3}" | head -8
echo "== memory"; free -m' ;;
  --stop)
    ssh "$HOST" "$remote_stop" ;;
  --status)
    ssh "$HOST" 'if [ -f '$DIR'/server.pid ] && kill -0 "$(cat '$DIR'/server.pid)" 2>/dev/null; then echo "RUNNING pid $(cat '$DIR'/server.pid)"; else echo "NOT RUNNING"; fi; ss -ltn 2>/dev/null | grep :5591 || true; tail -n 8 '$DIR'/logs/infer.log 2>/dev/null || true' ;;
  ""|--model)
    MODEL="${2:-}"
    ssh "$HOST" "mkdir -p $DIR/models $DIR/logs"
    scp -q "$HERE/infer_server.py" "$C1/preprocess.py" "$HOST:~/team04/vision/"
    if [ -n "$MODEL" ]; then
      for f in c1.onnx c1.json c1.engine; do [ -f "$MODEL/$f" ] && scp -q "$MODEL/$f" "$HOST:~/team04/vision/models/$f"; done
    fi
    ssh "$HOST" "$remote_stop"
    ssh "$HOST" 'cd '$DIR'; OMP_NUM_THREADS=2 nohup setsid nice -n 10 python3 infer_server.py >> logs/server.out 2>&1 < /dev/null & echo $! > '$DIR'/server.pid; sleep 2; cat '$DIR'/server.pid; tail -n 4 '$DIR'/logs/infer.log'
    ;;
  *) echo "usage: $0 [--check|--stop|--status|--model DIR]" >&2; exit 2 ;;
esac
