#!/usr/bin/env bash
# Build the TensorRT FP16 engine for c1.onnx ON the Jetson (engines are tied to the GPU and the TensorRT version). KIT-ADR-010.
#   ./build_engine.sh            run trtexec over ssh (alias cell04-jetson, env JETSON) on ~/team04/vision/models/c1.onnx
#   ./build_engine.sh --local    run it directly (when this script is executed on the Jetson)
# Writes only ~/team04/vision/models/c1.engine and logs/trtexec.log. Needs the .onnx there first (deploy.sh --model DIR). NOT RUN yet.
# Memory: workspace capped at 1024 MB; the build is the heaviest step (check `free -m` first: about 5.6 GB were free, no swap).
set -euo pipefail
HOST="${JETSON:-cell04-jetson}"
CMD='cd ~/team04/vision/models && T=/usr/src/tensorrt/bin/trtexec; [ -x "$T" ] || T=$(which trtexec) && nice -n 10 "$T" --onnx=c1.onnx --fp16 --memPoolSize=workspace:1024M --saveEngine=c1.engine 2>&1 | tee ../logs/trtexec.log | tail -n 25'
if [ "${1:-}" = "--local" ]; then bash -c "$CMD"; else ssh "$HOST" "$CMD"; fi
