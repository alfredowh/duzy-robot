#!/usr/bin/env bash
# Serve Cosmos-Reason1-7B + the K0 LoRA adapter with vLLM (the same image and flags as the L40S server, plus LoRA), for eval.py.
#   ADAPTER=~/finetune/runs/v1-synth/adapter PORT=8001 GPU_UTIL=0.30 bash serve_lora.sh start|stop|logs|health
# The model name of the adapter is "holder" (cosmos_check: COSMOS_MODEL=holder). Listens on 127.0.0.1 only.
set -euo pipefail
NAME=${NAME:-k0-lora-vllm}
IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0}
PORT=${PORT:-8001}
ADAPTER=${ADAPTER:-$HOME/finetune/runs/v1-synth/adapter}
GPU_UTIL=${GPU_UTIL:-0.30}
HFC=${HF_CACHE:-$(python3 -c "import os;print(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')))")}
[[ -d /ephemeral/cache/huggingface/hub ]] && HFC=${HF_CACHE:-/ephemeral/cache/huggingface}
case ${1:-start} in
  start)
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker run -d --name "$NAME" --gpus all --ipc=host -p 127.0.0.1:$PORT:8000 \
      -v "$HFC":/root/.cache/huggingface -v "$(readlink -f "$ADAPTER")":/adapter:ro -e HF_HUB_OFFLINE=1 \
      "$IMAGE" --model nvidia/Cosmos-Reason1-7B --served-model-name nvidia/Cosmos-Reason1-7B --max-model-len 8192 \
      --gpu-memory-utilization "$GPU_UTIL" --limit-mm-per-prompt '{"image": 4, "video": 0}' --port 8000 \
      --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules holder=/adapter
    echo "started $NAME on 127.0.0.1:$PORT (adapter $ADAPTER)";;
  stop) docker rm -f "$NAME";;
  logs) docker logs --tail 60 "$NAME";;
  health) curl -s -m 5 "http://127.0.0.1:$PORT/v1/models"; echo;;
esac
