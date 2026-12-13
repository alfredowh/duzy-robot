#!/usr/bin/env bash
# Serve nvidia/Cosmos-Reason2-8B with vLLM (OpenAI-compatible API) on the Brev L40S. KIT-ADR-008 amendment 3.
# Runs ON the instance (copy it there with: brev copy serve_cosmos_reason.sh vision-servo-l40s:~/serve_cosmos_reason.sh).
#
#   HF_TOKEN=hf_xxx bash serve_cosmos_reason.sh start     launch in the background, return after a short check
#   bash serve_cosmos_reason.sh wait [seconds]            poll /health until the server answers (default 1800 s)
#   bash serve_cosmos_reason.sh health                    health check + one text-only chat completion
#   bash serve_cosmos_reason.sh status | logs | stop
#
# The server listens on 127.0.0.1:8000 ONLY (reach it from the laptop through tunnel.sh).
# Env (all optional): MODE=docker|pip|auto (auto = docker when `docker run --gpus all` works, else a uv venv with pip vllm),
#   VLLM_IMAGE (default vllm/vllm-openai:v0.35.0), VLLM_SPEC (default vllm==0.35.0), MODEL (default nvidia/Cosmos-Reason2-8B),
#   MAX_LEN (8192), GPU_UTIL (0.55: ~26 GB of the 48 GB, leaves room for other jobs), PORT (8000), WORKDIR (~/cosmos-reason).
# The HF account behind HF_TOKEN must have accepted the NVIDIA Open Model License on https://huggingface.co/nvidia/Cosmos-Reason2-8B (gated: auto).
set -uo pipefail

# Default nvidia/Cosmos-Reason1-7B: NOT gated on Hugging Face (checked 2026-12-12 via the HF API), so no HF_TOKEN is needed.
# Cosmos-Reason2-8B is gated (needs an HF account that accepted the licence + HF_TOKEN): MODEL=nvidia/Cosmos-Reason2-8B.
MODEL="${MODEL:-nvidia/Cosmos-Reason1-7B}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.55}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0}"
VLLM_SPEC="${VLLM_SPEC:-vllm==0.35.0}"
MODE="${MODE:-auto}"
WORKDIR="${WORKDIR:-$HOME/cosmos-reason}"
LOG="$WORKDIR/serve.log"
CNAME="cosmos-reason-vllm"
mkdir -p "$WORKDIR"

# vllm serve flags per the Cosmos-Reason2 README (max-model-len 8192-16384, qwen3 reasoning parser) plus images only (no video) to save memory
SERVE_ARGS=(--served-model-name "$MODEL" --max-model-len "$MAX_LEN" $( [[ "$MODEL" == *Reason2* ]] && echo --reasoning-parser qwen3 ) --gpu-memory-utilization "$GPU_UTIL"
            --limit-mm-per-prompt '{"image": 4, "video": 0}' --port "$PORT")

need_token() {
  case "$MODEL" in *Reason2*) if [ -z "${HF_TOKEN:-}" ]; then echo "MISSING: HF_TOKEN (gated $MODEL)"; exit 3; fi ;; esac
}

pick_mode() {
  if [ "$MODE" != auto ]; then echo "$MODE"; return; fi
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1 && docker info 2>/dev/null | grep -qi nvidia; then echo docker; else echo pip; fi
}

health() {
  local rc=0
  echo "--- GET /health"
  curl -sS -m 10 -o /dev/null -w "http %{http_code}\n" "http://127.0.0.1:$PORT/health" || rc=1
  echo "--- GET /v1/models"
  curl -sS -m 10 "http://127.0.0.1:$PORT/v1/models" | head -c 400; echo
  echo "--- text-only chat completion"
  curl -sS -m 60 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"max_tokens\":32,\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}]}" | head -c 600; echo
  return $rc
}

start() {
  need_token
  command -v nvidia-smi >/dev/null || { echo "ERROR: no nvidia-smi on this host"; exit 4; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
  if curl -sS -m 3 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then echo "already serving on :$PORT"; health; exit 0; fi
  local m; m="$(pick_mode)"; echo "mode: $m  model: $MODEL  log: $LOG"
  if [ "$m" = docker ]; then
    docker rm -f "$CNAME" >/dev/null 2>&1 || true
    mkdir -p "$HOME/.cache/huggingface"
    # the host port is bound to 127.0.0.1 only; inside the container vLLM listens on all interfaces
    docker run -d --name "$CNAME" --gpus all --ipc=host -p "127.0.0.1:$PORT:$PORT" \
      -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -e HF_TOKEN="${HF_TOKEN:-}" \
      "$VLLM_IMAGE" --model "$MODEL" --host 0.0.0.0 "${SERVE_ARGS[@]}" > "$WORKDIR/container.id" || { echo "ERROR: docker run failed"; exit 5; }
    # follow the container log into the same file
    nohup docker logs -f "$CNAME" > "$LOG" 2>&1 &
  else
    if [ ! -x "$WORKDIR/venv/bin/vllm" ]; then
      command -v uv >/dev/null 2>&1 || python3 -m pip install --user -q uv || { echo "ERROR: cannot install uv"; exit 5; }
      export PATH="$HOME/.local/bin:$PATH"
      uv venv --python 3.12 "$WORKDIR/venv" >> "$LOG" 2>&1 || { echo "ERROR: uv venv failed, see $LOG"; exit 5; }
      uv pip install --python "$WORKDIR/venv/bin/python" "$VLLM_SPEC" >> "$LOG" 2>&1 || { echo "ERROR: pip install $VLLM_SPEC failed, see $LOG"; exit 5; }
    fi
    HF_TOKEN="${HF_TOKEN:-}" setsid nohup "$WORKDIR/venv/bin/vllm" serve "$MODEL" --host 127.0.0.1 "${SERVE_ARGS[@]}" >> "$LOG" 2>&1 &
    echo $! > "$WORKDIR/vllm.pid"
  fi
  echo "launched. First start downloads about 17.5 GB of weights and compiles CUDA graphs: minutes."
  echo "follow: tail -F $LOG    wait: bash $0 wait"
}

wait_ready() {
  local limit="${1:-1800}" t=0
  while [ "$t" -lt "$limit" ]; do
    if curl -sS -m 3 -o /dev/null -f "http://127.0.0.1:$PORT/health" 2>/dev/null; then echo "READY after ${t}s"; health; return 0; fi
    if grep -qE 'Traceback|CUDA out of memory|OutOfMemoryError|401|403 Client Error|GatedRepoError' "$LOG" 2>/dev/null; then
      echo "ERROR lines in $LOG:"; grep -nE 'Traceback|CUDA out of memory|OutOfMemoryError|401|403 Client Error|GatedRepoError' "$LOG" | tail -5; return 1; fi
    sleep 10; t=$((t + 10))
  done
  echo "not ready after ${limit}s (last log lines follow)"; tail -n 15 "$LOG"; return 2
}

stop() {
  docker rm -f "$CNAME" >/dev/null 2>&1 && echo "container stopped"
  if [ -f "$WORKDIR/vllm.pid" ]; then kill "$(cat "$WORKDIR/vllm.pid")" 2>/dev/null && echo "vllm stopped"; rm -f "$WORKDIR/vllm.pid"; fi
  nvidia-smi --query-gpu=memory.used --format=csv
}

case "${1:-start}" in
  start) start ;;
  wait) wait_ready "${2:-1800}" ;;
  health) health ;;
  status) nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv; docker ps --filter "name=$CNAME" 2>/dev/null; health ;;
  logs) tail -n 60 "$LOG" ;;
  stop) stop ;;
  *) echo "usage: [HF_TOKEN=...] $0 start|wait [s]|health|status|logs|stop"; exit 2 ;;
esac
