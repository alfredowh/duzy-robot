#!/usr/bin/env bash
# Run Cosmos3-Nano-Sim-Transfer on a prepared request batch (one model load for the whole JSONL).
# Usage: run_infer.sh <work dir with requests.jsonl> <output dir> [extra inference flags...]
# Runs on the GPU host inside tmux; needs ~/src/cosmos-framework installed with
#   uv sync --locked --python 3.13 --all-extras --group cu130-train
# No Hugging Face token: the checkpoint is ungated (OpenMDW 1.1); the gated guardrail is switched off.
set -euo pipefail
WORK=$(realpath "$1"); OUT=$(realpath -m "$2"); shift 2
FW=${COSMOS_FRAMEWORK_DIR:-$HOME/src/cosmos-framework}
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN LD_LIBRARY_PATH PYTHONPATH COSMOS_DISTILLATION_IMPL
export PATH="$HOME/.local/bin:$PATH" COSMOS_TRAINING=0 WANDB_MODE=disabled
# Brev hosts keep the big HF cache on /ephemeral; use it when present so the 32 GB checkpoint is not fetched twice.
if [ -z "${HF_HOME:-}" ] && [ -d /ephemeral/cache/huggingface/hub ]; then export HF_HOME=/ephemeral/cache/huggingface; fi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
cd "$FW"
source .venv/bin/activate
mkdir -p "$OUT"
start=$(date +%s)
python -m cosmos_framework.scripts.inference \
  -i "$WORK/requests.jsonl" \
  -o "$OUT" \
  --checkpoint-path nvidia/Cosmos3-Nano-Sim-Transfer \
  --seed 2025 \
  --no-use-torch-compile \
  --kv-cache-inference-size 0 --attention-sink-size 0 \
  --dp-shard-size 1 --cp-size 1 --cfgp-size 1 \
  --no-guardrails \
  --skip-invalid-samples \
  "$@" 2>&1 | tee "$OUT/inference.log"
rc=${PIPESTATUS[0]}
end=$(date +%s)
n=$(wc -l < "$WORK/requests.jsonl")
echo "{\"requests\": $n, \"wall_s\": $((end-start)), \"rc\": $rc}" | tee "$OUT/timing.json"
exit $rc
