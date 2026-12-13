#!/usr/bin/env bash
# Prepare a Brev GPU box for the K0 LoRA SFT of Cosmos-Reason1-7B (KIT-ADR-008 amendment 8).
# Creates ~/finetune/venv (torch, transformers, peft, accelerate), downloads nvidia/Cosmos-Reason1-7B (not gated, no token)
# into the HF cache and pulls the vLLM image used for serving (the same tag as the L40S: vllm/vllm-openai:v0.35.0).
#   bash setup_box.sh            # all steps
#   bash setup_box.sh venv|model|vllm
set -euo pipefail
ROOT=${FT_ROOT:-$HOME/finetune}
MODEL=${MODEL:-nvidia/Cosmos-Reason1-7B}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0}
step=${1:-all}
mkdir -p "$ROOT"

if [[ $step == all || $step == venv ]]; then
  # uv (in ~/.local/bin on the Brev boxes): python3-venv / ensurepip is not installed there
  UV=$(command -v uv || echo "$HOME/.local/bin/uv")
  [[ -x $ROOT/venv/bin/python ]] || "$UV" venv -q --python 3.10 "$ROOT/venv"
  VIRTUAL_ENV=$ROOT/venv "$UV" pip install -q torch torchvision
  VIRTUAL_ENV=$ROOT/venv "$UV" pip install -q "transformers>=4.51" "peft>=0.14" accelerate pillow opencv-python-headless numpy huggingface_hub hf_transfer
  "$ROOT/venv/bin/python" -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'peft', peft.__version__)"
fi

if [[ $step == all || $step == model ]]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 "$ROOT/venv/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
fi

if [[ $step == all || $step == vllm ]]; then
  docker pull -q "$VLLM_IMAGE"
fi
echo "SETUP DONE ($step)"
