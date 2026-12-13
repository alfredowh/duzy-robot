#!/usr/bin/env bash
# One-time setup on the GPU host (Brev vision-cosmos-a100, user shadeform): three tmux windows (dl, fw, docker).
# No Hugging Face token is used anywhere: every repo below is ungated.
# On Brev, ~/.cache/huggingface is a symlink to /ephemeral/cache/huggingface (do not delete one thinking it is a copy).
set -u
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p ~/ct ~/src
tmux new-session -d -s cosmos -n dl 2>/dev/null || true
# Note: give each --exclude its own flag; "--exclude a b" makes hf treat b as a file name and fail.
tmux send-keys -t cosmos:dl 'unset HF_TOKEN; python3 -m pip install -q --user -U huggingface_hub && export PATH=$HOME/.local/bin:$PATH && hf download nvidia/Cosmos3-Nano-Sim-Transfer --exclude "assets/*" --exclude "images/*" && hf download nvidia/Cosmos3-Nano --revision e59a53c25979a090fa8706c9acc0c254a6e89b92 --include "text_tokenizer/*" && hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e; echo "DONE-dl rc=$?"' Enter
tmux new-window -t cosmos -n fw
tmux send-keys -t cosmos:fw 'unset HF_TOKEN; (curl -LsSf https://astral.sh/uv/0.11.29/install.sh | sh) >/dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH; git clone -q https://github.com/NVIDIA/cosmos-framework.git ~/src/cosmos-framework && cd ~/src/cosmos-framework && git rev-parse HEAD && uv sync --locked --python 3.13 --all-extras --group cu130-train; echo "DONE-fw rc=$?"' Enter
# Optional fallback server (not used in the run): vLLM-Omni image with the Sim-Transfer pipeline.
tmux new-window -t cosmos -n docker
tmux send-keys -t cosmos:docker 'docker pull -q vllm/vllm-omni:cosmos3; echo "DONE-docker rc=$?"' Enter
python3 -m pip install -q --user opencv-python-headless numpy
echo started
