#!/usr/bin/env bash
# Install Isaac Sim 6.2.0.0 headless in its own venv on the Brev L40S instance (C12, KIT-ADR-015).
# Route: docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html (6.2.0, saved in
# _research/2026-12-13-isaac-sim-brev-install): Python 3.12, GLIBC 2.35+, torch 2.11.0 cu130 (driver 580 = CUDA 13),
# pip install isaacsim[all,extscache]==6.2.0.0 --extra-index-url https://pypi.nvidia.com.
# Touches nothing outside $ROOT (default ~/isaacsim-c12): the vLLM container and other runs stay as they are.
set -euo pipefail
export OMNI_KIT_ACCEPT_EULA=YES  # Omniverse licence: accepted for this team install (docs: install_python, EULA)
ROOT=${ROOT:-$HOME/isaacsim-c12}
VER=${VER:-6.2.0.0}
UV=${UV:-$HOME/.local/bin/uv}
mkdir -p "$ROOT"
cd "$ROOT"
echo "== $(date -Is) install isaacsim $VER into $ROOT/env"
ldd --version | sed -n 1p || true
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader || true
"$UV" venv --python 3.12 env
# shellcheck disable=SC1091
. env/bin/activate
"$UV" pip install --upgrade pip
"$UV" pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
"$UV" pip install "isaacsim[all,extscache]==$VER" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
"$UV" pip install scipy pyyaml opencv-python-headless imageio imageio-ffmpeg
python -c "import isaacsim, torch; print('isaacsim ok', torch.__version__, torch.cuda.is_available())"
echo "== $(date -Is) install done"
