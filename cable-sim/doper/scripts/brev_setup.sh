#!/usr/bin/env bash
# Install the DOPER toolchain on a Brev GPU VM (Ubuntu 24.04).
# Run from ~/doper on the VM. Installs uv, Blender LTS and the DOPER environment.
set -euo pipefail
cd "$(dirname "$0")/.."
BLENDER_SERIES=${BLENDER_SERIES:-4.5}
sudo -n apt-get update -qq
# Blender needs X11/EGL client libraries also in background mode.
sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    libegl1 libgl1 libglu1-mesa libxi6 libxkbcommon0 libxrender1 libxxf86vm1 libxfixes3 \
    libsm6 libice6 libxext6 libx11-6 libgomp1 xz-utils curl rsync git
if ! command -v uv >/dev/null && [[ ! -x ~/.local/bin/uv ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH=$HOME/.local/bin:$PATH
if [[ ! -x blender/blender ]]; then
    index=https://download.blender.org/release/Blender$BLENDER_SERIES/
    tarball=$(curl -fsSL "$index" | grep -o "blender-$BLENDER_SERIES\.[0-9]*-linux-x64\.tar\.xz" | sort -V | tail -1)
    echo "Blender: $tarball"
    curl -fsSL "$index$tarball" -o /tmp/blender.tar.xz
    mkdir -p blender && tar -xf /tmp/blender.tar.xz -C blender --strip-components=1
    rm /tmp/blender.tar.xz
fi
blender/blender --version | head -1
if [[ ! -d upstream ]]; then
    git clone https://github.com/NVlabs/DOPER.git upstream
fi
git -C upstream checkout -q "${DOPER_REV:-ff539f35005a50a94cca626ee5218d2437fcfc17}"
unset PYTHONPATH
export UV_PROJECT_ENVIRONMENT=$PWD/.venv
(cd upstream && uv sync --extra usd --extra keypoints)
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.ones(1, device="cuda"))'
echo "Setup complete"
