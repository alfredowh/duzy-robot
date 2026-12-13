#!/usr/bin/env bash
# Run inside the Brev VM. Reuse an existing installation on resume.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV DISPLAY
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 EGL_VISIBLE_DEVICES=0
export MEGAPOSE_DATA_DIR="$PWD/examples-data" MAMBA_ROOT_PREFIX="$PWD/mamba"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi -L
if [[ ! -x env/bin/python || ! -x bin/micromamba ]]; then
    sudo -n apt-get -qq update
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    git curl bzip2 libegl1 libgl1 libglx-mesa0 libglu1-mesa libglib2.0-0 \
    libx11-6 libxext6 libxi6 libxrender1 libxrandr2 libxkbcommon0 libgomp1 libsm6 xvfb xauth
fi

rev=f3b8e1247f133f3d098833a251b8f2d744c03e1f
if [[ ! -d upstream/.git ]]; then
    git clone -q https://github.com/megapose6d/megapose6d.git upstream
fi
git -C upstream checkout --detach "$rev"
git -C upstream submodule update --init --recursive
if [[ ! -x bin/micromamba ]]; then
    curl --retry 3 -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
fi
# Use Python 3.10 for the original dataclasses. Keep Pinocchio and its C++ dependencies together.
if [[ ! -x env/bin/python ]]; then
    bin/micromamba create -y -p "$PWD/env" --override-channels -c conda-forge \
    python=3.10 'pinocchio<4' numpy=1.26.4 pip 'setuptools<81'
fi
eval "$(bin/micromamba shell hook -s bash)"
micromamba activate "$PWD/env"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=5
python -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -q numpy==1.26.4 scipy==1.13.1 pandas==1.5.3 'matplotlib<3.10' \
    opencv-contrib-python-headless==4.10.0.84 omegaconf==2.3.0 trimesh==3.23.5 \
    bokeh==2.4.3 open3d==0.18.0 panda3d==1.10.15 webdataset==0.2.86 \
    roma kornia==0.7.4 torchgeometry colorama structlog \
    joblib simplejson transforms3d tqdm seaborn pillow imageio pypng pyyaml plyfile psutil
export PYTHONPATH="$PWD/upstream/src"
python -c 'import torch, pinocchio, roma
from megapose.utils import transform_utils
import brev_predict
print(torch.__version__, torch.cuda.get_device_name(0), torch.ones(1, device="cuda"))'

# These are the two RGB checkpoints used by the pinned load_named_model function.
base=https://www.paris.inria.fr/archive_ylabbeprojectsdata/megapose/megapose-models
for model in coarse-rgb-906902141 refiner-rgb-653307694; do
    dest="$MEGAPOSE_DATA_DIR/megapose-models/$model"
    mkdir -p "$dest"
    for file in config.yaml checkpoint.pth.tar; do
        if [[ ! -s "$dest/$file" ]]; then
            curl --retry 4 -fsSL "$base/$model/$file" -o "$dest/$file.part"
            mv "$dest/$file.part" "$dest/$file"
        fi
    done
    test "$(stat -c %s "$dest/checkpoint.pth.tar")" -gt 10000000
done

# Test the EGL backend before starting renderer subprocesses. Use a virtual X display if needed.
renderer=upstream/src/megapose/panda3d_renderer/panda3d_scene_renderer.py
sed -i 's/load-display pandagl/load-display p3headlessgl/' "$renderer"
if timeout 45 python -c 'from megapose.panda3d_renderer.panda3d_scene_renderer import App
app = App()
assert app.win is not None
print(app.win.get_gsg().get_driver_renderer())
app.destroy()'; then
    timeout 20m python -u brev_predict.py
else
    sed -i 's/load-display p3headlessgl/load-display pandagl/' "$renderer"
    timeout 20m xvfb-run -a python -u brev_predict.py
fi
echo MEGAPOSE_PREDICTIONS_READY
