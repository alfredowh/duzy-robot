#!/usr/bin/env bash
# venv for C1 on the A100: uv (python3-venv/ensurepip is not installed on the Brev boxes); torch/torchvision/cv2 are reused from the
# K0 finetune venv through a .pth file (no second torch download), onnx + onnxruntime installed here.
set -eu -o pipefail
cd ~/c1
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
if [ ! -f venv/.c1-ready ]; then
  rm -rf venv
  $UV venv -q -p /usr/bin/python3.10 venv
  SP=$(ls -d ~/finetune/venv/lib/python3*/site-packages)
  D=$(ls -d venv/lib/python3*/site-packages)
  echo "$SP" > "$D/finetune_venv.pth"
  $UV pip install -q -p venv/bin/python onnx onnxruntime
  touch venv/.c1-ready
fi
venv/bin/python -c "import torch,torchvision,onnx,onnxruntime,cv2,numpy;print(torch.__version__,torchvision.__version__,onnx.__version__,onnxruntime.__version__,numpy.__version__,torch.cuda.is_available())"
cd code/c1 && ../../venv/bin/python -m unittest test_train_c1 2>&1 | tail -4
