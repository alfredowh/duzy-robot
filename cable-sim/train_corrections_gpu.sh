#!/usr/bin/env bash
# Run from the project with a CUDA build of PyTorch and OpenCV.
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-python}
"$py" -c 'import cv2, torch; print(torch.cuda.get_device_name())'
mkdir -p correction_models_cuda
printf "*.pt\n" > correction_models_cuda/.gitignore
for kind in jitter cnn mlp; do
    epochs=40
    if [[ $kind == jitter ]]; then epochs=55; fi
    "$py" correction_model.py --device cuda --kind "$kind" --epochs "$epochs" | tee "correction_models_cuda/$kind.log"
done
"$py" correction_kernel.py --device cuda | tee correction_models_cuda/kernel.log
"$py" predict_correction.py --cuda-weights | tee correction_models_cuda/test.log
