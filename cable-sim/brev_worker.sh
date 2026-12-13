#!/usr/bin/env bash
# Run inside the extracted training directory on the Brev VM.
set -euo pipefail
cd "$(dirname "$0")"
epochs=$1
mkdir results
exec > >(tee results/worker.log) 2>&1
export PYTHONUNBUFFERED=1
device=cuda
if [[ ${2:-} == local-test ]]; then
    device=cpu
else
    nvidia-smi
    sudo -n apt-get update -qq
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv libgomp1
    python3 -m venv env
    source env/bin/activate
    python -m pip install -q --upgrade pip
    python -m pip install -q --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -q --no-cache-dir 'numpy<2.3' opencv-python-headless
    python -c 'import torch; print(torch.__version__,torch.cuda.get_device_name()); print(torch.ones(1,device="cuda"))'
    python -m pip freeze > results/requirements.txt
fi
cp settings.json results/
sha256sum labels.csv > results/labels.sha256
echo "Training SFP and SC for $epochs epochs each"
train=(python correction_model.py --device "$device" --kind jitter256 --data . --out results --epochs "$epochs")
if [[ $device == cuda ]] && (( $(python -c 'import torch; print(torch.cuda.device_count())') >= 2 )); then
    echo "Training SFP and SC concurrently on GPUs 0 and 1"
    CUDA_VISIBLE_DEVICES=0 "${train[@]}" --plug SFP > results/SFP.log 2>&1 &
    sfp=$!
    CUDA_VISIBLE_DEVICES=1 "${train[@]}" --plug SC > results/SC.log 2>&1 &
    sc=$!
    status=0
    wait "$sfp" || status=$?
    wait "$sc" || status=$?
    cat results/SFP.log results/SC.log | tee results/train.log
    ((status == 0)) || exit "$status"
else
    "${train[@]}" | tee results/train.log
fi
python predict_correction.py --data . --weights results --kinds jitter256 | tee results/test.log
for plug in SFP SC; do
    test -s "results/${plug}_jitter256.pt"
    grep -q "^$plug jitter256 " results/test.log
done
# Keep an unpacked copy on the stopped VM. Exclude the open log from the archive.
tar --exclude=results/worker.log -cf results.tar results
sha256sum results.tar > results.sha256
echo "Training results ready"
