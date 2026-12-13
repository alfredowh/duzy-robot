#!/usr/bin/env bash
# Run only the RGB estimator. The GPU host needs no simulator or reference poses.
set -euo pipefail
cd "$(dirname "$0")"
here=$(pwd -P)
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
runtime=$(realpath -m "${MP_RUNTIME:-$here/.runtime}")
data=$(realpath "${MP_DATA:-$here/data}")
export MEGAPOSE_DATA_DIR="$data"
export PYTHONNOUSERSITE=1
model=megapose-1.0-RGB-multi-hypothesis
if (($# == 0)); then
    for folder in "$data"/examples/*; do set -- "$@" "${folder##*/}"; done
fi
for name in "$@"; do
    if [[ ! $name =~ ^(base|offset)-(sfp|sc)-(plug|holder)$ || ! -s $data/examples/$name/inputs/object_data.json ]]; then
        echo "Missing or invalid case $name" >&2
        exit 2
    fi
done

mkdir -p "$runtime"
cd "$runtime"
if [[ -n ${MP_PYTHON:-} ]]; then
    py=("$MP_PYTHON")
    export PATH="$(dirname "$MP_PYTHON"):$PATH"
else
    if [[ ! -d upstream/.git ]]; then
        git clone https://github.com/megapose6d/megapose6d.git upstream
    fi
    cd upstream
    git rev-parse HEAD
    export MAMBA_ROOT_PREFIX="$runtime/mamba"
    prefix="$runtime/env"
    if command -v micromamba >/dev/null; then
        manager=(micromamba)
        create=(micromamba create -y)
    elif command -v conda >/dev/null; then
        manager=(conda)
        create=(conda env create)
    else
        if [[ ! -x "$runtime/bin/micromamba" ]]; then
            [[ $(uname -sm) == 'Linux x86_64' ]] || { echo "Install conda first." >&2; exit 1; }
            curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest |
                tar -xj -C "$runtime" bin/micromamba
        fi
        manager=("$runtime/bin/micromamba")
        create=("${manager[@]}" create -y)
    fi
    if [[ ! -f $prefix/conda-meta/history ]]; then
        git submodule update --init --recursive
        "${create[@]}" -p "$prefix" -f conda/environment_full.yaml
    fi
    py=("${manager[@]}" run -p "$prefix" python)
    if [[ ! -f $prefix/megapose-installed ]]; then
        "${py[@]}" -m pip install -e .
        if ! "${py[@]}" -c 'import shutil,sys; sys.exit(shutil.which("rclone") is None)'; then
            "${manager[@]}" install -p "$prefix" -y -c conda-forge rclone
        fi
        touch "$prefix/megapose-installed"
    fi
fi
"${py[@]}" -c 'import torch, megapose
if not torch.cuda.is_available(): raise SystemExit("MegaPose requires a visible CUDA device.")
print(torch.__version__, torch.cuda.get_device_name(0))'
if [[ ! -e $data/megapose-models && ! -L $data/megapose-models ]]; then
    mkdir -p "$runtime/megapose-models"
    ln -s "$runtime/megapose-models" "$data/megapose-models"
fi
if [[ ! -f $data/megapose-models/.downloaded && ${MP_OFFLINE:-0} != 1 ]]; then
    "${py[@]}" -m megapose.scripts.download --megapose_models
    find -L "$data/megapose-models" -type f -size +1M -print -quit | grep -q . || {
        echo 'No weights found after download.' >&2; exit 1;
    }
    touch "$data/megapose-models/.downloaded"
fi

for name in "$@"; do
    echo "$name / $model"
    folder="$data/examples/$name"
    if [[ -e "$folder/outputs" ]]; then
        mv "$folder/outputs" "$(mktemp -d "$data/previous-$name.XXXXXXXX")/outputs"
    fi
    "${py[@]}" -m megapose.scripts.run_inference_on_example "$name" --run-inference --model "$model"
    test -s "$folder/outputs/object_data.json"
done
