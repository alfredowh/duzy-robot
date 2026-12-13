#!/usr/bin/env bash
# Prepare the recorded RGB crops locally. Run MegaPose on a new or resumed VM.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
resume=false
case ${1:-run} in
    run|--prepare-only) ;;
    --resume)
        [[ $# == 2 && $2 =~ ^mp-[0-9]+-[0-9]+$ ]] || { echo "Specify an mp instance name" >&2; exit 2; }
        resume=true ;;
    *) echo "Usage: $0 [--prepare-only | --resume NAME]" >&2; exit 2 ;;
esac
org=${BREV_ORG:-alfredowijaya-6e2f59-hq}
read -ra gpus <<< "${GPU_NAME:-A10 L4 4090 L40S}"
name="mp-$(date +%s)-$RANDOM"
if "$resume"; then name=$2; fi
out="$PWD/data/brev/$name"
if "$resume"; then
    [[ -s "$out/input.tar.gz" && -s "$out/reference.json" ]] || { echo "No failed run in $out" >&2; exit 1; }
    exec 9>"$out/launcher.lock"
    flock -n 9 || { echo "Run already active" >&2; exit 1; }
else
    mkdir -p "$out"
fi
printf 'Run %s, output %s\n' "$name" "$out"
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
py=(.venv/bin/python -I)
if ! "${py[@]}" -c 'import cv2, scipy, numpy; from pxr import Usd' 2>/dev/null; then
    uv pip install --python .venv/bin/python -r requirements.txt
fi
temp=$(mktemp -d "$out/export.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
if "$resume"; then
    # Keep the original images and camera parameters. Replace both scripts in the upload.
    tar -xzf "$out/input.tar.gz" -C "$temp" --wildcards 'examples-data/examples/*'
else
    "${py[@]}" prepare.py --out "$temp/examples-data" --blur "${BLUR_SIGMA:-0}"
    mv "$temp"/examples-data/{reference.json,boxes.jpg} "$out/"
fi
"${py[@]}" score.py --data "$out" --check
tar -czf "$temp/upload.tar.gz" brev_worker.sh brev_predict.py -C "$temp" examples-data/examples
mv "$temp/upload.tar.gz" "$out/input.tar.gz"
digest=$(sha256sum "$out/input.tar.gz" | cut -d' ' -f1)
rm -rf -- "$temp"
trap - EXIT
if [[ ${1:-} == --prepare-only ]]; then exit 0; fi

remote() { brev --org "$org" "$@"; }
copy_file() {
    for attempt in 1 2 3; do
        if remote copy "$1" "$2"; then return 0; fi
        sleep 4
    done
    return 1
}
state=absent
stop_vm() {
    local rc=$? current
    trap - EXIT INT TERM HUP
    if [[ $state == absent ]]; then exit "$rc"; fi
    if [[ $state == pending ]]; then
        if ! current=$(remote ls) || ! grep -Fxq "$name" <<< "$current"; then
            echo "Provisioning uncertain. Check $name in $org." >&2
            exit 1
        fi
    fi
    for attempt in 1 2 3; do
        if remote stop "$name"; then
            echo "Brev accepted stop for $name"
            exit "$rc"
        fi
        sleep 5
    done
    echo "Stop failed. Run brev --org $org stop $name" >&2
    exit 1
}
trap stop_vm EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if "$resume"; then
    # Probe the requested VM directly. The instance list can omit a ready VM.
    echo "Connecting to $name in $org"
else
    existing=$(remote ls)
    if grep -Fxq "$name" <<< "$existing"; then echo "Name in use" >&2; exit 1; fi
    for gpu in "${gpus[@]}"; do
        echo "Requesting $gpu on a new VM in $org"
        state=pending
        if remote create "$name" --mode vm --gpu-name "$gpu" --min-vram 22 --min-disk 80 \
            --sort price --count 1 --stoppable --detached 2>&1 | tee -a "$out/create.log"; then
            state=created
            break
        fi
        # Retry only a definite inventory miss. A timeout can leave a VM running.
        if ! remote ls > "$out/instances.txt" || grep -Fxq "$name" "$out/instances.txt"; then exit 1; fi
        if ! grep -qiF "no GPU instances match the specified filters" "$out/create.log"; then exit 1; fi
        state=absent
        mv "$out/create.log" "$out/miss-$gpu.log"
    done
    if [[ $state != created ]]; then echo "No matching stoppable GPU available." >&2; exit 1; fi
fi
deadline=$((SECONDS+1200))
while true; do
    if reply=$(timeout 60 brev --org "$org" exec "$name" 'nvidia-smi -L && echo MP_GPU_READY' 2>&1) &&
        grep -q 'MP_GPU_READY' <<< "$reply" && grep -q 'GPU 0:' <<< "$reply"; then
        state=created
        echo "$reply"
        break
    fi
    echo "$reply" | tail -n 2
    if "$resume" && [[ $state == absent ]]; then
        if grep -Eiq 'status:[[:space:]]*(STOPPED|PAUSED|OFF)\b|instance is (stopped|paused|off)\b' <<< "$reply"; then
            remote start "$name" --detached
            state=created
        elif grep -Eiq 'instance .*not found|could not find instance|no instance(s)? found' <<< "$reply"; then
            echo "Brev could not connect to $name in $org" >&2
            exit 1
        fi
    fi
    if (( SECONDS >= deadline )); then echo "GPU readiness timed out." >&2; exit 1; fi
    sleep 12
done
copy_file "$out/input.tar.gz" "$name:/tmp/$name.tar.gz"
# Brev may retry an SSH command on a nonzero worker exit. Return the worker
# status as text so the local launcher can report the original error once.
command=$(cat <<EOF
set -eu
cd ~
mkdir -p $name
cd $name
exec 8>worker.lock
flock -w 3000 8
echo '$digest  /tmp/$name.tar.gz' | sha256sum -c -
tar -xzf /tmp/$name.tar.gz
if bash brev_worker.sh; then
    cp predictions.json /tmp/$name.json
    echo MP_RUN_COMPLETE
else
    echo "MP_WORKER_FAILED \$?"
fi
EOF
)
log="$out/run.log"
if "$resume"; then log="$out/resume-$(date +%s).log"; fi
timeout 55m brev --org "$org" exec "$name" "$command" 2>&1 | tee "$log"
if ! grep -q '^MP_RUN_COMPLETE' "$log"; then
    echo "No predictions. Check $log" >&2
    exit 1
fi
copy_file "$name:/tmp/$name.json" "$out/predictions.json"
"${py[@]}" score.py --data "$out" --predictions "$out/predictions.json" | tee "$out/scores.txt"
echo "Verified results in $out/metrics.json"
rm -- "$out/input.tar.gz"
