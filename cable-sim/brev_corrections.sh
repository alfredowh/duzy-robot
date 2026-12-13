#!/usr/bin/env bash
# Start one new Brev VM. Download the run and stop the VM on exit.
set -euo pipefail
cd "$(dirname "$0")"
org=alfredowijaya-6e2f59-hq
read -ra gpus <<< "${GPU_NAME:-B200 H200 H100 L40S A100 4090}"
data=${DATA:-correction_data/v3}
epochs=${EPOCHS:-300}
selection=()
case ${1:-run} in
    run) ;;
    --prepared|--resume) [[ $# == 2 && $2 =~ ^wrist-[0-9]+-[0-9]+$ ]] || { echo "Specify the existing wrist instance name" >&2; exit 2; } ;;
    --reuse) [[ $# == 2 ]] || { echo "Specify the previous run directory" >&2; exit 2; } ;;
    --smoke|--local-test) selection=(--small); epochs=1 ;;
    *) echo "Usage: $0 [--smoke | --local-test | --reuse DIR | --resume NAME]" >&2; exit 2 ;;
esac
[[ $epochs =~ ^[1-9][0-9]{0,5}$ ]] || { echo "Invalid epoch count" >&2; exit 2; }
name="wrist-$(date +%s)-$RANDOM"
resume=false
prepared=false
if [[ ${1:-} == --prepared ]]; then
    name=$2
    prepared=true
elif [[ ${1:-} == --resume ]]; then
    name=$2
    resume=true
fi
remote() { brev --org "$org" "$@"; }
if [[ $data == correction_data/v4 && -f $data/labels.csv && $resume == false &&
      $(readlink correction_data || true) == /mnt/Data/forgis_hackathon_2026/duzy-robot/cable-sim/correction_data ]]; then
    python3 move_data.py --corrections-only
fi
mkdir -p correction_data
out="$(realpath correction_data)/$name"
if "$resume" || "$prepared"; then
    [[ -s "$out/input.tar" && -f "$out/input.sha256" ]] || { echo "Missing archive under $out" >&2; exit 1; }
    exec 9>"$out/launcher.lock"
    flock -n 9 || { echo "Launcher already active for $name" >&2; exit 1; }
else
    mkdir "$out"
fi
printf 'Run %s, output %s\n' "$name" "$out"
if "$resume" || "$prepared"; then
    read -r digest file < "$out/input.sha256"
    [[ $digest =~ ^[0-9a-f]{64}$ && $file == input.tar ]] || exit 1
    (cd "$out" && sha256sum -c input.sha256)
elif [[ ${1:-} == --reuse ]]; then
    prior=$(realpath "$2")
    read -r digest file < "$prior/input.sha256"
    [[ $digest =~ ^[0-9a-f]{64}$ && $file == input.tar ]] || exit 1
    cmp "$prior/labels.csv" "$data/labels.csv"
    (cd "$prior" && sha256sum -c input.sha256)
    ln "$prior/input.tar" "$out/input.tar"
    cp "$prior"/{labels.csv,settings.json} "$out/"
    echo "Reusing verified training archive from $prior"
else
    python3 brev_dataset.py "$data" "$out" "${selection[@]}"
    digest=$(sha256sum "$out/input.tar" | cut -d" " -f1)
fi
if ! "$resume" && ! "$prepared"; then echo "$digest  input.tar" > "$out/input.sha256"; fi
if [[ ${1:-} == --local-test ]]; then
    cd "$out"
    sha256sum -c input.sha256
    tar -xf input.tar
    bash brev_worker.sh "$epochs" local-test
    sha256sum -c results.sha256
    exit 0
fi
stop_instance() {
    local rc=$?
    trap - EXIT INT TERM HUP
    if [[ $state == absent ]]; then exit "$rc"; fi
    if [[ $state == pending ]]; then
        if ! current=$(remote ls); then
            echo "Provisioning status unknown. Check $name in $org." >&2
            exit 1
        fi
        if ! grep -Fxq "$name" <<< "$current"; then exit "$rc"; fi
    fi
    for attempt in 1 2 3 4 5; do
        if remote stop "$name"; then
            echo "Brev accepted stop for $name in $org"
            exit "$rc"
        fi
        if ((attempt<5)); then sleep $((10*attempt)); fi
    done
    echo "Check $name in $org. Stop could not be confirmed." >&2
    exit 1
}
state=absent
trap stop_instance EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if "$resume"; then
    echo "Resuming $name in $org without creating another VM"
    state=created
else
    # The name is unique to this run. Never stop a pre-existing instance.
    existing=$(remote ls)
    if grep -Fxq "$name" <<< "$existing"; then echo "Name already exists" >&2; exit 1; fi
    if [[ -n ${BREV_TYPE:-} ]]; then gpus=("$BREV_TYPE"); fi
    for gpu in "${gpus[@]}"; do
        filter=(--gpu-name "$gpu")
        if [[ -n ${BREV_TYPE:-} ]]; then filter=(--type "$gpu"); fi
        echo "Requesting a stoppable $gpu VM"
        state=pending
        if remote create "$name" --mode vm "${filter[@]}" --min-disk 80 --stoppable --detached 2>&1 | tee "$out/create.log"; then
            state=created
            break
        fi
        # Only retry a definite inventory miss. A timeout can leave a VM running.
        if ! grep -qiF "no GPU instances match the specified filters" "$out/create.log"; then
            exit 1
        fi
        state=absent
    done
    if [[ $state != created ]]; then
        echo "No matching stoppable VM. Check: brev --org $org search --stoppable --min-disk 80" >&2
        exit 1
    fi
fi

# Brev can return success while the VM is still DEPLOYING. Require a remote
# sentinel and a working NVIDIA driver before sending the archive.
deadline=$((SECONDS+1200))
delay=10
started=false
while true; do
    echo "Waiting for SSH and GPU on $name"
    if reply=$(timeout 60 brev --org "$org" exec "$name" 'nvidia-smi -L && echo WRIST_GPU_READY' 2>&1) &&
        grep -q 'WRIST_GPU_READY' <<<"$reply" && grep -q 'GPU 0:' <<<"$reply"; then
        echo "$reply"
        break
    fi
    echo "$reply" | tail -n 3
    if "$resume" && ! "$started" && grep -Eiq 'status: *(STOPPED|PAUSED|OFF)\)' <<<"$reply"; then
        remote start "$name" --detached
        started=true
    fi
    if (( SECONDS >= deadline )); then echo "Timed out waiting for $name" >&2; exit 1; fi
    sleep "$delay"
    if ((delay<40)); then delay=$((delay*2)); fi
done
echo "Uploading to $name in $org"
for attempt in 1 2 3; do
    if remote copy "$out/input.tar" "$name:/tmp/$name.tar"; then break; fi
    if ((attempt==3)); then exit 1; fi
    sleep $((15*attempt))
done
remote exec "$name" "set -eu; cd ~; mkdir $name; cd $name; echo '$digest  /tmp/$name.tar' | sha256sum -c -; tar -xf /tmp/$name.tar; rm /tmp/$name.tar; bash brev_worker.sh $epochs; mkdir /tmp/$name; cp results.tar results.sha256 /tmp/$name/" 2>&1 | tee "$out/run.log"

fetch() {
    for attempt in 1 2 3; do
        if remote copy "$name:/tmp/$name/$1" "$out/$1"; then return 0; fi
        sleep 3
    done
    return 1
}
unpack() {
    (cd "$out"; sha256sum -c "$1.sha256"; tar -xf "$1.tar"; rm -- "$1.tar")
}
fetch results.sha256
fetch results.tar
unpack results
(cd "$out"; sha256sum -c results/labels.sha256)
rm -- "$out/input.tar"
echo "Verified checkpoints and metrics: $out/results"
