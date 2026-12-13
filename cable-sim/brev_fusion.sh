#!/usr/bin/env bash
# Generate the fused cam1+cam2 dataset and train the four insertion-correction networks on one Brev VM:
# SFP coarse -> SFP fine, SC coarse -> SC fine. Downloads the checkpoints and stops the VM on any exit.
#
#   ./brev_fusion.sh --local-test     # free: package, tiny dataset, 1 epoch on this machine's CPU
#   ./brev_fusion.sh --estimate       # free: print the plan and the worst-case cost, start nothing
#   CAM1_CAL=calibrations/x.json ./brev_fusion.sh      # PAID: pilot (PAIRS=5000 per network, MAX_HOURS=1.0)
#   CAM1_CAL=calibrations/x.json PAIRS=30000 EPOCHS=30 TRAIN_MINUTES=25 MAX_HOURS=2 ./brev_fusion.sh   # PAID: full
#
# Cost guard: the VM shuts itself down after MAX_HOURS even if this laptop disconnects, and this script stops it
# when it exits. Worst case = MAX_HOURS x the most expensive type in TYPES (plus disk while stopped).
# Internal: "bash brev_fusion.sh worker" runs on the VM inside the extracted package.
set -euo pipefail
cd "$(dirname "$0")"
org=${BREV_ORG:-alfredowijaya-6e2f59-hq}
# 2 GPUs (SFP and SC train at the same time) and many vCPUs (rendering and image decoding run on the CPU);
# in order of preference, all stoppable
TYPES=${TYPES:-a100-80gb.2x,l40s-48gb.2x,gpu-l40s-d.2gpu-64vcpu-384gb}
MAX_PRICE=${MAX_PRICE:-5.48}          # $/h of the most expensive type above (brev search gpu --stoppable)
INIT_DIR=${INIT_DIR:-}                # optional: a results folder; every network starts from its {plug}_{stage}.pt there.
                                      # With 4+ GPUs the four networks then train at the same time (fine does not wait for coarse)
PATIENCE=${PATIENCE:-5}               # epochs without improvement before a network stops
CAM1_CAL=${CAM1_CAL:-calibrations/cam1_20261213.json}   # cam1 calibration JSON inside the repo
BOARD_CENTRE=${BOARD_CENTRE:--4.5,-4,2.7}   # board pose vs the model (x mm, y mm, yaw deg): cam1 fit 53,-144,2.7 minus the arm-base move in the 2026-12-13 cell (-57.5,+140)
PART_JITTER=${PART_JITTER:-0,0,0}     # run B: per-part socket offsets mm,yaw_deg,tilt_deg (e.g. 10,5,2); 0,0,0 = fixed sockets
[[ $PART_JITTER =~ ^[0-9.]+,[0-9.]+,[0-9.]+$ ]] || { echo "bad PART_JITTER" >&2; exit 2; }
PAIRS=${PAIRS:-5000}                  # image pairs per network (plug x stage); 20 pairs per scene group
EPOCHS=${EPOCHS:-15}
TRAIN_MINUTES=${TRAIN_MINUTES:-10}    # per network
MAX_HOURS=${MAX_HOURS:-1.0}
for v in PAIRS EPOCHS TRAIN_MINUTES PATIENCE; do [[ ${!v} =~ ^[1-9][0-9]*$ ]] || { echo "bad $v" >&2; exit 2; }; done
[[ $MAX_HOURS =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "bad MAX_HOURS" >&2; exit 2; }
max_minutes=$(python3 -c "print(int(float('$MAX_HOURS')*60))")

# ------------------------------------------------------------------ on the VM
if [[ ${1:-} == worker ]]; then
    mode=${2:-cloud}
    cd ..   # package root: cable-sim/, calibrations/; data/ and results/ are created here
    mkdir -p results
    exec > >(tee -a results/worker.log) 2>&1
    export PYTHONUNBUFFERED=1
    start=$SECONDS
    cpus=$(nproc)
    if [[ $mode == cloud ]]; then
        # backstop: power off even if the laptop never comes back (stops compute billing)
        sudo -n shutdown -h +"$max_minutes" || echo "WARNING: could not schedule the shutdown backstop"
        nvidia-smi -L
        sudo -n apt-get update -qq
        sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv libgomp1 libegl1 libgl1 \
            libegl-mesa0 libgl1-mesa-dri >/dev/null
        python3 -m venv env
        source env/bin/activate
        python -m pip install -q --upgrade pip
        python -m pip install -q --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
        python -m pip install -q --no-cache-dir 'numpy<2.3' scipy opencv-python-headless usd-core PyOpenGL pillow
        python -m pip freeze > results/requirements.txt
        py=python
        device=cuda
        gpu_flag=--gpu
        groups=$((PAIRS / 20)); per=20; epochs=$EPOCHS; minutes=$TRAIN_MINUTES; batch=64; min_free=5
    else
        py=${PYTHON:-python}
        device=cpu
        gpu_flag=
        groups=4; per=4; epochs=1; minutes=5; batch=8; min_free=0.3
    fi
    cd cable-sim
    # GPU rendering probe; Mesa software rendering is the fallback (slower, still correct)
    if [[ -n $gpu_flag ]] && ! "$py" fusion_generate.py /tmp/fusion_probe --stage fine --plugs SFP --groups 1 \
            --per-group 2 --workers 1 --gpu; then
        echo "WARNING: NVIDIA EGL rendering failed, using Mesa on the CPU"
        gpu_flag=
    fi
    rm -rf /tmp/fusion_probe
    gen_workers=$(( cpus > 2 ? cpus - 1 : 1 ))
    for stage in coarse fine; do
        t=$SECONDS
        "$py" fusion_generate.py ../data/$stage --stage $stage --plugs SFP SC --groups $groups --per-group $per \
            --workers $gen_workers $gpu_flag --min-free-gb $min_free ${CAM1_CAL:+--cam1-calibration ../$CAM1_CAL} --board-centre="$BOARD_CENTRE" --part-jitter="$PART_JITTER"
        echo "generated $stage in $((SECONDS - t)) s"
    done
    cp ../data/fine/settings.json ../results/generate_settings.json
    sha256sum ../data/*/labels.csv > ../results/labels.sha256
    gpus=1
    [[ $device == cuda ]] && gpus=$("$py" -c 'import torch; print(torch.cuda.device_count())')
    load_workers=$(( cpus > 4 ? (cpus - 2) / gpus : 2 ))
    (( load_workers > 24 )) && load_workers=24
    patience=${PATIENCE:-5}
    train() {   # plug
        "$py" train_fusion.py --data ../data/coarse --plug "$1" --stage coarse --out ../results --epochs "$epochs" \
            --max-minutes "$minutes" --device "$device" --workers "$load_workers" --batch "$batch" --patience "$patience" \
            ${init_coarse:+--init "../init/$1_coarse.pt"} &&
        "$py" train_fusion.py --data ../data/fine --plug "$1" --stage fine --init "../results/$1_coarse.pt" \
            --out ../results --epochs "$epochs" --max-minutes "$minutes" --device "$device" --workers "$load_workers" \
            --batch "$batch" --patience "$patience"
    }
    train_one() {   # plug stage: started from init/ (no wait for the other stage)
        "$py" train_fusion.py --data "../data/$2" --plug "$1" --stage "$2" --init "../init/$1_$2.pt" --out ../results \
            --epochs "$epochs" --max-minutes "$minutes" --device "$device" --workers "$load_workers" --batch "$batch" \
            --patience "$patience"
    }
    init_coarse=
    [[ -f ../init/SFP_coarse.pt ]] && init_coarse=1
    if (( gpus >= 4 )) && [[ -f ../init/SFP_fine.pt && -f ../init/SC_fine.pt && -f ../init/SFP_coarse.pt && -f ../init/SC_coarse.pt ]]; then
        load_workers=$(( cpus > 8 ? (cpus - 4) / 4 : 2 ))
        (( load_workers > 24 )) && load_workers=24
        echo "Training the four networks on four GPUs at the same time, each from init/"
        pids=(); g=0
        for n in "SFP coarse" "SFP fine" "SC coarse" "SC fine"; do
            set -- $n
            CUDA_VISIBLE_DEVICES=$g train_one "$1" "$2" > "../results/$1_$2.log" 2>&1 & pids+=($!)
            g=$((g + 1))
        done
        status=0; for p in "${pids[@]}"; do wait "$p" || status=$?; done
        cat ../results/*_coarse.log ../results/*_fine.log > ../results/train.log
        cat ../results/train.log
        (( status == 0 )) || exit $status
    elif (( gpus >= 2 )); then
        echo "Training SFP on GPU 0 and SC on GPU 1 at the same time"
        CUDA_VISIBLE_DEVICES=0 train SFP > ../results/SFP.log 2>&1 & sfp=$!
        CUDA_VISIBLE_DEVICES=1 train SC > ../results/SC.log 2>&1 & sc=$!
        status=0; wait $sfp || status=$?; wait $sc || status=$?
        cat ../results/SFP.log ../results/SC.log
        (( status == 0 )) || exit $status
    else
        for plug in SFP SC; do
            train "$plug" 2>&1 | tee "../results/$plug.log"
        done
    fi
    for n in SFP_coarse SFP_fine SC_coarse SC_fine; do test -s "../results/$n.pt"; test -s "../results/${n}_result.json"; done
    # a few training inputs for a visual check
    mkdir -p ../results/examples
    for f in $(ls ../data/fine/SFP/00002/0[0-3]_cam*.jpg ../data/fine/SC/00002/0[0-3]_cam*.jpg 2>/dev/null); do
        cp "$f" "../results/examples/$(echo "$f" | tr / _ | sed 's/^\._*//')"
    done
    cd ..
    echo "worker finished in $(( (SECONDS - start) / 60 )) min"
    tar --exclude=results/worker.log -cf results.tar results
    sha256sum results.tar > results.sha256
    echo FUSION_RESULTS_READY
    exit 0
fi

# ------------------------------------------------------------------ on the laptop
case ${1:-run} in
    run|--local-test|--estimate) ;;
    *) echo "Usage: $0 [--local-test | --estimate]" >&2; exit 2 ;;
esac
cost=$(python3 -c "print(f'{float(\"$MAX_HOURS\")*$MAX_PRICE:.2f}')")
echo "Plan: $PAIRS pairs x 4 networks, at most $EPOCHS epochs and $TRAIN_MINUTES min per network."
echo "VM types (first available): $TYPES"
echo "Hard limit: $MAX_HOURS h -> at most \$$cost of compute (at \$$MAX_PRICE/h)"
echo "cam1: ${CAM1_CAL:-pose stored in the scene (old position)}; board centre: $BOARD_CENTRE; part jitter: $PART_JITTER"
if [[ -n $CAM1_CAL ]]; then [[ -f ../$CAM1_CAL ]] || { echo "missing ../$CAM1_CAL" >&2; exit 1; }; fi
[[ ${1:-} == --estimate ]] && exit 0
if [[ ${1:-run} == run ]]; then
    git diff --quiet HEAD -- . ../calibrations || { echo "Commit cable-sim first: the VM gets the committed files" >&2; exit 1; }
fi

name="fusion-$(date +%s)-$RANDOM"
out="$(pwd)/fusion_runs/$name"
mkdir -p "$out"
printf '*\n' > fusion_runs/.gitignore
# package: code, scene and calibrations only (~45 MB); the cloud run takes the committed files
if [[ ${1:-run} == run ]]; then
    (cd .. && git archive --format=tar HEAD -- 'cable-sim/*.py' cable-sim/brev_fusion.sh cable-sim/cable_cell.usda \
        cable-sim/cable_station.usdc cable-sim/assets cable-sim/textures cable-sim/checks/insertion_clearance calibrations) \
        > "$out/input.tar"
    git rev-parse HEAD > "$out/commit.txt"
    if [[ -n $INIT_DIR ]]; then   # starting weights (not in git): appended as init/{plug}_{stage}.pt
        for n in SFP_coarse SFP_fine SC_coarse SC_fine; do
            [[ -f $INIT_DIR/$n.pt ]] || { echo "missing $INIT_DIR/$n.pt" >&2; exit 1; }
        done
        tar -rf "$out/input.tar" -C "$INIT_DIR" --transform 's,^,init/,' SFP_coarse.pt SFP_fine.pt SC_coarse.pt SC_fine.pt
        echo "$INIT_DIR" > "$out/init_from.txt"
    fi
else
    (cd .. && tar -cf "$out/input.tar" cable-sim/*.py cable-sim/brev_fusion.sh cable-sim/cable_cell.usda \
        cable-sim/cable_station.usdc cable-sim/assets cable-sim/textures cable-sim/checks/insertion_clearance calibrations)
fi
digest=$(sha256sum "$out/input.tar" | cut -d" " -f1)
echo "$digest  input.tar" > "$out/input.sha256"
printf 'PAIRS=%s EPOCHS=%s TRAIN_MINUTES=%s MAX_HOURS=%s TYPES=%s\n' "$PAIRS" "$EPOCHS" "$TRAIN_MINUTES" "$MAX_HOURS" "$TYPES" > "$out/plan.txt"
echo "Run $name -> $out ($(du -h "$out/input.tar" | cut -f1) package)"
grep -qx 'cable-sim/train_fusion.py' <(tar -tf "$out/input.tar") || { echo "package is missing train_fusion.py" >&2; exit 1; }

if [[ ${1:-} == --local-test ]]; then
    work=$(mktemp -d)
    py_local=$(pwd)/.venv/bin/python
    tar -xf "$out/input.tar" -C "$work"
    (cd "$work" && PYTHON=$py_local bash cable-sim/brev_fusion.sh worker local)
    (cd "$work" && sha256sum -c results.sha256 && tar -xf results.tar && cp -r results "$out/")
    rm -rf "$work"
    echo "Local test passed: $out/results"
    exit 0
fi

remote() { brev --org "$org" "$@"; }
state=absent
stop_instance() {
    local rc=$?
    trap - EXIT INT TERM HUP
    [[ $state == absent ]] && exit "$rc"
    for attempt in 1 2 3 4 5; do
        if remote stop "$name"; then echo "Brev accepted stop for $name"; exit "$rc"; fi
        sleep $((10 * attempt))
    done
    echo "STOP NOT CONFIRMED: stop $name in org $org by hand (brev stop $name)" >&2
    exit 1
}
trap stop_instance EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if remote ls | grep -Fq "$name"; then echo "Name already exists" >&2; exit 1; fi
# One type at a time: a VM that ends in FAILURE (provider problem) is deleted and the next type is tried.
IFS=, read -ra types <<< "$TYPES"
ready=false
for type in "${types[@]}"; do
    state=pending
    if ! remote create "$name" --type "$type" --detached 2>&1 | tee -a "$out/create.log"; then
        if remote ls | grep -Fq "$name"; then state=created; else state=absent; continue; fi
    fi
    state=created
    echo "$type" > "$out/type.txt"
    deadline=$((SECONDS + 1200)); delay=10
    while true; do
        if reply=$(timeout 60 brev --org "$org" exec "$name" 'nvidia-smi -L && echo FUSION_GPU_READY' 2>&1) &&
                grep -q FUSION_GPU_READY <<<"$reply"; then echo "$reply"; ready=true; break; fi
        echo "$reply" | grep -v "Connection failed" | tail -n 1
        if grep -q "status: FAILURE" <<<"$reply" || (( SECONDS >= deadline )); then
            echo "$type did not come up; deleting $name and trying the next type" >&2
            remote delete "$name" || true
            for i in $(seq 1 30); do remote ls | grep -Fq "$name" || break; sleep 10; done
            state=absent
            break
        fi
        sleep "$delay"; (( delay < 40 )) && delay=$((delay * 2))
    done
    "$ready" && break
done
"$ready" || { echo "No VM type came up: $TYPES" >&2; exit 1; }
for attempt in 1 2 3; do
    remote copy "$out/input.tar" "$name:/tmp/$name.tar" && break
    (( attempt == 3 )) && exit 1; sleep $((15 * attempt))
done
# the local timeout ends the session (and the trap stops the VM) at MAX_HOURS
timeout "$((max_minutes * 60))" brev --org "$org" exec "$name" "set -eu; cd ~; mkdir $name; cd $name; \
    echo '$digest  /tmp/$name.tar' | sha256sum -c -; tar -xf /tmp/$name.tar; rm /tmp/$name.tar; \
    PAIRS=$PAIRS EPOCHS=$EPOCHS TRAIN_MINUTES=$TRAIN_MINUTES PATIENCE=$PATIENCE MAX_HOURS=$MAX_HOURS CAM1_CAL=$CAM1_CAL BOARD_CENTRE=$BOARD_CENTRE PART_JITTER=$PART_JITTER bash cable-sim/brev_fusion.sh worker cloud; \
    mkdir -p /tmp/$name; cp results.tar results.sha256 /tmp/$name/" 2>&1 | tee "$out/run.log"
for f in results.sha256 results.tar; do
    for attempt in 1 2 3; do remote copy "$name:/tmp/$name/$f" "$out/$f" && break; sleep 3; done
done
(cd "$out" && sha256sum -c results.sha256 && tar -xf results.tar && rm results.tar input.tar)
echo "Verified results: $out/results"
grep -h "TEST both" "$out"/results/*.log || true
