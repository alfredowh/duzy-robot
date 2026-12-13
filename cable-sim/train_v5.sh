#!/usr/bin/env bash
# Generate paired wrist images locally, then train one connector per fresh H200.
set -euo pipefail
cd "$(dirname "$0")"
root=/mnt/Data/projects/forgis_hackathon_2026/datasets/correction_data
count=${V5_GROUPS:-2500}
workers=${WORKERS:-12}
epochs=${EPOCHS:-300}
render=(--gpu)
launch=()
case ${1:-run} in
    run) ;;
    --local-test)
        root=$(mktemp -d /tmp/wrist-v5.XXXXXXXX)
        count=10
        workers=4
        render=()
        launch=(--local-test)
        export PATH="${TRAIN_ENV:-$HOME/code/intel_hackathon_2026/sim-vla/.venv}/bin:$PATH"
        ;;
    *) echo "Usage: $0 [--local-test]" >&2; exit 2 ;;
esac
if [[ ${1:-run} == run ]]; then
    mountpoint -q /mnt/Data && [[ -w /mnt/Data ]] || { echo "Mount /mnt/Data writable first." >&2; exit 1; }
    if [[ $(readlink correction_data || true) == /mnt/Data/forgis_hackathon_2026/duzy-robot/cable-sim/correction_data ]]; then
        python3 move_data.py --corrections-only
    fi
    mkdir -p "$root"
    if [[ ! -e correction_data && ! -L correction_data ]]; then ln -s "$root" correction_data; fi
    [[ "$root" -ef correction_data ]] || { echo "Check the correction_data link. Expected $root" >&2; exit 1; }
    command -v brev >/dev/null
    if [[ ${RENDER:-gpu} == cpu ]]; then render=(); fi
    exec 9>"$root/.v5-launch.lock"
    flock -n 9 || { echo "Another v5 launcher is active." >&2; exit 1; }
fi
data="$root/v5"
echo "Local dataset: $data"
"${USD_PYTHON:-/usr/bin/python}" generate_corrections.py "$data" --paired --resume \
    --seed 261217 --groups "$count" --workers "$workers" "${render[@]}"
"${USD_PYTHON:-/usr/bin/python}" check_corrections.py "$data"
exec python3 brev_pair.py --data "$data" --epochs "$epochs" "${launch[@]}"
