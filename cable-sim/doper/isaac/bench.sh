#!/usr/bin/env bash
# Measure Replicator throughput (images/s) against the number of tiled environments.
# Usage (on the VM, from ~/doper): isaac/bench.sh SFP "4 9 16 25 36 49 64" [tile] [subframes] [steps]
# Each count runs in its own process, because one session allows one tiled resolution.
set -uo pipefail
cd "$(dirname "$0")/.."
label=${1:-SFP}
counts=${2:-"4 9 16 25 36 49 64"}
tile=${3:-1024}
subframes=${4:-4}
steps=${5:-15}
cell=${CELL:-$HOME/cell}
source "${ISAAC_ENV:-$HOME/isaac/env}/bin/activate"
export OMNI_KIT_ACCEPT_EULA=YES
out=work/bench_${label}_${tile}_${subframes}.txt
: > "$out"
for n in $counts; do
    log=work/bench_${label}_${n}.log
    timeout 3000 python isaac/generate.py --label "$label" --out work/bench_tmp --envs "$n" --tile "$tile" \
        --subframes "$subframes" --benchmark "$steps" --stage "$cell/cable_cell.usda" \
        --textures "$cell/textures" work/backgrounds/images > "$log" 2>&1
    line=$(grep -h "^BENCHMARK" "$log" || echo "BENCHMARK envs $n failed (see $log)")
    echo "$line" | tee -a "$out"
done
echo "Results in $out"
