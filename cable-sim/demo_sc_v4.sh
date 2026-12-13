#!/usr/bin/env bash
# Run the v4 SC checkpoint alongside the v3 SFP baseline.
set -euo pipefail
cd "$(dirname "$0")"
export CORRECTION_SITE=${CORRECTION_SITE:-"$HOME/code/intel_hackathon_2026/sim-vla/.venv/lib/python3.12/site-packages"}
out=${OUT:-"checks/sc_v4_$(date +%s)"}
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir "$out/weights"
cp correction_data/pair-1797127003-398995/results/SC_relative256.pt "$out/weights/"
cp correction_data/wrist-1797117674-19640/results/SFP_jitter256.pt "$out/weights/"
out=$(realpath "$out")
echo "Demo output: $out"
python -c 'import numpy, cv2, pxr, scipy'
python servo_trials.py "$out/trials" --weights "$out/weights" --device "${DEVICE:-cuda}" --jobs "${JOBS:-3}" --pairs 0 "$@"
if [[ ${VIDEO:-1} == 1 ]]; then
    trial=$(python - "$out/trials/summary.csv" <<'PYTHON'
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
def score(row):
    return int(row["seated"] == "1" and not row["stop"])
def rank(sc):
    sfp = next(r for r in rows if r["trial"]==sc["trial"] and r["plug"]=="SFP")
    return score(sc), score(sfp), bool(sc["pre_xy_mm"]), sc["trial"]=="step", sc["trial"]=="shifted"
print(max((r for r in rows if r["plug"]=="SC"),key=rank)["trial"])
PYTHON
    )
    echo "Rendering $trial replay"
    python vision_video.py "$out/trials/$trial" "$out/$trial.mp4"
    echo "Video: $out/$trial.mp4"
fi
