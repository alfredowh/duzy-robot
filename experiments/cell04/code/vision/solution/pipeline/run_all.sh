#!/usr/bin/env bash
# Run the whole C02 pipeline in order; stops at the FIRST stage that reports MISSING (exit 2) or fails.
#   ./run_all.sh [--from N] [--only-dry] [--instance NAME] [--dry-run]
# Order: 00 10 11 20 30 40 41 42 50 60 70. --from 30 starts at the first stage whose number is >= 30. --dry-run runs every stage with --dry-run.
# 41 needs datasets from a live run at the arm, so a missing C1 dataset stops the chain there with its MISSING line: collect them, then rerun with --from 41.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FROM=0; PASS=(); STAGES=(00_check_access.sh 10_fetch_episodes.sh 11_extract_frames.py 20_to_lerobot.sh 30_synth_on_brev.sh 40_train_c2_yolox.sh 41_train_c1.sh 42_train_act.sh 50_build_engines_jetson.sh 60_deploy_jetson.sh 70_run_cell.sh)
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$((10#${2:-0}))"; shift ;;
    --dry-run) PASS+=(--dry-run) ;;
    --instance) PASS+=(--instance "$2"); shift ;;
    -h|--help) sed -n 2,6p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 64 ;;
  esac
  shift
done
for s in "${STAGES[@]}"; do
  n="$((10#${s%%_*}))"
  [ "$n" -ge "$FROM" ] || { echo "[run_all] skip $s (before --from $FROM)"; continue; }
  echo "[run_all] ===== $s ====="
  args=("${PASS[@]+"${PASS[@]}"}")
  case "$s" in 00_*|10_*|11_*|20_*|70_*) args=(); for a in "${PASS[@]+"${PASS[@]}"}"; do [ "$a" = --instance ] && break; args+=("$a"); done ;; esac
  if [[ "$s" == *.py ]]; then "${FORGIS_VENV_ROOT:-$HOME/venvs}/cell/bin/python" "$HERE/$s" "${args[@]+"${args[@]}"}"; else "$HERE/$s" "${args[@]+"${args[@]}"}"; fi
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "[run_all] STOP at $s rc=$rc (rc 2 = MISSING, see the line above; fix it, then ./run_all.sh --from $n)" >&2; exit "$rc"; fi
done
echo "[run_all] all stages finished"
