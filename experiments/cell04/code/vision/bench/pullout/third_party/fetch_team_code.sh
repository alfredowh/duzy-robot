#!/usr/bin/env bash
# Export Michal's cable-sim (branch feature/cable-insertion-sim) and the perception branch of Kosma (perception/m3t_pose_estimation) from the
# read-only team clone into local-only/team-export/ (git archive; the clone's checked-out branch is older than the branches we need).
# usage: fetch_team_code.sh [team-repo-dir]
set -euo pipefail
TASK="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"   # TASK-realization
TEAM="${1:-$TASK/local-only/team-repo}"
[ -d "$TEAM/.git" ] || { echo "no team clone at $TEAM (git clone of the team repo goes to local-only/team-repo)"; exit 1; }
OUT="$TASK/local-only/team-export"
mkdir -p "$OUT"
git --git-dir="$TEAM/.git" archive origin/feature/cable-insertion-sim cable-sim calibrations | tar -x -C "$OUT"
mkdir -p "$OUT/m3t"
git --git-dir="$TEAM/.git" archive origin/perception/m3t_pose_estimation perception | tar -x -C "$OUT/m3t"
echo "exported to $OUT: cable-sim/ (Michal), m3t/perception/ (Kosma)"
