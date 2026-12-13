#!/usr/bin/env bash
# Stage 70: the cell run itself. This script only CHECKS and PRINTS the recommended command; it never moves the arm and never calls the cell.
#   ./70_run_cell.sh [--dry-run]
# The runtime is code/vision/solution/runtime/c02_run.py (written by another agent: reference only, check its --help for the exact flags).
# Motion needs: CELL_TOKEN in the environment (never in a file), someone at the E-stop for a new motion, the arm held by this session only
# (motion lock), the vision server answering (60), guard.py on every target (KIT-ADR-012). Recommended first pass: dry run, then ONE end with --live.
STAGE=70_run_cell
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
RUN="$VISION/solution/runtime/c02_run.py"
[ -f "$RUN" ] || miss "$RUN (the runtime, written by another agent)" "wait for / merge its commit; read its --help"
[ -n "${CELL_TOKEN:-}" ] || miss "env CELL_TOKEN" "export CELL_TOKEN=<token from the organisers> in this shell (do not write it into a file)"
say "recommended sequence (run by hand; nothing is executed here):"
cat <<EOT
  1. $(venv_py cell) $RUN --dry-run                       # plan and offline checks only, no cell call
  2. $(venv_py cell) $RUN --runs 1 --correct goal --yes   # goal-image servo only (no Jetson needed): the baseline pass
  3. $(venv_py cell) $RUN --runs 1 --correct c1 --yes     # after stage 60: Jetson C1 first, goal-image servo as the fallback
  flags are those of c02_run.py --help at the time of writing (--dry-run --runs --correct {off,goal,c1} --yes --host --port); recheck them.
  4. read the run folder + runs/RUNS.md line before the next pass
  The server of stage 60 is used through C1_HOST / C1_PORT (default 192.168.252.29:5591); a stub answer routes to the goal-image servo.
EOT
finish
