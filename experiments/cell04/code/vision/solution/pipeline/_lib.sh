#!/usr/bin/env bash
# Shared helpers of the C02 solution pipeline (KIT-ADR-013 am.1 addition). Sourced by every stage script; never run alone.
#
# Conventions:
#   every stage: `./NN_name.sh [--dry-run] [--instance NAME] [stage options]`
#   --dry-run  prints every command it would run, runs none, never touches the network, exits 0 (also when something is MISSING:
#              the missing items are printed, a real run would stop there).
#   real run   stops at the FIRST missing credential / tool with `MISSING: <what> - do <exact action>` on stderr and exit code 2.
# Test overrides (env): FORGIS_LOCAL_ONLY, FORGIS_VENV_ROOT, BREV_BIN, SSH_BIN, SCP_BIN, TEAM_KEY, JETSON, MIN_FREE_GB.
set -uo pipefail

PIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(cd "$PIPE_DIR/../../../.." && pwd)"          # .../TASK-realization
VISION="$TASK_DIR/code/vision"
if [ -n "${FORGIS_LOCAL_ONLY:-}" ]; then
  LOCAL_ONLY="$FORGIS_LOCAL_ONLY"
else
  _common="$(git -C "$PIPE_DIR" rev-parse --path-format=absolute --git-common-dir 2>/dev/null | sed 's#/\.git$##')"
  if [ -n "$_common" ]; then LOCAL_ONLY="$_common/TASK-realization/local-only"; else LOCAL_ONLY="$TASK_DIR/local-only"; fi
fi
VENV_ROOT="${FORGIS_VENV_ROOT:-$HOME/venvs}"
BREV="${BREV_BIN:-brev}"
SSH="${SSH_BIN:-ssh}"
SCP="${SCP_BIN:-scp}"
JETSON="${JETSON:-cell04-jetson}"
TEAM_KEY="${TEAM_KEY:-${GOOGLE_APPLICATION_CREDENTIALS:-$HOME/.config/forgis/team_key.json}}"
REMOTE_ROOT='~/c02'                                      # on the Brev instance
JETSON_DIR='~/team04/vision'                             # on the Jetson (writes only under ~/team04/)
EPISODES_DIR="$LOCAL_ONLY/episodes/UFactory_850_3"
FRAMES_DIR="$LOCAL_ONLY/episodes_frames"
DATASETS_DIR="$LOCAL_ONLY/datasets"
MODELS_DIR="$LOCAL_ONLY/models"                          # c1/ c2/ act/ : onnx + sidecars brought back from Brev
SOLUTION_DIR="$LOCAL_ONLY/solution"                      # JETSON_OK marker, logs

STAGE="${STAGE:-stage}"
DRY=0
INSTANCE="${BREV_INSTANCE:-}"
MISSING_N=0
REST=()

parse_common() {
  REST=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --dry-run) DRY=1 ;;
      --instance) INSTANCE="${2:-}"; shift ;;
      *) REST+=("$1") ;;
    esac
    shift
  done
}

say() { echo "[$STAGE] $*"; }

# miss <what> <exact action>: real run -> print + exit 2; dry run -> print, count, go on.
miss() {
  echo "MISSING: $1 - do $2" >&2
  MISSING_N=$((MISSING_N + 1))
  if [ "$DRY" = 0 ]; then exit 2; fi
}

# run <cmd...>: print, execute unless --dry-run; a failing command stops the stage with its rc.
run() {
  echo "+ $*"
  if [ "$DRY" = 1 ]; then return 0; fi
  "$@" || { rc=$?; echo "[$STAGE] FAILED rc=$rc: $*" >&2; exit "$rc"; }
}

finish() {
  if [ "$DRY" = 1 ]; then
    if [ "$MISSING_N" -gt 0 ]; then
      say "dry-run done: nothing was executed; a real run would stop with exit 2 ($MISSING_N item(s) MISSING, listed above)"
    else
      say "dry-run done: nothing was executed; every precondition is met"
    fi
  else
    say "done"
  fi
  exit 0
}

venv_py() { echo "$VENV_ROOT/$1/bin/python"; }

need_venv_module() {  # <venv> <module> <what for>
  local py; py="$(venv_py "$1")"
  if [ ! -x "$py" ]; then miss "venv $VENV_ROOT/$1 ($3)" "recreate it: python3 -m venv $VENV_ROOT/$1 and install the packages named in the runbook"; return; fi
  if ! "$py" -I -c "import $2" >/dev/null 2>&1; then miss "python module '$2' in venv $1 ($3)" "$VENV_ROOT/$1/bin/pip install $2   (or run this step on the Brev instance)"; fi
}

need_team_key() {
  if [ ! -f "$TEAM_KEY" ]; then
    miss "the team's read key team_key.json at $TEAM_KEY" "get it from the organisers, then: mkdir -p ~/.config/forgis && cp <file> ~/.config/forgis/team_key.json && chmod 600 ~/.config/forgis/team_key.json"
  fi
}

need_brev() {
  if ! command -v "$BREV" >/dev/null 2>&1; then
    miss "the brev CLI" "install it: bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh)\""
    return
  fi
  if [ "$DRY" = 0 ] && ! "$BREV" ls >/dev/null 2>&1; then
    miss "a logged-in brev (brev ls fails)" "run 'brev login' yourself (browser), then 'brev org set <org>' if you have several organisations"
  fi
}

need_instance() {
  if [ -z "$INSTANCE" ]; then
    miss "the Brev instance name (--instance NAME or env BREV_INSTANCE)" "run 'brev ls' (or create one: brev create c02-l40s --gpu L40S, see the runbook) and pass its name with --instance"
    INSTANCE="<instance>"
    return
  fi
  if [ "$DRY" = 0 ] && ! "$BREV" ls 2>/dev/null | grep -q -- "$INSTANCE"; then
    miss "a Brev instance named '$INSTANCE' in 'brev ls'" "create it or fix the name: brev create $INSTANCE --gpu L40S (see runbook), then 'brev ls'"
  fi
}

brev_exec() {  # <remote command string>; --detach support through DETACH=1, LOG_NAME
  local cmd="$1"
  if [ "${DETACH:-0}" = 1 ]; then
    cmd="mkdir -p $REMOTE_ROOT/logs; nohup bash -c '$cmd; echo DONE-${STAGE} rc=\$?' > $REMOTE_ROOT/logs/${STAGE}.log 2>&1 < /dev/null &"
    run "$BREV" exec "$INSTANCE" "$cmd"
    say "started detached on $INSTANCE; follow: $BREV exec $INSTANCE 'tail -n 20 $REMOTE_ROOT/logs/${STAGE}.log' ; rerun with --fetch-only when DONE-${STAGE} rc=0 is there"
  else
    run "$BREV" exec "$INSTANCE" "$cmd"
  fi
}

need_jetson_ok() {  # organisers' OK marker + docker access on the Jetson
  if [ ! -f "$SOLUTION_DIR/JETSON_OK" ]; then
    miss "the organisers' OK to run our own processes on the Jetson ($SOLUTION_DIR/JETSON_OK)" "ask the organisers, then record it: mkdir -p $SOLUTION_DIR && echo \"OK from <name> on <date>\" > $SOLUTION_DIR/JETSON_OK"
  fi
  if [ "$DRY" = 0 ]; then
    if ! "$SSH" -o BatchMode=yes -o ConnectTimeout=8 "$JETSON" 'docker ps >/dev/null 2>&1'; then
      miss "docker access on the Jetson (organisers)" "ask the organisers to add user corentinplumet to the docker group (or to run the JetPack 7 TensorRT container for us, mounting ~/team04); we do not use sudo there"
    fi
  fi
}
