#!/usr/bin/env bash
# Stage 00: what does the C02 solution still need from a PERSON? Prints a table: OK / MISSING / SKIP + the exact action.
#   ./00_check_access.sh [--dry-run]
# --dry-run: local checks only (files, venvs, disk); brev login and the Jetson ssh / docker checks are SKIPped (no network, no ssh).
# Real run: also `brev ls` and `ssh -o BatchMode=yes cell04-jetson` (read only). Exit 0 when nothing is MISSING, else 2.
# Nothing is installed, logged in or changed.
STAGE=00_check_access
. "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
parse_common "$@"
MIN_FREE_GB="${MIN_FREE_GB:-20}"

ROWS=()
row() { ROWS+=("$1|$2|$3"); [ "$2" = MISSING ] && MISSING_N=$((MISSING_N + 1)); return 0; }

# 1 brev
if ! command -v "$BREV" >/dev/null 2>&1; then
  row "brev CLI" MISSING "install: bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/brevdev/brev-cli/main/bin/install-latest.sh)\""
elif [ "$DRY" = 1 ]; then
  row "brev CLI installed" OK "-"
  row "brev logged in (brev ls)" SKIP "dry-run: not called; real run checks it"
elif "$BREV" ls >/dev/null 2>&1; then
  row "brev logged in (brev ls)" OK "-"
else
  row "brev logged in (brev ls)" MISSING "person: run 'brev login' (browser), then 'brev org set <org>'"
fi

# 2 GCS key
if [ -f "$TEAM_KEY" ]; then
  if "$(command -v python3)" -I - "$TEAM_KEY" <<'PY' >/dev/null 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("type") == "service_account" and d.get("client_email") and d.get("private_key")
PY
  then row "GCS team key $TEAM_KEY" OK "-"
  else row "GCS team key $TEAM_KEY" MISSING "the file is not a service-account JSON: get a fresh team_key.json from the organisers"; fi
else
  row "GCS team key $TEAM_KEY" MISSING "person: get team_key.json from the organisers; mkdir -p ~/.config/forgis && cp <file> ~/.config/forgis/team_key.json && chmod 600 ~/.config/forgis/team_key.json"
fi

# 3 venvs (module probes with python -I)
probe() {  # <venv> <modules...>
  local v="$1"; shift; local py; py="$(venv_py "$v")"
  if [ ! -x "$py" ]; then row "venv $v" MISSING "create $VENV_ROOT/$v (runbook, section Preconditions)"; return; fi
  local bad=""; for m in "$@"; do "$py" -I -c "import $m" >/dev/null 2>&1 || bad="$bad $m"; done
  if [ -z "$bad" ]; then row "venv $v ($*)" OK "-"; else row "venv $v" MISSING "$VENV_ROOT/$v/bin/pip install$bad"; fi
}
probe cell numpy cv2 mcap mcap_ros2
probe ml torch onnxruntime numpy
probe sim scipy yaml
py="$(venv_py hack)"
if [ -x "$py" ] && "$py" -I -c "import lerobot" >/dev/null 2>&1; then row "venv hack (lerobot, stage 20)" OK "-"
else row "venv hack (lerobot, stage 20)" WARN "optional locally: $VENV_ROOT/hack/bin/pip install 'lerobot[dataset]' (or run stage 20 on the Brev instance)"; fi

# 4 Jetson
if [ -f "$SOLUTION_DIR/JETSON_OK" ]; then row "organisers' OK for our processes on the Jetson" OK "-"
else row "organisers' OK for our processes on the Jetson" MISSING "person: ask the organisers, then echo \"OK from <name> on <date>\" > $SOLUTION_DIR/JETSON_OK"; fi
if [ "$DRY" = 1 ]; then
  row "Jetson ssh alias $JETSON (BatchMode)" SKIP "dry-run: no ssh"
  row "docker access on the Jetson" SKIP "dry-run: no ssh. LAST KNOWN 2026-12-12: MISSING docker access on the Jetson (organisers): user not in the docker group"
else
  if "$SSH" -o BatchMode=yes -o ConnectTimeout=8 "$JETSON" true >/dev/null 2>&1; then
    row "Jetson ssh alias $JETSON (BatchMode)" OK "-"
    if "$SSH" -o BatchMode=yes -o ConnectTimeout=8 "$JETSON" 'docker ps >/dev/null 2>&1' >/dev/null 2>&1; then row "docker access on the Jetson" OK "-"
    else row "docker access on the Jetson (organisers)" MISSING "organisers: add user corentinplumet to the docker group, or run a JetPack 7 TensorRT container for us (mount ~/team04); no sudo from us"; fi
  else
    row "Jetson ssh alias $JETSON (BatchMode)" MISSING "join the cell Wi-Fi; check 'ssh $JETSON true' by hand; the alias is in ~/.ssh/config"
    row "docker access on the Jetson" SKIP "ssh failed"
  fi
fi

# 5 disk
mkdir -p "$LOCAL_ONLY" 2>/dev/null
free_gb=$(df -Pk "$LOCAL_ONLY" 2>/dev/null | awk 'NR==2{printf "%d", $4/1048576}')
free_gb="${free_gb:-0}"
if [ "$free_gb" -ge "$MIN_FREE_GB" ]; then row "disk free at $LOCAL_ONLY (${free_gb} GB, need ${MIN_FREE_GB})" OK "-"
else row "disk free at $LOCAL_ONLY (${free_gb} GB, need ${MIN_FREE_GB})" MISSING "free space: episodes are about 270 MB per minute (stage 10)"; fi

printf '%-62s %-8s %s\n' ITEM STATUS ACTION
for r in "${ROWS[@]}"; do IFS='|' read -r a b c <<<"$r"; printf '%-62s %-8s %s\n' "$a" "$b" "$c"; done
echo
if [ "$MISSING_N" -eq 0 ]; then say "all required items OK"; else say "$MISSING_N item(s) MISSING"; fi
if [ "$DRY" = 1 ]; then say "dry-run: no network, no ssh"; exit 0; fi
[ "$MISSING_N" -eq 0 ] && exit 0 || exit 2
