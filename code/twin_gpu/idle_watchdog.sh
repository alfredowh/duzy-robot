#!/usr/bin/env bash
# Runs ON the Brev instance (installed by `twin-gpu up`). Warns when nobody uses it.
# Default ACTION=warn: only logs. An OS shutdown does NOT stop a Brev instance (live test 2026-12-12: it shows
# UNHEALTHY and likely keeps billing), so the real guards are `twin-gpu down` and the laptop-side budget cap.
#
# Busy = an SSH session or tunnel from the laptop is open (sshd has an established connection), or a client is
# connected to one of WATCH_PORTS, or ~/twin_gpu/keepalive was touched in the last IDLE_MIN minutes (for a long batch
# job that runs with nobody connected: `touch ~/twin_gpu/keepalive` from the job).
# Idle for IDLE_MIN minutes in a row -> log a warning (ACTION=warn) or `sudo shutdown -h now` (ACTION=shutdown).
#
# Env: IDLE_MIN (20), WATCH_PORTS ("5560 8080"), CHECK_S (60), ACTION (warn|shutdown), DRY_RUN (1 = only print), KEEPALIVE.
set -uo pipefail
IDLE_MIN="${IDLE_MIN:-20}"
WATCH_PORTS="${WATCH_PORTS:-5560 8080}"
CHECK_S="${CHECK_S:-60}"
DRY_RUN="${DRY_RUN:-0}"
ACTION="${ACTION:-warn}"
KEEPALIVE="${KEEPALIVE:-$HOME/twin_gpu/keepalive}"
SSHD_PORT="${SSHD_PORT:-22}"

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

connections() {  # established TCP connections on a local port
  ss -Htn state established "( sport = :$1 )" 2>/dev/null | wc -l
}

busy() {
  [ "$(connections "$SSHD_PORT")" -gt 0 ] && { echo ssh; return 0; }
  local p
  for p in $WATCH_PORTS; do [ "$(connections "$p")" -gt 0 ] && { echo "port $p"; return 0; }; done
  if [ -f "$KEEPALIVE" ] && [ $(( $(date +%s) - $(stat -c %Y "$KEEPALIVE") )) -lt $((IDLE_MIN * 60)) ]; then
    echo keepalive; return 0
  fi
  return 1
}

log "watchdog start: idle limit $IDLE_MIN min, ports '$WATCH_PORTS', check every $CHECK_S s, dry run $DRY_RUN"
idle_since=""
while :; do
  if why="$(busy)"; then
    [ -n "$idle_since" ] && log "busy again ($why)"
    idle_since=""
  else
    now=$(date +%s)
    [ -z "$idle_since" ] && { idle_since=$now; log "idle: no client"; }
    if [ $((now - idle_since)) -ge $((IDLE_MIN * 60)) ]; then
      if [ "$ACTION" != shutdown ]; then
        log "WARNING idle for $IDLE_MIN min: nobody uses the GPU, run 'twin-gpu down' on the laptop"
        idle_since=$now; sleep "$CHECK_S"; continue
      fi
      log "idle for $IDLE_MIN min: shutting down"
      if [ "$DRY_RUN" = 1 ]; then log "DRY_RUN: would run 'sudo shutdown -h now'"; exit 0; fi
      sudo shutdown -h now
      exit 0
    fi
  fi
  sleep "$CHECK_S"
done
