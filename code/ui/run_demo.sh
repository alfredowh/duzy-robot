#!/usr/bin/env bash
# The twin console demo, all on this laptop: sim_gateway.py (the simulated UF850 behind cell_api's protocol, 127.0.0.1),
# optionally the headless Isaac Sim twin and a local L0 watchdog, and the console server on http://127.0.0.1:8090/.
# Ctrl-C stops everything this script started. Never talks to the real cell.
#
#   code/ui/run_demo.sh                 # sim gateway + console
#   code/ui/run_demo.sh --twin          # + Isaac Sim twin (checks first that no other Isaac Sim runs)
#   code/ui/run_demo.sh --local-l0      # + l0_watchdog.py against the sim gateway (the Jetson's watchdog, locally)
#   extra args after -- go to server.py, e.g.  code/ui/run_demo.sh -- --band 0.03
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TWIN_DIR="$ROOT/code/twin"
GW_PORT=${GW_PORT:-15560}
L0_PORT=${L0_PORT:-15591}
UI_PORT=${UI_PORT:-8090}
ISAAC=${ISAAC:-$HOME/isaac-sim-6.0.0/python.sh}
LOGS="$ROOT/local-only/ui/logs"
mkdir -p "$LOGS"

twin=0; l0=0; extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --twin) twin=1 ;;
    --local-l0) l0=1 ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

set -m  # every background job in its own process group: cleanup signals whole groups (uv, python.sh -> kit)
pids=(); groups=()
started() { pids+=("$1"); groups+=("$(ps -o pgid= -p "$1" | tr -d ' ')"); }
cleanup() {
  trap - INT TERM EXIT
  echo; echo "[run_demo] stopping process groups: ${groups[*]:-nothing}"
  for g in "${groups[@]}"; do kill -INT -- "-$g" 2>/dev/null || true; done
  for _ in 1 2 3 4 5 6; do
    alive=0; for g in "${groups[@]}"; do pgrep -g "$g" >/dev/null && alive=1; done
    [[ $alive == 0 ]] && break; sleep 1
  done
  for g in "${groups[@]}"; do kill -TERM -- "-$g" 2>/dev/null || true; done
  sleep 1
  for g in "${groups[@]}"; do kill -KILL -- "-$g" 2>/dev/null || true; done
}
trap cleanup INT TERM EXIT

cd "$TWIN_DIR"
echo "[run_demo] sim gateway on 127.0.0.1:$GW_PORT (log $LOGS/sim_gateway.log)"
# --no-mirror: the console feeds the twin itself (leader = rehearsal, ghost = this gateway's arm)
uv run python sim_gateway.py --port "$GW_PORT" --no-mirror >"$LOGS/sim_gateway.log" 2>&1 &
started $!

if [[ $twin == 1 ]]; then
  # an Isaac Sim process: its executable is .../kit/kit or .../kit/python/bin/python3 (not any command line that
  # merely mentions those words)
  if pgrep -f '^[^ ]*/kit/(kit|python/bin/python3)( |$)' >/dev/null; then
    echo "[run_demo] another Isaac Sim is running (pgrep kit): not starting a second one on this 16 GB GPU."
    echo "           The console shows 'twin offline' unless that one serves http://127.0.0.1:8080."
  elif [[ ! -x "$ISAAC" ]]; then
    echo "[run_demo] $ISAAC not found: no twin"
  else
    echo "[run_demo] Isaac twin starting (30-40 s; log $LOGS/isaac_twin.log)"
    # started from the repo root as in README_isaac.md (started from code/twin, Kit hung at startup here, 2026-12-12)
    (cd "$ROOT" && exec "$ISAAC" code/twin/isaac_twin.py) >"$LOGS/isaac_twin.log" 2>&1 &
    started $!
  fi
fi

srv_args=(--port "$UI_PORT" --gateway-port "$GW_PORT")
if [[ $l0 == 1 ]]; then
  echo "[run_demo] local L0 watchdog on 127.0.0.1:$L0_PORT (log $LOGS/l0_watchdog.log)"
  echo fake-token | uv run python l0_watchdog.py --gateway "127.0.0.1:$GW_PORT" --udp "127.0.0.1:$L0_PORT" \
    --heartbeat-s 0.5 --log "$LOGS/l0_watchdog.jsonl" >"$LOGS/l0_watchdog.log" 2>&1 &
  started $!
  srv_args+=(--jetson-l0 "127.0.0.1:$L0_PORT")
fi

sleep 2  # the gateway binds
echo "[run_demo] console on http://127.0.0.1:$UI_PORT/  (Ctrl-C stops all)"
uv run python "$ROOT/code/ui/server.py" "${srv_args[@]}" "${extra[@]}" &
started $!
wait "${pids[-1]}" || true
