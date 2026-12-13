#!/usr/bin/env bash
# The Isaac twin on the Brev GPU instance (duzy-gpu, L40S), used from a console on the laptop. Sim only: nothing here
# talks to the cell, the gateway or the Jetson; no token is read or written.
#
#   code/twin/brev_twin.sh sync      # copy code/twin, configs/calibration, the UF850 URDF and the team scene up
#   code/twin/brev_twin.sh install   # once per instance: Isaac Sim 6.0.0.1 (pip) in ~/isaacsim-6.0.0 (~2.5 min, 23 GB)
#   code/twin/brev_twin.sh start [twin args]   # twin + relay on the instance (first boot ~3.5 min: shader cache;
#                                              # then 12-16 s). `start --fps 8`: 265 ms input->frame vs 350 at 4 fps
#   code/twin/brev_twin.sh tunnel    # laptop: ssh -L for HTTP and the relay's TCP, plus the local UDP relay
#   code/twin/brev_twin.sh status    # instance, remote processes, tunnel, /stats, GPU
#   code/twin/brev_twin.sh stop      # stop twin + relays + tunnel (instance keeps running and billing)
#   code/twin/brev_twin.sh down      # stop, then `brev stop` the instance (billing ends)
#
# Then a console that uses it (code/twin's uv env):
#   cd code/twin && uv run python sim_gateway.py --port 15562 --no-mirror &
#   uv run python ../ui/server.py --port 8092 --gateway-port 15562 \
#       --twin-http http://127.0.0.1:8082 --twin-udp 127.0.0.1:5572
#
# Path: console --UDP 127.0.0.1:$UDP_LOCAL--> udp_tcp_relay send --TCP 127.0.0.1:$RELAY_TCP--> ssh -L -->
#       udp_tcp_relay recv (instance) --UDP 127.0.0.1:$REMOTE_UDP--> isaac_twin.py; frames and /stats come back on
#       http://127.0.0.1:$HTTP_LOCAL (ssh -L to the twin's 127.0.0.1:$REMOTE_HTTP). Nothing listens on a public port.
#
# Env (defaults chosen so they never clash with the laptop's own twin 8080 / UDP 5570):
#   INSTANCE=duzy-gpu  SRC_REPO=<checkout to copy from; default this script's repo>  HTTP_LOCAL=8082  UDP_LOCAL=5572
#   RELAY_TCP=15572  REMOTE_HTTP=8080  REMOTE_UDP=5570  USD_PER_HOUR=1.74
# SRC_REPO matters for `sync`: local-only/ is git-ignored and code/twin may hold uncommitted work, so copy from the
# main checkout (SRC_REPO=/home/eeschner/duzy-robot) when running this from a worktree.
# Brev box: Virginia (US), ~95 ms RTT from the laptop; the instance's clock ~9 ms behind the laptop's, so the twin's
# leader_age_* in /stats read ~9 ms low.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_REPO="${SRC_REPO:-$(cd "$HERE/../.." && pwd)}"
INSTANCE="${INSTANCE:-duzy-gpu}"
HTTP_LOCAL="${HTTP_LOCAL:-8082}"
UDP_LOCAL="${UDP_LOCAL:-5572}"
RELAY_TCP="${RELAY_TCP:-15572}"
REMOTE_HTTP="${REMOTE_HTTP:-8080}"
REMOTE_UDP="${REMOTE_UDP:-5570}"
USD_PER_HOUR="${USD_PER_HOUR:-1.74}"
BREV="${BREV:-$HOME/.local/bin/brev}"
STATE="${STATE:-$HOME/.cache/brev_twin}"   # laptop pid files and logs
URDF_REL=code/cell/forgisx-december-docs/ros2_ws/src/robot/robot_sdk/test/data/models/uf850.urdf
# own connections: Brev's ssh_config shares one master (ControlPersist), which would let forwards outlive `stop`
SSH=(ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=15 -o LogLevel=ERROR)
mkdir -p "$STATE"

say() { printf '[brev_twin] %s\n' "$*"; }
remote() { "${SSH[@]}" "$INSTANCE" "$@"; }

sync_up() {
  say "copying from $SRC_REPO to $INSTANCE:~/duzy-robot"
  remote "mkdir -p ~/duzy-robot/code/twin ~/duzy-robot/configs ~/duzy-robot/local-only/sim/team-setup ~/duzy-robot/$(dirname $URDF_REL)"
  local RS=(rsync -a -e "${SSH[*]}")
  "${RS[@]}" --exclude .venv --exclude __pycache__ --exclude .ruff_cache "$SRC_REPO/code/twin/" "$INSTANCE:duzy-robot/code/twin/"
  # the relay may live only next to this script (not yet in SRC_REPO)
  "${RS[@]}" "$HERE/udp_tcp_relay.py" "$INSTANCE:duzy-robot/code/twin/"
  "${RS[@]}" "$SRC_REPO/configs/calibration" "$INSTANCE:duzy-robot/configs/"
  "${RS[@]}" "$SRC_REPO/$URDF_REL" "$INSTANCE:duzy-robot/$URDF_REL"
  "${RS[@]}" "$SRC_REPO/local-only/sim/team-setup/cable-sim" "$INSTANCE:duzy-robot/local-only/sim/team-setup/"  # 147 MB, slow uplink
  say "done"
}

install() {
  remote 'bash -s' <<'EOF'
set -e
export PATH=$HOME/.local/bin:$PATH
if [ -x ~/isaacsim-6.0.0/bin/python ] && ~/isaacsim-6.0.0/bin/python -c "import importlib.metadata as m; print('isaacsim', m.version('isaacsim'))" 2>/dev/null; then exit 0; fi
uv venv -p 3.12 ~/isaacsim-6.0.0
VIRTUAL_ENV=$HOME/isaacsim-6.0.0 uv pip install --index-strategy unsafe-best-match --extra-index-url https://pypi.nvidia.com \
  "isaacsim[all,extscache]==6.0.0.1" pyyaml scipy pillow
EOF
}

start() {
  local extra="${*:-}"
  remote "bash -s" <<EOF
set -u
mkdir -p ~/twin_run ~/duzy-robot/local-only/sim/twin
if [ -f ~/twin_run/twin.pid ] && kill -0 \$(cat ~/twin_run/twin.pid) 2>/dev/null; then echo "twin already running (pid \$(cat ~/twin_run/twin.pid))"
else
  cd ~/duzy-robot
  date +%s.%N > ~/twin_run/start_epoch
  OMNI_KIT_ACCEPT_EULA=YES setsid nohup ~/isaacsim-6.0.0/bin/python code/twin/isaac_twin.py \
    --udp 127.0.0.1:$REMOTE_UDP --http 127.0.0.1:$REMOTE_HTTP $extra > ~/twin_run/isaac_twin.log 2>&1 < /dev/null &
  echo \$! > ~/twin_run/twin.pid; echo "twin started (pid \$!), log ~/twin_run/isaac_twin.log"
fi
if [ -f ~/twin_run/relay.pid ] && kill -0 \$(cat ~/twin_run/relay.pid) 2>/dev/null; then echo "relay already running"
else
  setsid nohup python3 ~/duzy-robot/code/twin/udp_tcp_relay.py recv --tcp 127.0.0.1:$RELAY_TCP --udp 127.0.0.1:$REMOTE_UDP \
    > ~/twin_run/relay.log 2>&1 < /dev/null &
  echo \$! > ~/twin_run/relay.pid; echo "relay started (pid \$!)"
fi
EOF
  say "waiting for the twin (log: ssh $INSTANCE tail -f twin_run/isaac_twin.log)"
  remote "bash -s" <<'EOF'
for i in $(seq 1 400); do
  grep -q "MJPEG on http" ~/twin_run/isaac_twin.log && break
  kill -0 $(cat ~/twin_run/twin.pid) 2>/dev/null || { echo "twin DIED:"; tail -20 ~/twin_run/isaac_twin.log; exit 1; }
  sleep 1
done
echo "twin ready after $(python3 -c "import time;print(round(time.time()-$(cat ~/twin_run/start_epoch),1))") s"
EOF
}

tunnel() {
  if [ -f "$STATE/ssh.pid" ] && kill -0 "$(cat "$STATE/ssh.pid")" 2>/dev/null; then say "tunnel already up (pid $(cat "$STATE/ssh.pid"))"
  else
    # -tt + a remote command, not -N: with a pty both ssh ends mark the link interactive (TCP_NODELAY). Measured
    # 2026-12-13: frame push -> laptop 71-77 ms median with the pty vs 150-198 ms with -N (Nagle on sshd's side).
    "${SSH[@]}" -tt -o ExitOnForwardFailure=yes \
      -L "127.0.0.1:$HTTP_LOCAL:127.0.0.1:$REMOTE_HTTP" -L "127.0.0.1:$RELAY_TCP:127.0.0.1:$RELAY_TCP" \
      "$INSTANCE" 'exec sleep infinity' < /dev/null > "$STATE/ssh.log" 2>&1 &
    echo $! > "$STATE/ssh.pid"; say "tunnel pid $!: 127.0.0.1:$HTTP_LOCAL -> twin HTTP, 127.0.0.1:$RELAY_TCP -> relay"
  fi
  if [ -f "$STATE/relay.pid" ] && kill -0 "$(cat "$STATE/relay.pid")" 2>/dev/null; then say "local relay already up"
  else
    python3 "$HERE/udp_tcp_relay.py" send --udp "127.0.0.1:$UDP_LOCAL" --tcp "127.0.0.1:$RELAY_TCP" > "$STATE/relay.log" 2>&1 &
    echo $! > "$STATE/relay.pid"; say "local relay pid $!: UDP 127.0.0.1:$UDP_LOCAL -> TCP 127.0.0.1:$RELAY_TCP"
  fi
  for _ in $(seq 1 20); do curl -s -m 2 "http://127.0.0.1:$HTTP_LOCAL/stats" >/dev/null && { say "twin /stats reachable on :$HTTP_LOCAL"; return 0; }; sleep 0.5; done
  say "twin /stats NOT reachable on :$HTTP_LOCAL yet (twin still booting? see status)"
}

kill_pidfile() {  # laptop side
  local f="$STATE/$1.pid"
  [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null && say "stopped local $1 (pid $(cat "$f"))"
  rm -f "$f"
}

stop() {
  kill_pidfile relay
  kill_pidfile ssh
  remote 'bash -s' <<'EOF'
for n in relay twin; do
  f=~/twin_run/$n.pid
  if [ -f $f ] && kill -0 $(cat $f) 2>/dev/null; then
    kill -INT $(cat $f); for i in $(seq 1 15); do kill -0 $(cat $f) 2>/dev/null || break; sleep 1; done
    kill -0 $(cat $f) 2>/dev/null && kill -9 $(cat $f)
    echo "stopped remote $n"
  fi
  rm -f $f
done
EOF
}

status() {
  "$BREV" ls 2>/dev/null | grep -E "NAME|$INSTANCE"
  say "cost while RUNNING: USD $USD_PER_HOUR/h"
  remote 'for n in twin relay; do f=~/twin_run/$n.pid; if [ -f $f ] && kill -0 $(cat $f) 2>/dev/null; then echo "remote $n: running (pid $(cat $f))"; else echo "remote $n: not running"; fi; done
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader' 2>/dev/null || say "instance not reachable"
  for n in ssh relay; do
    if [ -f "$STATE/$n.pid" ] && kill -0 "$(cat "$STATE/$n.pid")" 2>/dev/null; then say "local $n: running"; else say "local $n: not running"; fi
  done
  curl -s -m 2 "http://127.0.0.1:$HTTP_LOCAL/stats" | head -c 600 && echo || say "/stats not reachable on :$HTTP_LOCAL"
}

case "${1:-}" in
  sync) sync_up ;;
  install) install ;;
  start) shift; start "$@" ;;
  tunnel) tunnel ;;
  status) status ;;
  stop) stop ;;
  down) stop; "$BREV" stop "$INSTANCE" ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
