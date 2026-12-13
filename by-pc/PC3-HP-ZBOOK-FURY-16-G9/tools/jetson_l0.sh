#!/usr/bin/env bash
# The L0 watchdog on cell 04's Jetson (code/twin/l0_watchdog.py, code/twin/README_l0.md), from this laptop.
# The watchdog can only call state() and stop() on the gateway: it never moves the arm.
#
#   jetson_l0.sh login    # ONCE, in your own terminal: asks the Jetson password, keeps one SSH connection open 8 h
#   jetson_l0.sh start    # copy l0_watchdog.py, run it on the Jetson (foreground: Ctrl-C or `stop` ends it)
#   jetson_l0.sh status   # running? its newest log lines
#   jetson_l0.sh stop     # end the watchdog on the Jetson
#   jetson_l0.sh logout   # close the kept SSH connection
#
# The password is never stored: `login` asks it once and the other commands reuse that connection (ControlMaster).
# The team token goes to the watchdog on ssh's stdin (printf is a shell builtin: not in ps), never in argv or a file.
# CELL_TOKEN from the environment, else from ~/.config/forgis/cell.env. Env overrides: JETSON, GATEWAY, L0_UDP,
# HEARTBEAT_S, L0_SRC.
set -euo pipefail

# ssh calls this script back as its SSH_ASKPASS (login without a terminal, e.g. Claude Code's `!`): a password box
if [[ -n "${_JETSON_L0_ASKPASS:-}" ]]; then
  exec zenity --password --title "Jetson login: ${1:-password}"
fi

JETSON=${JETSON:-corentinplumet@192.168.252.29}
GATEWAY=${GATEWAY:-192.168.16.30:5560}   # the gateway's wired address on the Jetson (not 127.0.0.1: README_l0.md)
L0_UDP=${L0_UDP:-0.0.0.0:5591}
HEARTBEAT_S=${HEARTBEAT_S:-0.5}
REMOTE_DIR='~/team04/l0'
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
L0_SRC=${L0_SRC:-$ROOT/code/twin/l0_watchdog.py}
CM=(-o ControlPath="$HOME/.ssh/cm-jetson-l0-%r@%h:%p")
USE=("${CM[@]}" -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=5)

have_master() { ssh "${CM[@]}" -O check "$JETSON" 2>/dev/null; }
need_master() {
  have_master || { echo "no SSH connection to $JETSON: run '$0 login' once in your own terminal" >&2; exit 3; }
}
remote() { ssh "${USE[@]}" "$JETSON" "$@"; }

case "${1:-}" in
  login)
    if have_master; then echo "already connected to $JETSON"; exit 0; fi
    if [[ ! -t 0 ]] && command -v zenity >/dev/null && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
      echo "no terminal here: the password box opens on the desktop"
      export _JETSON_L0_ASKPASS=1 SSH_ASKPASS="$(realpath "$0")" SSH_ASKPASS_REQUIRE=force
    fi
    ssh -o NumberOfPasswordPrompts=1 "${CM[@]}" -o ControlMaster=yes -o ControlPersist=8h -o ConnectTimeout=10 -fN "$JETSON"
    echo "connected to $JETSON for 8 h (the password is not kept; '$0 logout' closes it)"
    ;;
  logout)
    ssh "${CM[@]}" -O exit "$JETSON" 2>/dev/null && echo "closed" || echo "no connection open"
    ;;
  start)
    need_master
    if [[ -z "${CELL_TOKEN:-}" ]]; then
      set -a; . "$HOME/.config/forgis/cell.env"; set +a
    fi
    [[ -n "${CELL_TOKEN:-}" ]] || { echo "CELL_TOKEN not set and not in ~/.config/forgis/cell.env" >&2; exit 2; }
    if remote "pgrep -f '[t]eam04/l0/l0_watchdog.py' >/dev/null"; then
      echo "a watchdog already runs on the Jetson: '$0 stop' first" >&2; exit 4
    fi
    remote "mkdir -p $REMOTE_DIR"
    scp "${USE[@]}" -q "$L0_SRC" "$JETSON:team04/l0/l0_watchdog.py"
    log="l0-$(date +%Y%m%d-%H%M%S).jsonl"
    echo "watchdog on $JETSON: gateway $GATEWAY, UDP $L0_UDP, heartbeat $HEARTBEAT_S s, log $REMOTE_DIR/$log"
    printf '%s\n' "$CELL_TOKEN" | remote "cd $REMOTE_DIR && exec python3 -u ~/team04/l0/l0_watchdog.py \
      --gateway $GATEWAY --udp $L0_UDP --heartbeat-s $HEARTBEAT_S --log $log"
    ;;
  status)
    need_master
    remote "pgrep -af '[t]eam04/l0/l0_watchdog.py' || echo 'watchdog: not running'; \
      f=\$(ls -t $REMOTE_DIR/l0-*.jsonl 2>/dev/null | head -1); [ -n \"\$f\" ] && { echo \"log \$f:\"; tail -n 5 \"\$f\"; } || true"
    ;;
  stop)
    need_master
    remote "pkill -INT -f '[t]eam04/l0/l0_watchdog.py' && echo 'watchdog: stopped' || echo 'watchdog: was not running'"
    ;;
  *)
    sed -n 2,14p "$0"; exit 2 ;;
esac
