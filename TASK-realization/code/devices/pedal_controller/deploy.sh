#!/usr/bin/env bash
# Deploy / start / stop / status of the Jetson event server on cell 04.
#   ./deploy.sh            copy jetson_server.py to ~/team04/pedal_controller/ and (re)start it
#   ./deploy.sh --stop     stop it
#   ./deploy.sh --status   show process, listening ports, last log lines
# Writes only under ~/team04/ on the Jetson. No tmux there: nohup + pid file.
set -euo pipefail
HOST="${JETSON:-cell04-jetson}"
DIR='~/team04/pedal_controller'
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

remote_stop='if [ -f '$DIR'/server.pid ] && kill -0 "$(cat '$DIR'/server.pid)" 2>/dev/null; then kill "$(cat '$DIR'/server.pid)"; sleep 0.5; echo stopped; else echo "not running"; fi; rm -f '$DIR'/server.pid'

case "${1:-}" in
  --stop)
    ssh "$HOST" "$remote_stop" ;;
  --status)
    ssh "$HOST" 'if [ -f '$DIR'/server.pid ] && kill -0 "$(cat '$DIR'/server.pid)" 2>/dev/null; then echo "RUNNING pid $(cat '$DIR'/server.pid)"; else echo "NOT RUNNING"; fi; ss -ltn 2>/dev/null | grep :5590 || true; tail -n 8 '$DIR'/server.log 2>/dev/null || true' ;;
  "")
    ssh "$HOST" "mkdir -p $DIR"
    scp -q "$HERE/jetson_server.py" "$HOST:~/team04/pedal_controller/jetson_server.py"
    ssh "$HOST" "$remote_stop"
    ssh "$HOST" 'cd '$DIR'; nohup setsid python3 jetson_server.py >> server.log 2>&1 < /dev/null & echo $! > '$DIR'/server.pid; sleep 1.5; cat '$DIR'/server.pid; tail -n 5 '$DIR'/server.log'
    ;;
  *) echo "usage: $0 [--stop|--status]" >&2; exit 2 ;;
esac
