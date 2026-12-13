#!/usr/bin/env bash
# Laptop side: forward the Cosmos Reason vLLM server of the Brev L40S to 127.0.0.1:8000 (KIT-ADR-008 amendment 3).
#   bash tunnel.sh            start the tunnel in the background and curl the health check
#   bash tunnel.sh health     only the health check
#   bash tunnel.sh stop       stop the tunnel
# `brev port-forward <name> -p local_port:remote_port` (verified with `brev port-forward --help`); it keeps running in the foreground, so it is backgrounded here.
set -uo pipefail
INSTANCE="${INSTANCE:-vision-servo-l40s}"
LPORT="${LPORT:-8000}"
RPORT="${RPORT:-8000}"
LOG="${TUNNEL_LOG:-${TMPDIR:-/tmp}/cosmos-tunnel.log}"
PIDF="${TUNNEL_PID:-${TMPDIR:-/tmp}/cosmos-tunnel.pid}"

health() {
  curl -sS -m 5 -o /dev/null -w "health http %{http_code}\n" "http://127.0.0.1:$LPORT/health" && curl -sS -m 5 "http://127.0.0.1:$LPORT/v1/models" | head -c 300 && echo
}

case "${1:-start}" in
  health) health ;;
  stop) [ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null && rm -f "$PIDF" && echo stopped || echo "no tunnel pid file" ;;
  start)
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$LPORT/health" 2>/dev/null; then echo "something already answers on :$LPORT"; health; exit 0; fi
    nohup brev port-forward "$INSTANCE" -p "$LPORT:$RPORT" > "$LOG" 2>&1 &
    echo $! > "$PIDF"
    for _ in 1 2 3 4 5 6 7 8 9 10; do sleep 1; curl -sS -m 2 -o /dev/null "http://127.0.0.1:$LPORT/health" 2>/dev/null && break; done
    health || { echo "no answer: is the server up (serve_cosmos_reason.sh wait)? tunnel log: $LOG"; exit 1; }
    echo "tunnel pid $(cat "$PIDF"); stop with: bash $0 stop" ;;
  *) echo "usage: $0 [start|health|stop]"; exit 2 ;;
esac
