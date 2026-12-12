#!/bin/bash
# Run on the laptop. Token goes through ssh stdin only, never into a file or a command line.
#   start_stop.sh start [fps] | stop | status
set -e
J=cell04-jetson
case "$1" in
start)
  set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
  printf '%s\n' "$CELL_TOKEN" | ssh $J 'read -r CELL_TOKEN; export CELL_TOKEN; export CELL_HOST='"$CELL_HOST"'; cd ~/team04/stream; [ -f server.pid ] && kill $(cat server.pid) 2>/dev/null; setsid nohup python3 -u mjpeg_server.py --fps '"${2:-1}"' --pause-file ~/team04/stream/PAUSE > server.log 2>&1 < /dev/null & echo $! > server.pid; sleep 1; cat server.pid'
  ;;
stop) ssh $J 'kill $(cat ~/team04/stream/server.pid) && rm -f ~/team04/stream/server.pid && echo stopped' ;;
status) ssh $J 'ps -o pid,etime,pcpu,rss,cmd -p $(cat ~/team04/stream/server.pid) | cut -c1-100; tail -3 ~/team04/stream/server.log' ;;
esac
