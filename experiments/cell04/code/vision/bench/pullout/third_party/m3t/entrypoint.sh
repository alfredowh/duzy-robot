#!/bin/sh
# xvfb-run hangs as PID 1 of a container (SIGUSR1 handshake is ignored by PID 1), so start Xvfb by hand and wait for its socket.
Xvfb :99 -screen 0 1280x1024x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
XPID=$!
i=0
while [ ! -S /tmp/.X11-unix/X99 ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i+1)); done
export DISPLAY=:99
/usr/local/bin/m3t_port_tracker "$@"
rc=$?
kill $XPID 2>/dev/null
exit $rc
