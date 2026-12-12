#!/usr/bin/env bash
# Serve the viewer on http://127.0.0.1:8099/ (GLB loading needs http) and open the browser.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
URL=http://127.0.0.1:8099/index.html
( sleep 1; (xdg-open "$URL" || sensible-browser "$URL" || true) >/dev/null 2>&1 ) &
exec python3 -m http.server 8099 --bind 127.0.0.1
