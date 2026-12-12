# jetson_stream

Low-rate MJPEG viewer of cam1 and cam2 (frames only, no robot command). Runs on the cell Jetson, binds 127.0.0.1:8090 there.

Deploy: `scp mjpeg_server.py latency_probe.py cell04-jetson:team04/stream/` (only ~/team04 is written; cell_api is already installed system-wide on the Jetson, no pip).
Start from the laptop: `./start_stop.sh start [fps]` (token goes through ssh stdin, never into a file); `./start_stop.sh stop`; `./start_stop.sh status`.
The Jetson has no tmux: the server runs under setsid/nohup, log `~/team04/stream/server.log`, pid `~/team04/stream/server.pid`.
Tunnel (laptop port 8090 is taken by live_two_cams.py): `ssh -N -L 8091:127.0.0.1:8090 cell04-jetson`, then open http://127.0.0.1:8091/ .
Pause during motion: `ssh cell04-jetson touch ~/team04/stream/PAUSE` (remove the file to resume).
Rate: buttons on the page or `/set?fps=0.2..5` (default 1). `/stats.json` has fps over the last 10 s, frame age, grab time, bytes per camera.
`latency_probe.py` = the measurement (CELL_HOST, CELL_TOKEN from env): 20x state, 10x image per camera.
