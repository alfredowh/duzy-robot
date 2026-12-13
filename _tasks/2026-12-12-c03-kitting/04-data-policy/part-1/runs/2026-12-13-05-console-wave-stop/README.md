# 2026-12-13-05-console-wave-stop

Goal: the twin console (code/ui, real target, Jetson L0) runs the "wave" on the real arm and the operator STOP ends it.
Cell: UFactory_850_3, 2026-12-13 02:02-02:03 CET, someone at the e-stop. Code: branch real2sim 08a065d + the uncommitted console of the working copy; watchdog code/twin/l0_watchdog.py on the Jetson, started by by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/jetson_l0.sh. Driver: wave_stop.py (here).

Wave at 0.05 rad/s (J1 +-0.05, J2 lift 0.08, J6 +-0.15 rad; TCP ~0.47 m over the table), plan 37.7 s, 755 points.
Rehearsed in the Isaac twin (laptop): sim error max 6.1 mrad, 0 collisions. Jetson L0 armed with 755 points.

Result: STOP (POST /api/stop) at t_plan 18.9 s: "stop asked: arm stopped", stop() reply 89.8 ms, run thread ended
160 ms. Real arm vs plan max 10.7 mrad, vs rehearsal 5.1 mrad (191 batches); state() p50 55 ms, max 201 ms. The Jetson
watched 19 s of motion at 96-101 Hz without a false stop, then saw "robot mode disabled" and stopped too (15.6 ms,
"nothing was moving"). Moved after the STOP poll: 0.0135 rad (braking at 0.05 rad/s + read latency).
