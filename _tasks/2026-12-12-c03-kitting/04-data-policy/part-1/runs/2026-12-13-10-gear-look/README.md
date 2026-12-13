# 2026-12-13-10-gear-look

Goal: gear calibration series, motion 1: from where a teammate left the arm (TCP 79 mm over the table, just in front of the
SFP plug, J5 -0.16 near the wrist singularity) to straight down over the free white table at base (0.56, -0.13), TCP z
0.18 m (204 mm over the table), where the yellow sun gear is laid under the jaws for G1/G2/G3.
Cell: UFactory_850_3 (cell 04), 2026-12-13 06:39 CET, someone at the e-stop, user's ok. SFP plug + fibre taken off the
board first (the fibre ran between the open jaws). Jetson L0 NOT armed (not logged in; user's choice); laptop band 0.05 rad.
Code: branch real2sim 08a065d + uncommitted working copy (patches console-retry-slowpick, measured-base-height,
console-jetson-real-only); driver by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/gear/gear_probe.py `look 0.56 -0.13 0.18`.
z source: measured (base 24 mm over the white table). Twin: laptop Isaac twin of this driver (UDP 5571 / HTTP 8081).

Plan: joint space, 23.7 s, 475 points, peak 0.05 rad/s; TCP rises 79 -> 204 mm over the table, to -y before the
board's x; jaw yaw 90 deg. Rehearsal: sim error 5.8 mrad, twin collisions 0 -> 0.
Result: done. TCP (0.560, -0.130, 0.180) m; real vs rehearsal 6.8 mrad at a 165 ms shift (vs the plan unshifted 19.3 mrad).
Check: the scene's board, holders and the TCP projected into the wrist frame (T_tcp_cam BB) land on the real board and
between the real fingertips within ~10-20 px: board not moved relative to the robot; hand-eye and TCP consistent.
Files: driver.log, gear.log, look-plan.json, look-real.json, *-before*/ *-look* (joints + cam1/cam2; local frames show
no people). cam1 was REMOUNTED today: its frames are for the record, its extrinsics are void.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-10-gear-look/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
