# 2026-12-13-11-gear-side

Goal: gear series motion 2, on the user's ask: the gripper 50 mm sideways toward the fixed camera's stand (cam1's
column at the table's far edge = base -y), horizontal, height and straight-down tool kept.
Cell: UFactory_850_3, 2026-12-13 06:45 CET, someone at the e-stop, user's ok. Jetson L0 not armed; laptop band 0.05 rad.
Code: as run 10; driver by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/gear/gear_probe.py `line 0 -50 0 --mm-s 10`. z source measured.
Plan: straight TCP line 7.5 s, 26 points, peak joint 0.017 rad/s; rehearsal 1.9 mrad, twin collisions 0 -> 0.
Result: done. TCP (0.560, -0.180, 0.180) m (204 mm over the white table); real vs rehearsal 1.0 mrad (70 ms shift),
vs plan 3.5 mrad. cam1: the gripper moved toward the camera stand (direction confirmed); the forearm now hides more
of the table around the gripper in cam1's view.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-11-gear-side/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
