# 2026-12-13-12-gear-side2

Goal: gear series motion 3, user's ask "5 cm again": the gripper another 50 mm toward the fixed camera's stand (base -y),
horizontal, height and straight-down tool kept. Cell: UFactory_850_3, 2026-12-13 06:47 CET, e-stop manned, user's ok.
Jetson L0 not armed; laptop band 0.05 rad. Code as run 10; `gear_probe.py line 0 -50 0 --mm-s 10`. z source measured.
Plan: 7.5 s, 27 points, peak joint 0.016 rad/s; rehearsal 1.8 mrad, twin collisions 0 -> 0 (the twin has cam1's OLD
mount: clearance to the remounted cam1 eyeballed by the user).
Result: done. TCP (0.560, -0.230, 0.180) m; real vs rehearsal 0.5 mrad (15 ms shift), vs plan 2.2 mrad.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-12-gear-side2/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
