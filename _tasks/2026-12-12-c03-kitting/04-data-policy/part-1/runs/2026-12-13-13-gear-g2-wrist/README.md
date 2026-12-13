# 2026-12-13-13-gear-g2-wrist

Goal: G2, no motion: the yellow sun gear (CAD: 24 teeth, tip dia 51.0, height 16.0, bore 22.0 mm) lying flat on the
white table near the jaws, seen by the wrist camera (cam2, 2048x1536, K/D rational + T_tcp_cam BB) from TCP
(0.56, -0.23, 0.18) m, tool straight down. Estimate the gear's x, y and the table height from its known size.
Cell: UFactory_850_3, 2026-12-13 06:48 CET, arm still (ready). Code: by-pc/PC3-HP-ZBOOK-FURY-16-G9/tools/gear/
gear_probe.py grab; gear_arc_fit.py (tooth-tip arc fit, full lens model, damped Gauss-Newton). gear_fit.py and
gear_probe.find were first tries (HSV mask caught only the hub / a yellow object at the frame edge: not used).

Frame: the white table is overexposed; only the far ~half of the tooth ring and the lit bore wall show (Lab b* mask);
6-7 tooth tips (one per 15 deg bin) usable.
Results:
- Gear position: y = -0.181 m in every fit (robust); x 0.556-0.574 m (depends on the assumed size: the camera looks
  along x at ~38 deg). = under the TCP of motion 2 (0.56, -0.18): the user laid it there before motion 3, within ~4 mm.
- Size vs height cannot be separated from this frame alone (short arc, oblique view):
  - table fixed at the measured -24 mm -> best tip diameter 40.0 mm (+-0.5), rms 0.23 px (12.8 or 16 mm high: same);
  - CAD 51.0 mm -> the table would be ~90 mm lower than measured: impossible (ruler).
  => the print is most likely scaled (~78-80 %), OR the camera chain is ~25 % off in range. Decided by the caliper
  value A (tip dia) the user measures. The scene overlays at run 10 (board within ~10-20 px) favour the scaled print.
- Lessons: the wrist camera saturates on the white table (exposure fixed by the camera node); use the Lab b* channel,
  not HSV saturation; take the frame closer and more frontal for size-based heights.
Files: 064817-g2.json/-cam1/-cam2 (+ -find, -fit, -arcfit overlays).

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-13-gear-g2-wrist/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
