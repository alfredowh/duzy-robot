# 2026-12-13-14-gear-over

Goal: gear series motion 4: TCP straight back over the gear's G2 position (0.572, -0.182), away from the remounted cam1,
204 mm over the table, so G3 can descend onto the gear (jaws 100 mm open, axis along base y).
Cell: UFactory_850_3, 2026-12-13 06:58 CET, e-stop manned, user's ok. First grab (06:58:03) showed hands (cam1 bottom,
wrist frame top + right): held, user cleared, re-grab clear (06:58:26), then run. Jetson L0 not armed; band 0.05 rad.
Code as run 10; `gear_probe.py line 12 48 0 --mm-s 10`. z source measured.
Gear measured by the user (caliper): tip dia A 42 mm, bore C 22 mm, height B 15 mm (CAD 51 / 22 / 16: not the CAD
gear at scale; the measured values are the reference).
Plan 7.4 s, 26 points, peak joint 0.017 rad/s; rehearsal 1.9 mrad, twin collisions 0 -> 0.
Result: done. TCP (0.572, -0.182, 0.180) m; real vs rehearsal 0.5 mrad (30 ms).
BUT the gear had been moved meanwhile (hands at 06:58): wrist fit (tooth-tip arc, tip 42 / h 15, table fixed at the
measured -24 mm) puts it at (0.572, -0.225) (sigma ~1 mm, 1.6 px rms), cam1 shows it beside the gripper. It now lies
~43 mm -y of the TCP, under where the jaws were at 06:48 (y -0.23).
Free-height fit with the true size: table 17.9 mm below the measured -24 mm (sigma 7 mm, 4 tips) - same as G2 (15-19
mm), consistent with the tooth tips eroded by the overexposure (~1 mm radius => ~5 % size => ~18 mm). Not a height
result: G3's ruler check decides.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-14-gear-over/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
