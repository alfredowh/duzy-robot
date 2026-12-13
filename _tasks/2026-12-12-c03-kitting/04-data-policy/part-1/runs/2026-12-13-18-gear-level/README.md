# 2026-12-13-18-gear-level

Goal: model-free check of the fingertip height (run 17's open +8 mm): the fingertips (ruler g = 30 mm before) moved
15 mm straight down beside the gear; the user compares the fingertip ends with the gear's top face (15 mm, caliper).
Cell: UFactory_850_3, 2026-12-13 07:44-07:45 CET, e-stop manned, user's ok ("validate, then park"); frames clear.
Driver gear_probe.py `line 0 0 -15 --mm-s 1 --allow-jaw-table-mm 20`: new, narrow twin exception (only jaw vs table
contacts <= 20 mm ignored: the twin's jaws reach ~18 mm further than the real fingers); slow lines now get >= 4 points/s
(at 1 mm/s the 2 mm spacing left empty servo windows: rehearsal 17.7 -> 0.2 mrad). Twin contacts: jaws-table 10.6/10.2 mm
(ignored), nothing else.
Result: done, real vs rehearsal 0.2 mrad. TCP (0.5615, -0.1669, -0.0289): model fingertips 4.9 mm BELOW the table.
User: fingertip ends 7.5 mm BELOW the gear top = 7.5 mm over the table -> real fingertips 12.4 mm higher than modelled.
=> TCP ~0.1596 m (172 - 12.4), arm where the model says (as the wrist camera said, 0 +- 3 mm; table by cam1 + ChArUco
-21 +- 5). The ruler readings of run 17 were ~7.5-8 mm high (ruler zero margin?): corrected g 22.5, B 95.5-96 (= model),
H ~188; B - g = 73.5 is unaffected -> TCP 160 mm. One consistent answer: TCP 0.160 m (+-2 mm), not 0.172.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-18-gear-level/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
