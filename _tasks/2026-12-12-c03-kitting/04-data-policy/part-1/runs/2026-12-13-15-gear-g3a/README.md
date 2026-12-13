# 2026-12-13-15-gear-g3a

Goal: G3 stage A: TCP straight down from 204 mm to 65 mm over the white table (50 mm over the gear's top), over the
gear the user slid under the jaws. Cell: UFactory_850_3, 2026-12-13 07:03-07:04 CET, e-stop manned, user's "go";
frames clear before. Jetson L0 not armed; band 0.05 rad. Code as run 10; `gear_probe.py line 0 0 -139 --mm-s 10`.
Gear (caliper, user): tip dia 42, height 15, bore 22 mm. z source measured (table -24 mm in the base frame).
Plan 20.9 s, 71 points, peak joint 0.017 rad/s; rehearsal 2.0 mrad, twin collisions 0 -> 0.
Result: done. TCP (0.572, -0.182, 0.041) m; real vs rehearsal 1.3 mrad (75 ms).
Gear fits (gear_arc_fit.py, fixed to merge the tooth ring and the bore wall; tip 42 / h 15):
| frame | range | tips | free-fit table vs measured | gear - TCP (x, y) at the measured table |
|---|---|---|---|---|
| 070312 before (TCP z 0.18) | 0.35 m | 17 | -9.7 mm (sigma 1.9) | -4.6, +14.9 mm |
| 070423 after (TCP z 0.041) | 0.21 m | 18 | -2.3 mm (sigma 2.4) | -0.4, +12.2 mm |
With runs 13/14 (0.43 m: -15..-19 mm) the bias falls with range as expected from tooth tips eroded by overexposure
(constant px loss). Closest frame: the wrist camera + hand-eye agree with the ruler's table height within ~2 mm.

PAUSED here by the user (07:10). Not done: stage B (centre +12 mm y, fingertips down to 20 mm over the table, ruler
gap check), C (10 mm), D (grasp at 7.5 mm, close 10 N, width vs 42), E (lift / set down). G1 not done.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-15-gear-g3a/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
