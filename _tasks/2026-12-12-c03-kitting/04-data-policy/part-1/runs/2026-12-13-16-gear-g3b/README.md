# 2026-12-13-16-gear-g3b

Goal: G3 stage B: centre over the gear (+12 mm y) and lower the fingertips from 65 to 20.0 mm over the white table
(planned, TCP 0.172 m = fingertip ends, table -24 mm by ruler), then the user measures the real gap with a ruler.
Cell: UFactory_850_3, 2026-12-13 07:11-07:12 CET (resumed after a pause; frames unchanged), e-stop manned, user's ok.
Jetson L0 not armed; band 0.05 rad. `gear_probe.py line 0 12 -45 --mm-s 2`; own laptop twin 5571/8081 (-6.0 mm).
Plan 34.9 s, 25 points, peak joint 0.003 rad/s; rehearsal 0.5 mrad, twin collisions 0 -> 0 (the twin has no gear).
Result: done. TCP (0.572, -0.170, -0.0039) m; real vs rehearsal 0.2 mrad (20 ms).
Wrist fit (0.16 m range): table +1.2 mm (sigma 2.8) vs the ruler value; gear across the jaws within ~1 mm; x poorly
determined this close (fit 16 mm, rms 7.8 px); the user sees it centred along the finger width within ~5 mm.

RULER CHECK (user): real gap lowest fingertip -> white table = OVER 30 mm (planned 20.0): the fingertips are >= 10 mm
HIGHER than the model. The wrist camera (hand-eye) agrees with the ruler table height within ~2 mm, so the likely cause
is the TCP length: real fingertip ends >= 10 mm shorter than 0.172 m from the flange (or the lowest finger point is not
at the jaw tips). For the SC pick that leaves the jaws >= 10 mm short of the grip line along the 45 deg approach.
Exact value pending.

07:13: the e-stop was pressed by accident at the stop (no motion running): mode emergency_stop, joints NaN, jaws 100 mm.
07:2x: button released by the user; recover() on the user's ok -> "errors cleared, motors enabled, position mode",
mode ready, held (0.1 mrad / 1 s). The arm SETTLED during the e-stop (brakes): TCP (0.572, -0.170, -0.0039) ->
(0.5677, -0.1688, -0.0084): 4.5 mm down, 4 mm -x, tool tilted ~0.6 deg. Model fingertips now 15.6 mm over the table.
New cam1 calibration (user, ~/Downloads/overhead_camera_calibration.json, 05:39, 49 views, ~4 mm / 1.3 deg): cam1 at
(0.454, -0.325, 0.637) m in the base frame, 0.66 m over the table, 15 deg tilt; live-frame overlay: base origin on the
base column, table grid flat, SC/SFP holders on/near the real ones. TCP-length errors are absorbed in its tool_from_board:
it cannot decide the >= 10 mm fingertip gap.

Full camera frames (cam1 + wrist, people may be in frame): local-only/gear/frames/2026-12-13-16-gear-g3b/ (git-ignored); the gear crops (*-fit / *-arcfit) stay here.
