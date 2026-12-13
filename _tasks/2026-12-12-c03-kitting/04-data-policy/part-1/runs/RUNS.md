# Runs (newest last)

| run | what | result |
|---|---|---|
| 2026-12-12-01-null-static | null run static, read-only | static 60 s, 510 samples: joint std max 7.14e-06 rad; state age p50 7.4 ms, p99 16.7 ms, max 23.2 ms |
| 2026-12-12-02-null-replay-wiggle | null run replay x1 | try 1: done, shift -100 ms, err 0.0255 rad |
| 2026-12-13-01-contact-static | contact-monitor state capture, read-only | 1029 samples in 60.0 s (17.1 Hz); state() call p50 51 ms, p90 89 ms, max 383 ms |
| 2026-12-13-02-contact-static-pose2 | contact-monitor state capture, read-only, arm at rest (second pose; the teammate's move had ended) | 1579 samples in 120.0 s (13.2 Hz); state() call p50 58 ms, p90 128 ms, max 1110 ms |
| 2026-12-13-03-contact-capture-motion | contact-monitor state capture, read-only, during a teammate's move | 211 samples in 15.1 s (14.0 Hz), moving 207/211; setpoint leads by 0.07-0.10 s x v |
| 2026-12-13-04-jetson-l0-start-stop | Jetson L0 watchdog on cell 04, no motion | start PASS (101 Hz, no trip); stop PASS (J6 0.1 rad off -> stop in 26.9 ms, arm did not move) |
| 2026-12-13-05-console-wave-stop | console wave, real arm, Jetson armed, operator STOP at half | stop() 90 ms, run ended 160 ms; real vs plan 10.7 mrad; Jetson no false trip |
| 2026-12-13-06-console-wave-full | console wave to the end | ended at 20 s: one Wi-Fi connect > 1 s, laptop stopped the arm safely |
| 2026-12-13-07-pick-sc-pregrasp-slow | SC pick to the pre-grasp, x2.7 slower | done, TCP = plan within 1.1 mm; operator: fingertips > 10 mm off the real plug |
| 2026-12-13-08-pick-sc-grasp-half | SC approach 2 mm/s, STOP at 50% | 2 tries stopped before motion (hand, plug out); try 3: 35.2 mm along the axis, 1.4 mrad |
| 2026-12-13-09-pick-sc-grasp-75 | back to pre-grasp, approach to 75% | ended by a Wi-Fi gap > 0.8 s during the move back up; arm at the pre-grasp, disabled |
| 2026-12-13-10-gear-look | gear series motion 1: free-space move to straight down over the white table (0.56,-0.13), TCP 204 mm over it, 0.05 rad/s | done, TCP = target, vs rehearsal 6.8 mrad; scene board + TCP overlay the wrist frame within ~10-20 px |
| 2026-12-13-11-gear-side | gear series motion 2: TCP straight 50 mm toward cam1's stand (-y) at 204 mm over the table | done, TCP (0.56,-0.18,0.18), vs rehearsal 1.0 mrad |
| 2026-12-13-12-gear-side2 | gear series motion 3: TCP another 50 mm toward cam1's stand (-y), 204 mm over the table | done, TCP (0.56,-0.23,0.18), vs rehearsal 0.5 mrad |
| 2026-12-13-13-gear-g2-wrist | G2 no motion: gear on the table seen by the wrist camera, pose from the tooth-tip arc | y -0.181 m robust; size/height coupled: table at -24 mm => gear tip dia 40.0 mm (print ~78 %?), CAD 51 mm => table 90 mm lower (impossible); caliper A decides |
| 2026-12-13-14-gear-over | gear series motion 4: TCP back +48 mm y over the gear's G2 position (away from cam1) | done, TCP (0.572,-0.182,0.18), 0.5 mrad; but the gear was moved meanwhile (now (0.572,-0.225)) |
| 2026-12-13-15-gear-g3a | G3 stage A: TCP down 139 mm to 65 mm over the table, over the gear | done, 1.3 mrad; wrist fit at 0.21 m: table -2.3 +- 2.4 mm vs the ruler value; gear 12 mm +y off the jaw centre |
| 2026-12-13-18-fp-board-still | FoundationPose on the board, still frames cam1 + cam2, single-image depth fitted to the table plane; no motion (read-only) | cam1: register 1.4 s, vs scene prior dx 3 / dy -14 / dz +44 mm, 2.2 deg (z = depth error); cam2 FAILED (overexposed, depth fit 154 px): flipped, 303 mm. Table-plane fit: FoundationPose cam1 snapped (400.1, 113.3 mm, -89.4 deg) vs wrist edge fit (407.4, 100.3, -91.5) vs prior (400, 102.5, -90): agree within ~1.5 cm, 2 deg |
| 2026-12-13-16-gear-g3b | G3 stage B: centre +12 mm y, fingertips down to 20.0 mm over the table (plan), ruler check | done, 0.2 mrad; RULER: real gap > 30 mm (>= 10 mm higher than the model; TCP 172 mm too long?); then e-stop pressed by accident (arm still) |
| 2026-12-13-17-gear-touch | no motion: ruler (g, H, B), gear as gauge, new cam1 + ChArUco: why the fingertips stand 20 mm high | table confirmed (-21 +- 5 vs -24); fingers 73.5 mm below the body -> TCP ~160 mm, not 172 (12 of 20 mm); remaining +8 mm arm offset unsettled |
| 2026-12-13-18-gear-level | model-free check: fingertips 15 mm straight down beside the gear, compared with its top face | fingertips 7.5 mm over the table, model -4.9 -> 12.4 mm higher: TCP ~0.160 m, arm OK; run-17 ruler readings ~7.5 mm high |
| 2026-12-13-19-gear-park | end of the gear series: TCP 100 mm straight up | done, 0.6 mrad; arm ready, real fingertips ~107 mm over the table |
