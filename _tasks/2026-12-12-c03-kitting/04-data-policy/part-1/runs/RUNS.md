# Runs (newest last)

| run | what | result |
|---|---|---|
| 2026-12-12-01-null-static | null run static, read-only | static 60 s, 510 samples: joint std max 7.14e-06 rad; state age p50 7.4 ms, p99 16.7 ms, max 23.2 ms |
| 2026-12-12-02-null-replay-wiggle | null run replay x1 | try 1: done, shift -100 ms, err 0.0255 rad |
| 2026-12-13-18-fp-board-still | FoundationPose on the board, still frames cam1 + cam2, single-image depth fitted to the table plane; no motion (read-only) | cam1: register 1.4 s, vs scene prior dx 3 / dy -14 / dz +44 mm, 2.2 deg (z = depth error); cam2 FAILED (overexposed, depth fit 154 px): flipped, 303 mm. Table-plane fit: FoundationPose cam1 snapped (400.1, 113.3 mm, -89.4 deg) vs wrist edge fit (407.4, 100.3, -91.5) vs prior (400, 102.5, -90): agree within ~1.5 cm, 2 deg |
