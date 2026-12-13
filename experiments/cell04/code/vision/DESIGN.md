# code/vision - live vision, goal-image servoing and automatic runs (KIT-ADR-008, KIT-ADR-010)

Session vision-servo, 2026-12-12. Owner order: start automatic pull-out + insert runs as fast as possible, record and analyse each.

## Facts measured 2026-12-12 ~19:00 (read-only, from PC2B over Wi-Fi)
- state() carries `current` (A), `target_position`, `position`, `velocity`, `tcp_pose` [x,y,z,qx,qy,qz,qw], `mode`, `moving`.
  Stall signal = joint current rise and tracking error (target_position - position). Estimated TCP force is unusable.
- image("cam1") 0.35 s, 276 kB; image("cam2") 2.9 s, 136 kB. cam2 over Wi-Fi is slow: stop-and-look only, at most one cam2 grab
  in flight, and never while replay.py polls the guard during a move unless needed.

## Modules (one owner per folder)
| Path | What |
|---|---|
| `servo/offset.py` | goal-image offset: cam2 current vs goal frame, masked crop (gripper fingers/plug fixed in the eye-in-hand view are excluded), ECC/phase correlation -> dx, dy px, rotation deg, scale, confidence |
| `servo/goals.py` | stages -> key pose names and goal frames of reference run 5 / 5b (`programs/pullplace-reference*`) |
| `servo/jacobian.py` | pixel-to-mm 2x2 per look pose from four +-2 mm test moves (measured per pose, never reused across poses) |
| `servo/stage_servo.py` | per-stage decision correct / insert / retry / abort; dry-run default; real moves only with `--live` |
| `autorun/auto_run.py` | N automatic runs of reference run 5 / 5b through replay.py stages, cam2 checks at grasp and pre-insert, gripper width check, timing, per-run analysis, optional random start/approach offsets inside safe bounds |
| `live/live_two_cams.py` | live page with cam1 + cam2 + state, goal overlay and offset, low rate, pauses while a motion lock exists |
| `c1/` | self-labelled dataset collection (`collect_c1.py`), training + ONNX export (`train_c1.py`, Brev), Jetson inference server (`jetson/infer_server.py`, port 5591, `~/team04/vision/`) and laptop client |
| `act/` | episodes from gs://hackathon-nvidia/UFactory_850_3/ -> intermediate npz/jpg -> LeRobot dataset; ACT training + ONNX export for Brev (KIT-ADR-010) |

## Shared rules
- Only one program commands the arm. Motion lock file: `local-only/vision/motion.lock` (JSON: pid, program, since). Live viewer and
  any capture pause their cam2 grabs while it exists.
- Speeds: <= 0.05 m/s near the board, insert <= 5 mm/s (replay.py caps it). replay.py settings proven by teach-rse for run 5 / 5b:
  `--speed 0.15 --lin-speed 0.01 --force-limit 1000000 --force-jump 0`.
- After any STOP: mode disabled -> recover() first. gripper_open() fails at full stroke: use gripper_move(0.1, 20).
- Token only from CELL_TOKEN. Data to local-only/ of the main checkout. Runs: run folders + runs/RUNS.md as replay.py does.
- Calibration (KIT-ADR-011) results, once they exist: configs/calibration/cell04_cameras.yaml (undistort cam2), code/sim/world/cell04_world.yaml.

## Input from teach-rse (2026-12-12 ~21:00): cam1 classical segmentation, reusable for S0 (board / port finding)
`_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-26-teach-sc-portb/segmentation/` (seg.py, overlay, README).
Blue SC adapter = Port B at cam1 px (1068,861,84,35), HSV H 88-130 S>80 (cam1 is yellow-tinted); Port A cages on the NIC bracket at
(1572,774,44,66) and (1582,885,46,69). Misses the grey plug holders; false positive on the blue SCHUNK logo (mask the gripper).
cam1 was moved during calibration: pixel positions from frames before KIT-ADR-011 do not transfer.

## Safety guard (KIT-ADR-012)
Incident 2026-12-12 21:37: a wrong ChArUco decode gave the target (795, 425, -102) mm in base and the arm went toward the operator's laptop.
`guard.py` is the single source of truth: `WORKSPACE_BOX` (base frame, x 0.360..0.763, y -0.212..0.151, z -0.0250..0.506 m; the extents of every
taught tcp_pose of pullplace-reference and pullplace-reference-run5b plus 30 mm, floor = board table z -0.0418 + 10 mm + 6.8 mm, the closed fingertips sit 6.8 mm below the TCP point, measured 2026-12-12 22:15) and `check_target(target,
nominal, kind, quality, min_quality, current_pose)`: box, max jump (correction and offset 30 mm / 10 deg from the nominal AND the current pose, look
0.25 m / 30 deg), finite numbers, quality >= min_quality (None or NaN rejects). `guarded_move_l` sends nothing on a reject, logs `GUARD REJECT <kind>:
<reasons>`, appends a JSON line to `local-only/vision/guard-rejects.jsonl` of the main checkout and returns the failed result; the caller aborts and
never retries the same target. `test_guard.py` fails with the pose names when a taught program leaves the box: widen it consciously, in `guard.py`.
Guarded: servo/stage_servo.servo_loop (correction), c1/c1_client.guarded_correction_pose (correction), c1/collect_c1 (samples: offset; return to the
taught pose and the taught poses incl. --goto-pose: box), autorun/auto_run (offset poses before the run starts, outcome `guard_reject`; every taught
pose before a LIVE session). Not guarded by the box: calibration/touch_check.py and capture.py (the board lies partly outside the taught-program
box; they keep their own SAFE box and stepping), replay.py (taught poses, checked by auto_run), code/cell/examples/policy_loop.py (joint targets).
Any future sender (ACT, retargeting) must use `guard.guarded_move_l` or `guard.check_target`.

## Live frames from the Jetson stream (2026-12-13 ~00:00)
BB runs a Jetson-side camera stream reached at http://127.0.0.1:8091/ (cam1.jpg, cam2.jpg = last frame). The cell gateway serialises image()
calls (2.9 s per grab while two clients poll), so laptop tools must NOT grab through cell_api image() for live views any more: read the stream.
live_two_cams.py was stopped for this. stills.py / c02_run.py still use image() at standstill; switch them to the stream before the next live run.
