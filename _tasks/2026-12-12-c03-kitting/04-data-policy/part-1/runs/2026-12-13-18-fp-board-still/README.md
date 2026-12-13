# fp-board-still: FoundationPose on the board, one still frame per camera, single-image depth (no robot motion)

- 2026-12-13 07:10, cell 04, arm in `ready`, not moved (joint change during the grab 4e-6 rad). Read-only: `state()` and
  `image()` through `cell_api`. KIT-ADR-006 Amendment 1 (A3b, Level 1 board check), first try.
- Frames: cam1 1920x1200, cam2 2048x1536 (full mode, as the cameras run; sources unchanged). Originals and all
  intermediates: `local-only/fp/20261213-071037*` (git-ignored).
- Pipeline (code/twin/fp/): `prep_frames.py` (laptop: undistort with configs/calibration/cell04_cameras.yaml, half
  size, camera pose in the base frame: cam1 calibration 2026-12-13, cam2 = tcp_pose x BB's T_tcp_cam; board mask) ->
  `mono_depth.py` (duzy-gpu: Depth Anything V2 metric indoor, one scale per image fitted to the table plane z = -24 mm)
  -> `fp_board.py` (duzy-gpu, container `foundationpose`: FoundationPose register, 5 iterations).
- Board model: the team scene's Baseplate (taskboard 3-rail + NIC/port A + SC port B + both park holders, no plugs),
  exported to one mesh (213 x 250 x 191 mm). Prior = the same scene's board pose in the robot base frame.

## Result

| | cam1 (top) | cam2 (wrist) |
|---|---|---|
| depth fit to the table | scale 0.738, 15.7k table px, residual p50 4.3 mm | FAILED: 154 table px agree (overexposed, close, fisheye) |
| FoundationPose register | 1.38 s | 1.10 s |
| vs the scene prior (base frame) | dx 3, dy -14, dz +44 mm; 2.2 deg | 303 mm, 178 deg: wrong (flipped) |

- cam1: the outline sits on the board in the image; the 44 mm is along the camera's view (z), i.e. the single-image depth
  error, as expected. The board lies on the table, so z is known to ~6 mm anyway.
- cam2: unusable depth -> a flipped pose. Also the wrist frame is overexposed (auto exposure on the dark gripper).
- Next: real depth from two wrist-camera shots ~5 cm apart (stereo, robot motion, e-stop manned); or, for Level 1, use
  the table plane: z, roll, pitch known, fit only x, y, yaw.

Images: `prior_both.jpg` (red = scene prior, green = mask), `fp_both.jpg` (green = FoundationPose, red = prior).

## Table-plane fit (same frames, 07:40): z, roll, pitch from the table (z = -24 mm), fit only x, y, yaw

code/twin/fp/plane_fit.py. A = FoundationPose cam1 slid along cam1's line of sight onto the table; B = edge fit (the
board's projected outline on the image edges, no depth).

| | x mm | y mm | yaw deg | vs scene prior |
|---|---|---|---|---|
| scene prior | 400.0 | 102.5 | -90.00 | |
| A: FoundationPose cam1, snapped to the table | 400.1 | 113.3 | -89.44 | +0.1, +10.8 mm, +0.6 deg |
| B: edge fit cam2 (wrist) | 407.4 | 100.3 | -91.51 | +7.4, -2.2 mm, -1.5 deg |
| B: edge fit cam1 | 386.3 | 175.7 | -84.06 | WRONG: locked onto the arm / cable edges |

- A and B-cam2 are independent (different cameras, different method) and agree within 7 / 13 mm and 2.1 deg; the scene
  prior lies between them. Level 1 accuracy here: ~1-1.5 cm, ~2 deg. Enough to plan a safe approach, not the grasp.
- cam1 sees only about a third of the board: the arm (in `ready`) covers the rest, so its edge fit fails. Parking the
  arm out of cam1's view before the check should fix that.
- `planefit_both.jpg`: cam1 red = A, green = B (wrong); cam2 red = prior, green = B; cyan = image edges.
