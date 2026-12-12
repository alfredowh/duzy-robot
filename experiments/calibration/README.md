# Cell 04 camera calibration with a ChArUco board

How we calibrated the two cameras of our cell (UFactory 850, "cell 04") on 2026-12-12 without touching the organisers'
calibration, the code we used, and the result. Everything here is read-only towards the cell except the arm moves of
`capture.py`; **nothing is written to the cell or the Jetson** (no `cell.calibrate` save).

Result file: [`results/cell04_cameras.yaml`](results/cell04_cameras.yaml).

## Result in short

| Item | Value |
|---|---|
| cam2 (gripper, 2048 x 1536) intrinsics | rational model (k1..k6, p1, p2), 0.89 px rms over 33 views (32 used), fx 854.2 (organisers' tool: 853.97) |
| cam2 hand-eye (Daniilidis, 14 joint-space poses, board fixed) | board spread 1.99 mm rms (3.7 mm max), 0.46 deg rms; leave-one-out 2.33 mm / 4.9 px |
| vs the organisers' `tool_from_camera` | differs by 19 mm and 2.9 deg (ours: t = -2.5, 94.3, -131.7 mm; theirs 16.0, 97.4, -128.5 mm) |
| compensation model | constant residual 2.0 mm; an affine correction on the TCP position is not better in leave-one-out (2.4 mm), so none is applied |
| cam1 (fixed, top, 1920 x 1200) | moved during the session, so it was solved at its new pose: nominal intrinsics (8 mm / 5.86 um, no distortion), PnP 0.28 px, 0.52 mm jitter on the static board, camera at z = 0.42 m in the base frame, `T_base_cam1` in the yaml. An independent TCP check was not possible (cam1 node stopped answering mid-run, only 9 to 14 static views) |
| data | run 2 (good): 14 poses with 14 cam1 and 14 cam2 images (hand-eye and cam1 pose); an earlier run (19 cam2, 9 cam1 images) adds its cam2 views to the intrinsics only, 33 cam2 views in total (the yaml counts 32 used). Images are not in this repo |

Hand-eye methods compared on the board spread (mm rms): Daniilidis 1.99, Park 2.11, Horaud 2.11, Tsai 4.85, Andreff 5.92;
Daniilidis was kept. The five methods do not agree to better than 11 mm in position (Tsai and Andreff are weak on 14 poses),
which is why the spread score decides.

## Board

ChArUco, 5 x 7 squares (OpenCV size `(5, 7)`, the board lies rotated on the table), `DICT_4X4_50`, marker ids 0..16.
The organisers' file says 30 mm squares / 22 mm markers; we measured the printed board with calipers:
**squares 28.5 mm, markers 21 mm** (print is about 95 %). These values are in `board.py`. The scale the robot chain
would prefer (0.9925 of the measured size) is reported but not used. The board was not moved during the run.

## Setup

- Python 3.10+, `numpy`, `scipy`, `pyyaml`, `opencv-contrib-python` (for `cv2.aruco.CharucoDetector`), and the cell API
  `cell_api` 0.4.0 (see the repo's `Hackathon-NvidiaxForgis-CellsAPI`, install with the `[images]` extra).
- Credentials only through the environment, never in a file:
  ```bash
  export CELL_HOST=<cell address> CELL_TOKEN=<team token>
  ```
- Someone stands at the emergency stop for every run that moves the arm. Only one program may command the arm at a time.

## Steps

1. **Live view** (moves nothing): `python live.py`. It writes `runs/live/cam1.jpg`, `cam2.jpg` and `index.html` (reloads every
   second) with the detected ChArUco corners drawn in, so you see on the laptop whether the board is visible in both cameras.
2. **Poses.** A first set was generated with `move_l` around the start pose (tool axis kept pointing at the board, tilt
   15 to 35 deg, roll +-25 deg), but tilting drove joint 5 toward 0 (the wrist singularity) and the guard stopped it at -8.5 deg.
   So the poses that were used are planned in **joint space**:
   - `plan_joints.py` solves numeric IK on the UF850 forward kinematics so every pose's J5 is known before the arm moves;
   - `sample_joints.py` (the one that produced the final set) samples joints around the start pose and keeps a candidate only if
     the whole board, projected into cam2 through FK and a first hand-eye estimate, is in the image; |J5| >= 15 deg with the
     sign of the start pose; the TCP is inside the safe box (x <= 0.42 m, fingertips at least 10 cm above the table);
     and it adds rotation diversity.
   Both depend on a forward-kinematics module of our private world model (`world.py`, not in this repo); they are included
   to show the method. To reproduce with another kinematics source, produce a `joints.json` (list of `{"joints": [6 rad]}`) yourself.
3. **Capture** (`python capture.py --plan` prints the poses and moves nothing; `--run` moves and records;
   `--resume <run> --joints` visits `<run>/joints.json`). Safety in the script: `move_j` at 0.3 rad/s at most
   (`move_l` at 0.05 m/s in 5 deg / 3 cm steps); after every step the mode must be ready, the TCP within 5 mm of the target and
   |J5| >= 10 deg, otherwise `stop()` and abort; touching `<run>/STOP` aborts between steps. At each pose it stores
   `pose_NN_cam1.jpg`, `pose_NN_cam2.jpg` and one line of `poses.jsonl` (TCP pose and joints before and after the images).
   Use `--cams cam2` when the cam1 node is down. Output goes to `runs/<time>/`.
4. **Solve** (reads local files only): `python solve.py runs/<run> [--write] [--intrinsics-from runs/<other>] [--first N --last M] [--compare <organisers cam2 json>]`.
   - cam2 intrinsics with both `cv2.fisheye` (0.887 px) and the rational pinhole model (0.887 px, kept for the full-resolution image);
   - cam2 hand-eye with `cv2.calibrateHandEye`, gripper = controller TCP pose, all five methods scored by how little the
     board pose in the base frame moves between views; board pose in base = mean of `T_base_tcp * T_tcp_cam2 * T_cam2_board`;
   - compensation: per-pose residual of the board against its mean, plus a leave-one-out affine fit on the TCP position, used
     only if it beats the constant model (it did not);
   - cam1: the board is static, so all cam1 views count as one; `T_base_cam1 = T_base_board * inv(T_cam1_board)`;
   - checks: leave-one-out hand-eye, comparison with the organisers' calibration, TCP projected into cam1 (`check_cam1_tcp_*.jpg`).
   `--write` writes `results/cell04_cameras.yaml`.

## Using the yaml

Units are metres and pixels, quaternions are `x, y, z, w`, camera axes are OpenCV (x right, y down, z forward).

- **cam2 undistort**: `K` and `D` (14 coefficients, rational model; pass them to `cv2.undistort` / `cv2.initUndistortRectifyMap`
  as they are) are for the full 2048 x 1536 image. For the 1024 x 768 (2 x 2 binned) stream use fx/2, fy/2 and
  `c' = (c + 0.5) / 2 - 0.5`.
- **cam2 on the arm**: `cam2.hand_eye.T_flange_cam` is the camera in the flange frame (TCP offset 0.174 m along z removed);
  `T_tcp_cam` is the same relative to the controller TCP. Camera in base = `T_base_tcp * T_tcp_cam`.
- **cam1**: `cam1.T_base_cam` is the camera in the base frame; use it with `cam1.K` (nominal, no distortion).
- `board.T_base_board` is where the board lay in the base frame.

## Caveats

- 2 mm (about 5 px in cam2) is the accuracy of the hand-eye; it is a spread over poses and a leave-one-out, not a ground truth.
- cam1 intrinsics are nominal, and cam1 extrinsics come from the same board pose as the hand-eye, so cam1's 0.28 px is its own
  PnP fit and not an independent validation. If cam1 is moved again, re-solve it.
- The hand-eye uses the 14 poses of run 2; per-view reprojection errors are in the yaml (two views above 1.7 px).
- The pedal STOP link dropped once during the run; the run went on with a person at the E-stop and the script's own `stop()`.
- The board scale (calipers) and the robot-chain scale differ by 0.75 %; this is inside the 2 mm.
