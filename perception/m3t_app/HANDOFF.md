# Handoff: 6-DoF connector pose estimation (M3T) for the cable insertion challenge

State as of 2026-12-12 22:40 (Sat, day 1 of the Forgis x NVIDIA Physical AI Hackathon, Sat 09:00 to Sun 17:00).
Written for another Claude instance. The user is Kosma (MSc Systems & Control, TU Delft, aerospace background):
he wants technically exact answers, every symbol defined, numbers, uncertainty flagged, and direct opinions.

## 1. The task
- Team "duzy-robot" (team 7), Challenge 2 "Cable insertion". Robot cell **UFactory_850_3** (table label 04):
  UFactory 850 arm, Weiss/SCHUNK WSG 50-110 gripper (no force/torque sensing, only estimated TCP wrench from motor
  currents), driven from laptops through the ForgisX **cell API**.
- The robot picks a fiber cable's two ends from sockets on a 3D-printed board and inserts them: duplex **LC** into an
  **SFP** module in a NIC card (port A), duplex **SC** into a blue SC adapter (port B). Tolerance about 1 mm.
  Connector geometry can't be changed. Scoring favours NVIDIA tools feeding a learned policy.
- Kosma owns work package 3, "Estimate pose": 6-DoF pose of plug and socket, live, as precise as possible.
  Team plan: `docs/PLAN.md` on the `real2sim` branch (v1 is active; v2 uses Kosma's poses for the trajectory).

## 2. Chosen approach
- **M3T** (DLR-RM/3DObjectTracking): monocular region-based 6-DoF tracking from CAD (silhouette and colour
  histograms; Gauss-Newton with Tikhonov). Needs a start pose within about 10 mm / 10 deg.
- Plan: B1 (M3T on the wrist camera) + B3 (keypoints trained on Replicator data) + multi-view fusion + A1 (top camera
  for the coarse board pose). So far only B1 is built.
- Pose covariance $\Sigma \approx (-H)^{-1}$ from M3T's Hessian. In sim it was about 2x optimistic and it doesn't
  capture bias.
- Depth bias from a silhouette-size bias of $\delta$ px: $\Delta z \approx -z^2\delta/(fL)$, with $z$ distance, $f$
  focal length in px, $L$ object length. Single-view depth error leaks into lateral error at tilt $\alpha$ as
  $e_z \sin\alpha$. Two opposite views cancel it by symmetry (fused in information form, $W=\sum R\Sigma^{-1}R^\top$).

## 3. Hardware facts (verified from the organisers' repo and live runs)
- Cell gateway: Jetson Orin Nano 8 GB at `192.168.252.29:5560` (event Wi-Fi). It already runs the cell's ROS 2
  nodes (one CPU core about 98% busy), so don't put heavy work on it.
- **cam1**: Basler acA1920-40uc, top view, 1920x1200. Intrinsics come from the organisers' calibration of the same
  serial (25310762) in its previous cell: fx = fy = 1345.6, c = (935.7, 602.6), plumb-bob k1 = -0.068, k2 = 0.055.
  NOT re-verified in cell 04.
- **cam2**: Lucid PHX032S-C on the **wrist**, served at 1024x768 (2x2 binning of 2048x1536). A teammate calibrated
  it: **fisheye/equidistant**, K ≈ [[427.0, 0, 512.2], [0, 427.2, 383.4], [0, 0, 1]], D = [-0.00616, 0.00927,
  -0.01432, 0.00492]. The file (`$REPO/cam2_tool_final_1024x768.json`) also has `tool_from_camera` (relative to the
  `tcp_pose` frame, TCP 0.172 m from the flange; stated accuracy about 1-2 cm / 1 deg) and `base_from_board`.
- `image()` gives JPEG quality 90, debayered. One cam2 frame took **1.5 s**; a cam1 call is about 60-80 ms.
  `state()` takes about 75 ms median from a laptop. Expect a few fps at best.
- **The cameras switch to a smaller "dataset" size once anyone calls `record_start`.** All intrinsics are then wrong;
  the tools stop with a message when the size doesn't match.
- Safety (team rule): someone at the e-stop for every new motion. `enable(True)` = motors on, brakes off;
  `recover()` clears protective stops; `freedrive(True/False)` = hand guiding. A pressed e-stop must be released by
  hand, then `recover()`.

## 4. Repos and paths (Kosma's laptop, Ubuntu 22.04, HP ZBook, Quadro T1000: no RT cores, so no local Isaac Sim)
```bash
export REPO=/home/kosma/Documents/DuzyRobot/duzy-robot          # github.com/alfredowh/duzy-robot (public)
export WS=$HOME/ws                                               # 3DObjectTracking (patched), venv, meshes, runs
export TOOLS=$REPO/perception/m3t_app/tools
export TRACKER=$REPO/perception/m3t_app/build/m3t_port_tracker
export CELLAPI=$REPO/Hackathon-NvidiaxForgis-CellsAPI           # submodule; code/cell/forgisx-cell-api on real2sim
set -a; . ~/.config/forgis/cell.env; set +a                     # CELL_HOST, CELL_TOKEN (token never in a file in the repo)
```
- Kosma's branch: `perception/m3t_pose_estimation` (pushed; cut from `main`). `main` is stale (it still describes
  the kitting challenge). The team's current work is on `real2sim` / `brainstorm`, with a different layout (`code/...`,
  `configs/cell.yaml`). Rebase onto it later.
- Push needs GitHub auth via `gh auth login` (done). The account must be a collaborator on alfredowh/duzy-robot.
- Python tools that talk to the cell run in the cell API's uv environment: `uv run --project $CELLAPI python <tool>`.
- CAD: `.../Challenge_2_Cable_insertion/03_Card_and_connectors/SFP_module_connector/SFP_module_connector.glb`
  turned into the body `SFP_module_connector` (6862 faces, not watertight, origin = bounding-box centre, LC end at
  +Z, extents 14.75 x 12.23 x 56.42 mm) in `$WS/meshes_sfp/` (`.obj` plus M3T body `.yaml`).
- Isaac Sim runs only on the Brev L40S instance (browser VS Code; `/isaac-sim/python.sh`); files there are in
  `/workspace/m3t`.

## 5. `perception/m3t_app` contents
- `src/main.cpp` -> `m3t_port_tracker <config.yaml>`.
  - `camera_mode: loader` reads an image sequence; `camera_mode: opencv` reads a VideoCapture source (index, file,
    GStreamer, or the HTTP MJPEG URL from the bridge) and undistorts it (pinhole or `fisheye: 1`) to the same K.
  - Output: `out/poses.csv` = `frame,body,tx_m,ty_m,tz_m,qw,qx,qy,qz,sig_rx_deg..sig_tz_mm,time_ms`. This is
    **T_cam_body in the camera frame**; the sigmas are in body axes.
  - `save_overlays: 1` writes overlay PNGs; `display: 1` shows a live window (`q` stops it).
  - Start pose: `<body>_detector.yaml` (`link2world_pose` = T_cam_body). `model_sphere_radius` should be the
    camera-object distance; it is rounded to a sqrt(2) ladder (0.071, 0.1, 0.141, ... 0.8 m). Meshes are read from
    `mesh_directory` (the tools write `--body-dir` there, no copies). The region model (about 30 s, ~80 MB) is
    stored once in `<mesh_directory>/m3t_models/<body>_<mesh hash>_r<mm>.bin` and reused by every run with the same
    mesh file and rounded radius (README section 2, "Meshes and region models").
  - Headless runs need `xvfb-run -a` (OpenGL through GLFW).
- `m3t_no_xfeatures2d.patch`: makes M3T build against OpenCV without contrib (`git apply` in the 3DObjectTracking
  root).
- Tools (`tools/`):
  - `prep_meshes.py`: GLB/STL -> M3T bodies (`--one-body-per-file`, `--list`, `--map`).
  - `make_synthetic_sequence.py`: simple synthetic renders.
  - `render_m3t_sequence_isaac.py`: Isaac Sim renders; use `--lighting slow|fixed`, because per-frame lighting
    broke tracking.
  - `evaluate_poses.py`, `diagnose_run.py`: compare against ground truth.
  - `make_detector_yaml.py`: start pose from robot kinematics plus calibrations.
  - Cell camera tools:
    - `cell_cam.py`: helper. Connect, grab with metadata (stamp), intrinsics in either format (tool JSON or the
      team's calibration JSON with fisheye), default `tools/<camera>_intrinsics.json`.
    - `view_cell_camera.py --camera camN`: live view. Keys: `s` save, `u` undistort, zoom/pan.
    - `record_cell_sequence.py`: undistorted PNGs, `camera.yaml`, `frames.csv` (stamp + tcp_pose), `config.yaml`.
    - `align_init_pose.py`: click the two ends (+long-axis end first), nudge the overlay, **Enter saves**. Writes
      the detector file and `model_sphere_radius`. `--live` mode also writes a live `config.yaml`.
    - `cell_mjpeg_bridge.py`: relays the cell's JPEGs to `http://127.0.0.1:8090/camN.mjpg`. Keep `--max-fps`
      below the tracker's rate, or frames queue (about 95 measured) and the tracker lags.
  - `tools/cam1_intrinsics.json`; `tools/cam2_intrinsics.json` is a copy of the teammate's cam2 calibration.

## 6. Results so far
| Setup | Lateral | Depth | Rotation |
|---|---|---|---|
| Synthetic SFP, f = 400, z = 0.08 m, tilt 25 deg (best operating point from a z/tilt sweep) | 0.13 / 0.19 mm std | bias -1.4 mm | 0.4-1.0 deg |
| Isaac Sim SFP, z = 0.08, tilt 25, slow lighting, 120 frames | 0.21 / 0.24 mm std | bias -0.9 mm, std 1.0 | ~1-2.6 deg |
| Fusion estimate from the Isaac numbers: 1 view / 2 opposite views / 3 views | 3σ 1.51 / 0.71 / 0.58 mm | | |
| Fake cell, cam1 model, SFP-sized box at 0.8 m | bias 0.3, std 0.1 mm | bias -5, std 2 mm | ~1 deg |
| Fake cell, cam2 fisheye model, box at 8 cm, live via bridge | within 0.05 mm | within 0.3 mm | |
- Tilt 0 (head-on) is poorly observable in rotation. Depth is the weak axis everywhere. From the start pose, M3T
  converges from 5-10 mm / 5-10 deg errors, and from 28 mm in depth at 0.8 m.
- Frames from one still viewpoint are correlated, so averaging them barely helps; distinct views help.
- **Real cell:** first cam2 run done (10 frames recorded, aligned, tracked, `$WS/cam2_seq1/out/`). Not yet checked:
  the overlays and the frame-to-frame spread of `poses.csv`.

## 7. Known issues and gotchas
- Downloads to Kosma's laptop often don't land where expected; find them with
  `find ~ -name '<name>*' -mmin -30`. Placeholders like `<that path>` get pasted literally.
- Don't paste blocks that include long-running commands (the bridge) together with what follows.
- Qt (opencv-python) toolbar save crash: fixed by using `WINDOW_GUI_NORMAL` and a guarded `waitKey`.
- The SFP plugged into the NIC is mostly hidden. The full SFP mesh then doesn't match; model the occluder or use the
  visible part only. Test with a loose SFP first.
- cam2 at about 1.5 s per frame: live tracking only for a still arm unless the organisers can speed it up.

## 8. Next steps (in order)
1. Check the real cam2 run: overlays and jitter (std over frames). Fix the alignment if the outline is off.
2. Multi-view: record the same SFP from 2-3 wrist poses (log `tcp_pose`), map each pose to base with
   `tool_from_camera`, and fuse. But the hand-eye error (1-2 cm) is too big for 1 mm in the base frame, so prefer
   **relative** measurements (plug and port in the same image) or refine hand-eye.
3. Bodies for the other parts (SC adapter / port B fixture, NIC card + SFP as seen, LC and SC plugs) via
   `prep_meshes.py --map`.
4. Output for the team: plug pose and port pose (and the error between them) in a form P2/P10 (trajectory) can use.
5. Later: B3 keypoint network on Replicator data, TensorRT on the Orin, occluder modelling.
