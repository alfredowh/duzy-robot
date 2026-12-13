# code/sim/world - world model of cell 04 and the reference program in it (C02)

Session sim-world, 2026-12-12. This folder puts the real cell 04 (UFactory_850_3, WSG 50, cam1 top, cam2 on the gripper)
and Michal's Isaac Sim scene (`local-only/team-repo/cable-sim/`, branch `feature/cable-insertion-sim`) into one set of
frames. It also converts the reference program (`programs/pullplace-reference`, teach run 5) into trajectories
expressed relative to the port, the holder and the board, so a detected board or port pose can re-target the program.
Nothing here moves the robot. The only cell call is one optional read-only `state()` (`fit_world.py --live`).

| File | What it is |
|---|---|
| `cell04_world.yaml` | The world model. Frames in metres with `parent`, `xyz`, `quat_xyzw`, `source` and `confidence`: base, board (= Michal's `/World`), table, port_a (NIC SFP cage), port_b (blue SC adapter), holder_sfp, holder_sc, sfp_grip_parked, sc_grip_parked, cam1, cam2. It also holds the robot TCP offset, our real home (joints) and guessed camera intrinsics. Written by `fit_world.py`. |
| `world.py` | Loader: `World.load()`, `T(a, b)`, `fk_tcp(q)`, `project(cam, p)`, `retarget(T_anchor_tcp, anchor, T_base_anchor_detected)`. |
| `fit_world.py` | Fits the model from recorded data and writes the yaml and `checks/fit_report.json` plus the overlay images. |
| `make_trajectories.py` | Writes `trajectories/pullplace_ref.json`: key poses and a 10 Hz trajectory, with joints, TCP in base, and TCP in the stage's anchor frame. Standstills are cut to 1 s, so 1337 s of teaching plays in 426 s. |
| `write_usd_layer.py` | Writes `trajectories/pullplace_ref.usda`. This layer sublayers Michal's `cable_cell.usda` without changing his files. It moves the UF850 base to our fitted pose, sets the joint drives and joint states to our home, time-samples the six links, the WSG50 and both jaws (recorded width), and adds markers under `/World/SimWorld` (anchor axes and key-pose TCPs). |
| `plot_checks.py`, `checks/` | Check plots: TCP path over the board (top view), FK against the controller TCP, key-pose TCPs projected into their own cam1 frames, and the board model drawn over cam1. |
| `test_world.py` | Unit tests (6, pass): frame composition, grasp contact, home FK, projection, re-targeting, USD link6 against FK. |

Rebuild (venv `~/venvs/sim`: usd-core, numpy, scipy, opencv-contrib, matplotlib, pyyaml, pytest):

```bash
cd TASK-realization
~/venvs/sim/bin/python code/sim/world/fit_world.py            # [--fx 1365] [--live]  (first fit only: it overwrites the calibration's camera entries)
~/venvs/sim/bin/python code/sim/world/refit_board_z.py --table-z -0.0418 --source "..."   # measured table plane; keeps the calibration frames
~/venvs/sim/bin/python code/sim/world/make_trajectories.py
~/venvs/sim/bin/python code/sim/world/write_usd_layer.py --cell-usda local-only/team-repo/cable-sim/cable_cell.usda
~/venvs/sim/bin/python code/sim/world/plot_checks.py
cd code/sim/world && ~/venvs/sim/bin/python -m pytest -q test_world.py
```

Isaac Sim, on Brev: open `trajectories/pullplace_ref.usda` with the cable-sim checkout at
`TASK-realization/local-only/team-repo/cable-sim/`. Move through the timeline at 10 fps for the kinematic playback.
Do not press Play: once physics runs, it overrides the time samples. The cell starts from our home.

## Method (most constrained first)

1. **TCP offset and FK check.** The URDF FK of the recorded joints is compared with the controller TCP over 5382 static
   samples. Result: TCP = flange + 0.1740 m along the flange z axis.
2. **cam1 relative to the board.** Sub-pixel line fits of the four edges of the black task board in frame 02 (no arm in
   view) give its corners. PnP then uses the CAD size (212.5 x 250 mm, top face at 12 mm) with fx = 1365 px nominal
   (8 mm lens, 5.86 um pixels; no calibration exists).
3. **Real SFP holder.** The holder disc pixel is intersected with the plane at the SC holder's height. That height comes
   from the SC holder, which agrees with Michal's model to within 1.8 mm.
4. **Robot base relative to the board.** A least-squares fit uses two taught contacts. The grasp1 TCP is the SFP plug
   grip point in the real holder. The lin_insert_deep TCP is the port A mouth plus the plug axis times (grip-to-tip
   minus depth). Fitted: x, y, z, yaw and depth. The base is assumed level.
5. **Closure check.** Every key-pose TCP is projected into its own cam1 frame (`checks/cam1_keypose_projection.jpg`).

## Results and measured errors (2026-12-12)

| Quantity | Value | Error / confidence |
|---|---|---|
| TCP offset | flange + (0, 0, 0.1740) m | FK (nominal URDF) vs controller TCP on static samples: mean 6.5 mm, p95 ~12 mm, max 13.2 mm. Orientation error mean 1.1 deg, max 2.3 deg. The controller likely applies a factory kinematic calibration that the URDF does not have. |
| NVIDIA UF850 USD chain vs URDF | identical | 0.000 mm and 0.000 deg over 203 trajectory samples (joint zeros and signs agree) |
| cam1 in board frame | (0.095, 0.092, 0.847) m, tilt 15.4 deg | 4-corner PnP reprojection 0.4 px. The height scales with fx: 0.811 m at fx 1300, 0.866 m at fx 1400. Michal's model: (0.090, 0.034, 0.870). Confidence medium. |
| ChArUco on the table (5x7, DICT_4X4_50) | 4 of 17 markers decoded (blurred), 24 corners refined, 0.29 px | The squares measure 28.2 mm against the board CAD; the nominal is 30 mm. The ratio does not depend on fx. It matches a "fit to page" print (30 x 0.945 = 28.35 mm, the organisers' note on their small board). A ruler confirms the print scale. **fx itself stays open**: it needs a cam1 calibration, or jaw-tip pixels at several heights (the robot is the metric ruler). |
| Michal's ports vs cam1 | port A on the upper NIC cage, port B on the blue adapter | about 7 px, about 4 mm, judged by eye in `checks/cam1_board_model_overlay.jpg` |
| SC holder | Michal's position confirmed | 1.8 mm |
| SFP holder | real (-0.028, -0.096) m; Michal (-0.044, -0.053) | **46 mm off in Michal's model**: on the real board it sits in the lower row, next to the SC holder |
| Robot base in board frame (real cell, controller TCP) | (-0.018, -0.677, +0.042) m, yaw 82.7 deg | z (table plane -0.0418 m in base) is MEASURED by the camera calibration (ChArUco on the table, KIT-ADR-011; organisers' file -0.039). x, y and yaw were refitted with z fixed (`refit_board_z.py`): they moved by 0.4 / -6.9 mm and -0.4 deg. 1-sigma 5 mm in x and y, 3 deg in yaw. Residual 6 mm (x and z at the grasp): the parked plug pose in Michal's model does not quite fit BB's grip. With this z the taught TCP heights read: grasp 46.7 mm above the table, insert TCP 25.5 mm above the port A mouth, so the grip slide on the plug plus the SFP depth is 23 mm (the old z = -0.061 gave an implausible 4 mm). |
| Robot base for the simulation (`robot.sim_base_in_board`) | (+0.031, -0.675, +0.042) m, yaw 86.5 deg | Fitted on nominal FK(q) + offset with the same z, because the NVIDIA asset has no factory kinematic calibration. Used only by the USD layer. In the sim the gripper lands 1.1 mm from the real grasp contact and 3.2 mm from the real insert contact. With the real-cell base it would miss the holder by about 12 mm. It differs from the real-cell fit by 49 mm and 3.9 deg: the FK error at the contacts is levered over 0.7 m. |
| vs Michal's base | his (0.054, -0.665, 0.030), yaw 90 deg | Real-cell fit: **x -72 mm, y -12 mm, z +12 mm (base mount 41.8 mm above the tabletop, not 30 mm), yaw -7.3 deg**. Michal's own note says the base yaw is an estimate. |
| Closure in cam1 (poses not used in the fit) | TCP on the jaw tips and plug in all 20 key frames | By eye: about 5-8 mm near the board. lin_retreat, 30 cm off the board: about 30 px, about 14 mm. |
| Trajectory playback | joint-interpolated TCP vs controller TCP | mean 6.5 mm (FK model). Up to 24 mm inside recording gaps, where Wi-Fi sampling dropped to 0.2 Hz. |

Not measured, and to be done next. Each costs minutes:

- A ruler on one ChArUco square confirms the print scale (28.2 mm expected).
- Jaw-tip pixels in about 6 cam1 frames at different heights would give a numeric closure residual and an fx estimate.
- A real cam1 calibration. `cell.calibrate` moves the arm and saving it changes the calibration for every team, so it
  needs the organisers.
- A second taught contact on port B, or a TCP touch on a board corner, would make the board pose over-determined.
- The cam2 mount and lens (fisheye, never calibrated) are only Michal's estimate (confidence low).

## Frames and conventions

- Root `base` = the frame of the cell_api `tcp_pose`. The board frame equals Michal's `/World`: origin at the centre of
  the board's bottom face, +X from the NIC rail to the SC rail, +Y towards the foot profile and camera post, z up.
- Cameras use OpenCV axes (z forward, y down). USD cameras look down -Z: `USD_TO_CV = diag(1, -1, -1)`.
- Stage anchors in the trajectory: `base` (start, home, retreat), `board` (transfers), `sfp_grip_parked` (approach,
  grasp, pull-out), `port_a` (pre-insert ... release). Re-target with
  `World.retarget(T_anchor_tcp, anchor, T_base_anchor_detected)`.
- The re-targeted poses are TCP poses. **Send them to the cell as TCP poses** (cell_api `move_l` / `servo_pose`): the
  controller has its own calibrated kinematics. IK on our nominal URDF would add the 6-13 mm FK error, against an
  insertion window of about 2 mm.
- Two base poses: the frame `board` (real cell, controller TCP) is for the cameras, the cell and re-targeting.
  `robot.sim_base_in_board` (nominal FK) is only for the USD layer.

## For Michal's scene (cable_cell.usda, /World = board frame)

Measured values to put into `build_cell.py`, all in his `/World` frame (metres). Our layer `trajectories/pullplace_ref.usda`
already applies them without editing his files.

- Robot base: `base_position = (-0.018, -0.677, 0.042)`, yaw 82.7 deg (his: (0.054, -0.665, 0.030), yaw 90).
  The mount face is **41.8 mm** above the tabletop, not 30 mm (camera calibration ChArUco plane, KIT-ADR-011).
- For kinematic replay of our recorded joints on the NVIDIA UF850 asset (no factory calibration), use the sim base:
  (0.031, -0.675, 0.042), yaw 86.5 deg.
- SFP holder: centre (-0.028, -0.096) instead of (-0.044, -0.053). On the real board it is in the lower row, next to
  the SC holder.
- Ports A and B and the SC holder: his values agree with cam1 to within about 2-4 mm.
