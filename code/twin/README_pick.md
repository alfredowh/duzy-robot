# Pick plans: cable end from its holder to the pre-insert hover (sim only)

`pick_plan.py` computes, from the team's measured scene (`local-only/sim/team-setup/cable-sim/cable_cell.usda`, read
only), the grasp of each cable end in its holder and a hover in front of its port, in the robot base frame. It then
plans and checks the motion: start, pre-grasp, grasp, close, extraction, hover. It stops at the hover; the insertion
is a separate closed loop. Nothing here connects to the cell. The plans were rehearsed in SimCell only.

```bash
cd code/twin
uv run python pick_plan.py                      # pose table, plans from home() and the real arm's last joints, checks, JSON
uv run python pick_plan.py --rehearse           # ... and play every plan in SimCell (~6 min; no twin mirror)
uv run python pick_plan.py --start q1,q2,q3,q4,q5,q6   # also plan from these joints (rad)
uv run python pick_plan.py --z-source scene     # the scene's table height instead of the calibration's (see "Height")
uv run python pick_plan.py --allow-j5-cross     # quicker plans; J5 may pass 0 inside the joint-space moves
uv run --with usd-core python pick_plan.py      # re-read the USD (otherwise local-only/twin/pick/scene_frames.json)
```

To reuse it from code, call `plan(connector, q_start) -> (traj, gripper_events, segments)` with connector `"sfp"` or
`"sc"`, and `check(connector, traj, events, segments)`. Use `rehearse(...)` to play the plan in SimCell.

Output: `local-only/twin/pick/<sfp|sc>_from_<home|real>[ _j5cross][ _scenez].json`. Each file holds:

- `traj`: `[t, [J1..J6]]`, the format `rehearse_replay.py` uses.
- `gripper`: `gripper_move` width/force events at times where the traj holds still.
- `segments`: the parts to play one by one with `play()`, with the gripper moved between them. This is the way to
  replay on the real arm. `rehearse()` shows it.
- `poses`, `checks` and `sim_rehearsal`.

## Frames

- Base = the URDF `base` link = the USD prim `/World/Cell/UF850/Arm`. Check: the scene's authored arm pose
  `[20.73, -28.93, -73.19, 180, 44.27, 0.73]` deg gives URDF FK = USD link6 relative to the Arm prim, error 0.00004 mm
  and 0.00001 deg. The joint mapping is the identity.
- Base in the scene world: xyz (0.0537, -0.665, 0.030), yaw +90 deg. Base x points to the board (world +Y), base y
  is world -X.
- Tool = the cell's TCP: 0.172 m from the flange (tool.yaml, ruler), at the closed fingertips' ends. The jaws close
  along tool x (= the WSG's slide axis; scene and insert_plugs.py).
- The grasp and plug frames come from the scene's own `Grip` and `Tip` frames and `insert_plugs.py`'s grasp axes.
  The scene's ground-truth sim script extracts and seats both plugs with them (`checks/insertion_check.txt`). The
  fingertip ends go 7 mm past the plug's grip line, as in that script.

## Height: scene vs the camera calibration (2026-12-12)

| | table top, base z |
|---|---|
| scene (mounting face 30 mm above the tabletop) | -0.0300 m |
| calibration PR #6 (`cell04_cameras.yaml`): ChArUco face at -0.04181 m, minus a 3 mm board (ESTIMATE) | -0.0448 m |
| difference | -14.8 mm (-11.8 mm if the ChArUco has no thickness) |

The ChArUco lay on the same white table as the task board (base (0.31, -0.08) is world (0.14, -0.36), inside the
table). A real measurement wins for z, so **the default (`--z-source calib`) lowers every scene-derived pose by
14.8 mm**: the scene is moved down so its tabletop is at -0.0448 m in base. The scene's z would put the fingertips
about 12-15 mm above the grasp line, so the jaws would close on the top of the plug or on air. `--z-source scene`
keeps the scene's z (files `*_scenez.json`). Measure the ChArUco board's thickness (`CHARUCO_THICKNESS_M`).
Only z is corrected. The calibration has no x/y of the task board, so x/y still come from the scene.

## Pose table (TCP in the base frame, default calib z; rpy = fixed X-Y-Z, R = Rz(yaw) Ry(pitch) Rx(roll), deg)

| pose | x m | y m | z m | roll | pitch | yaw |
|---|---|---|---|---|---|---|
| SFP pre-grasp (70 mm back along the holder axis) | 0.5338 | 0.0980 | 0.0654 | -135.0 | 0.0 | -90.0 |
| SFP grasp | 0.5833 | 0.0980 | 0.0159 | -135.0 | 0.0 | -90.0 |
| SFP pre-insert hover, tip 40 mm above Port A (NIC, rear left) | 0.7121 | 0.0921 | 0.2179 | 179.2 | 0.0 | 180.0 |
| SC pre-grasp | 0.5090 | -0.0120 | 0.0432 | -135.0 | 0.0 | -90.0 |
| SC grasp | 0.5585 | -0.0120 | -0.0063 | -135.0 | 0.0 | -90.0 |
| SC pre-insert hover, tip 40 mm above Port B (blue adapter, rear right) | 0.7200 | 0.0100 | 0.0421 | 180.0 | 0.0 | 180.0 |

With `--z-source scene`, every z is 14.8 mm higher (SFP grasp 0.0307, SC grasp 0.0085).

- **Approach**: both holders hold their plug at 45 deg (CAD clamp). "Down to the grasp" is along that axis, base
  direction (0.707, 0, -0.707): forward and down, away from the robot. The extraction is the same line backwards.
  The scene's sim extraction needs 35 mm or more, and we plan 70 mm.
- **Ports**: both mouths face up. The SFP cage is tilted 0.774 deg (CAD), which is the 179.2 deg roll. The hover is
  40 mm along the insertion axis. The joint-space move ends 60 mm above the hover, and a straight 60 mm move down
  the axis reaches it, so the plug comes from straight above.
- **Jaw opening** (CAD mesh, across the jaws):
  - SFP: 12.3 mm at the grip line, 14.8 mm widest over the pads. Open 45 mm, close command 12.8 mm at 20 N.
  - SC duplex: 10.1 mm (body thickness). Open 40 mm, close command 8.1 mm at 10 N.
  - The forces are estimates.
- **Grasp flip**: both 180 deg rotations of the grasp about the tool axis are planned. The one that passes the checks
  and is quicker wins. With the SC grasp flipped, the gripper housing and camera bracket hit the NIC card at the SC
  hover (310 mesh points), so the planner rejects it.

### What is measured and what is estimated

| value | source |
|---|---|
| Base xy on the bench (820 / 405 mm from the table edges) | measured (scene README) |
| Base yaw (exactly 90 deg in the scene) | **ESTIMATE**. 1 deg is about 10 mm at the plugs (0.58 m out) |
| Base height over the table | calibration (ChArUco) used. Scene 30 mm. The ChArUco thickness is an estimate |
| Board on the table (foot, edges) | measured (scene README) |
| Holder centres (62 mm / 172 mm from the left edge, rows) | measured |
| Holder yaw | **ESTIMATE** (scene README) |
| Holder 45 deg opening, plug seat in the clamp | CAD + scene build (`build_scene.py`), not checked at the cell |
| Grip point on the plug, 7 mm pad depth | scene `Grip` frame + insert_plugs.py. **ESTIMATE** for the real fingers |
| Blue adapter (70 mm from the far edge), NIC (CAD placement), mouth frames | measured / CAD |
| TCP 0.172 m | measured (ruler). The scene's WSG has its fingertips at 0.1775 m |
| Gripper hull for the clearance checks | scene WSG 50 + camera bracket, shifted to TCP 0.172 (approximate) |
| Plug widths, gripping force | CAD mesh / **ESTIMATE** |

## Plans and checks (default: calib z, J5 keeps its sign)

The checks are the same for every plan:

- Joint limits (SimCell `limits()` minus 1 deg).
- |J5| along the whole plan.
- Largest step between points. Singularity jumps would make `pose_joints` raise, and none did.
- TCP height over the task-board top.
- Gripper hull and carried plug: their lowest point, and the scene's mesh points (ports, holders, the other plug)
  inside the fingers, the housing or the carried plug's box (+2 mm).
- Peak speeds.
- Then `trajectory.play()` in SimCell (the default lag of 0.05 s dead time + 0.05 s tau), segment by segment.

| plan | time | peak joint | peak TCP (Cartesian) | min abs J5 | TCP min over board | hull min over board | mesh hits | SimCell max err (raw / at 0.1 s lag) | final |
|---|---|---|---|---|---|---|---|---|---|
| SFP from home | 85.8 s | 0.135 rad/s | 18 mm/s | 0.793 | 48.7 mm | 38.1 mm | 0 | 0.0158 / 0.0024 rad | 0.0 |
| SFP from real | 60.0 s | 0.135 | 18 mm/s | 0.422 (start) | 48.7 mm | 38.1 mm | 0 | 0.0158 / 0.0025 | 0.0 |
| SC from home | 90.8 s | 0.135 | 18 mm/s | 0.653 | 26.5 mm | 15.9 mm | 0 | 0.0158 / 0.0023 | 0.0 |
| SC from real | 94.1 s | 0.135 | 18 mm/s | 0.422 (start) | 26.5 mm | 15.9 mm | 0 | 0.0159 / 0.0024 | 0.0 |

- All plans PASS:
  - Joint limits OK.
  - The largest step between points is 0.0067 rad.
  - The TCP never goes below the board top, not even at the grasp. Its lowest point is the grasp.
  - The lowest point of the carried plug is 70-78 mm above the table.
- The SimCell error is the 0.1 s lag at 0.135 rad/s. At the right lag it is 0.0025 rad. The arm ends exactly on the
  plan.
- The real start `[0.002, -0.287, -0.196, -3.43, -0.422, 1.763]` puts the TCP at base (0.30, 0.03, 0.053). That is
  in front of the board, about 98 mm over the table.
- Joints, from the real start, SFP (in the JSON):
  - pre-grasp `[0.274, -0.62, -0.586, -2.876, -0.818, 1.583]`
  - grasp `[0.241, -0.806, -0.756, -2.911, -0.834, 1.587]`
  - hover `[0.124, -0.838, -1.743, 0.017, -0.904, 0.113]`
- **J5 sign**:
  - Between the 45 deg grasp and the vertical hover, the tool axis crosses the forearm's direction. In one wrist
    family, J5 passes 0 on the way.
  - Keeping J5's sign (the default) costs a ~pi roll of J4 (with J6), done in the joint-space move while carrying
    the plug: J4 from -2.9 to 0.0.
  - `--allow-j5-cross` avoids the roll: SFP 59.9 / 48.1 s, SC 59.4 / 77.3 s from home / real. Its Cartesian parts
    keep |J5| > 0.65, and J5 passes 0 only inside joint interpolation (no IK there). Those plans pass the same
    clearance checks.
- J4 and J6 stay within +-229 deg (`J46_MAX`).

## What to check at the cell before a real replay

1. **Jog the TCP to each grasp pose once** (gripper open, slowly, someone at the e-stop): first the pre-grasp, then
   step along the holder axis to the grasp. Compare the fingertips with the plug's grip line, and note the offset in
   x/y/z. The main unknowns are the base yaw, the holder yaw and position, and the table height. Then measure
   `CHARUCO_THICKNESS_M`, or replace the z correction with the jogged one.
2. Check that the jaw axis (tool x) goes across the SFP's 14.8 mm width and across the SC body's 10.1 mm thickness
   (not the 25 mm duplex width), and that the open fingers clear the holder clamps.
3. Check the hovers against the ports by jogging with the plug in hand, or with the camera.
4. Check the gripping force and the close width: the plug must not slip when it comes out of the clamp.
5. The real replay is the same as `rehearse()`: per segment `play(cell, part, monitor=joint_band_monitor(...))`,
   then `gripper_move` between segments. Replay only from the start the plan was made from. Re-plan with
   `--start <the arm's joints>` otherwise. Get a human confirmation first.

## Known limits

- The collision check is approximate:
  - Box hulls for the gripper, its fingers and the carried plug.
  - Mesh vertices only, not edges.
  - No arm links (only the gripper and the carried plug are checked).
  - No cable.
  - The cable joins both plugs, so the second plug's extraction may drag on it.
- The plug is assumed rigid in the jaws. Any slip at the grasp moves the hover by the same amount. The closed
  insertion loop must correct it.
- Plans assume both plugs parked. The second plug's plan must start from where the first insertion ends
  (`plan(connector, q_now)`).
