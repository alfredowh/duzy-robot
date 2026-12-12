# code/sim/viewer - local 3D viewer of cell 04 (C02 cable insertion)

Session sim-world, 2026-12-12 (KIT-ADR-009). A three.js page (three@0.160.0 from jsdelivr, OrbitControls, GLTFLoader) that
shows the world model of `../world/cell04_world.yaml` and plays the reference program (`../world/trajectories/pullplace_ref.json`).
Nothing here moves the robot. World frame of the page = robot base (the cell_api `tcp_pose` frame), metres, z up.

## Build and serve

```bash
cd TASK-realization/code/sim/viewer
~/venvs/cad/bin/python build_viewer.py      # assets/*.glb (about 2 MB) + scene.json; needs ~/venvs/sim for yaml/pxr (called itself)
./serve.sh                                  # http://127.0.0.1:8099/index.html, opens the browser
~/.claude/tools/playwright-stack/.venv/bin/python shot.py "http://127.0.0.1:8099/index.html?t=216" screenshot.png   # headless check (system Chrome)
```

URL parameters: `?view=iso|top|side|front|cam1`, `?t=<seconds of play time>`.
The UF850 STL path in `build_viewer.py` (`URDF_MESH`) points at the organisers' `cell_description` checkout in the session scratchpad; change it if that moved.
Meshes are decimated by vertex clustering (budget `--target-tris`, default 12000 per connector part); textures are reduced to one colour per part.

## What is shown

UF850 links (organisers' visual STL, posed by forward kinematics of J1..J6), WSG50 (housing and two jaws, width from the recorded gripper width),
table, robot bench, camera post, task board, cable-end holders, NIC card (port A), blue SC adapter (port B), SFP and SC plugs, both cameras as frustums
(cam1 fixed, cam2 on the flange), world axes and frame axes with labels, the TCP path of the reference program (green line) and 20 key poses (orange dots, labelled).
Controls: J1..J6 sliders, a time slider with play (1x to 10x), HOME, a key-pose list (jumps to its time), views Iso/Top/Side/Front/Camera 1, toggles.
The SFP plug follows the TCP between the grasp (gripper closes, play time 161 s) and the release after the insert (376 s); before it is parked, after it stays in port A.

Live mode: `set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a; ~/venvs/cell/bin/python live_state.py` writes `live.json` at 2 Hz (read-only `state()` and
`gripper_state()`); tick "live" in the page to drive the model from it. The page shows mode and the age of the data.

## Accuracy notes (details in ../world/README.md)

- Robot base in the board frame: xy about 5 mm, yaw 2.7 deg (medium). **z is an assumption** (low). The viewer uses the real-cell fit (`frames.board`), not `sim_base_in_board`.
- FK uses the nominal URDF; against the controller TCP it is off by 6.5 mm on average (max 13 mm). Path and arm come from the same FK, so they agree with each other, but the arm may sit a few mm off the board.
- Board, ports A/B, SC holder: medium (CAD placement from Michal's scene, SC holder confirmed 1.8 mm). SFP holder and SFP plug: real position from cam1 (medium), Michal's model is 46 mm off.
- SC plug, SC grip, cam2 (mount and fisheye): low, estimates. cam1 intrinsics are nominal (fx 1365 px), height scales with fx.
- Table (1430 x 700 mm), bench and post are Michal's estimates (low); the bench is placed from our fitted base. Table top is at the board's bottom plane; the base z mismatch is visible as the bench floating over the table level.
- The cable is not drawn.
