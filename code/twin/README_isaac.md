# Isaac twin: the UF850 cell in Isaac Sim, driven over UDP

`isaac_twin.py` opens the team's measured cell (`local-only/sim/team-setup/cable-sim/cable_cell.usda`) headless in
Isaac Sim 6.0.0. It moves the simulated UF850 to the joint angles that arrive on UDP, renders one camera and serves
the newest frame as MJPEG. The scene files are only read. All edits go to the session layer: the ghost arm,
CPU dynamics, and synced objects. The twin never talks to the robot or the cell.

## Run

```bash
# check first: only one Isaac Sim process at a time on this 16 GB GPU
pgrep -fa "[k]it/python/bin/python3"

~/isaac-sim-6.0.0/python.sh code/twin/isaac_twin.py                 # live: UDP in, kinematic arm, 4 fps
~/isaac-sim-6.0.0/python.sh code/twin/isaac_twin.py --demo          # no UDP: slow sweep around home + lagging ghost
~/isaac-sim-6.0.0/python.sh code/twin/isaac_twin.py --check-fk      # compare twin FK with the cell URDF, then quit
python3 code/twin/send_test_pose.py --ghost                         # 4 test poses, 4 s each (any Python 3)
~/isaac-sim-6.0.0/python.sh code/twin/bench_prims.py                # object-update benchmark (about 9 min)
```

Startup takes about 30-40 s (Kit boot, scene load, renderer warm-up). After that, the twin prints `mode: ...` and a
stats line every second. View the stream at http://127.0.0.1:8080/ (page), `/stream` (MJPEG), `/frame.jpg`
(newest JPEG) or `/stats` (the stats line as JSON). The newest frame is also written to
`local-only/sim/twin/frame.jpg` (tmp file + rename).

| Flag | Default | Meaning |
|---|---|---|
| `--cam PRIM` | `/World/Cell/CellView` | camera to render; others: `/World/Cell/CameraPost/Camera/RGB` (post), `/World/Cell/UF850/WSG50/WristCamera/RGB` (wrist) |
| `--fps` | 4 | render rate |
| `--res WxH` | 800x600 | render size |
| `--drive` | off | drive position targets + real-time physics (default: kinematic teleport) |
| `--physics-hz` | 240 (kinematic), 60 (drive) | physics step rate |
| `--kin-steps` | 1 | kinematic: physics steps per rendered frame |
| `--subframes` | 2 | RTX subframes per render (1 is faster but leaves more motion trails after big jumps) |
| `--gpu-dynamics` | off | keep the scene's GPU dynamics (CPU is faster for this 42-body scene) |
| `--no-ghost` | off | do not add the ghost arm |
| `--demo` | off | no UDP; sine sweep around home, gripper 20-80 mm, ghost lags 0.6 s |
| `--udp`, `--http` | `127.0.0.1:5570`, `127.0.0.1:8080` | input / output addresses (`--http ''` turns HTTP off) |
| `--seconds N`, `--snap SEC=NAME` | 0, none | quit after N s; save a copy of the frame at SEC as `local-only/sim/twin/NAME` |
| `--gui` | off | Isaac window (debug) |

## Message format (UDP JSON, one object per datagram)

```json
{"t": 1765560000.12,
 "leader":  [q1, q2, q3, q4, q5, q6],
 "ghost":   [q1, q2, q3, q4, q5, q6],
 "gripper": 0.044,
 "objects": {"/World/Station/Baseplate/ParkedSC": [x, y, z, qx, qy, qz, qw]}}
```

- Every field is optional. A missing or null field keeps its last value. Each field keeps its own newest value, so
  SimCell can send `{"t","leader","gripper"}` and the ghost streamer can send `{"t","ghost"}` independently.
  The twin drains the socket every loop, and only the newest value of each field counts.
- `leader`: radians, cell joint order joint1..joint6 (= URDF J1..J6). This drives the white twin arm.
  Values are clipped to the joint limits.
- `ghost`: the real arm's measured joints, same order. This drives the translucent cyan second UF850. The ghost has
  no gripper, no colliders and no gravity.
- `gripper`: jaw opening in metres (0-0.11). The twin sets LeftSlide = -w/2 and RightSlide = +w/2. The slides are
  DOFs of the arm articulation.
- `objects`: world frame, metres, quaternion xyzw. Each prim is moved by a per-prim USD xformOp write. A rigid body
  becomes kinematic the first time it is synced, so it holds the pose and pulls the cable instead of fighting it.
  Prims with `resetXformStack` (the plugs) are handled. An unknown path is logged and skipped.
- `t`: sender time. When it is epoch time, the message age is `now - t`; otherwise it is the receive age.

## Joint mapping (checked)

Articulation root: `/World/Cell/UF850/Arm/root_joint`. Twin DOF order: `joint1..joint6, LeftSlide, RightSlide`.
Links: `world, link1..link6, WSG50, LeftJaw, RightJaw`. Revolute joints are at `/World/Cell/UF850/Arm/joints/jointN`.

| cell / twin | URDF | limits in the USD asset (deg) | URDF limits (rad) |
|---|---|---|---|
| joint1 | J1 | -360 .. 360 | -6.283 .. 6.283 |
| joint2 | J2 | -132 .. 132 | -2.304 .. 2.304 |
| joint3 | J3 | -242 .. 3.5 | -4.224 .. 0.061 |
| joint4 | J4 | -360 .. 360 | -6.283 .. 6.283 |
| joint5 | J5 | -124 .. 124 | -2.164 .. 2.164 |
| joint6 | J6 | -360 .. 360 | -6.283 .. 6.283 |

The mapping is the identity: same order, same zero, same sign, radians. `--check-fk` sets 6 poses (home and 5
random poses within ±0.6 rad of it) and compares the twin's link6 pose, relative to its base link, with FK from
`code/cell/forgisx-december-docs/.../uf850.urdf`. The worst error is 0.05 mm and 0.01 deg.
Home pose (the scene's authored joint state): `[0.3618, -0.5049, -1.2774, 3.1416, 0.7727, 0.0127]` rad.
Initial jaw opening: 44 mm.

## Measured timings (RTX A5500 Laptop 16 GB, i9-12950HX)

Twin, kinematic (default), 800x600, 4 fps, CellView, ghost on (logs in `local-only/sim/twin/logs/`):

| item | value |
|---|---|
| physics step (CPU dynamics, USD write-back) | 13-17 ms; one step per rendered frame |
| render (`rep.orchestrator.step`, 2 subframes) | 55-95 ms |
| JPEG encode + atomic file write | 13-30 ms |
| achieved render rate | 4 fps (steady) |
| leader age when applied to a rendered frame | 7-12 ms (sender at 30 Hz) |
| leader age at the moment the stats line prints | about 100 ms (the loop is blocked while rendering) |
| apply joints (tensors API) | 0.5-1 ms |

`--drive --demo` (60 Hz physics): about 15 ms/step, so only about 45 of 60 steps/s. Physics runs at about 0.75x
real time, and the twin drops what it cannot catch up (lag capped at 0.1 s). The arm follows the targets. For
real time, use `--physics-hz 30`, or keep the kinematic default.

Physics probes for the whole scene (42 rigid bodies, 30-link cable, the scene's 240 Hz):
GPU dynamics 17 ms/step; CPU 14 ms/step; CPU without USD write-back 4.7 ms/step (4.0 ms without CCD).
Real-time 240 Hz physics is out of reach on this laptop. That is why kinematic mode steps physics only before a
render.

### Object update benchmark (`bench_prims.py`)

Each run lasts 30 s. Each tick gives every target a new world pose (1 cm circle plus a yaw of ±0.3 rad), then runs
one physics step (1/240 s, CPU, USD write-back on). The targets are the two plugs (made kinematic) plus kinematic
3 cm boxes, N = 1, 5, 10, 20. The last column checks whether the last commanded pose landed. The raw data is in
`local-only/sim/twin/bench_prims.json` and the log in `logs/bench.log`.

| method | N | update ms (mean) | update ms p95 | ms per prim | physics step ms | last pose err mm |
|---|---|---|---|---|---|---|
| usd (per-prim Set) | 1 | 1.13 | 1.55 | 1.13 | 10.5 | 0.0 |
| usd | 5 | 3.72 | 5.00 | 0.74 | 10.8 | 0.0 |
| usd | 10 | 6.60 | 8.62 | 0.66 | 11.0 | 0.0 |
| usd | 20 | 12.31 | 16.48 | 0.62 | 11.4 | 0.0 |
| usd_block (one Sdf.ChangeBlock) | 1 | 0.80 | 1.03 | 0.80 | 10.3 | 0.0 |
| usd_block | 5 | 1.30 | 1.66 | 0.26 | 10.7 | 0.0 |
| usd_block | 10 | 1.86 | 2.46 | 0.19 | 10.9 | 0.0 |
| usd_block | 20 | 2.95 | 3.73 | 0.15 | 11.2 | 0.0 |
| tensors (RigidBodyView.set_kinematic_targets) | 1 | 0.19 | 0.25 | 0.19 | 10.1 | 0.0 |
| tensors | 5 | 0.18 | 0.23 | 0.036 | 10.2 | 0.0 |
| tensors | 10 | 0.18 | 0.25 | 0.018 | 10.3 | 0.0 |
| tensors | 20 | 0.17 | 0.21 | 0.008 | 10.1 | 0.0 |
| usdrt (XformPrim, Fabric) | 1-20 | 1.08-2.11 | 1.43-2.73 | 1.08-0.11 | 10.4-11.3 | wrong (72-182 m) |

Findings:
- The physics step (about 10-11 ms) dominates every method. Rendering (about 60-90 ms) dominates the frame.
  Object updates are cheap compared with both.
- Per-prim USD writes cost about 0.6 ms per prim (12 ms for 20 prims). One `Sdf.ChangeBlock` around them cuts this
  to 3 ms for 20 prims. Batched tensors are flat at about 0.2 ms for any N.
- The usdrt/Fabric path wrote the poses, but the read-back is about 72-182 m off. It is render-only, and it probably
  conflicts with the PhysX USD write-back or with `resetXformStack` on the plugs. Do not use it.
- Recommendation: per-prim USD (the current `objects` code) is fine at 4 fps for the ~2-7 objects we have (under
  5 ms). If many objects are synced every tick, switch to one tensors `RigidBodyView` over the synced kinematic
  bodies (`set_kinematic_targets`, one call, about 0.2 ms).

## What did not work / known limits

- `app.update()` alone leaves the replicator `rgb` annotator empty here. Only `rep.orchestrator.step(delta_time=0,
  pause_timeline=True)` fills it, and that costs most of the render time.
- `omni.physx.fabric` (physics writes to Fabric instead of USD, which would save about 9 ms/step) hung for more
  than 300 s in a probe. I dropped it; physics writes to USD.
- The scene's GPU dynamics is slower than CPU for this small scene. The twin switches to CPU in the session layer.
- The NVIDIA UF850 asset's link `visuals` and `collisions` are instanceable, so session edits inside them are not
  possible. For the ghost, the twin deactivates the `collisions` instances and un-instances the `visuals` to bind the
  translucent material. Before this fix, the ghost was invisible.
- Teleporting a dynamic plug that is chained to the 30-link cable made the chain explode and disturbed the arm
  read-back. Synced bodies are now made kinematic. Teleporting a plug far from its holder still stretches the cable
  (by design).
- Large jumps between frames leave RTX temporal trails for one frame. `--subframes 4` reduces them at a higher
  render cost.
- In kinematic mode, physics advances only `--kin-steps` x 1/240 s per rendered frame. Free bodies (the cable)
  therefore move in slow motion. That is fine for a twin whose objects come from `objects` messages. Use `--drive`
  or a higher `--kin-steps` if the cable must react in real time.
- The ghost shows the arm only (the asset's gripper variant is `None`).
- The UDP socket does not set SO_REUSEADDR, so a second twin on the same port fails at start instead of silently
  taking the datagrams.
