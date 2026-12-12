# C: the same controller in sim and on the cell, trajectory generation, where compute runs

Research for v3 (real2sim twin), 2026-12-12. Scope: category C of `00-context.md`.
Nothing was sent to the robot or the cell gateway. Local NOVA: read-only GETs only.
Tags: **VERIFIED** = read in code or docs (source given). **ESTIMATE** = my reasoning, not measured.
**UNVERIFIED** = could not confirm.

## Summary (5 bullets)

- **Yes, a `SimCell` with the exact `cell_api.Cell` interface is cheap, because the organisers already wrote most of it.**
  The cell's servo loop (`robot_sdk/servo.py`, `ServoLoop`) is pure Python with no ROS. Their dry-run `FakeCell`
  (`tools/check_api/fake.py`) already has `cell_api.Cell`'s methods and runs that same `ServoLoop` on a toy arm. We swap
  the toy arm for the Isaac Sim UF850 articulation plus a fitted lag model. That gives us the same controller code in
  sim and on the cell (VERIFIED in code).
- **On the UF850 the cell's servo is not "0.1 rad from the arm".** The loop clamps to
  `min(0.1, 0.75 x 2 deg) = 0.026 rad`, runs at **100 Hz** (`SERVO_RATE_HZ`), and caps at **0.5 rad/s and 2 rad/s²**.
  It ends after **1 s idle** and allows a **3 s horizon** (VERIFIED in code). The only part we must *identify* is
  command -> measured (dead time + first-order lag), from `/robot/servo_applied` vs `/robot/state`.
- **Wandelbots NOVA only inspires us; we can't use it.** Our local NOVA 26.6.1 lists 151 robot models from 7 makers
  and **no UFactory** (VERIFIED by GET). It has a real Isaac Sim connector (the NOVA extension), but it is non-NVIDIA
  and cannot drive a UF850 in 1 day. Copy its pattern instead: the same API, and a virtual controller that emulates
  the real controller.
- **NVIDIA trajectory tool for day 1: cuMotion, which ships inside our Isaac Sim 6.0.0.** Its version is
  `cumotion 1.1.0a2` (x86_64, VERIFIED on disk). It needs a UF850 XRDF (sphere model, ~1-2 h with the bundled XRDF
  editor). Fallback with no XRDF: the organisers' own UF850 IK (`robot_sdk/kinematics.py`) for straight-line insertion
  moves. Both feed `cell.servo()` batches. Standalone cuRobo MPC and Isaac Manipulator do not fit in 1 day.
- **Compute: everything live runs on this laptop. Nothing new runs on the Jetson.** Isaac Sim's only supported
  aarch64 system is DGX Spark, so it cannot run on a Jetson (VERIFIED, NVIDIA docs). The cloud (Brev) cannot reach the
  cell's private Wi-Fi address without a relay through the laptop. Use the RTX PRO 6000 box and Brev only offline
  (training, batch rehearsal).

## 1. SimCell: design

### What the code says (VERIFIED, local files)

| Fact | Where |
|---|---|
| `cell_api.Cell` is a thin ZMQ REQ client. Each call opens a socket, sends JSON `{token, command, args}` and parses the reply. The interface is the method list: `state, move_j, move_l, move_c, stop, servo_start, servo, servo_stop, gripper_*, image*, record_*, ...` | `code/cell/forgisx-cell-api/cell_api/client.py`, `protocol.py` |
| The robot node's servo is backend-agnostic. `ServoLoop(backend, ServoSettings, joint_min, joint_max)` interpolates batches linearly, ramps from the current command, caps speed and acceleration, brakes before the last point, keeps the command within `deviation` of the measured joints, and ends on `idle_s`. It only calls `backend.capabilities/read/ready/servo/servo_send`. Imports: `math, threading, time`, `robot_sdk.backend`, `robot_sdk.checks` (yaml), `robot_sdk.kinematics` (numpy). No ROS. | `code/cell/forgisx-december-docs/ros2_ws/src/robot/robot_sdk/robot_sdk/servo.py` |
| `ServoSettings` defaults: `speed_max 0.5 rad/s, acceleration_max 2.0 rad/s², deviation_max 0.1 rad, idle_s 1.0, horizon_s 3.0, points_max 1000`. Same values in `robot_system/config/robot.yaml`. | same, + `robot_system/config/robot.yaml:55` |
| UF850 backend: streaming = `set_servo_angle_j` (mode 1), `SERVO_RATE_HZ = 100`, `servo_max_step = 2 deg` (so the loop's deviation is `min(0.1, 0.75*2 deg) = 0.026 rad`). `move_j` = UFactory `set_servo_angle`, `move_l` = UFactory `set_position`. So **the 850's own controller plans move_j/move_l, including its IK**. Defaults: joint 0.3 rad/s, 0.5 rad/s²; tool 0.05 m/s, 0.25 m/s²; gateway refuses > 1.0 rad/s, > 0.25 m/s. | `robot_sdk/ufactory/backend.py` lines 1-30, 81-132, 197-215 |
| UF850 state: ~237 Hz arriving, published every 8 ms (~125 Hz). | `docs/robot/check-api.md` |
| `FakeCell`: "a client of a fake cell, with cell_api.Cell's methods". Its `Gateway` runs **robot_sdk's own ServoLoop** on a duck backend (`ServoBackend`) whose `Arm` follows each command at once. Toy kinematics. Same refusals word for word (`parse_request`). | `code/cell/forgisx-december-docs/tools/check_api/fake.py` (1556 lines) |
| Shared UF850 kinematics from the URDF: `Chain.from_urdf`, `fk`, `ik` (damped least squares), `pose_joints` (straight-line walk, 2 mm / 1 deg steps). numpy only. The recordings carry the expanded URDF on `/robot_description`. | `robot_sdk/kinematics.py`; guide.md "Getting your episodes" |

### Design

Two ways, same result for the policy code:

- **A (recommended, ~3-5 h): fork `FakeCell` into `SimCell`.** Keep its `Gateway` (protocol checks, refusals,
  `ServoLoop`). Replace `Arm` with an `IsaacArm` that writes joint targets to the Isaac Sim UF850 articulation and
  reads its joints. Replace `tool_pose()` with `Chain.fk` on the UF850 URDF. Set `robot="uf850"`, `rate_hz=100`,
  `servo_max_step=2 deg`, and the cell's joint limits (`cells/UFactory_850_3/joint_limits.yaml`). Policy code then reads
  `cell = SimCell(...) if SIM else Cell(host, os.environ["CELL_TOKEN"])`.
- **B (later): a local "sim gateway"**: a ZMQ REP server on `127.0.0.1:5560` that speaks `cell_api.protocol` and is
  backed by A. Then even the unmodified `cell_api.Cell("127.0.0.1", token)` drives the sim, and other processes and
  languages can use it. This is the closest analogue to NOVA's virtual controller.

Clock: drive `ServoLoop.tick(now, measured)` from **sim time** in a physics callback at 100 Hz. Do not use wall time.
Then rehearsal can run faster than real time and stays deterministic. `ServoLoop(run_thread=False)` exists for this
(its tests do it).

### Pseudocode (~40 lines)

```python
# sim_cell.py: runs in Isaac Sim's python (~/isaac-sim-6.0.0/python.sh); robot_sdk + cell_api on sys.path
from robot_sdk.servo import ServoLoop, ServoSettings, Batch      # the cell's own loop, ROS-free
from robot_sdk.kinematics import Chain
UF850 = dict(rate_hz=100.0, max_step=radians(2.0))                # ufactory/backend.py

class Lag:                         # command -> measured, per joint; FITTED from /robot/servo_applied vs /robot/state
    def __init__(s, delay_s, tau_s, dt): s.buf = deque(maxlen=round(delay_s/dt)+1); s.a = dt/(tau_s+dt); s.y = None
    def step(s, u): s.buf.append(u); x = np.array(s.buf[0]); s.y = x if s.y is None else s.y + s.a*(x - s.y); return s.y

class IsaacArm:                    # the backend duck that ServoLoop drives (as fake.py's ServoBackend)
    servo_max_step = UF850["max_step"]
    def __init__(s, art, chain): s.art, s.chain, s.cmd = art, chain, None
    def capabilities(s): return NS(joint_names=J, servo_rate_hz=UF850["rate_hz"], robot="uf850-sim")
    def read(s): q = s.art.get_joint_positions(); return NS(position=q, tcp_pose=pose_of(s.chain.fk(q) @ TOOL), stamp=sim_t())
    def ready(s): return None
    def servo(s, on): s.cmd = list(s.read().position) if on else None; return Result(True, "")
    def servo_send(s, q): s.cmd = list(q); return Result(True, "")

class SimCell:                     # same method names, arguments, returns and refusals as cell_api.Cell
    def __init__(s, world, art, urdf, lag):
        s.arm, s.lag = IsaacArm(art, Chain.from_urdf(urdf, J)), lag
        s.loop = ServoLoop(s.arm, ServoSettings(), JMIN, JMAX, clock=sim_t)
        world.add_physics_callback("servo", s._tick)             # physics at 200 Hz, servo every 2nd step = 100 Hz
    def _tick(s, dt):
        if s.loop.running and due_100hz():
            out = s.loop.tick(sim_t(), s.arm.read())             # identical code to the Jetson's robot node
            if isinstance(out, str): s.loop.end(out)              # its own end reasons (idle 1 s, limits, ...)
            else: s.arm.servo_send(out)
        if s.arm.cmd is not None: s.arm.art.set_joint_position_targets(s.lag.step(s.arm.cmd))
    def state(s): st = s.arm.read(); return dict(position=st.position, tcp_pose=st.tcp_pose, stamp=st.stamp, mode="ready", moving=...)
    def servo_start(s): return s.loop.start(run_thread=False).message
    def servo(s, times, positions): return check(s.loop.submit(Batch(sim_t(), times, positions, sim_t())))
    def servo_stop(s): return check(s.loop.end("servo_stop"))
    def move_j(s, q, speed=0.3, acceleration=0.5): return s._play(trapezoid_joint(s.state()["position"], q, speed, acceleration))
    def move_l(s, pose, speed=0.05, acceleration=0.25):      # stand-in for UFactory's own IK + planner (set_position)
        q = s.arm.chain.pose_joints(s.state()["position"], TOOL, line(s.state()["tcp_pose"], pose))
        return s._play(time_cartesian(q, speed, acceleration))
    def gripper_move(s, width, force): ...                     # two prismatic fingers; {"width","holding","reached_goal"}

# The mirror loop (rehearse, then replay the SAME batches; lockstep twin for display and the disagreement check)
def run(traj, sim, cell, twin):
    pred = rehearse(sim, traj)                                 # sim time, faster than real; abort on refusal or contact
    if not pred.ok: return pred.reason
    cell.servo_start(); cell.servo([2.0], [cell.state()["position"]]); t0 = time.monotonic()
    while (t := time.monotonic() - t0) < traj.end:
        cell.servo(*traj.window(t + LATENCY, ahead=1.0, step=0.02))   # same windows as in rehearsal
        q = cell.state()["position"]; twin.set_joint_positions(q)        # lockstep display
        if np.max(np.abs(q - pred.at(t))) > 0.01 or pose_disagrees(): cell.servo_stop(); return "resync"
        time.sleep(max(0, t0 + (k := k + 1) * 0.1 - time.monotonic()))
    cell.servo_stop()
```

### Mirror modes, against the servo facts

| Mode | Fit with cell_api | 1-day? |
|---|---|---|
| Lockstep twin (sim copies real joints) | Easy. Poll `state()` at 20-30 Hz (round trip p95 <= 50 ms); set the sim joints. No dynamics needed. | Yes, ~1-2 h once the scene opens. Best demo value. |
| Rehearse-then-replay | Best. The servo takes *timed batches*, so the same batches can go to `SimCell` first, then to `Cell`. The disagreement check compares real joints with the rehearsal's prediction. | Yes, as a partial prototype. |
| Sim-runs-ahead (MPC-like) | Possible. The horizon is <= 3 s and each batch replaces the rest of the last. But it needs fast replanning and an identified lag. | Pitch only. |

## 2. Servo-model parameters to identify, and how

The servo chain has three parts. Only part 3 needs fitting. Parts 1 and 2 are code or config we copy.

| # | Part | Parameters | Source |
|---|---|---|---|
| 1 | Laptop -> gateway | Batch arrival delay; clock offset between the laptop and the cell's `stamp` | Measure: `state()` round trips (NTP-like midpoint gives the offset); time from `cell.servo()` to the first change on `/robot/servo_applied` |
| 2 | ServoLoop (Jetson) | 100 Hz; 0.5 rad/s; 2 rad/s²; deviation 0.026 rad; idle 1 s; horizon 3 s; linear interpolation; ramp from the current command; braking before the last point | **Copy the code** (VERIFIED). CHECK the cell's own `robot.yaml` overrides and `capabilities()["servo_rate_hz"]` (read-only call, when the team is at the cell) |
| 3 | UF850 controller, `set_servo_angle_j` -> measured joints | Per joint: dead time `d` (s); first-order `tau` (s), or 2nd-order `wn`/`zeta`; steady-state offset (gravity, ~0) | **Fit** `/robot/state.position(t)` vs `/robot/servo_applied(t)` |
| 4 | move_j / move_l (UFactory planner) | Profile shape (trapezoid or S-curve), real duration vs speed/acc asked, straight-line error of move_l | Fit from `/robot/state` during recorded moves. Our sim stand-in uses robot_sdk's IK; check it against the recorded `tcp_pose` |
| 5 | State sampling | ~125 Hz published, `age_s` | Measured already (check-api.md) |
| 6 | WSG gripper | Finger speed; time to `reached_goal` | `/gripper/state` vs `/gripper/command` |

Note on "~0.1 s lag": the guide says ~0.1 s, but that is the UR's smoothing. The UF850 backend comment says
`set_servo_angle_j` reaches each target "at once" and the joints trail "~0.15 deg". So on the 850 the lag mostly
comes from part 2's caps and ramp, plus the network. Part 3 may be only ~10-30 ms (ESTIMATE). Measure it.

**How (1-2 h, needs one recorded run at the cell with someone at the e-stop):**
1. `record_start("sysid servo")`, `servo_start()`, then small excitations one joint at a time: a step of 1-2 deg, then
   a chirp of 0.2-2 Hz at ±2 deg (servo_wave.py-style, J6 first, then J5..J1). Also log every batch we send, with the
   laptop's time. `servo_stop()`, `record_stop()`. Add one `move_l` of 5 cm at 0.02 m/s and one `move_j`.
2. Download the episode (gcloud, team key). Read `bag/bag_0.mcap` with `mcap` + `mcap-ros2-support` (guide.md shows the
   code). Match messages by `header.stamp`.
3. Part 3: for each joint, cross-correlate `servo_applied` with `state.position` to get `d`. Then least squares for
   `tau` on the delayed signal (`scipy.optimize.least_squares`). Accept if RMS < 0.1 deg.
4. Validate: replay the logged batches through `SimCell` (with the fitted `Lag`) and compare with the recorded joints.
   Target: RMS < 0.2 deg, max < 0.5 deg (ESTIMATE thresholds). These numbers also set the disagreement monitor's
   threshold.
5. Episodes the team already has (jogging or servo, if any) carry `/robot/servo_applied` too. Fit from them first;
   that needs no new motion.

**Sim side (Isaac Sim drives):** do not try to make PD gains reproduce a dead time; PD cannot do that. Model `d` and
`tau` in Python (the `Lag` class) and give the articulation **stiff** position drives that track their target almost
exactly. Tune those with the bundled `isaacsim.robot_setup.gain_tuner` (step and sine tests, near-critical damping;
VERIFIED installed). Set the drives' max force to the URDF effort limits. The real 850 is a stiff, position-controlled
arm: in contact it does not yield until its collision detection trips, so the sim arm must not be soft either.
`code/sim` currently has `stiffness 1000, damping 50` per degree as first guesses (layout.yaml).

## 3. Wandelbots NOVA findings

| Question | Finding |
|---|---|
| Virtual vs real controller | Same API; only the controller id changes. Docs: "Virtual controllers simulate physical controllers in software", and they execute with idealized motion, ~30 ms round trip vs 100-300 ms for physical ones. An "external joints stream" injects motion from external simulators into virtual controllers (Wandelbots docs, unified controller interface). Locally (VERIFIED, GET): `ur5e-demo-l` has `kind: VirtualController, manufacturer: universalrobots`. Its `virtual-robot-configuration` is a list of recorded request/response pairs of the real UR controller protocol, so the virtual controller **emulates the real controller's protocol**. |
| Same motion planner for both? | Implied by the architecture (planning sits above the controller layer), but not stated outright in the docs I read. UNVERIFIED. |
| UFactory / xArm / 850 support | **No.** Local NOVA 26.6.1 `GET /api/v2/robot-configurations`: 151 models, makers kuka 43, abb 35, yaskawa 30, fanuc 24, universalrobots 10, techman 5, staubli 4. No UFactory (VERIFIED). The 26.6 setup docs list the same 7 makers for physical and virtual controllers. |
| Isaac Sim / Omniverse connector | **Yes**: the "Wandelbots NOVA extension" for Isaac Sim (formerly "Omniservice"). It streams MotionGroup state over WSS, real-time via WebSockets (NVIDIA blog, Wandelbots docs). Compatibility per the docs: Isaac Sim 5.0-5.1 in current docs (from a search summary; the compatibility page itself was not read, UNVERIFIED for 6.0). |
| OpenAPI spec locally | Not found under `/api/v2/openapi*`; `/docs` redirects to `https://docs.wandelbots.io/26.6`. |
| **Verdict** | **Inspiration only, non-NVIDIA.** Not usable for the UF850 within 1 day: no UFactory controller, and a custom controller integration is not possible in a day. Take its pattern into the pitch: one controller API, a virtual controller that emulates the real one, and the simulator injecting the joints. Our `SimCell` + the organisers' `ServoLoop` is exactly that pattern, built with NVIDIA tools. |

## 4. Trajectory generation options

How "A -> B from pose estimates" becomes servo batches (same path for sim and real):
1. Pose estimates (plug in the gripper, port) in the robot base frame -> pre-insert pose = port pose x offset
   (e.g. 10 mm back along the insertion axis) -> insert pose.
2. Free-space approach A -> pre-insert: collision-aware plan (cuMotion `TrajectoryOptimizer.plan_to_task_space_target`
   against the taskboard mesh), or IK + time-optimal profile (`TrajectoryGenerator`).
3. Insertion: a straight line. Densify at 2 mm / 1 deg (`servo.densify`), get IK per point (`Chain.pose_joints`, keeps
   the branch), and time it slowly (e.g. 5 mm/s).
4. Resample at 20 ms. Keep joint speeds <= 0.5 rad/s and accelerations <= 2 rad/s², or the cell slows the batch
   (`_lag` in ServoLoop). Send a 1 s window every 0.1 s with `cell.servo(times, positions)`, dropping points already
   past (the `policy_loop.py` pattern). The first batch holds the arm (`servo([2.0], [q])`). Send exactly the same to
   `SimCell` first.
5. Alternative: `move_l(pose, speed)`. It is simpler, but the 850's own planner owns the timing, so the sim copy is
   approximate. Prefer the servo for mirroring: then we own every target.

| Tool | NVIDIA? | UF850 support | Speed | 1-day? |
|---|---|---|---|---|
| **cuMotion in Isaac Sim 6.0** (`isaacsim.robot_motion.cumotion` 1.3.0, `cumotion 1.1.0a2` wheel; `TrajectoryOptimizer`, `GraphBasedMotionPlanner`, `TrajectoryGenerator`, `RmpFlowController`) | Yes | Ships configs for Franka and UR10 only (VERIFIED on disk). The UF850 needs URDF + XRDF (collision spheres; UR10's XRDF is 138 lines, 38 spheres). The XRDF editor ext is installed. | Not published for this laptop; ESTIMATE 10-50 ms per plan on an A5500 laptop | **Yes, if XRDF in <= 2 h**; otherwise the IK fallback |
| cuRobo standalone (MotionGen, IK, MPC) | Yes (NVlabs) | No UF850 config in the repo (UNVERIFIED that none exists anywhere); needs the URDF + sphere YAML | Docs: mean plan 3.3 ms on an RTX 5090, 20.8 ms on a Jetson AGX Orin (Franka). Older blog: < 100 ms median on AGX Orin. A5500: ESTIMATE 10-30 ms | Risky: install + CUDA build + config. The MPC mode is pitch only |
| Isaac Lab `DifferentialIKController` (pinv/svd/dls) / `OperationalSpaceController` | Yes | Any articulation, including the Isaac Sim `Ufactory/uf850/uf850.usd` asset (listed in the latest Isaac Sim asset docs; not checked on disk) | GPU-batched, sub-ms (ESTIMATE) | No: Isaac Lab is **not installed** here. OSC outputs torques, but the real cell only takes joint positions |
| Isaac Manipulator / Isaac ROS cuMotion | Yes | Tested on UR5e, UR10e, Franka; ROS 2 + Jetson Orin JetPack 6 or x86 | - | No (setup is days) |
| Pink IK (`isaacsim.robot_motion.pink`, installed) | In Isaac Sim, but Pink itself is open source, not NVIDIA's | URDF-based, any arm | fast | Possible fallback |
| robot_sdk `Chain` IK (organisers', numpy DLS) | No | **Yes**, built from the cell's own UF850 URDF; already used by the cell for `servo_pose` | ms | **Yes, ready now**. Same IK as the cell's servo_pose, so sim and real agree |
| UFactory controller `move_l` (`set_position`) | No | Native | - | Already works on the real cell; the sim copy is approximate |

Recommendation: use robot_sdk `Chain` for the insertion line on day 1 (zero setup, identical to the cell). Use cuMotion
`TrajectoryOptimizer` for the collision-aware approach if the XRDF is done by midday. That is the "NVIDIA tool" box
ticked with real use.

## 5. Compute placement

| Where | Isaac Sim? | Link to the cell | Use for |
|---|---|---|---|
| **This laptop** (RTX A5500 16 GB, Isaac Sim 6.0.0, cuMotion) | Yes. 16 GB VRAM is the documented minimum and recommended amount for 6.0 (VERIFIED) | Wi-Fi to 192.168.252.29, ping 3-17 ms; `state()` p95 <= 50 ms | **The live twin, SimCell, rehearsal, cuMotion, pose estimation, the mirror loop** |
| 2x RTX PRO 6000 box | Yes (RTX PRO 6000 Blackwell is the "ideal" GPU in the docs) | Location not known; if remote, internet + VPN (UNVERIFIED) | Offline: training (GR00T), batch rehearsal, domain randomisation. Not in the live loop |
| Brev L40S (cloud) | Yes (has RT cores; headless + livestream) | Internet RTT unknown (ESTIMATE 20-150 ms). It **cannot reach 192.168.252.29** (private Wi-Fi) without a tunnel through the laptop | Offline only: rehearsal batches, RL. Spend the credit there |
| Jetson Orin Nano Super 8 GB (cell gateway) | **No.** "Isaac Sim aarch64 builds are currently only supported on DGX Spark system" (Isaac Sim 6.0.0 requirements). Jetson is not listed | It is the gateway | **Nothing new.** It already runs the gateway, robot node and camera_system (one process at ~98% CPU). Its software is the organisers' (they deploy it). Isaac ROS lists Orin Nano Super for JetPack 6.2, but cuMotion's newer releases list Thor only, and this Jetson is L4T R39 / Ubuntu 24.04 (JetPack match UNVERIFIED). Risk to the servo loop's 100 Hz > benefit |

### Latency budget per tick (laptop-centred; 0.1 s client tick, 1 s batch window)

| Step | Time | Note |
|---|---|---|
| `state()` round trip over Wi-Fi | 10-50 ms | p95 <= 50 ms is check_api's PASS line; ping 3-17 ms |
| Disagreement check + lockstep twin update (set joints, render at ~30 Hz) | 5-30 ms | ESTIMATE; physics at 200 Hz is cheap; rendering dominates |
| Replan (only on events): cuMotion / IK | 5-50 ms | ESTIMATE; not every tick |
| `servo()` round trip | 10-50 ms | the batch's times count from its arrival |
| ServoLoop on the Jetson | 10 ms period | 100 Hz, VERIFIED |
| Arm lag (command -> measured) | 10-100 ms | **to identify** (section 2) |
| **Total, client side** | **~30-130 ms per 100 ms tick** | A 1 s window absorbs a slow tick; at 1 s with no batch the cell stops by itself |
| Pose estimation (cam1 ~15 fps + JPEG over Wi-Fi + model) | 70-200 ms | Runs in its own thread at its own rate; feeds resyncs, never blocks the servo tick |

**Recommendation:** one laptop process (or two: Isaac Sim + the controller) does pose estimation, the twin, `SimCell`
rehearsal and the mirror loop. Keep the servo tick at 10 Hz with a 1 s window. Run the gripper in its own thread (the
guide says so). Keep the Jetson untouched. Use Brev / the RTX PRO 6000 box only for offline work. The pitch line: "the
same controller code (the cell's ServoLoop) runs on the Jetson for the real arm and in Isaac Sim for the twin".

## Risks

- `code/sim/scene.usda` has never been opened in Isaac Sim, and its poses are ESTIMATE. The twin is only as good as
  the calibration (KIT-ADR-005) and the layout measurement. This blocks everything in sim.
- Real-arm lag not yet measured. Without one sysid run, the disagreement threshold is a guess.
- `ServoLoop` and `FakeCell` are the organisers' code at a pinned commit. Import them as-is from the submodule; do not
  edit them. If the cell's `robot.yaml` overrides the servo settings, our copy differs. CHECK via `capabilities()`.
- `move_l` in sim uses robot_sdk IK, not UFactory's. Joint paths may differ near singularities. Use the servo for
  mirrored motions.
- Contact physics (plug into port, ~1 mm tolerance) in PhysX needs SDF colliders; the cable is not modelled. "Physics
  disagreement ~0" holds for the free arm, not for contact.
- cuMotion UF850 XRDF: unknown effort; it may slip past day 1.
- Polling `state()` at 20-30 Hz plus batches plus images from several threads: each call opens a new ZMQ socket. The
  cell allows 32 commands in flight. Fine, but measure.
- Reading the cell's ROS topics directly (DDS or Foxglove `ws://<jetson>:8765`) would give full-rate state, but the
  team rule is "robot access only through cell_api". Ask the organisers before using it.
- Wi-Fi jitter > 1 s stops the servo (safe, but it ends the demo run).

## Sources

Local (read 2026-12-12):
- `code/cell/forgisx-cell-api/cell_api/client.py`, `protocol.py`, `docs/guide.md` (sections "The servo", "Running a policy", "Getting your episodes"), `examples/policy_loop.py`, `examples/servo_wave.py`
- `code/cell/forgisx-december-docs/ros2_ws/src/robot/robot_sdk/robot_sdk/servo.py`, `backend.py`, `kinematics.py`, `ufactory/backend.py`
- `code/cell/forgisx-december-docs/tools/check_api/fake.py`, `tools/ufactory/servo_check.py`, `docs/robot/ufactory-850.md`, `docs/robot/check-api.md`, `cells/UFactory_850_3/*.yaml`, `ros2_ws/src/robot/robot_system/config/robot.yaml`
- `code/sim/README.md`, `code/sim/cable_scene/layout.yaml`, `build_scene.py`
- `~/isaac-sim-6.0.0/exts/isaacsim.robot_motion.cumotion` (extension.toml, `robot_configurations/{franka,ur10}`, impl/*.py), ext list (gain_tuner, xrdf_editor, pink, ros2.bridge)
- Local NOVA (GET only): `/api/v2/system/version` (26.6.1), `/api/v2/cells/cell`, `/api/v2/cells/cell/controllers/*`, `/api/v2/robot-configurations`, `/api/v2/motion-group-models`

Web:
- Isaac Sim 6.0.0 requirements (aarch64 = DGX Spark only; 16 GB VRAM): https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html
- Isaac Sim forum, IGX Thor not supported: https://forums.developer.nvidia.com/t/isaac-sim-6-0-on-igx-thor/372744
- cuMotion robot configuration (URDF + XRDF; franka, ur10): https://docs.isaacsim.omniverse.nvidia.com/6.0.1/cumotion/tutorial_robot_configuration.html
- Isaac Sim manipulator assets (Ufactory/uf850/uf850.usd): https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_robots_manipulator.html
- Gain Tuner: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/robot_setup/ext_isaacsim_robot_setup_gain_tuner.html
- cuRobo benchmarks: https://nvlabs.github.io/curobo/latest/reference/benchmarks.html ; config for a new robot: https://curobo.org/tutorials/1_robot_configuration.html ; blog (<100 ms on AGX Orin): https://developer.nvidia.com/blog/cuda-accelerated-robot-motion-generation-in-milliseconds-with-curobo
- Isaac Lab controllers: https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.controllers.html
- Isaac ROS cuMotion platforms: https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_cumotion/index.html ; Isaac Manipulator: https://nvidia-isaac-ros.github.io/reference_workflows/isaac_manipulator/reference_architecture.html ; Isaac ROS releases: https://nvidia-isaac-ros.github.io/releases/index.html
- UFactory servo mode guide (mode 1, set_servo_angle_j, up to 250 Hz): https://docs.supportarticle.ufactory.cc/support_articles/developer/ufactory-servo-mode-guide.html ; https://help.ufactory.cc/en/articles/3973629-guide-to-use-the-interface-set_servo_cartesian-and-set_servo_anagle_j
- Wandelbots NOVA unified controller interface (virtual vs physical, external joints stream): https://docs.stg.wandelbots.io/nova/26.6/nova-api/core-concepts/unified-controller-interface
- Wandelbots NOVA robots overview (7 makers): https://docs.stg.wandelbots.io/nova/26.6/setup/robots/overview
- Wandelbots Isaac Sim extension: https://docs.wandelbots.com/simulation/introduction ; NVIDIA blog: https://developer.nvidia.com/blog/building-custom-robot-simulations-with-wandelbots-nova-and-nvidia-isaac-sim/
