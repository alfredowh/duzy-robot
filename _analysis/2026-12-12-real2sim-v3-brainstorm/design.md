# v3: a real-time real2sim twin, the real arm mirrors the sim (design)

Date: 2026-12-12. Status: PROPOSED (alfredo + Claude; the team agrees it). Decision record: KIT-ADR-006.
Companion plan: `_plans/2026-12-12-cable-insertion-work-packages/` (P15 demo UI, P16 v3 twin).
Research: [research/](research/) (A twin and mirror modes, B perception and disagreement, C same controller and compute;
context in `research/00-context.md`). Pitch: 2026-12-13 17:00. v3 is pitch + partial prototype; v2 is the demo that must work.

## 1. The versions

| | What it adds | Who | State |
|---|---|---|---|
| v1 | take out + move scripted, insertion as a closed loop (estimate pose -> trajectory -> error) | team | active |
| v2 | no scripted reach: 6-DoF poses of plug and hole -> trajectory A -> B from the poses | Kosma (pose) | **design pending: wait for Kosma** |
| v3 | a live Isaac Sim twin kept in sync with the cell; the motion is rehearsed in sim and the real arm replays it; a monitor resyncs or stops on disagreement | alfredo, Michael | this doc |
| v4 | v2 + v3: v2's poses resync the twin and form a disagreement channel; v2's trajectory is the twin's policy | later | open until v2 is known |

v4 stays open on purpose: nothing below assumes how v2's estimator works, only the interface in section 5.

## 1b. The v3 case: the pick, not the plug-in (alfredo, 2026-12-12: "the easier is the one we should try")

v3 mirrors **pick -> lift -> move to the hover pose above the socket**. The plug-in itself (the last millimetres) stays
with v1/v2's closed loop. Why the pick is easier for a twin:
- free-space motion: sim and real should agree to ~0 (minus the fitted lag), so the monitor gets clean signals;
- millimetre tolerance, which cam1 (~0.7 mm per pixel) supports; the plug-in needs < 1 mm;
- the grasp is not simulated: on gripper close the twin fixes the plug to the gripper;
- insertion contact (latch, friction) will not match PhysX SDF contact, so a "gap ~0" check would raise false alarms.
The plug-in under the twin is a v4 stretch (twin watches, does not lead).

## 2. The loop (mirror mode: rehearse, then replay, the twin watches)

```
        +---------------- resync (pose update / replan) ----------------+
        v                                                                |
  [1 sync] --> [2 plan + rehearse in sim] --> [3 replay on the real arm] --> [4 monitor] --> done
  state() +       cuMotion / UF850 IK,          the same servo batches        L0 125 Hz: joints, effort
  object poses    SDF contact check             via cell_api.servo()          L1 1-5 Hz: render-and-compare, poses
  -> twin prims   (faster than real time ok)    ghost arm = real joints       breach -> STOP or resync
```

Why this mode (research A, section "Mirror modes"):
- **Lockstep** (sim computes each tick, real follows, real state written back): needs exact real time over Wi-Fi
  (3-17 ms), and the cell stops itself after 1 s without a batch. Writing the real state back also erases the
  prediction, so nothing is left to disagree with. Rejected for now.
- **Sim runs ahead (MPC-like)**: the best story but needs cheap state cloning and good contact dynamics. Roadmap (v4,
  Isaac Lab / Newton with N parallel twins).
- **Rehearse -> replay**: `servo(times, positions)` is built for timed batches; every motion is tested in sim before it
  runs; the rehearsal is the "expected" signal. Chosen.

## 3. The same controller in sim and on the cell

- The cell's servo loop (`robot_sdk/servo.py`, `ServoLoop`) is plain Python with no ROS. The organisers' dry-run `FakeCell`
  (`code/cell/forgisx-december-docs/tools/check_api/fake.py`) already has `cell_api.Cell`'s methods and runs that loop.
- **SimCell** = FakeCell with its toy arm swapped for the Isaac Sim UF850 articulation and the clock driven by sim time.
  Policy code: `cell = SimCell(...) if SIM else Cell(host, os.environ["CELL_TOKEN"])`. Same calls, same refusals, same
  servo loop: one API, and a virtual controller that copies the real one.
- UF850 servo numbers (checked in code): 100 Hz, 0.5 rad/s, 2 rad/s², command at most 0.026 rad from the arm, stops 1 s
  after the last batch, 3 s horizon. The only thing to fit is commanded -> measured (dead time + first-order lag), from
  `/robot/servo_applied` vs `/robot/state` of one recorded run.
- Wandelbots NOVA was checked (local 26.6.1: no UFactory robot among 151 models): not used, and not cited in the pitch
  (alfredo, 2026-12-12: "dont cite NOVA").

## 4. Updating the scene (alfredo, 2026-12-12: "simple and performant ... adjusting the individual prims ...
I would actually prefer all the obj in sim bcs it might be shift in real")

- **Every real object is a prim in the twin**: table, taskboard + holders, NIC card, SC port, SC plug, SFP module, the
  arm, the gripper. Nothing is assumed fixed for good; slow objects are only *checked less often*.
- **The update is a direct pose write per prim**, no scene rebuild: one batched write per tick (Isaac Sim's
  `XFormPrim` / `RigidPrim` views `set_world_poses`, Fabric-backed), not one USD attribute edit per object.
- **Per-object rate and deadband**:

| Object | Source | Rate | Deadband (write only if moved more than) |
|---|---|---|---|
| arm joints (ghost) | `state()` | 125 Hz | none |
| gripper width | `gripper_state()` | 10-20 Hz | 0.5 mm |
| plug in hand | FK x in-hand offset (offset re-measured per grasp) | with the arm | offset: 0.3 mm |
| free plug / SFP | pose estimate (fiducial now, Kosma / FoundationPose later) | 1-5 Hz | 0.5 mm / 0.5 deg |
| board, port, card holder | cam1 + board ChArUco | 1 Hz, and on trigger | 0.5 mm / 0.3 deg |
| table | cam1 (board marker) | on trigger, phase boundaries | 1 mm |

- **Resync rules** (research B, 4.2): a free object is teleported to its estimate; a grasped one only gets its in-hand
  offset updated; an object touching the board is never teleported (penetration blows up the physics): stop instead.
- **Measure first**: a benchmark writes N = 1, 5, 10, 20 prims per tick for 60 s and logs the ms per update and the sim
  step time. If all objects at their rates cost more than ~5 ms a tick, drop the slow objects to on-trigger only
  (alfredo's fallback: e.g. the table assumed fixed).

## 5. Disagreement monitor (shared with v2 -> v4)

| Layer | Rate | Signals | On a hard breach |
|---|---|---|---|
| L0 reflex | 125 Hz | heartbeat; joint error vs rehearsal shifted by the fitted lag; effort / estimated wrench vs the free-space baseline; gripper width | **STOP** at once, never waits for vision |
| L1 watch | 1-5 Hz | render the twin from calibrated cam1 vs the real image (silhouette IoU, edge distance); pose residual from any pose source | resync (section 4), repeated -> pause |
| L2 re-register | on trigger, phase boundaries | full pose estimate (FoundationPose / MegaPose), wrist-camera close-up | teleport, replan, resume |
| L3 judge (stretch) | phase boundaries | Cosmos Reason on real + rendered frame | log, explain, ask a human |

- Jam without F/T: the TCP stops advancing while the joint error rises.
- Physics gap: during replay the real joints should equal the rehearsal shifted by the lag (gap ~0). Contact physics will
  not match to that level; L0 uses bands measured in a null run, not zero.
- **One interface for every pose source**: `PoseEstimate {object_id, frame, T (4x4), cov (6x6) or None, score, stamp,
  source}`. Kosma's v2 output plugs in here unchanged; that is the v4 merge.
- Thresholds are starting guesses until the **null run** (30 min at the cell, someone at the e-stop): 60 s static
  scene, then the planned path in free space 3x. Gives the lag, the noise of every signal and the cam1 calibration bias.

## 6. Cable and accuracy

- The cable is not simulated: Newton cables are not in Isaac Sim 6.0.x, and PhysX deformables fit a thin cable badly.
  Plugs are rigid with SDF colliders, fixed to the gripper after grasp.
- cam1 sees ~0.7 mm per pixel: no vision method gives reliably < 1 mm from it. The twin is as precise as calibration;
  the last millimetre stays with compliance / search (v1's closed loop). "100 % precise twin" is the assumption of the
  concept, not a measured fact.

## 7. Where things run

| Machine | Runs | Why |
|---|---|---|
| this laptop (RTX A5500 16 GB, Isaac Sim 6.0.0) | Isaac Sim headless, SimCell, monitor, the UI | next to the cell; 16 GB is Isaac Sim's minimum, so no VLM / FoundationPose beside it live |
| RTX PRO 6000 box | GR00T training, batch rehearsal, FoundationPose / Cosmos if needed | strong GPU, offline |
| Brev L40S | offline only | cannot reach the cell's Wi-Fi without a relay |
| cell Jetson Orin Nano (192.168.252.29) | nothing new | it is the cell gateway (ROS 2, cameras at high CPU); Isaac Sim's only aarch64 target is DGX Spark |

## 8. Demo UI (to build, P15)

One small page: **Start / Stop** (STOP never gated, rule 01), headless Isaac Sim frames (rendered twin, ghost arm over
the plan), the live status panel (L0 / L1 values, sync state AGREE / SOFT / HARD, last resync), the version in use.
Pitch = this UI live + the one-pager (architecture + NVIDIA stacks used in development and at rollout).

## 9. NVIDIA stack

| Stage | Tool | Used for | When |
|---|---|---|---|
| dev | Isaac Sim 6.0 (PhysX, SDF colliders, OpenUSD) | the twin, rehearsal, headless rendering | build day |
| dev | cuMotion (in Isaac Sim 6.0) | collision-aware trajectories (needs a UF850 XRDF, ~1-2 h) | build day, fallback UF850 IK |
| dev | FoundationPose / MegaPose | 6-DoF pose from CAD (needs depth; RGB-only is weaker) | stretch / v4 |
| dev | GR00T N1.7, Cosmos Transfer | policy training, data augmentation (existing work packages) | running |
| rollout | Isaac Sim headless + replicator camera | twin render-and-compare | v3 |
| rollout | Cosmos Reason | phase-boundary judge | stretch |
| roadmap | Isaac Lab 3 / Newton 1.0 | N parallel twins, sim-runs-ahead, RL insertion residual | v4 |
| hardware | Jetson Orin Nano (cell gateway) | the organisers' ROS 2 cell stack | given |

Non-NVIDIA, cited: Real-is-Sim (RAI Institute, arXiv 2504.03597; policy acts in a synced twin, real follows; built on
NVIDIA Warp, no disagreement handling: our monitor adds that).

## 10. Tasks for 2026-12-13 (owner to be named by the team)

1. Open `scene.usda` in Isaac Sim 6.0.0, press Play, the arm holds still (blocker for all of v3).
2. Null run at the cell (someone at the e-stop): lag fit, signal noise, calibration bias.
3. SimCell (fork FakeCell, Isaac Sim UF850, sim clock): ~3-5 h.
4. Prim-update benchmark (section 4) and the per-object updater.
5. L0 monitor + ghost arm; L1 render-and-compare if time allows.
6. Demo UI (P15): start/stop, headless frames, status panel.
7. One-pager page for the pitch (published 2026-12-12, update with real numbers).
8. Talk to Kosma: v2 output format -> `PoseEstimate`.
9. P17 on-demand cloud GPU, only if the laptop is too slow (section 11).

## 11. Decisions by alfredo (2026-12-12 evening, yes/no round)

| Question | Answer |
|---|---|
| Mirror mode: rehearse, then replay | yes |
| v3 case: the pick; the plug-in stays with the closed loop | yes |
| SimCell from FakeCell | yes, "but dont cite NOVA" |
| Cable not simulated | yes, "but i dont want to limited to not considering newton": Newton stays on the roadmap (cable simulation, many parallel twins, differentiable tuning); revisit after the pitch |
| Live work on the laptop, nothing on the Jetson | "if the L0 on the jetson make a big difference, we can do that. the organizer allow that" (see below) |
| Cloud GPU | "if we notice some latency or runtime issue i would use the nvidia gpu ... create a pipeline to connect only the gpu on demand" (P17) |
| Monitor owner | Alfredo |

**L0 on the Jetson: a conditional step.** The gain over the laptop is ~20-40 ms per check (no Wi-Fi round trip) and,
more important, STOP keeps working when the Wi-Fi drops, instead of relying on the cell's own 1 s self-stop. The
null run decides: if Wi-Fi RTT p99 > ~50 ms or any dropout > ~200 ms, L0 moves to the Jetson as a small separate
plain-Python process (no GPU, the organisers' gateway code unchanged), which gets the rehearsed plan from the laptop
and calls stop locally. Otherwise L0 stays on the laptop.

**On-demand cloud GPU (P17).** Isaac Sim runs on the laptop first. If the null run or the benchmark shows a latency or
runtime problem, the twin moves to the Brev L40S (`duzy-gpu`, ~USD 1.74/h, credit ~USD 1000):
- `twin-gpu up`: `brev start duzy-gpu`, wait until ready, open an SSH tunnel, start Isaac Sim headless + SimCell there;
- the laptop stays the only link to the cell (the cloud cannot reach the cell's Wi-Fi): it relays robot state and
  camera frames up and the rehearsed plan down; L0 never runs in the cloud;
- `twin-gpu down`: `brev stop duzy-gpu`; plus an idle watchdog on the instance that stops it after ~20 min without a
  client, so no GPU hours burn while nobody uses it.
Fits the mirror mode: rehearsal is not time-critical, so the internet round trip (tens of ms) is acceptable there.

**Newton, found 2026-12-12 evening:** the local Isaac Sim 6.0.0 ships an experimental Newton app
(`isaac-sim.newton.sh` -> `apps/isaacsim.exp.full.newton.kit`). So Newton as a physics backend is already on this
laptop; cables are still not part of it (research A). A starting point for the after-pitch Newton check.

## 12. Physics calibration after the first sim -> real run (alfredo, 2026-12-12: "if we notice some physics gap on robot
arm and rigid objects, we can measure the physics manually ... or run some calibration processes")

Measure only what the v3 pick depends on, cheapest first. Every robot motion that is new (static poses, sweeps) runs
with someone at the e-stop (rule 01).

| Gap | How | Effort |
|---|---|---|
| arm tracking (commanded -> measured) | fit dead time + lag per joint from `/robot/servo_applied` vs `/robot/state` (null run / first run); tune the Isaac Sim drive gains until sim replays the same curve | logs only |
| arm effort (gravity, friction) | 6-8 static poses, read `effort` -> link masses and centres of mass by least squares (the URDF has none); slow per-joint sweeps -> Coulomb + viscous friction | ~30 min at the cell |
| object mass, size | kitchen scale; calipers vs CAD | 10 min, no robot |
| friction (plug, holder, board) | tilt test: raise a surface until the part slides, mu = tan(theta) | 10 min, no robot |
| plug pull-out force from its holder | luggage scale by hand; then cross-check with the estimated wrench during the first pick | 10 min |
| geometry (board, table pose) | touch 3 points with the TCP vs cam1 (KIT-ADR-005) | 15 min |
| automatic fit (after the pitch) | replay the logged trajectory in sim, optimise gains / friction / masses against the log (CMA-ES); with Newton (differentiable) gradient-based: a concrete Newton use case | later |

The fitted values go into the twin (scene parameters next to `code/sim/cable_scene/layout.yaml`) and set the L0 bands.
