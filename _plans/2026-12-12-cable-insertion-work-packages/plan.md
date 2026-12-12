# Cable insertion: modular work packages and tracks

Status: PROPOSED (team, not BB). Date: 2026-12-12. Source of truth: `wps.json` (regenerate with `notes/gen_docs.py`).
Reference spec: `spec.md` -> `_analysis/2026-12-12-cable-insertion-brainstorm/design.md`. Deck: `docs/deck/cable-insertion-reach-and-click.pptx`.

## Goal

Split the cable insertion work so that five people can build in parallel, and so that the concept stays modular:
every work package fills a **slot** with a fixed signature, and a **track** is only a choice of which package fills
which slot (`configs/tracks/<track>.yaml`). Swapping the scripted reach for GR00T, or the scripted insert for RL, is a
one-line config change, and the A/B between them runs on the same start poses.

Facts this rests on (NOTES.md, 2026-12-12 11:12): board fixed; connector tolerance ~1 mm; Day 1 = plug at a fixed start
pose, stretch = plug moved; wrist + context camera; no F/T sensor on our cell (WSG 50-110 has none); cell_api gives the controller's estimated joint torques and TCP wrench.

## Given: what we have to work with

confirmed = seen on our cell or in the organisers' source code; stated = said by the organisers or the team; researched = from docs, not tried here; to get = we still need it.

| Area | Item | Detail | Status | Used by |
|---|---|---|---|---|
| Robot and cell | UFactory 850 on cell 04 | 192.168.252.29:5560, table label 04; 6 joints; repeatability ±0.02 mm, so taught poses are exact | confirmed | P0, P2 |
| Robot and cell | Motion through cell_api 0.5.0rc1 | Joint servo: up to 1000 targets, 0.5 rad/s cap, at most 0.1 rad per target, ~0.1 s lag, stops after 1 s of silence. Blocking joint moves. No impedance or force mode | confirmed | P0, P2, P6, P9 |
| Robot and cell | Robot state at 125 Hz | position, velocity, current, effort, target, tcp_pose, tcp_twist, extras (controller sends 250 Hz) | confirmed | P0, P3, P5 |
| Robot and cell | WSG 50-110 gripper | Width 0-110 mm, force 5-80 N (20 N default), width + grip_detected. No F/T; its reported force is not the grip force | confirmed | P1, P2 |
| Robot and cell | Recording and teleop | record_start/stop: robot state 125 Hz, gripper ~10 Hz, cameras ~15 fps. DualShock 3 / SpaceMouse jog on the cell computer, Start/Select label success/failure | confirmed | P5 |
| Robot and cell | Live view | Foxglove at ws://192.168.252.29:8765 | confirmed | P11 |
| Force / torque | Estimated torques and TCP wrench (our 850) | effort = joint torques and extras.estimated_tcp_wrench_0..5 = TCP wrench, both estimated by the controller from motor currents. The wrench field is NaN; the frame of the TCP estimate is not known yet. Noise and resolution: to measure (P3 test 1) | confirmed | P3 |
| Force / torque | F/T ground truth in the dataset | Every recorded run has force/torque ground truth: thresholds for the click, evidence, a label source | stated | P3, P5 |
| Force / torque | Measured F/T on other cells | UR5e and UR12e cells stream a measured wrench from the wrist F/T sensor through the same cell_api. Only relevant if the cable task may run there (table below) | confirmed | P3 |
| Cameras | Context camera (cam1) | Basler acA1920-40uc, top view, RGB, no depth, 15 fps in datasets | confirmed | P4, P5, P6 |
| Cameras | Wrist camera | Part of the task setup (team, 12 Dec). Not in cell 04's config yet: mount and register it | to get | P1, P4, P6 |
| Cameras | Calibration | ChArUco boards on the table; cell.calibrate(camera, mount = fixed or tool) | confirmed | P4 |
| Cameras | Phone camera | Walk-around video of the cell for the NuRec / 3DGUT reconstruction to USD | stated | P8 |
| Compute | Local 2x RTX PRO 6000 (96 GB each) | GR00T: 30k steps ~18 h, so ~6 h per 10k. RTX cards, so Isaac Sim runs here too | confirmed | P6, P8, P9 |
| Compute | Brev credit ~USD 1,000 | duzy-gpu (1x L40S, USD 1.74/h, stopped); 8x L40S ~USD 14/h for a parallel GR00T run. Isaac Sim needs RTX (L40S yes, H100 no). Check the balance in the console | confirmed | P6, P7, P8, P9 |
| Software | GR00T N1.7 | 3B VLA; LeRobot v2 + modality.json, NEW_EMBODIMENT. A public UF850 fine-tune exists as a template (wrist + base camera, 6 joints + gripper) | researched | P5, P6 |
| Software | Isaac Sim 6.2 / Isaac Lab 3.0 | No UF850 asset: import the URDF, WSG as two prismatic fingers. Factory / FORGE insertion envs: check they are in our version | researched | P8, P9 |
| Software | NuRec / 3DGUT | Phone video to a Gaussian reconstruction, loaded into Isaac Sim as USD (NVIDIA guide) | researched | P8 |
| Software | Cosmos 3 (Transfer) and Flora | Re-light and re-texture demo videos; Flora scores demos 1-5 | researched | P5, P7 |
| Software | Cosmos Reason 2 (8B) | Free API on build.nvidia.com: video + text in, reasoning out | researched | P10 |
| Task | Board and connector | Board fixed; connector tolerance ~1 mm; Day 1 from a fixed plug pose, stretch: plug moved | stated | P2, P4, P9 |
| Task | Dataset and baseline | A dataset recorded on the task and a baseline policy to beat | stated | P5, P6, P12 |
| Task | Connector details | Type, latch force, cable length and stiffness, CAD or a sample to measure | to get | P1, P3, P8 |
| Kit | Printer, scale, mic, tape | 3D printer access, kitchen scale, USB microphone, coloured tape, calipers | to get | P1, P3 |

Force / torque by robot at the event (organisers' gateway source, `code/cell/forgisx-december-docs/ros2_ws/src/robot/robot_sdk/`):

| Robot | Sensor | What cell_api gives |
|---|---|---|
| UFactory 850 (cells 1-3, ours: 3) | No sensor | effort + extras.estimated_tcp_wrench (estimated from currents); wrench NaN |
| UR5e, UR12e (e-Series) | Wrist F/T sensor | wrench: measured TCP force/torque |
| UR3 (CB3) | No sensor | wrench estimated from motor currents |
| Franka Panda | Joint torque sensors | wrench estimated from them; tau_ext in extras |
| Dobot CR5A, Nova 5 | No sensor | effort estimated from currents; tcp_force in extras |
| Fairino FR3 | No sensor | effort = joint torques from the controller |
| KUKA iisy | - | effort only; no wrench |

## Architecture: slots (the interfaces)

| Slot | Required | Signature | Why |
|---|---|---|---|
| Cell I/O (`cell`) | yes | `CellIO: move_j / servo / gripper / images / state (incl. effort, estimated wrench) / record / stop; AttemptLog.write(attempt)` | Every module talks to the robot only through this; stub mode lets everyone work without the cell |
| Grasp + reach (`reach`) | yes | `reach(plug_pose | None) -> PreInsert{tcp_pose, grasp_ok, width}` | Picks the plug and carries it to the pre-insert pose 5 mm above the socket |
| Insert (`insert`) | yes | `insert(pre: PreInsert, offset) -> InsertResult{ok, depth_mm, trace, reason}` | The last 5 mm: contact, search, force cap, back-off |
| Verify (`verify`) | yes | `verify(attempt) -> Seated{seated, confidence, signals}` | Never report 'in' without it: click, depth, pull test |
| Orchestrator + UI (`orchestrate`) | yes | `run(track.yaml, n) -> attempts; web UI start / stop / live trace` | Loads the modules named in track.yaml; the track is a config, not a code change |
| Fingers + fixtures (`hardware`) | yes | `Printed parts + configs/hardware.yaml (tip stiffness, cradle pose)` | Compliance and a repeatable grasp: there is no F/T and no impedance mode |
| Locate (`locate`) | no | `locate_plug(ctx_img) -> plug_pose; grasp_offset(wrist_img) -> (dx, dy, dyaw)` | Needed for the stretch (plug moved); grasp offset helps Day 1 |
| Data (`data`) | no | `LeRobot v2 dataset dir + modality.json + dataset card` | Feeds every learned module |
| Sim scene (`sim`) | no | `sim/scene.usd + Isaac Lab env id` | Feeds RL and synthetic data |
| Explain (`explain`) | no | `explain(attempt) -> {cause, suggestion}` | Failure reasoning for the UI, the log and the retry choice |
| Eval + pitch (`eval`) | yes | `ab_run(tracks, start_poses) -> metrics.csv; demo script; backup video` | Turns runs into the numbers the judges score |

A track is runnable when every required slot is filled. The orchestrator (P11) refuses to start otherwise.

## Pipeline: policy development and roll-out

Diagram: the work-packages page (artifact) or `notes/page/index.html`. Dashed / stretch steps are optional.

| Phase | Step | What | Tools | Output | WPs | Tier |
|---|---|---|---|---|---|---|
| Policy development | 1. Build the scene automatically | Phone walk-around video of the cell (ChArUco board in view) becomes a metric USD scene with one command | ffmpeg, COLMAP, NuRec / 3DGUT, Isaac Sim USD composer script | sim/scene.usd | P8 | core for sim tracks |
| Policy development | 2. Collect demonstrations | Joystick teleop for reach + grasp to the pre-insert pose; label each episode with Start / Select | cell_api jog_start + record_start/stop, DualShock 3 / SpaceMouse | raw episodes (state 125 Hz, cameras 15 fps) | P13, P0 | core |
| Policy development | 2b. Auto-demos | The scripted grasp + insert loop runs unattended and records every attempt, auto-labelled by click, band and pull test | P2 + P3 + self-resetting loop | labelled attempts | P2, P3, P13 | core |
| Policy development | 2c. Human videos (HV) | Phone videos of a hand inserting the plug; hand keypoints retargeted to a gripper trajectory in the robot frame | MediaPipe Hands or HaMeR, ChArUco for the frame | extra reach trajectories | P13 | stretch |
| Policy development | 3. Sim demos | Scripted and randomised demos in scene.usd: plug start pose, grasp offset, lighting | Isaac Lab (AutoData / Mimic-style generation) | sim episodes | P8, P9 | optional |
| Policy development | 4. Curate and convert | One LeRobot v2 dataset from all sources; Flora scores demos, bad ones dropped | converter, modality.json, Flora | data/cable-*/ | P5 | core |
| Policy development | 5. Augment | Re-light and re-texture real videos; sim images made to look real | Cosmos Transfer | augmented dataset | P7 | optional |
| Policy development | 6. Train | GR00T N1.7 fine-tune for reach + grasp (10k-step checkpoints); RL residual on the insert in sim | Isaac-GR00T on 2x RTX PRO 6000; Isaac Lab on Brev L40S | checkpoints, residual policy | P6, P9 | core |
| Policy development | 7. Evaluate offline | Open-loop action error on held-out episodes; closed loop in scene.usd if it exists | eval scripts, Isaac Sim | eval report per checkpoint | P6, P8, P12 | core |
| Roll-out | 8. Serve | Checkpoint behind a policy server on the GPU workstation; wired link to the cell if possible; latency measured | GR00T inference server (TensorRT optional) | policy endpoint | P6 | core |
| Roll-out | 9. Shadow run | Policy predicts, the script moves; predicted vs taken path compared, nothing commanded | orchestrator shadow mode | divergence plot | P11, P6 | core |
| Roll-out | 10. Slow run | Policy commands the arm at reduced speed, person at the e-stop, workspace box and force cap on | servo bridge, safety layer | first real attempts | P0, P6 | core |
| Roll-out | 11. A/B and switch | Same plug start poses: scripted vs learned module; switch only if the learned one is at least as good (Sun 12:00) | ab_run(), metrics.csv | switch decision | P12 | core |
| Roll-out | 12. Run and learn | Live attempts logged; failures explained; failed attempts and joystick corrections go back into the dataset | orchestrator, Cosmos Reason, P5 converter | next dataset version | P11, P10, P5 | core |
| Roll-out | 13. Live scene building (stretch) | During the demo: the context camera updates plug and board poses in the twin in seconds; a full re-reconstruction from a fresh phone sweep runs alongside and swaps in when done | build_scene.py, context-camera pose updates, Isaac Sim viewport in the UI | live twin next to the real cell | P8, P4, P11 | stretch |
| Roll-out | 14. Agentic fallback (stretch) | 3 failures in a row: reason why (P10), rebuild the moment in sim (P8, P4), a coding agent rewrites the insert program, an adversary attacks it, the gate keeps it only if nominal cases and past failures still pass; then a slow run on the robot | Cosmos Reason 2, build_scene.py, coding LLM, Isaac Sim, ANTS-style gate | accepted insert program version | P10, P8, P14 | stretch |

## Two routes: Real2Sim agent (fallback) or VLA + RL (main)

| | Route A · Real2Sim agent | Route B · VLA + RL |
|---|---|---|
| trains | No weights: programs and parameters | GR00T weights (reach) + RL residual (insert) |
| strong | Explainable fixes, works from few real attempts, every fix tested in sim first | Strongest NVIDIA pipeline story; learns what is hard to script |
| weak | Needs a faithful scene and contact sim; LLM cost and latency | Needs data and GPU hours; a failure is hard to explain |
| packages | P8, P10, P14 | P5, P6, P9, P13 |

Shared: cell_io + safety (P0), verify (P3), attempt log, scene.usd (P8), orchestrator (P11). Route B (or the scripted floor) runs the demo; Route A is the fallback that kicks in after 3 failures in a row, or a track of its own (T5). Route A follows ANTS (`~/alfredo/workspace/ANTS`): synthesizer, adversary, regression gate; no weights trained.

## How we control the robot

Control loop of the learned reach (top to bottom):

1. **Policy server**: GR00T reads wrist + context images and joint state; returns an action chunk (joint targets + gripper) (one inference per chunk; latency to measure)
1. **Servo bridge (P0)**: Interpolates the chunk, clamps each target to <= 0.1 rad from the current pose and 0.5 rad/s, sends a batch up to 3 s ahead; the next batch replaces it (batches every ~0.3-0.5 s)
1. **cell_api servo**: Joint targets only; stops by itself after 1 s of silence, so a crashed policy stops the arm (~0.1 s lag)
1. **850 controller**: Tracks the targets; reports state, estimated torques and TCP wrench (state 125 Hz)

| Mode | Owner | How | When |
|---|---|---|---|
| Scripted moves | P2 | Blocking joint moves to taught poses (pick, pre-insert, retreat) | Day 1, fallback for every track |
| Learned reach | P6 | Policy server -> servo bridge -> cell_api servo, until the pre-insert pose is reached or a step budget runs out | T1, T3, T4 |
| Insert skill | P2 / P9 | Servo micro-steps of 0.3-0.5 mm: step, settle, read the estimated wrench; force cap; back off on a jam | Every track |
| Joystick teleop | P13 | jog_start on the cell computer: DualShock 3 or SpaceMouse, Cartesian 3 or 10 cm/s, no collision checking; Start / Select label the episode | Data collection; manual takeover in rehearsals |
| Human videos (stretch) | P13 | Not a live control mode: hand trajectories from videos become extra training data | Stretch |
| STOP | everyone | UI stop and the hardware e-stop; never gated, never behind a confirmation | Always |

- One owner of the arm at a time: the orchestrator hands over between modes, and the previous mode is stopped (servo_stop) before the next starts.
- Handover learned reach -> insert at the pre-insert pose: the policy stops, the insert skill re-reads the state and starts from where the arm really is.
- Someone at the e-stop the first time and every time a mode moves the arm in a new way; the force cap and workspace box are checked in every mode.

## Work packages

| WP | Name | Fills slot | Depends on | Hours | Risk | Needs |
|---|---|---|---|---|---|---|
| P0 | Cell platform and safety | cell | - | 4-6 | Low | cell 04, CELL_TOKEN |
| P1 | Hardware and fixtures | hardware | - | 3 + print time | Med | 3D printer, calipers, connector sample |
| P2 | Scripted grasp and insert | reach, insert | P0, P1 | 8-10 | Med | cell 04, person at the e-stop |
| P3 | Contact sensing and verify | verify | P0 | 6-8 | High | kitchen scale, USB mic |
| P4 | Perception | locate | P0 | 5-7 | Med | wrist + context camera |
| P5 | Data pipeline | data | P0 | 4-6 | Med | dataset access, disk (local-only/) |
| P6 | VLA: GR00T setup, training, inference | reach | P0, P5 | 10-14 + training | High | local 2x RTX PRO 6000 (~6 h per 10k steps); Brev 8x L40S for a parallel run |
| P7 | Augmentation (Cosmos Transfer) | data | P5 | 4 | Med | H100 or L40S, 2-4 GPU-h |
| P8 | Automatic scene building (video to USD) | sim | - | 8-10 | High | phone, Brev duzy-gpu (L40S) |
| P9 | RL in Isaac Lab | insert | P8 | 10-14 | High | Brev L40S, the connector geometry |
| P10 | Failure reasoning: why it doesn't work | explain | P0 | 4-6 | Low | build.nvidia.com API key |
| P11 | Orchestrator and UI | orchestrate | P0 | 6-8 | Low | - |
| P13 | Demonstrations: joystick teleop (+ human videos) | data | P0 | 6-8 | Med | DualShock 3 or SpaceMouse on the cell computer, person at the e-stop |
| P14 | Agentic repair in sim (ANTS-style fallback) | insert, explain | P8, P10, P2 | 8-12 | High | scene.usd, an LLM API (coding agent), Brev L40S or local RTX for sim |
| P12 | Eval, demo and pitch (PM) | eval | P11 | ongoing | Low | - |

Detail per package (goal, output, Day 1 / Day 2 done, verification): `subtasks/`.

## Tracks: combinations of work packages

| Track | Packages | People | Risk | Pipeline score | reach / insert / verify / explain |
|---|---|---|---|---|---|
| **T0 Engineered floor** | P0 P1 P2 P3 P4 P11 P12 | 3 | Low | Low | scripted / scripted / residual+mic+pull / none |
| **T1 Learned reach (recommended)** | P0 P1 P2 P3 P4 P5 P13 P6 P10 P11 P12 | 5 | Med | High | vla / scripted / residual+mic+pull / cosmos |
| **T2 Sim-to-real contact** | P0 P1 P2 P3 P4 P8 P9 P10 P11 P12 | 5 | High | Med | scripted / rl_residual / residual+mic+pull / cosmos |
| **T3 End-to-end VLA** | P0 P1 P3 P5 P13 P6 P7 P11 P12 | 4 | High | High | vla / vla / residual+mic+pull / none |
| **T4 Full NVIDIA stack** | P0 P1 P2 P3 P4 P5 P13 P6 P7 P8 P9 P14 P10 P11 P12 | 8 | High | Max | vla / rl_residual / classifier / cosmos |
| **T5 Real2Sim agent (fallback)** | P0 P1 P2 P3 P4 P8 P10 P14 P11 P12 | 5 | High | High | scripted / agent_program / residual+mic+pull / cosmos |

- **T0**: Works first and always: the fallback every other track stands on.
- **T1**: GR00T does the reach where vision is enough; the engineered insert does the last 5 mm; Cosmos Reason explains failures.
- **T2**: A digital twin from a phone video, RL learns the insert correction, the scripted spiral stays as the fallback.
- **T3**: One policy from pixels to the click; P3 only verifies. Strong story, blind to force in the last mm.
- **T4**: Everything, if T1 is already green by Sunday 10:00. Too much for five people from the start.
- **T5**: No weights trained: when the insert fails, the robot rebuilds the moment in sim, an agent rewrites the program, an adversary breaks it, a gate keeps only real fixes (ANTS on a real cell).

Recommendation: build **T0 first** (it is every track's fallback), aim for **T1**, and run P8/P9 (T2) only if a sixth
pair of hands or spare time exists. T3 and T4 are pitch material unless T1 is green by Sunday 10:00.

## Gates

- **Sat 14:00**: Interfaces frozen: slot signatures, log schema, track.yaml format. Everyone builds against stubs.
- **Sat 18:00**: T0 inserts at the fixed plug pose. Data converted (P5). Sim scene loads (P8).
- **Sat 20:00**: Real GR00T training run started (needs ~6 h for 10k steps).
- **Sun 10:00**: Each learned module A/B against the scripted one on the same start poses, 10 attempts.
- **Sun 12:00**: Switch rule: a learned module replaces the scripted one only if its success rate is at least as high.
- **Sun 15:00**: Freeze. Three rehearsals, backup video.
- **Sun 17:00**: Demo.

## Rules

- Robot access only through P0's `cell_io` (wraps `cell_api`); someone at the e-stop for every new motion; STOP never gated.
- Every attempt is logged with the same schema, whatever track ran it; that log is the A/B, the training data and the evidence.
- Runs go to `_tasks/2026-12-12-c03-kitting/<topic>/part-N/runs/<run id>/` + `runs/RUNS.md` until a cable task folder exists.
- Big files (datasets, checkpoints, videos) in `local-only/`.

## Self-review

- Open: who owns which package (names at the team meeting); whether the organisers' dataset has the wrist + context views GR00T needs;
  whether a wrist camera must be mounted on cell 04 (config lists cam1 only).
- Risk concentration: P3 (can the current residual see a latch?) and P6 (training time) decide T1; both start first.

## Day-2 plan and fallbacks (Sun 2026-12-13, added 2026-12-12 evening)

Source: alfredo + Claude session 2026-12-12; v3 details in KIT-ADR-006 and
`_analysis/2026-12-12-real2sim-v3-brainstorm/design.md`. The team's progress on T0/T1/v2 was not known when this was
written: check it at 08:30 and move the times.

### What we show at 17:00: two ladders, take the highest rung that works at the 15:00 freeze

**Task ladder (the cable insertion itself):**

| Rung | Reach | Insert | Condition |
|---|---|---|---|
| 1 | v2: trajectory from estimated poses (Kosma) or T1: GR00T | closed loop (v1) | wins the 10:00 A/B (same start poses, 10 tries) |
| 2 | T0: scripted, taught poses | closed loop (v1) | the floor; must be green before anything else |
| 3 | T0 scripted | scripted push + compliance / spiral | if the closed loop is not stable |
| 4 | backup video of the best real run | | always recorded by 14:30 |

**Twin ladder (v3, on top of the task ladder):**

| Rung | What the judges see | Needs |
|---|---|---|
| A | the pick is rehearsed in Isaac Sim, the real arm replays it, the monitor stops on a forced disagreement; insert by the task ladder | scene runs, SimCell, cell run, L0 |
| B | the twin follows the real arm live (ghost + objects), monitor values on screen; the real arm runs the task ladder | scene runs, state streaming |
| C | sim only: SimCell rehearses in Isaac Sim beside a recorded real run | scene runs |
| D | one-pager + video; v3 is "next" | nothing |

### Timeline and gates (existing gates kept)

| Time | Task ladder (team) | Twin ladder (alfredo, Michael) |
|---|---|---|
| 08:30 | status round: T0 green? v2 accuracy? | open `scene.usda` in Isaac Sim 6.0 headless, Play, arm holds still |
| 09:00 | | cell run (someone at the e-stop): 60 s static + free path 3x -> lag, noise, calib bias |
| 09:30 | | **check 1: scene runs?** no -> fix colliders / drop physics (kinematic twin), C at best |
| 10:00 | **gate: A/B** of learned / pose-based reach vs scripted | SimCell (fork FakeCell) on the Isaac Sim UF850 |
| 11:00 | | **check 2: rehearsed pick replays on the real arm?** no -> rung B |
| 12:00 | **gate: switch rule** (a module replaces scripted only if at least as good) | L0 monitor + prim updater |
| 13:00 | | **check 3: monitor stops on a forced disagreement?** no -> B with values only |
| 14:30 | backup video recorded | P15 UI shows twin frames + status |
| 15:00 | **freeze**: nothing new; 3 rehearsals | freeze |
| 17:00 | demo | |

P15 (UI) runs in parallel all morning (alfredo; reminder at 08:47).

### Fallbacks per risk

| Risk | Fallback |
|---|---|
| `scene.usda` does not load or the physics explodes | kinematic twin: joints teleported, no physics; collisions off; still Isaac Sim rendering |
| Isaac Sim too slow on the laptop | headless, lower render rate (frames at 2-5 Hz); then `twin-gpu up` (Brev L40S, laptop relays) |
| cam1 not calibrated (workspace box empty) | board pose by touching 3 points with the TCP; L1 (render-and-compare) off |
| no cell time for the null run | fit the lag from the organisers' recorded episodes; wide L0 bands |
| Kosma's poses not ready / not accurate | fiducials (ArUco / ChArUco) or taught poses feed the twin |
| cuMotion XRDF not ready | the organisers' UF850 IK (`robot_sdk/kinematics.py`), straight-line moves |
| replay on the real arm unstable or unsafe | lower speed; else rung B (twin follows, does not lead) |
| monitor false alarms | widen bands to the null run's noise x3; L0 joints only |
| Wi-Fi jitter / dropouts | L0 watchdog on the Jetson (organisers allow it); or a wired link |
| demo UI not ready | Isaac Sim viewport + terminal status + the one-pager |
| GPU credit | `twin-gpu down` after every use; budget cap 3 h; the instance watchdog only warns |
