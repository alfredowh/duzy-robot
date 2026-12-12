# A: the real-time twin and how the sim drives the real arm (v3 research, category A)

Date: 2026-12-12. Web and reading only; nothing was run at the cell. Context: [00-context.md](00-context.md).
Verified = read at the linked source. UNVERIFIED = from search snippets, secondary sites or my own estimate.

## Summary (5 bullets)

- **Use mirror mode (b), "rehearse, then replay under a watching twin".** Plan and rehearse in Isaac Sim, then send the timed
  joint trajectory with `cell_api.servo(times, positions)`. A ghost copy of the real arm in the same stage is fed from
  `state()`. A monitor compares ghost and plan (with a 0.1 s lag model) and the perceived object poses against the twin.
  It stops and resyncs on disagreement. This fits the cell API, the laggy servo and a 1-day build.
- **Lockstep (a) is the wrong fit here.** The servo lags ~0.1 s, Wi-Fi jitters (3-17 ms), and Isaac Sim with SDF contacts
  on a 16 GB laptop is not guaranteed to hold real time. If you write the real state back each tick, the sim stops
  predicting anything. Real-is-Sim (the closest paper) makes it work with a Franka at 1 kHz, a wired link and an RTX 6000
  Ada. **MPC-ahead (c)** is the best story but needs fast state cloning and faster-than-real-time physics. Keep it for v4.
  In v3 a cheap one-step version of (c) is the lag-model predictor inside (b).
- **NVIDIA stack for the build day:** Isaac Sim 6.0.0 (already installed; PhysX backend, the default), the core experimental
  `Articulation` API (`set_dof_positions` = teleport for the ghost, `set_dof_position_targets` = PD drive for the leader),
  PhysX SDF colliders for plug/port, and cuMotion (bundled in 6.x) for collision-free planning. Newton, Isaac Lab 3.x,
  Cosmos and GR00T are real, but on this laptop and this timeline they are pitch and roadmap items, not the build.
- **Do not simulate the cable.** In Isaac Sim 6.0.x, Newton cables are not integrated (NVIDIA staff, Aug 2026). PhysX
  deformables are FEM volumes and surfaces, a poor fit for a thin cable. Treat each plug as a rigid body welded to the
  gripper after grasp. Model the cable at most as a visual-only capsule chain.
- **Honest caveat:** the twin cannot be more precise than its inputs (cam1 RGB 15 fps, calibration, ESTIMATED layout).
  At ~1 mm tolerance the twin's value is rehearsal (reach, collisions, joint limits), a disagreement monitor and a strong
  demo visual. The last millimetre still needs a local closed loop (wrist camera and/or a search motion, joint-error
  "jam" detection). That is true for v1, v2 and v3 alike.

## NVIDIA tools

Newest versions seen today: Isaac Sim 6.2.0 (we have 6.0.0, GA 2026-06-08), Isaac Lab 3.0 (GA post 2026-10-29),
Newton 1.0 GA (GTC, 2026-03-16; Isaac Sim 6.2 ships Newton 1.6.1), Cosmos Predict 2.5, GR00T N1.6. Do not upgrade
Isaac Sim on the build day.

| Tool | Role in v3 | Fits? | 1-day usable on A5500 16 GB + Isaac Sim 6.0.0? | Link |
|---|---|---|---|---|
| Isaac Sim 6.0.0, PhysX backend | The twin: UF850 articulation, taskboard, plugs; leader arm + ghost arm in one stage | Yes, core | **Yes.** The scene exists in `code/sim` but has never been opened in Isaac Sim, so do that first. The 16 GB VRAM is exactly the stated minimum (min GPU class RTX 4080). One arm, a few parts and 1-2 cameras are fine. Many RTX sensors are not. | [requirements](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html), [6.0 GA post](https://forums.developer.nvidia.com/t/isaac-sim-6-0-general-availability/372621) |
| Core experimental API `isaacsim.core.experimental.prims.Articulation` | Ghost: `set_dof_positions(q_real)` (teleport, no dynamics). Leader: `set_dof_position_targets(q_plan)` (PD drive, contacts act) | Yes | **Yes.** Plain Python in a standalone `SimulationApp` script. Install pyzmq into Isaac Sim's Python (`./python.sh -m pip install pyzmq`) and call `cell_api` directly, with no ROS needed. | [API 6.0.0](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.core.experimental.prims/config/python_api.html), [snippets](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/python_scripting/robots_simulation.html) |
| Isaac Sim ROS 2 bridge (Joint States graph, `/joint_states`, `/joint_command`) | Standard twin wiring: subscribe to the real `/joint_states` | Partly | **Not needed.** Rule 2 says robot access is only through `cell_api`. The Jetson runs ROS 2 Jazzy, but we must not bypass the gateway. Forum: with 6.0.0 + Newton, adding Publish Joint State with a direct `targetPrim` crashed. That is irrelevant if we stay on PhysX. 6.1 adds `isaacsim.ros2.control`. | [tutorial](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/digital-twin-robotics/05-create-joint-state-publisher-and-subscriber.html), [crash thread](https://forums.developer.nvidia.com/t/isaac-sim-6-0-0-newton-physics-ros-2-joint-state-action-graph-addition-system-crash/371539), [6.2 notes](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/overview/release_notes.html) |
| PhysX SDF mesh collision | Plug-in-port contact during rehearsal (1 mm clearance jams with convex hulls) | Yes | **Probably.** This is the Factory/IndustReal recipe (0.5-0.6 mm clearances). Use a small physics dt (>=120 Hz). Rehearsal may run slower than real time, which is fine in mode (b). UNVERIFIED speed on this laptop. | [Factory](https://arxiv.org/pdf/2205.03532v1.pdf), [IndustReal](https://arxiv.org/html/2305.17110) |
| cuMotion / experimental motion generation (in Isaac Sim 6.x) | Plan a collision-free trajectory in the twin's world, then rehearse it | Yes | **Maybe.** The API moved in 6.x (`isaacsim.robot_motion.cumotion`; Lula deprecated). It needs a UF850 robot description (URDF + collision spheres). If that takes more than ~1 h, use plain IK + `move_j`-style joint interpolation. | [6.0 notes](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/overview/release_notes.html), [Isaac ROS cuMotion](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_cumotion/index.html) |
| Newton (1.0 GA Mar 2026; Warp-based; MJWarp, Kamino, VBD; SDF + hydroelastic contact) | Future twin physics: fast, differentiable, and the right contact model for connector insertion (Skild rack assembly, Samsung/Lightwheel hose insertion) | Yes, later | **No for the build.** In Isaac Sim 6.0 it is experimental, MJWarp solver only, and cables/deformables are not integrated. Standalone `newton` is a separate stack to learn. A good pitch line: "twin physics moves to Newton for contact-rich insertion." | [Newton blog](https://developer.nvidia.com/blog/newton-adds-contact-rich-manipulation-and-locomotion-capabilities-for-industrial-robotics), [GitHub](https://github.com/newton-physics/newton/releases) |
| Isaac Lab 3.0 | Many parallel twins for (c)-style rollouts and RL insertion policies (Factory tasks) | Later | **No.** Another install, and the version pairing with Isaac Sim 6.0.0 is UNVERIFIED. It is the right home for v4 "sim-ahead" rollouts and for training an insertion residual. | [Isaac Lab 3.0 post](https://forums.developer.nvidia.com/t/nvidia-isaac-lab-3-0-now-available/387354) |
| Omniverse "Mega" blueprint | Fleet-scale factory twin; robot brains in containers, sensors via Sensor RTX, ROS 2 bridges | Analogy only | **No.** Preview, cloud/fleet scale, warehouse AMRs. Cite it in the pitch as "the same pattern at factory scale." | [Mega blog](https://blogs.nvidia.com/blog/mega-omniverse-blueprint), [blueprint card](https://build.nvidia.com/nvidia/mega-multi-robot-fleets-for-industrial-automation/blueprintcard) |
| Isaac for Manipulation (ex-Isaac Manipulator): cuMotion + FoundationPose (Isaac ROS 4.x) | FoundationPose = 6-DoF pose of plug/port for resync (that is v2/v4) | Yes for v4 | **Not in category A.** It needs CAD meshes (we have them) and depth or a good RGB setup. It is ROS 2 based and Jetson-friendly, but the gateway Jetson is already at ~98% CPU on one process. | [Isaac for Manipulation](https://nvidia-isaac-ros.github.io/reference_workflows/isaac_for_manipulation/index.html), [FoundationPose pkg](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_pose_estimation/index.html) |
| Cosmos Predict 2.5 (action-conditioned robot checkpoint) | A "learned sim": predict video from actions; policy evaluation | No as a live twin | **No.** Predict2 2B took ~80 s per clip on an H100 (Predict2.5 numbers not found), so it is far from real time. It has no mm-accurate geometry. Fine as a pitch slide ("offline policy evaluation"). | [Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5), [model matrix](https://docs.nvidia.com/cosmos/latest/predict2/model_matrix.html), [video-world-model eval](https://arxiv.org/html/2511.11520v3) |
| GR00T (N1.6) / GR00T-Dreams | Dreams = offline synthetic trajectories from Cosmos. N1.6 = a VLA "policy in sim" | Later | **No in 1 day.** Training takes ~18 h on the user's box for 30k steps (MEMORY). Dreams is a data pipeline, not a twin. Possible v4 story: a GR00T policy acts on the twin and the real arm mirrors it. | [Dreams blog](https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models), [N1.6](https://research.nvidia.com/labs/gear/gr00t-n1_6) |
| NVIDIA Warp | The physics layer under Real-is-Sim / Embodied Gaussians and Newton | Indirect | Only as the pitch link: "Real-is-Sim is built on Warp." | [Warp + Gaussian splatting blog](https://developer.nvidia.com/blog/building-robotic-mental-models-with-nvidia-warp-and-gaussian-splatting/) |

Latency and real-time notes for this cell:
- `state()` is a ZMQ request/reply call over Wi-Fi, not a stream. The cell samples at ~125 Hz, but polling from the laptop
  costs one round trip per call (ping 3-17 ms). A realistic ghost update rate is ~30-60 Hz (UNVERIFIED, measure it).
- The servo follows timed batches at its own rate, with ~0.1 s lag, a ~0.5 rad/s cap, and a self-stop 1 s after the last
  batch. That self-stop is a good watchdog: if the twin process dies, the arm stops within 1 s.
- Isaac Sim real-time factor: one articulation and ~10 rigid parts at 60-120 Hz physics plus a viewport should run at or
  above real time on this GPU. SDF contacts at small dt may not. UNVERIFIED, measure on first open.

## Prior work

| Work | Who / where | NVIDIA? | Pattern | What to take | Link |
|---|---|---|---|---|---|
| **Real-is-Sim** (2025) | RAI Institute + QUT | No, but built on NVIDIA Warp | **Exactly v3.** The policy acts only on the sim robot. The real Franka follows the sim joint positions (Ruckig + Franka joint controller; "consistently lags slightly behind"). RGB cameras correct the sim's objects at 60 Hz. Deploy vs. virtual eval differs only in whether the follower is on. PushT only. No disagreement handling ("sync may not be reliable" when vision and physics conflict). No code link found. | The architecture and the pitch line. Note what they lack: a disagreement monitor, which is our addition. | [arXiv 2504.03597](https://arxiv.org/html/2504.03597v2), [site](https://real-is-sim.github.io) |
| Physically Embodied Gaussians (CoRL 2024, PMLR v270) | QUT / Adelaide | No; Warp + gsplat | A real-time correctable world model: particles + Gaussians; render-vs-camera error becomes "visual forces" that pull the sim to reality; 30 Hz with 3 cameras | Idea for resync without a pose estimator. Too much for 1 day. | [arXiv 2406.10788](https://arxiv.org/abs/2406.10788), [site](https://embodied-gaussians.github.io) |
| RialTo, real-to-sim-to-real (RSS 2024) | MIT (Agrawal) | No (sim engine UNVERIFIED) | Build a twin from a scan, RL-fine-tune the policy in it, distil back. Offline, not live. | "The twin as a practice ground" framing | [arXiv 2403.03949](https://arxiv.org/abs/2403.03949) |
| ACDC "digital cousins" (CoRL 2024) | Stanford | No (OmniGibson, which runs on Omniverse: UNVERIFIED) | Similar scenes instead of exact twins, for robustness | The counterpoint: exact twins overfit. It matters less for one fixed board. | [arXiv 2410.07408](https://arxiv.org/html/2410.07408v2), [site](https://digital-cousins.github.io) |
| Wandelbots NOVA | Wandelbots (NVIDIA partner) | No, but has an Isaac Sim extension | The same API for virtual and physical controllers; only the controller id changes. Docs: virtual ~30 ms round trip, physical **100-300 ms**; "motion differs". The twin is a configuration copy, with no continuous sync. | The analogy is "same controller, two targets". Our v3 adds live sync + monitor. Our local NOVA has only UR5e, so it is not usable on the UF850. | [unified controller docs](https://docs.stg.wandelbots.io/nova/26.6/nova-api/core-concepts/unified-controller-interface), [NOVA + Isaac Sim blog](https://developer.nvidia.com/blog/building-custom-robot-simulations-with-wandelbots-nova-and-nvidia-isaac-sim/) |
| MJPC + whole-body MPC on hardware (2025) | Google DeepMind / Zhang et al. | No (MuJoCo; MuJoCo Warp is now a Newton solver) | Mode (c) for real: iLQR on MuJoCo at 50 Hz, TV-LQR at 300 Hz, state from encoders + mocap; GUI shows the twin next to the hardware | How (c) is done when the sim is fast and the state is good. Via Newton/MJWarp this is the NVIDIA path to (c). | [arXiv 2503.04613](https://arxiv.org/html/2503.04613v2), [MJPC paper](https://arxiv.org/pdf/2212.00541) |
| Drake HardwareStation | MIT / TRI | No | One scenario YAML builds either a sim diagram or a hardware-interface diagram (`hardware=True`). Same controller code. | The "same controller, sim or real" software pattern | [Manipulation course: station](https://manipulation.csail.mit.edu/robot.html) |
| Phantom-robot predictive display (1990) | Bejczy et al., NASA JPL | No | A graphics robot driven without delay, overlaid on delayed video. This is the original "sim runs ahead". | The ghost-overlay visual for the pitch | [NTRS 19910050529](https://ntrs.nasa.gov/citations/19910050529) |
| RAPT (2026) | arXiv 2602.01515 | UNVERIFIED | A 50 Hz deployment monitor trained on sim rollouts. Per-dimension predictive-deviation signals flag when and where reality leaves nominal. | The disagreement monitor done properly (learned thresholds). We use fixed thresholds. | [HF page](https://huggingface.co/papers/2602.01515) |
| Factory -> IndustReal -> AutoMate | NVIDIA | **Yes** | SDF contact makes tight insertion simulable. IndustReal: 0.5-0.6 mm clearances, sim-to-real with Franka impedance at 60-100 Hz. Policy transfer, not a live twin. | SDF colliders and dt for the rehearsal; v4 insertion residual policy | [IndustReal](https://arxiv.org/html/2305.17110), [Isaac Lab assembly blog](https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/) |
| Newton industrial users (2026) | Skild AI; Samsung + Lightwheel | **Yes** | Connector insertion with Newton SDF + hydroelastic contact. Hose-connector insertion with MJWarp coupled to a VBD cable. | Proof that the cable-insertion twin is on NVIDIA's roadmap. A pitch slide. | [Newton blog](https://developer.nvidia.com/blog/newton-adds-contact-rich-manipulation-and-locomotion-capabilities-for-industrial-robotics) |
| WireCraft (CoRL 2026 spotlight) | U Toronto group | Simulator not stated | A DLO benchmark including connector insertion, with articulated and deformable cable models. Sim data adds 15-65 pp on a real UR5. | Evidence that an articulated (rigid-chain) cable is an accepted approximation | [arXiv 2606.18097](https://arxiv.org/abs/2606.18097) |

## Mirror modes for ~1 mm insertion, ~0.1 s servo lag, no F/T

| | (a) Lockstep twin | (b) Rehearse -> replay, twin monitors | (c) Sim runs a short horizon ahead (MPC-like) |
|---|---|---|---|
| Loop | Each tick: sim policy -> servo batch -> read `state()` -> write back to sim | Plan + rehearse the whole segment in sim (any speed) -> send the timed trajectory in servo batches -> the ghost follows the real arm; the monitor compares | Each tick: clone the twin, roll 0.2-0.5 s ahead, send the first part. The prediction error vs. the real state is the disagreement. |
| Fit with `cell_api` | Poor. A REQ/REP round trip each tick, Wi-Fi jitter, and the 1 s self-stop fires on any sim hiccup (shader compile, GC). | **Good.** `servo(times, positions)` is built for timed batches. `state()` can poll at its own rate. | Medium. Same as (b) in transport, but needs a tight loop. |
| Sim speed needed | Exactly real time, every tick | None (rehearsal can be slower than real time) | Faster than real time plus cheap state clone/reset. Isaac Sim single-env has no cheap clone; Isaac Lab/Newton multi-env could. |
| Disagreement signal | Weak. Writing the real state back erases the sim's own prediction for the arm. Only objects can disagree. | Clear. (1) ghost vs. plan with a lag model, joint and TCP error; (2) perceived plug/port pose vs. twin; (3) during insertion: TCP stops advancing while joint error rises = jam (no F/T needed); estimated wrench from motor currents as a weak extra. | Best in principle (a physics-predicted error), but it needs a good contact model and dynamics. URDF inertias and drive gains are guesses today. |
| Safety | The real arm executes untested sim output live | Every motion is rehearsed before it runs; abort = stop sending (arm stops <=1 s) or `stop` | Like (a), plus a prediction check |
| 1-day effort | Medium, fragile | **Low-medium** | High |
| Pitch value | "Real follows sim" (Real-is-Sim) | "Sim rehearses, real executes, twin watches and resyncs." Ghost overlay visual. | Strongest story, weakest demo |

**Recommendation: (b), with a lag-model predictor as a mini (c).**
Concrete v3 loop:
1. **Sync:** read `state()` -> teleport both arms. Set plug/port poses from the latest perception (cam1 / wrist cam via
   KIT-ADR-005 calibrations). Attach the grasped plug to the TCP with a fixed joint.
2. **Plan + rehearse** the next segment (reach, pre-insert, insert) in sim. Check joint limits, collisions and, for the
   insert, SDF contact depth. Fail -> replan, or ask for a re-estimate.
3. **Execute** with servo batches (~0.2-0.5 s each, slow near the port, e.g. 2-5 mm/s; 0.1 s lag x 5 mm/s = 0.5 mm).
4. **Monitor** at ~30-60 Hz: expected(t) = plan(t - 0.1 s) (or a first-order filter of the plan). Abort when the TCP
   error exceeds ~2 mm in free motion or ~0.5-1 mm in the insert phase, or on a jam signature, or when perception and twin
   disagree on object pose by more than ~1 mm. (Thresholds are starting guesses; tune on dry runs.)
5. **Resync** on abort or at fixed checkpoints (e.g. at pre-insert): new perception -> twin -> go to 2.

This keeps "the same controller drives sim and real" true. The planner/policy only ever talks to the twin's leader arm;
a small "mirror" module turns the leader's rehearsed trajectory into servo batches. Turning the mirror off = pure sim
(the Real-is-Sim switch).

**What changes for v4 (merge with the v2 pose pipeline):**
- v2's pose estimator becomes the twin's resync source (step 1) and the second disagreement channel (step 4). Keep a
  single interface: `perceive() -> {object: pose, covariance, stamp}`. The twin needs no other change.
- v2's trajectory generator becomes the "policy in sim" (step 2). Rehearsal becomes a check on v2's trajectory before
  execution.
- Use the pose covariance in the monitor: abort only when the disagreement is larger than the estimator's own uncertainty.
- v4 upgrade path to (c): move the rehearsal into Isaac Lab / Newton with N parallel twins that sample pose uncertainty.
  This gives "sim ahead" predictions and success odds before each insert. It is also the place for an RL insertion
  residual (Factory/AutoMate style) or a GR00T policy.

## Cable

- **Isaac Sim 6.0.x:** Newton cables, Cosserat rods and deformables are "not yet supported" in the Isaac Sim integration
  (NVIDIA staff, forum, 2026-08-25). PhysX deformables in 6.0 are the new volume/surface FEM bodies (beta schema). They
  need a tet mesh. A thin cable needs many small elements, which makes it slow and stiff/unstable, and it is not worth it.
- **Standalone Newton** has a VBD cable (Samsung/Lightwheel hose insertion). Isaac Lab marks cable support experimental
  and CUDA-only, and Newton 1.5 still changed cable helpers. Speed numbers are not published. It is not usable on day 1.
- **Does the cable matter for the twin?** Mostly no. The gripper holds the plug close to its connector. The cable adds a
  small pull or torque on the plug, which shows up as a slight grasp offset. Vision catches that offset at the pre-insert
  checkpoint better than any cable model could. The cable matters when pulling a plug out of its clamp, and that step is
  scripted (v1).
- **Recommendation:** plugs are rigid bodies (SDF colliders for the insert). They are welded to the TCP after grasp
  (fixed joint or kinematic follow) and released at the end. Ignore the cable in physics. Optional: draw it as a
  visual-only spline or a 10-20 capsule chain with joints and no collisions with the board, so the twin "looks right" in
  the demo. A capsule-chain (articulated) cable is the accepted approximation (WireCraft offers it next to the deformable
  model). Pitch line: "cable physics moves to Newton VBD when Isaac Sim integrates it."

## Risks

- **The twin's precision is bounded by perception and calibration.** The `layout.yaml` poses are ESTIMATES. "Sim at ~100%
  precision" is an assumption, not a fact. Say so in the pitch.
- The scene has never been opened in Isaac Sim 6.0.0. Drive gains and link masses are guesses (the URDF has no inertias).
  Make the leader arm effectively kinematic (high-stiffness drives or teleport along the plan). Use physics only for the
  plug-port contact.
- Isaac Sim 6.0.0 had bugs fixed in 6.0.1+ (e.g. the Newton + ROS 2 joint state crash). Stay on PhysX, avoid ROS graphs,
  and do not upgrade today.
- 16 GB VRAM is exactly the minimum: keep RTX cameras to 1-2 and use a low resolution.
- Wi-Fi jitter to the gateway, and `state()` is request/reply polling. Measure the real ghost rate before setting
  thresholds.
- Every sim-generated motion is a "new motion" under the cell rules: someone at the E-stop. STOP is never gated by the twin.
- Monitor thresholds are untested guesses. Run dry runs in air first, then with the plug 10 mm above the port.
- Hype to avoid in the pitch: Cosmos as a live twin, GR00T doing mm insertion tomorrow, Newton cable in Isaac Sim today.

## Sources

- Real-is-Sim: https://arxiv.org/html/2504.03597v2 , https://real-is-sim.github.io
- Embodied Gaussians: https://arxiv.org/abs/2406.10788 , https://embodied-gaussians.github.io , https://developer.nvidia.com/blog/building-robotic-mental-models-with-nvidia-warp-and-gaussian-splatting/
- RialTo: https://arxiv.org/abs/2403.03949
- ACDC digital cousins: https://arxiv.org/html/2410.07408v2 , https://digital-cousins.github.io
- Isaac Sim 6.0.0 release notes: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/overview/release_notes.html
- Isaac Sim 6.2.0 release notes: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/overview/release_notes.html
- Isaac Sim 6.0 GA (2026-06-08): https://forums.developer.nvidia.com/t/isaac-sim-6-0-general-availability/372621
- Isaac Sim 6.0 requirements: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html
- Articulation API 6.0.0: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.core.experimental.prims/config/python_api.html
- Robot simulation snippets 6.0.0: https://docs.isaacsim.omniverse.nvidia.com/6.0.0/python_scripting/robots_simulation.html
- Joint state pub/sub tutorial: https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/digital-twin-robotics/05-create-joint-state-publisher-and-subscriber.html
- Newton + ROS 2 joint state crash (6.0.0): https://forums.developer.nvidia.com/t/isaac-sim-6-0-0-newton-physics-ros-2-joint-state-action-graph-addition-system-crash/371539
- Newton cable not in Isaac Sim 6.0.1: https://forums.developer.nvidia.com/t/isaac-sim-6-0-1-newton-engine-cable-cosserat-rod-example-cable-twist-support-how-to-convert-physx-usd-to-newton/381163
- Newton 1.0 blog: https://developer.nvidia.com/blog/newton-adds-contact-rich-manipulation-and-locomotion-capabilities-for-industrial-robotics
- Newton releases: https://github.com/newton-physics/newton/releases
- Isaac Lab deformables / cable (experimental): https://isaac-sim.github.io/IsaacLab/main/source/concepts/deformables.html
- Isaac Lab 3.0: https://forums.developer.nvidia.com/t/nvidia-isaac-lab-3-0-now-available/387354
- Mega blueprint: https://blogs.nvidia.com/blog/mega-omniverse-blueprint , https://build.nvidia.com/nvidia/mega-multi-robot-fleets-for-industrial-automation/blueprintcard
- Isaac for Manipulation: https://nvidia-isaac-ros.github.io/reference_workflows/isaac_for_manipulation/index.html
- Cosmos Predict 2.5: https://github.com/nvidia-cosmos/cosmos-predict2.5 , https://research.nvidia.com/labs/cosmos-lab/cosmos-predict2.5 , timing: https://docs.nvidia.com/cosmos/latest/predict2/model_matrix.html
- Policy eval with video world models: https://arxiv.org/html/2511.11520v3
- GR00T-Dreams: https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models ; GR00T N1.6: https://research.nvidia.com/labs/gear/gr00t-n1_6
- Wandelbots NOVA unified controller: https://docs.stg.wandelbots.io/nova/26.6/nova-api/core-concepts/unified-controller-interface ; NOVA + Isaac Sim: https://developer.nvidia.com/blog/building-custom-robot-simulations-with-wandelbots-nova-and-nvidia-isaac-sim/
- MJPC on hardware: https://arxiv.org/html/2503.04613v2 ; MJPC: https://arxiv.org/pdf/2212.00541
- Drake HardwareStation: https://manipulation.csail.mit.edu/robot.html
- Phantom robot: https://ntrs.nasa.gov/citations/19910050529
- RAPT: https://huggingface.co/papers/2602.01515
- Factory: https://arxiv.org/pdf/2205.03532v1.pdf ; IndustReal: https://arxiv.org/html/2305.17110 ; Isaac Lab assembly: https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/
- WireCraft: https://arxiv.org/abs/2606.18097
- Local: `code/sim/README.md`, `code/cell/forgisx-cell-api/cell_api/client.py` (state() is ZMQ request/reply; servo(times, positions)).

Not verified: RialTo's and ACDC's simulator; RAPT's affiliation; the Isaac Lab 3.0 / Isaac Sim 6.0.0 pairing; Isaac Sim
real-time factor with SDF contacts on this laptop; the ghost poll rate over Wi-Fi; the Cosmos Predict 2.5 per-clip time.
