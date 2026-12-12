# B. Keeping the twin's objects in sync, and detecting sim-vs-real disagreement

Date: 2026-12-12. Research only (web + repo reading), no robot use. Context: `00-context.md`.
Status: input to the v3 brainstorm. Nothing here is decided.
Marking: **[NV]** = NVIDIA tool or NVIDIA co-authored work. **[non-NV]** = not NVIDIA. **(unverified)** = I could not confirm it from a source.

## 1. Summary (5 bullets)

- **Most of the twin is kinematics, not vision.** The board is fixed and its socket pose is taught (cable brainstorm, section 0).
  The plug in the gripper is FK x grasp offset. Vision only has to (a) check the board pose now and then and
  (b) measure the in-hand plug offset after each grasp. That is cheap and fits one day.
- **FoundationPose [NV] needs depth, and we have none.** Options without depth: the RGBTrack hack (FoundationPose with zero
  depth, about 20 % lower recall), MegaPose-RGB [NV] (slow, only for re-registration), stereo from two wrist-camera views
  plus FoundationStereo [NV] (2-day risk), or fiducials (works today). None of them reliably reaches the ~1 mm
  tolerance from cam1 (about 0.7 mm per pixel). Insertion still needs compliance or a search.
- **The best cheap disagreement signals are the robot's own.** Use the lag-compensated joint/TCP tracking residual, the effort and
  TCP-wrench residual against a free-space baseline, the gripper width and heartbeats, all at 125 Hz on the laptop. They catch
  collisions, jams, lost grasps and dropped servo batches within about 0.1 s. Vision signals come at 1-15 Hz; a VLM
  (Cosmos Reason 2 / Cosmos 3 [NV]) only at phase boundaries, taking seconds.
- **Render-and-compare is the pitchable NVIDIA piece.** An Isaac Sim camera uses the calibrated cam1 intrinsics and extrinsics,
  and a Replicator instance mask is compared with the real mask (SAM2 via Isaac ROS [NV], or a simple background difference).
  That gives per-object silhouette IoU and an edge distance at 1-5 Hz. It is shown live as a "disagreement heat map". This is the same idea
  as FoundationPose's refiner and Diff-DOPE [NV] (nvdiffrast).
- **Recommendation for tomorrow:** build L0 (robot residuals plus STOP) and L1 (render-and-compare on cam1, plus a pose residual for any pose source
  through one `PoseEstimate` interface that Kosma's v2 output can feed). Show L2/L3 (FoundationPose re-registration, Cosmos judge)
  as stretch or slides. Closest prior work is Real-is-Sim (RAI Institute, 2025) [non-NV]: a policy runs in a synced
  twin and the real robot follows. Cite it in the pitch.

## 2. Perception options

Pixel scale: cam1 is a Basler acA1920-40uc. At the earlier review's ~700 mm field of view that is ~0.7 mm/px
(`_tasks/.../review/2026-12-12-plan-review.md`). A wrist camera at 100-200 mm gives roughly 0.1-0.2 mm/px (estimate). Recordings
are 640x480, coarser still.

| Method | NVIDIA? | Input | Accuracy (honest) | Rate | Runs where | 1-day? |
|---|---|---|---|---|---|---|
| FoundationPose, research repo | NV | RGB-D + first-frame mask + CAD | YCB-Video ADD-S AUC 97.4 (model-free); the paper gives no mm numbers. With good close-range depth: ~mm (unverified) | estimate ~1.3 s per object; tracking ~32 Hz (RTX 3090) | laptop A5500. Isaac ROS gives ~7 GB peak GPU (FP32) | **No depth = no**, unless a depth source exists. Docker build ~1-2 h |
| Isaac ROS FoundationPose (TensorRT) | NV | RGB-D + mask (RT-DETR or SAM) + mesh | same model | model card: Orin 4.7 est/s, 46 track/s | x86 RTX or Jetson AGX Thor. **Orin Nano 8 GB: users fail to build the TRT engine** (forum). Latest docs (5.1) target ROS 2 Lyrical; the cell runs Jazzy | Not on the cell's Nano. On the laptop: install risk |
| RGBTrack (FoundationPose with zero depth + XMem + Kalman) | non-NV authors, builds on NV model | RGB + CAD | recall 0.71 vs 0.89 for RGB-D FoundationPose (YCBInEOAT). Depth along the optical axis is from mask size → the weakest axis | ~22 FPS (3090) | laptop | Maybe. Code "will be public" (unverified that it is) |
| MegaPose, RGB model | NV (+Inria) | RGB + bbox + CAD | coarse-to-fine render-and-compare. mm-level unlikely on small parts (unverified) | ~1.7 s per detection | laptop | Only as L2 re-registration |
| Diff-DOPE (refiner, no training) | NV | RGB (+mask, +depth optional) + CAD + initial pose | best with mask + depth. Refines an initial pose | seconds (unverified) | laptop (CUDA kernels) | Stretch. Good pitch story (render-and-compare) |
| DOPE / CenterPose (Isaac ROS) | NV | RGB | DOPE needs per-object synthetic training (hours to a day). CenterPose is category-level, no connector category | real time | laptop / Jetson | No |
| FoundationStereo / Fast-FoundationStereo (`isaac_ros_foundationstereo`) | NV | rectified stereo pair | zero-shot metric depth. Close-range accuracy depends on baseline (unverified for us) | FoundationStereo heavy; the Fast variant aims at real time (unverified) | laptop | Only with two wrist-camera views at known FK poses (motion stereo) → then FoundationPose. 2-day job |
| Depth Anything V2 metric | non-NV | RGB | scale errors at cm level on tabletops. **Not mm** | real time | laptop | No (for mm) |
| SAM2 (`isaac_ros_segment_anything2`) | NV wrapper, Meta model | RGB + prompt | masks only | near real time | laptop. Jetson Thor validated | **Yes**, as the mask for IoU or FoundationPose |
| nvblox | NV | depth + pose | voxels at cm level, for collision maps | real time | - | No (not object pose) |
| Fiducials: ChArUco (cell `calibrate`), AprilTag (`isaac_ros_apriltag`, GPU) or OpenCV ArUco | AprilTag node NV, others non-NV | RGB | sub-mm to mm at close range with good intrinsics. ~1-2 mm from cam1. **Measure it ourselves**; the literature gives no clean number | >30 Hz | anywhere, even the Jetson | **Yes.** A tag on the board and on a finger. The SC plug is too small for a tag |
| Relative visual alignment (plug tip and socket in the same image) | non-NV | RGB | cancels hand-eye and robot errors. Best available at 0.7 mm/px | 15 Hz | laptop | Yes (already in the cable brainstorm) |
| Kosma's v2 estimator | ? | ? | ? | ? | ? | Plug it into the same `PoseEstimate` interface (section 4) |

Verdict: no RGB-only method gives a reliable < 1 mm pose of the SC plug from cam1. Use vision to decide *whether* the
twin is right, and FK plus the taught socket pose for *where* things are. Leave the last mm to compliance or a spiral search.

## 3. Disagreement signals

Rates assume state() at ~125 Hz and cam1 at ~15 fps. Every threshold comes from a "null run" (section 4.3). The numbers
below are starting guesses, marked as such.

| Signal | How computed | Rate | Noise / threshold | Catches what |
|---|---|---|---|---|
| Heartbeat / staleness | age of the last state(), last frame and last servo batch. Wi-Fi RTT (3-17 ms seen) | 125 Hz | hold if state age > 50 ms or frame age > 200 ms (guess) | gateway or Wi-Fi drop. The cell stops by itself 1 s after the last batch |
| Joint tracking residual | `q_meas(t) - q_cmd(t - lag)`, lag ≈ 0.1 s fitted in the null run. Also TCP via FK: `‖p_sim - p_real‖` in mm | 125 Hz | uncompensated lag alone is ~0.05 rad at 0.5 rad/s, so compensation is a must. Soft = 3σ of the null run. Hard = 2 mm TCP (guess) | collision, blocked motion, protective stop, dropped batches, wrong sim robot model |
| Effort residual | `effort_meas - effort_expected`. "Expected" = same trajectory recorded in free space (rehearse-then-replay gives this for free) or the Isaac Sim articulation's inverse dynamics | 125 Hz, low-pass ~10 Hz | from motor currents, so noisy. Friction and motor constants are the known error sources. Soft = 4σ, hard = 8σ (guess). Measure σ first | unexpected contact, jam, cable pulling, early or late contact vs sim |
| TCP-wrench residual | `extras.estimated_tcp_wrench` minus its free-space baseline at the same pose. Frame not documented yet | 125 Hz | expect several N of noise (unverified). Good for contact yes/no, not for force magnitude | contact timing: real touches before the sim says → pose error along the approach axis |
| Sim contact vs real contact | sim contact flag (PhysX contact report on plug vs board) vs real wrench or effort step | event | compare event *times* along the path. Δ > 1-2 mm of travel = disagreement | plug or socket depth error. Needs SDF colliders in sim; the current USD has a kinematic plug |
| Gripper width | width after closing vs the plug's CAD width. Width at grasp vs during transport | 10-125 Hz (check what cell_api gives) | ±0.3 mm (guess). Width → 0 = lost | missed grasp, slip, plug dropped |
| Pose residual | `T_sim⁻¹ · T_est` → (Δt, Δθ). Normalise with the estimate's covariance Σ: `d² = eᵀ Σ⁻¹ e` | 1-15 Hz (per pose source) | resync if d² > χ²₆(0.99) = 16.8 for 3 frames running, **and** ‖Δt‖ > 0.5 mm (half the tolerance). No Σ given → use frame-to-frame jitter over the last N frames | object moved, wrong grasp offset, board knocked |
| Render-and-compare: silhouette IoU | Isaac Sim camera with cam1 K, distortion and extrinsics. Replicator `instance_segmentation` per object vs the real mask (SAM2 box-prompted from the rendered bbox, or background difference) | 1-5 Hz | IoU < 0.8 for small parts, < 0.9 for the board (guess). Calibrate on a null run | object missing or moved, cam1 calibration drift (the robot's own IoU drops), cable occluding |
| Render-and-compare: edge distance | Canny on the real image, edges of the rendered depth or mask, chamfer distance in px → mm with the px/mm scale | 1-5 Hz | > 2 px mean (≈1.4 mm on cam1) (guess) | finer offsets than IoU. Wrist camera gives ~5x finer |
| Render-and-compare: score network | FoundationPose ScoreNet (or Diff-DOPE loss) on the rendered vs real crop | on trigger | relative: score drop vs the start-of-run score | the "learned" version of the above. Needs the FoundationPose stack |
| Outcome check | after each skill, sim predicts the outcome (plug in hand / plug seated at depth d). Compare with width, wrench and wrist image | per phase | discrete pass/fail | failed grasp, half-seated plug |
| VLM judge | Cosmos Reason 2 (8B free API on build.nvidia.com, or 2B local) or Cosmos 3 Edge. Prompt with the real frame + the rendered twin frame: "same state? plug seated?" | per phase, 1-10 s (unverified) | yes/no + an explanation. Never on its own a reason to stop | semantic errors: wrong port, cable snag, foreign object. AHA [NV] is the research version |

## 4. Layered monitor and resync policy

### 4.1 Layers

| Layer | Rate | Where | Signals | Action on hard breach |
|---|---|---|---|---|
| L0 reflex | every state() tick, 125 Hz | laptop, plain Python/numpy | heartbeat, joint/TCP residual, effort and wrench residual, gripper width | **STOP now** (cell stop / stop sending servo batches). Never gated, never waits for vision |
| L1 watch | cam1 15 fps → 1-5 Hz | laptop, next to Isaac Sim | render-and-compare IoU + edges. Pose residual from any `PoseEstimate` source (fiducials, Kosma, FoundationPose) | soft resync of objects (4.2). Repeated breach → pause |
| L2 re-register | on trigger, and at each phase boundary | laptop or remote GPU (RTX PRO 6000 box / Brev L40S) | full pose estimate (FoundationPose / MegaPose / Diff-DOPE refine), wrist-camera close-up | teleport sim objects, replan, resume |
| L3 judge | phase boundaries | remote (build.nvidia.com API or GPU box) | Cosmos Reason 2 / Cosmos 3 on real + rendered frame | log + explain. Ask a human on "no" |

This "fast statistical check + slow VLM check" split matches Sentinel (Stanford + NVIDIA, CoRL), which found that neither
detector alone covers all failure types.

### 4.2 Resync policy (state machine)

- **AGREE.** All residuals inside the soft band. Sim keeps running. The sim robot always follows the measured joints
  (the robot is never teleported). Free objects get a slow blend toward the estimate, as Real-is-Sim does with its
  "fictitious forces".
- **SOFT DISAGREE.** Pose residual d² over the gate for ≥ 3 frames, or IoU under the soft gate. Object not in contact →
  pause sim-ahead, teleport the sim object to the estimate (`set_world_pose`), replan the rest, resume.
  Object in the gripper → update the **in-hand offset**, not the world pose. Object in contact with the board →
  do not teleport, since that can cause penetration and a physics blow-up. Go to HARD.
- **HARD DISAGREE.** Any L0 hard breach, a lost grasp, staleness, or two soft resyncs in one phase. **Stop the arm**, freeze
  sim, run L2 from a safe retreat pose, then resume or ask a human.
- **Insertion phase.** The board is fixed and the socket is taught, so the port is frozen in sim. Only the in-hand offset may
  change. Disagreement here is mostly effort/wrench vs the expected contact profile, and insertion depth.
- **Periodic resync** at every phase boundary, even when all signals agree. It catches slow drift under the thresholds.
- **Mirror modes.** Lockstep: the residuals are real vs sim at the same tick. Rehearse-then-replay: the residuals are real
  vs the recorded rehearsal (best, because the effort baseline comes free). Sim-runs-ahead (MPC-like): the residual
  is real vs the prediction made one horizon ago. The same monitor code serves all three.

### 4.3 Null run and the v4 interface

- **Null run (do first, ~30 min on the cell, with someone at the e-stop).** Static scene for 60 s, then the planned path
  in free space 3x. Record state() and cam1. From it: the lag, σ of every residual, and the static IoU and pose bias. A
  biased cam1→base calibration shows up here as a constant pose residual. Subtract it, or every frame triggers a resync.
- **One interface for v2 and v3.** `PoseEstimate {object_id, frame, T (4x4), cov (6x6) or None, score, stamp, source}`.
  The monitor does not care whether it came from Kosma's estimator, a fiducial or FoundationPose. v4 = Kosma's poses
  feed this monitor unchanged.

## 5. Prior work

**Closest to v3**
- Real-is-Sim (Abou-Chakra et al., RAI Institute + QUT, 2025) [non-NV]. A policy runs only in a synced twin (Embodied
  Gaussians). The real robot mirrors the sim joints, and corrections come from real RGB. https://arxiv.org/abs/2504.03597
- Wandelbots NOVA virtual/real controllers [non-NV] (in `00-context.md`): the same controller drives both, but there is no object sync.

**Object real2sim and render-and-compare [NV]**
- FoundationPose (CVPR 2024): render-and-compare refiner plus a score network. Estimate ~1.3 s, tracking ~32 Hz (3090), RGB-D.
  https://arxiv.org/abs/2312.08344 , https://github.com/NVlabs/FoundationPose
- Isaac ROS FoundationPose (TensorRT, ~7 GB peak, mask from RT-DETR):
  https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_pose_estimation/isaac_ros_foundationpose/index.html
- MegaPose (NVIDIA + Inria, CoRL 2022), RGB-only model available: https://github.com/megapose6d/megapose6d
- Diff-DOPE (2023), training-free differentiable-rendering refiner (RGB, depth, edges, mask terms):
  https://arxiv.org/abs/2310.00463 , https://github.com/NVlabs/diff-dope
- Isaac Lab gear assembly sim-to-real (UR10e): SAM mask + depth → FoundationPose → RL policy.
  https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/
- IndustReal (2023): sim-trained insertion. It deals with perception noise through randomisation and a policy-level action
  integrator. https://arxiv.org/abs/2305.17110

**Failure / disagreement detection**
- Sentinel (Stanford + NVIDIA): temporal-consistency detector plus a VLM progress check. https://arxiv.org/abs/2410.04640 [NV co-authored]
- AHA (NVIDIA + UW, ICLR 2025): VLM that detects and explains manipulation failures, trained on sim-perturbed data (FailGen).
  https://arxiv.org/abs/2410.00371 [NV]
- Fail2Progress (Utah/NVIDIA per search snippet, unverified): rebuild the sim from the observation and re-predict the effect.
  Sim ≠ real → the failure is labelled a sim2real gap. Link not verified.
- RAPT (2026) [non-NV]: model-predictive OOD detection; treats the sim-real gap as a calibrated continuous signal.
  https://arxiv.org/abs/2602.01515
- Neural Fidelity Calibration (2025) [non-NV]: online residual-fidelity estimation and anomaly detection. https://arxiv.org/abs/2504.08604

**Tight insertion with visual tracking**
- Marougkas et al. (Rutgers, 2025) [non-NV]: < 1 mm insertion. The plug and socket SE(3) come from the M3T RGB-D tracker. Trained
  with a noise curriculum up to 5 mm / 5°. Even this paper needs a residual policy to absorb tracker error.
  https://arxiv.org/abs/2505.11858
- RGBTrack (2025) [non-NV, builds on FoundationPose]: depth-free tracking. https://arxiv.org/abs/2506.17119

## 6. Risks

- **No depth.** Off-the-shelf FoundationPose does not apply. Every RGB-only route is research code or a two-view hack.
- **Calibration bias beats tolerance.** Camera plus hand-eye error is about 1 mm, which is as large as the whole tolerance. Without the
  null-run bias subtraction, pose residuals fire all the time.
- **Effort and wrench noise unknown.** It comes from motor currents, and the wrench frame is not documented. Contact force *magnitude*
  comparison with sim is not credible tomorrow. Contact *timing* is.
- **Sim contact not ready.** The plug is kinematic, there are no SDF colliders and the cable is not modelled, so sim contact
  events do not exist yet.
- **16 GB VRAM.** Isaac Sim plus FoundationPose (~7 GB FP32 per Isaac ROS) plus a VLM will not fit together. Put L2/L3 on the RTX PRO 6000 box,
  Brev or the free build.nvidia.com API.
- **Versions.** Isaac ROS 5.1 docs target ROS 2 Lyrical. The cell runs Jazzy on an Orin Nano, where the FoundationPose engine
  build fails for users. Keep all perception off the Jetson.
- **Symmetry.** The SC plug and SFP are near-symmetric, so a 180° flip gives a false pose residual. Set symmetry axes
  or compare modulo symmetry.
- **Latency alignment.** Camera ~15 fps, state lag ~0.1 s, Wi-Fi jitter. Every residual must compare signals with matching timestamps.
- **Teleporting in contact** blows up the physics. The policy above forbids it.

## 7. Sources

- FoundationPose paper: https://arxiv.org/abs/2312.08344 (runtime and accuracy read from https://arxiv.org/html/2312.08344v2)
- FoundationPose repo: https://github.com/NVlabs/FoundationPose
- Isaac ROS FoundationPose: https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_pose_estimation/isaac_ros_foundationpose/index.html
- FoundationPose model card (Orin numbers): https://catalog.ngc.nvidia.com/orgs/nvidia/teams/isaac/models/foundationpose
- Orin Nano 8 GB FoundationPose issue: https://forums.developer.nvidia.com/t/gpu-limitations-of-foundation-pose-in-jetson-orin-nano-8gb/358377
- Isaac ROS FoundationStereo: https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_dnn_stereo_depth/isaac_ros_foundationstereo/index.html
- Isaac ROS SAM2: https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_image_segmentation/isaac_ros_segment_anything2/index.html
- RGBTrack: https://arxiv.org/abs/2506.17119
- MegaPose: https://research.nvidia.com/publication/2022-12_megapose-6d-pose-estimation-novel-objects-render-compare , GigaPose timing: https://arxiv.org/abs/2311.14155
- Diff-DOPE: https://arxiv.org/abs/2310.00463 , https://github.com/NVlabs/diff-dope (nvdiffrast backend not confirmed on the README)
- Depth Anything V2: https://arxiv.org/abs/2406.09414 ; tabletop scale failures: https://arxiv.org/abs/2611.20518
- ArUco accuracy (no clean mm figure): https://www.mdpi.com/1424-8220/20/17/4825 , https://arxiv.org/abs/2601.07723
- Real-is-Sim: https://arxiv.org/abs/2504.03597
- Sentinel: https://arxiv.org/abs/2410.04640 ; AHA: https://arxiv.org/abs/2410.00371
- RAPT: https://arxiv.org/abs/2602.01515 ; Neural Fidelity Calibration: https://arxiv.org/abs/2504.08604
- Isaac Lab gear assembly: https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/
- IndustReal: https://arxiv.org/abs/2305.17110 ; tight insertion (Rutgers): https://arxiv.org/abs/2505.11858
- Cosmos Reason 2: https://build.nvidia.com/nvidia/cosmos-reason2-8b/modelcard , https://huggingface.co/nvidia/Cosmos-Reason2-2B
- Cosmos 3 Edge: https://huggingface.co/nvidia/cosmos3-edge , https://nvidianews.nvidia.com/news/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai
- Current-based torque noise (general): https://arxiv.org/abs/2309.16219
- Repo facts: `configs/cell.yaml`, `_analysis/2026-12-12-cable-insertion-brainstorm/design.md` (section 0),
  `_tasks/2026-12-12-c03-kitting/review/2026-12-12-plan-review.md`, `_analysis/2026-12-12-c03-research/01-cell-api.md`.

Unverified (flagged above): VLM latency on our hardware, Fast-FoundationStereo rate, RGBTrack code release, Fail2Progress link,
UFactory 850 effort and wrench noise and frame, Diff-DOPE runtime, all thresholds marked "guess".
