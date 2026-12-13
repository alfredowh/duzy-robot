# KIT-ADR-006 - v3: a real2sim twin; rehearse in Isaac Sim, replay on the real arm, a monitor watches

**Status:** PROPOSED (alfredo agreed each point, 2026-12-12 evening; the team confirms); amended 2026-12-13 (Amendment 1, PROPOSED)
**Date:** 2026-12-12
**Deciders:** alfredo, 2026-12-12 ("we do have a realtime real2sim pipeline and run the policy or rehearsed in the sim ... the cable insertion is done by mirroring the policy ran in sim and mirrored in the real"; "the easier is the one we should try"; "I would actually prefer all the obj in sim bcs it might be shift in real")
**Supersedes:** -
**Amends:** -
**Relation:** KIT-ADR-004, KIT-ADR-005; docs/PLAN.md v3 (proposed)
**Topic:** sim, architecture
**Sets:** v3 mirror mode = rehearse in sim then replay the same servo batches on the real arm; the same controller code via a SimCell with cell_api.Cell's interface; every object a prim updated by batched pose writes; a layered disagreement monitor; the v3 case is the pick (not the plug-in); live twin on the laptop, the Brev GPU on demand if the laptop is too slow; L0 on the cell's Jetson only if the null run shows it matters.
**Evidence:** _analysis/2026-12-12-real2sim-v3-brainstorm/ (design.md, research/A, B, C)

## Context

v1 scripts the take-out and the move and closes the loop only for the insertion. v2 (Kosma, design pending) computes
the trajectory from 6-DoF poses. alfredo's v3 idea: a real-time real2sim twin in Isaac Sim, the motion run in sim and
mirrored on the real UF850, the twin kept in sync during the rollout and resynced when sim and real disagree, like
a virtual controller running next to the real one. The pitch is 2026-12-13 17:00, so v3 is pitch + partial prototype.

## Decision

1. **Mirror mode: rehearse, then replay.** Each segment is planned and rehearsed in sim, then sent to the real arm as
   the same timed `servo()` batches. A ghost arm follows the real joints. Lockstep (rejected: Wi-Fi jitter, 1 s
   self-stop, erases the prediction) and sim-runs-ahead (roadmap, v4) are not used now.
2. **The same controller**: a `SimCell` with `cell_api.Cell`'s methods, forked from the organisers' `FakeCell`, runs
   the cell's own `ServoLoop` on the Isaac Sim UF850 with sim time. Wandelbots NOVA was checked and is not used (no
   UFactory robot); not cited in the pitch (alfredo: "dont cite NOVA").
3. **Scene update**: every object is a prim; batched pose writes with a per-object rate and deadband; a free object is
   teleported, a grasped one gets its in-hand offset, an object in contact is never teleported (stop instead). A
   benchmark decides whether slow objects drop to on-trigger only.
4. **Monitor**: L0 at 125 Hz (joints vs lag-shifted rehearsal, effort, gripper) stops at once; L1 at 1-5 Hz
   (render-and-compare from cam1, pose residual) resyncs. Every pose source goes through one `PoseEstimate` interface,
   so v2's estimator plugs in (v4).
5. **The v3 case is the pick** (pick, lift, move to hover above the socket). The plug-in stays with the v1/v2 closed loop.
6. **The cable is not simulated**; plugs are rigid with SDF colliders. Newton stays on the roadmap for later use cases
   (cable, many parallel twins, differentiable tuning); revisit after the pitch (alfredo: "i dont want to limited to not
   considering newton").
7. **Compute**: live twin, SimCell, monitor and UI on the laptop (Isaac Sim 6.0.0, headless); training and batch
   rehearsal on the RTX PRO 6000 box. If the laptop shows a latency or runtime problem, the twin moves to the Brev L40S,
   started on demand and stopped when idle (P17); the laptop stays the only link to the cell.
8. **L0 on the Jetson only if the null run shows it matters** (Wi-Fi RTT p99 > ~50 ms or a dropout > ~200 ms): a
   small plain-Python watchdog next to the gateway, the organisers allow it (alfredo, 2026-12-12). Otherwise nothing
   new runs on the Jetson.
9. **Owner** of the twin and the monitor: alfredo.

## Consequences

- Every real motion is rehearsed before it runs; STOP stays ungated (rule 01).
- A null run at the cell (someone at the e-stop) is needed before any threshold means anything.
- `scene.usda` has never been opened in Isaac Sim: that is the first blocker.
- v4 (v2 + v3) stays open until v2's design is known.

## Amendment 1 (2026-12-13): two sync levels, the board as the anchor, camera frames from the cell's ROS 2 topics

**Status of this amendment:** PROPOSED (alfredo, 2026-12-13; the team confirms; point A6 also needs the organisers' ok).
**Deciders:** alfredo, 2026-12-13: "maybe we can define into 2 problems, one is more higher level disagreement, etc. at
least when the black board where the plugs are located ... making a regular checker (not high frequency like for the
insertion or picking case bcs for that task we need more precision) ... both dont have to be the same solutions but can
be one solutions, only by the case of inserstion and pick we need realtime performance"; "about the latency issue of
the camera, we can solve this by using the ros2 topic camera imgs, make sure it has the spec and config that we already
had"; later the same morning: "i think kosmas model is not the solution, we can use another model if we want to
ideally without any training and nvidia works. and we can run the camera first without the change of camera img
sources. and run the model in our local or maybe in nvidia gpu if that a bigger models".

**Why.** The first real-arm runs (2026-12-13-04..09) showed that the scene values were measured by hand: the SC
pre-grasp was ~19.5 mm off because of the chain robot base -> table height -> board. The team repositioned the setup at
04:28, so the hand values are stale again. Points 3 and 4 above assume a twin that starts out right and only keeps it in
sync; nothing registers the scene first. Camera frames through `cell_api`'s `image()` are slow: cam2 ~1.5 s per frame,
cam1 60-80 ms, over an event Wi-Fi with >1 s gaps. cam1's extrinsics are ~18-21 mm off in z.

**What changes from points 3-5 (the rest stays):**

- **A1. Two problems, two levels** (refines point 4; L0 stays as it is):

  | | Level 1: scene sync | Level 2: real-time sync |
  |---|---|---|
  | Question | Is the board (holders, ports, parked plugs) where the twin has it? | Where is the plug relative to the gripper, now? |
  | When | The first run is the check (startup), then regularly: before each pick, or every few s | Only during the pick and the insertion |
  | Precision, rate | A few mm; ~0.1-1 Hz; not real-time | ~1 mm (connector tolerance); 10-100 Hz |
  | On disagreement (above the measurement uncertainty) | Move the board in the twin and replan: allowed, nothing is in contact | Never teleport (point 3): correct the motion or stop |

  Both use one pipeline: a pose from the `PoseEstimate` interface -> compare with the twin -> act. Only the rate, the
  precision, the sensors and the reaction differ. One estimator may serve both if it meets Level 2.
- **A2. The board is the anchor of Level 1.** It is one rigid part with CAD; every holder and port follows from its one
  pose. It is measured **in the robot base frame through the wrist camera** (BB's hand-eye, 2.0 mm rms) from a fixed
  viewing pose, so the base -> table height chain drops out. Level 1 replaces measuring again by hand after a setup
  change. cam1 render-and-compare (point 4's L1) stays as a coarse check until cam1 is calibrated again.
- **A3. Level 2 watches the plug, not only the arm.** L0 compares the joints, the current and the gripper with the
  rehearsal; it catches a collision but not a plug 3 mm off in the jaws. Level 2 adds the plug's pose relative to the
  gripper from the wrist camera. **Scope
  change to point 5:** the insertion joins v3's real-time level; the v1/v2 closed loop stays the fallback.
- **A3b. The pose model: training-free, NVIDIA where possible, not M3T** (alfredo, 2026-12-13). It takes the CAD
  mesh of the board or the plug and needs no training on our parts. Candidate: NVIDIA FoundationPose (6-DoF estimate
  and tracking from a mesh). It needs depth and the cell has no depth camera: depth from two or more wrist-camera
  views at known arm poses (kinematics + BB's hand-eye; e.g. NVIDIA FoundationStereo on the pair), or an RGB-only
  model (e.g. MegaPose, NVIDIA co-authored, slower). Chosen by a test on real frames, not here.
- **A4. Camera frames from the cell's ROS 2 topics, not from `image()`.** The cell's `camera_system` publishes
  `/cameras/<name>/image` (JPEG at the dataset size and rate, with `header.stamp`; organisers' guide, section
  recording). Subscribe to it where it is published, on the Jetson (ROS 2 Jazzy), and match frames to the robot state by
  `header.stamp`, not by arrival time.
- **A5. Same spec and config as before** (`configs/calibration/README.md`):
  - cam2 (wrist, Lucid PHX032S-C): 1024x768 in the dataset mode (2x2 binning of 2048x1536), fisheye intrinsics at
    1024x768 (Michał's file, the one the twin and M3T already use); extrinsics = BB's `T_tcp_cam` (decision 2026-12-12
    22:30).
  - cam1 (Basler acA1920-40uc): BB's `T_base_cam` with nominal intrinsics, taken before cam1 moved: to calibrate again
    after the repositioning.
  - Ignore the topic's `/cameras/<name>/camera_info`: it holds zeros until the organisers' wizard calibrates, and cell
    04 has no calibration node.
  - The reader checks each frame's size against the calibration's size and refuses a mismatch (`image()` gives the full
    frame outside the dataset mode, the topic gives the dataset size).
- **A4b. First without changing the cameras' sources** (alfredo, 2026-12-13): the cameras stay in the full mode; the
  frames come from what flows now (`/cameras/<name>/video`, H.264, through the cell's running foxglove_bridge on port
  8765, or `image()` for a still arm). The dataset mode (`/image`) only if these turn out too slow or too lossy.
- **A6. Where it runs** (alfredo, 2026-12-13): the pose model on the laptop (RTX A5500, 16 GB), or on the Brev GPU
  (L40S) if the model is too big; not on the Jetson, which is near full. The fast stop check L0 stays on the Jetson. Reading ROS topics is cell access outside
  `cell_api` (rule 2): read-only, nothing published to the cell's topics, and only with the organisers' ok, as for L0.

**Checked on the Jetson, 2026-12-13 ~05:57 (read-only, nothing changed; ROS 2 Jazzy, domain 0, Fast DDS):**

- Per camera: `/cameras/<name>/image` (`sensor_msgs/CompressedImage`, JPEG, sensor-data QoS = BEST_EFFORT),
  `/video` (`foxglove_msgs/CompressedVideo`, H.264, the live view, 5 Mbit/s), `/camera_info` (latched), `/stats`; plus
  `/cameras/settings` and the services `<name>/set_mode` and `<name>/get_snapshot`.
- **`/image` is silent now: 0 frames in 10 s.** The node publishes it only in the **dataset** mode; both cameras run in
  the **full** mode. The mode changes through `set_mode` or when a recording starts (`cell_api`; the cameras stay in
  the dataset mode after an episode).
- Full mode now: cam2 (Lucid 264002530) 2048x1536 BayerRG8 at 10 fps, auto exposure up to 48 ms (blur when the arm
  moves), auto gain at 48; cam1 (Basler 25310762) 1920x1200 at 20 fps, 3 ms. Dataset mode (cell.yaml): cam2 1024x768
  (2x2 binning) at 15 fps, which matches the 1024x768 fisheye calibration of A5; cam1 at 15 fps.
- `/video` flows now: cam1 21 Hz, cam2 10.5 Hz; capture stamp -> received on the Jetson p50 83/104 ms, p95 ~300 ms
  (cam2 through `image()` from the laptop: ~1.5 s per frame). Lossy H.264; its frame size not checked.
- Jetson: 6 cores, load ~6.5 (the camera nodes alone ~1.1 and ~0.7 cores), 5.2 GB memory free. A model on the Jetson does
  not fit (A6). For Level 2's rate over Wi-Fi, a wired link to the laptop (the gateway already binds the Jetson's
  wired address 192.168.16.30) may be needed.
- The cell's foxglove_bridge (WebSocket) answers on 192.168.252.29:8765 from the laptop (TCP check). Not in the teams'
  guide: read-only use, organisers' ok as in A6's rule-2 point.

**Consequences.** Until Level 1 exists, every setup change needs a one-off wrist-camera check of the board before a
pick. docs/PLAN.md v3 work package 7 (disagreement monitor) grows by Level 1 and the plug part of Level 2: to update
there once the team agrees.
