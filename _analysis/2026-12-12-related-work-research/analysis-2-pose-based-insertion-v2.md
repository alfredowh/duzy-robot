# Related work 2: pose-estimation-driven insertion (the team's v2)

Date: 2026-12-12. Author: Claude (research subagent), asked by alfredo. Status: analysis, nothing decided.

**Scope.** Works on cable, connector and peg insertion that estimate plug and socket poses and plan the insertion from them (docs/PLAN.md v2: estimate poses -> trajectory A -> B -> execute -> get error -> loop).

**Cell 04, the yardstick for every work:**
- Arm: UFactory 850 behind a Wi-Fi gateway; joint servo, ~0.5 rad/s, ~0.1 s lag, 75 ms to 1 s per call.
- Force: no F/T sensor; only the controller's estimated joint torques and TCP wrench.
- Gripper: WSG 50.
- Cameras: Basler acA1920-40uc top view (RGB, ~15 fps, ChArUco eye-to-hand, KIT-ADR-005); a wrist camera still to be mounted; no depth.
- Accuracy: ~1 mm connector tolerance against ~1 mm camera and hand-eye error.
- Board fixed; the socket pose can be taught.

**Labels.**
- [full] = I read the full text or the results section.
- [abs] = abstract or project page only.
- [snip] = search-engine snippets only; details unverified.

Numbers are quoted from the sources. Lines marked "Judgement" are mine, not the papers'.

## 1. Summary

- **v2 is sound as a coarse stage, not as the whole insertion.** Every pipeline that inserts reliably from estimated poses adds a relative or contact-based last stage.
  - Where the absolute "pose -> trajectory" route works alone, it relies on industrial calibration: Lian et al. measured **<0.1 mm** hand-eye error.
  - They note that research setups have **0.5-5 mm**. Ours is ~1 mm, the same as the tolerance.
- **Most direct evidence: Insert-One (MERL/Rutgers).** It is v2 almost exactly.
  - It tracks the object and the gripper in the same camera, runs an iterative alignment loop, then a local search.
  - Moving directly to the estimated pose, then the same search: **11/30**. Iterative relative loop + search: **29/30**.
- **Generalist pose estimators are not 1 mm tools on small parts.**
  - FoundationPose: median **4.4 mm / 1.9°** on LINEMOD.
  - NVIDIA's connector team found a generalist estimator "ineffective" on small textureless connectors and built a specialist one (DOPER, not released).
  - NVIDIA's Isaac Lab gear workflow assumes FoundationPose noise of **±5 mm**.
  - FoundationPose needs depth and ~7 GB GPU, so it cannot run on the Orin Nano.
- **Biggest gap: the last mm and "get error" without F/T or impedance control.** Three things are needed:
  - a relative measurement (plug edge vs socket edge in the same wrist-camera image);
  - passive compliance;
  - a contact or seating signal (TCP z-drop, estimated-wrench change, a vision band).

  The socket side of v2 is already solved by teaching; the open risk is the plug in the fingers.
- **Most useful works and tools, ranked:**
  1. **Insert-One:** the loop design.
  2. **ICG / DLR 3DObjectTracking:** open-source CAD edge/region tracker on the CPU; works with RGB only.
  3. **Haugaard et al. (SDU):** peg and hole in the same image; 100 % at 0.4-0.6 mm clearance.
  4. **Lian et al. (NIST ATB1 benchmark):** shows calibration is the bottleneck.
  5. **NVIDIA multi-connector blog and Isaac Lab gear insertion:** what the NVIDIA stack really reaches.

## 2. Comparison table

Fit codes:
- **A** = usable as is
- **B** = usable with a stated change
- **C** = take an idea only
- **D** = not usable

Effort is for the team, today.

| # | Work (venue, year) | Code | Sensors | Object / tolerance | Reported result | Fit (effort) |
|---|---|---|---|---|---|---|
| 1 | Insert-One, Chang/Boularias/Jain (MERL/Rutgers, ~2024, venue unverified) [full] | none found | 2x RealSense D405 RGB-D fixed; Franka impedance | AMP 15-pin connector, NEMA plug, gear; "sub-millimeter" | 29/30 vs 11/30 direct control; with 8 mm/8° noise injected into camera or in-hand pose: 7/10 and 9/10 vs 0/10 | B: copy the loop; RGB-only tracker; stepped search instead of impedance (4-6 h) |
| 2 | Lian et al., Benchmarking OTS assembly (arXiv 2021) [full] | none | Gocator 3D (static + wrist), Sensopart 2D, ATI F/T | NIST ATB1: pegs 4-16 mm, DSUB, USB, RJ45, Waterproof | 3D vision: 150 trials/task, 100 % except 4 RJ45 failures; calibration <0.1 mm | C: shows what the absolute route needs |
| 3 | Industrial Dexterity Benchmark, He et al. (Analog Devices, arXiv 2026) [full sec. II-B] | board designs only | xArm6, wrist cam, F/T, RealSense IR stereo + FoundationStereo | NIST ATB4 harness connectors | classical pipeline (fiducials -> YOLO + FoundationStereo + FoundationPose -> IK -> visual servo -> F/T spiral): no numbers; "sensitive to lighting", "difficulty in estimating in-hand connector pose" | C |
| 4 | NVIDIA "The Machines that Make the Machines" (blog 2026) [full] | DOPER/TALOS "will be released" | overhead RGB + wrist D405, F/T, 2x Rizon 4S | small and large server cable connectors | generalist pose "ineffective"; DOPER + constraining fingers + SPARR residual RL: 90-95 % | C: constraining fingers; specialist estimator |
| 5 | IndustReal, Tang et al. (RSS 2023) [full, perception part] | IndustRealKit/Lib announced | wrist D435; Franka impedance | pegs 0.5-0.6 mm clearance, gears, connectors | 2D (x, y, θ) perception; real noise ~±2 mm; place error 4.23 ± 1.96 mm; insert 76.7 % / 92.5 % / 85 % | D as is; lesson: train for the noise you have |
| 6 | Isaac Lab gear insertion + Isaac ROS gear assembly (docs) [full] | yes | D435 + FoundationPose + SAM; impedance | gear on shaft | assumed noise ±5 mm (UR10e), ±10 mm/±2° (Rizon); no success rate | D on the 850; evidence for FoundationPose error size |
| 7 | Haugaard et al., Fast robust peg-in-hole, continuous visual servoing (arXiv 2020) [full] | renderer only | 2x D435 colour, on a 2nd robot; compliant insert after | ~0.4-0.6 mm clearance, H7 bearing | 100 % on 5 cases, avg 2.3 s; synthetic-trained peg + hole keypoints | B: look-then-move instead of 150 Hz (1 day incl. data) |
| 8 | Haugaard et al., Self-supervised deep visual servoing (CASE 2022) [full] | none | 2 fixed cams + spiral | PCB through-hole parts, sub-mm | 50/50, 0.03 mm retrospective error, 1.9 s vs 32.2 s | C: self-labelling from the search |
| 9 | Hagelskjær & Kraft, In-hand pose + pin inspection (CASE 2022) [abs] | none | camera at a known-background inspection pose | through-hole components | "very precise" grasp-constrained template matching; all objects inserted | B: inspection pose + outline fit (2-3 h) |
| 10 | Yu et al., Siamese CNN sub-mm camera pose (arXiv 2019) [abs] | none | end-effector cam, no force | VGA connector | 0.6 mm / 0.4° from 10 mm / 5°; 97.5 % | B: relative to a taught reference image |
| 11 | KOVIS, Puang et al. (IROS 2020) [full] | github.com/enyen/KOVIS_VisualServo | eye-in-hand stereo | 4 mm clearance peg, shaft, M13 | >90 % with Adex; calibration-free | C |
| 12 | CFVS, Lu et al. (arXiv 2022/23) [full] | "will release" | eye-in-hand RGB-D | 4 mm clearance | 100/91/82 % (3/4/6-DoF) | D |
| 13 | P2HNet, Shen et al. (Actuators 2023) [full] | none | wrist D435; Franka estimated wrench | DB-25, 0.2 mm clearance | 10/10; visual servo -> spiral -> constant force | B (4 h) |
| 14 | Morgan et al., Vision-driven compliant manipulation (RSS 2021) [abs] | none | RGB-D 6D tracker, no F/T | 0.25 mm | "tight ... tolerances (0.25mm)" without force sensors | C: vision + passive compliance |
| 15 | Mou et al., YOLO + layout features (EAAI 2022) [abs] | none | 2D camera, admittance | cable connectors | "over 94 %" [snip] | C |
| 16 | MCFR (arXiv 2026) [abs] | none | fixed inspection view | board-to-board connectors | 99.25 % | C |
| 17 | Fu et al., RGB-only 6D assembly (IROS 2022) [abs] | none | monocular RGB, synthetic | blocks, tight | n/a | C |
| 18 | b-it-bots Robothon 2023 [README] | github.com/RavisankarSelvaraju/robothon2023 | wrist D410, torque-estimated wrench | Robothon plug | XY visual servo; force change vs window mean; retry with realignment; no rates | A (pattern) (2 h) |
| 19 | So et al., Robothon task board (arXiv 2022) [abs] | board | various | localisation, insertion | 9 platforms | C |
| 20 | Naik et al., WRS 2020 lessons (UCSD) [full] | none | wrist cams, UR5e F/T | WRS parts | insertion unreliable (Wi-Fi noise on F/T); "fall into place" fingers | C |
| 21 | Team O2AS WRS 2018 [abs]; O2AC code [snip] | github.com/o2ac/o2ac-ur | depth map, passive-compliance gripper | WRS parts | 4th place | C |
| 22 | FoundationPose (CVPR 2024) [full] | NVlabs/FoundationPose; Isaac ROS | RGB-D; CAD or ~16 ref. images + mask | BOP/YCB | ~32 Hz tracking, 1.3 s first estimate; fails on textureless + occluded orientation | B only with depth, coarse only (3-6 h) |
| 23 | Sarowar & Kim (arXiv 2026) [full sec. 3.1] | n/a | LINEMOD RGB-D | household objects | FoundationPose median 4.4 mm / 1.9° | evidence |
| 24 | MegaPose (CoRL 2022) [abs + project page] | megapose6d/megapose6d | RGB, CAD + ROI | BOP | no mm figures | B: coarse plug pose on the table (3-5 h) |
| 25 | GDR-Net (CVPR 2021) / GigaPose (CVPR 2024) / FoundPose [snip] | git.io/GDR-Net, nv-nguyen/gigaPose | RGB | BOP | no mm figures | C |
| 26 | DOPE (CoRL 2018) + Isaac ROS DOPE [snip] | NVlabs/Deep_Object_Pose | RGB, per-object training, textured model | household objects | no mm figures | C |
| 27 | ICG, Stoiber et al. (CVPR 2022) [snip] | DLR-RM/3DObjectTracking | region (RGB) + optional depth, CAD | textureless objects | 1.3 ms/frame on 1 CPU core; SOTA tracking | A/B (3-5 h) |
| 28 | FoundationStereo (CVPR 2025) [abs] | project page | stereo pair | - | zero-shot stereo depth | C |
| 29 | Park et al., partial spiral, tilted peg (RA-L 2020) [snip] | none | compliance, no F/T | peg-in-hole | faster blind search | B (2 h) |
| 30 | Shan & Pham, Fine manipulation without F/T (RA-L) [abs] | none | NN wrench from internal signals | pin, 100 µm clearance | "accurate" | C (stretch) |
| 31 | Negi et al., Contact-manifold pose (ICRA-W 2025) [abs] | none | contact states | 0.1-1.0 mm clearance | sub-mm/sub-deg; 93.3 % | C |
| 32 | Aubeeluck et al., Force offset GP (arXiv 2026) [abs] | none | integrated F/T + monocular | keyed peg | 67 % -> 87 % | C |
| 33 | Jha et al., Compliance learning (arXiv 2021) [abs] | none | wrist F/T | peg | "high success rate" | D |
| 34 | Yajima et al., Zero-shot peg insertion with VLMs (arXiv 2025) [abs] | none | camera | PC back-panel connectors | 90.2 % hole identification, 88.3 % insertion | C |
| 35 | Touch2Insert (ICRA 2026), Depth2Pose (MERL 2025), visuo-tactile in-hand (arXiv 2025) [abs/snip] | none | tactile | connectors | 86.7 % real; visuo-tactile 7.5 mm / 16.7° | D (no tactile sensors) |
| 36 | PoseInsert, Sun et al. (arXiv 2025/26) [abs] | "will be" at sunhan1997/PoseInsert | poses + RGB-D | down to 0.01 mm | 7-10 demos/task | C |
| 37 | cuRobo (ICRA 2023; v2 2026) [snip] | NVlabs/curobo | - | - | collision-free IK >7000 q/s; ~53 ms motion | B for transport only |
| 38 | Rosales et al., 3D-feature visual servoing (ICIEA 2024) [abs] | none | end-effector cam | cylinder hole | n/a | C |
| 39 | Johns, Coarse-to-fine imitation (ICRA 2021) [snip] | - | wrist cam | 8 tasks | single demo | C |
| 40 | Wang et al., wire-harness vision reviews (arXiv 2309.13744/13745) [snip] | - | - | harness | 7 mating systems reviewed | C |

## 3. Findings by topic

### 3.1 Full pipelines

**Insert-One [full].**
- **Offline:** one demonstration image of the object at the pre-insertion pose.
- **Online tracking:** ICG tracks T_CO (object) and T_CE (end-effector) in the same camera. The in-hand pose is T_EO = T_CO · T_CE⁻¹. A feedback loop drives T_CO to the demonstrated pose.
- **Search:** an impedance "windmill" search with z set 1 mm below the receptacle top. A z-drop ">2mm" counts as partial insertion, and z is then reset 5 mm lower.
- **Results:** 29/30 overall; 20/30 without the search; 11/30 with direct control. Robust to 8 mm / 8° injected noise.
- **Stated limitation:** tracking "becomes notably more intricate with smaller objects."
- **Judgement:** this is the team's whiteboard loop. The error is measured object-vs-gripper in one camera, so calibration cancels, and the last stage is contact search. On the 850 that search has to be step-settle-read plus passive compliance.

**Lian et al. [full].**
- **What they compared:**
  - position control (KUKA, 0.14 mm accuracy);
  - force spiral (ABB + ATI);
  - 3D-vision position control (UR5e; a static Gocator measures the peg in the gripper, a wrist Gocator gives a fine hole pose; template matching).
- **Results:** 3D vision reached 100 % except RJ45, where translucent plastic gave bad point clouds. Calibration error was <0.1 mm.
- **Spiral search:** did not fix rotation and jammed sharp connectors; DSUB pins "latched" while misaligned.
- **Judgement:** the absolute route needs calibration about 10x better than the tolerance. Their peg-in-gripper measurement is the in-hand step v2 lacks.

**Industrial Dexterity Benchmark [full sec. II-B].**
- **Pipeline:** an NVIDIA-stack classical pipeline on NIST ATB4 (xArm6, wrist camera, F/T): fiducial board localisation, then CAD-layout matching, then YOLO + FoundationStereo + FoundationPose, then IK plus visual servo on the clip, then F/T classification with a spiral search.
- **Results:** no numbers for this pipeline.
- **Stated limits:** lighting, and in-hand connector pose. The authors call it "brittle."

**NVIDIA connector blog [full].**
- A generalist pose estimator was "ineffective" on small connectors, so they built DOPER (keypoints trained on CAD renders and fine-tuned on pseudolabels, ≥30 Hz).
- Printed fingers constrain the post-grasp pose.
- Insertion is a sim base policy plus an F/T residual (SPARR); 90-95 %, 40 s per cable.

**IndustReal [full, perception].**
- **Perception:** a wrist D435 gives 2D (x, y, θ) target poses plus a known height. Place error 4.23 ± 1.96 mm.
- **Noise:** ±1 mm observation noise in sim training; real target noise ~±2 mm.
- **Control:** a Franka impedance controller.

**Isaac Lab gear insertion [full docs].** FoundationPose + D435 for the shaft pose. Assumed noise ±5 mm on UR10e and ±10 mm / ±2° on Rizon. Uses an impedance controller.

**Haugaard 2020 [full].**
- **Setup:** two D435 colour cameras; a network trained on synthetic Blender data predicts peg and hole heatmaps in the same images.
- **Control:** visual servoing at 150 Hz, then compliant insertion.
- **Result:** 100 % on five cases, 1.6-3.6 s.

**Haugaard CASE 2022 [full].** Spiral search gives self-supervised labels. 50/50 successes, 0.03 mm retrospective error, 15x faster than spiral alone.

**Robothon, b-it-bots [README].**
- **Board localisation:** a colour-circle pair.
- **Alignment:** XY visual servo.
- **Insertion:**
  - The estimated wrench is "noisy and inaccurate", so they monitor it only at low speed and compare against a moving-window mean.
  - Success is a height + force threshold check.
  - Failed insertions are "retried multiple times (with realignment)."

**WRS.**
- **UCSD [full]:** behaviour trees with recovery; MoveUntilForce, spiral SearchAlign and NonJammingInsert. Insertion was unreliable because Wi-Fi interfered with the F/T sensors. Finger depressions made parts "fall into place".
- **O2AS 2018 [abs]:** passive compliance absorbs small errors.
- **O2AC [snip]:** code at github.com/o2ac/o2ac-ur.

**Abstract-level works:**
- **Mou et al. 2022:** YOLO + pin-layout features.
- **MCFR:** 99.25 %.
- **Fu et al. (IROS 2022):** RGB-only.
- **Yajima et al. 2025:** VLM; 88.3 % insertion.

### 3.2 Pose estimators

- **FoundationPose [full].**
  - Inputs: RGB-D; CAD or ~16 reference images; a detector mask.
  - Speed: ~32 Hz tracking; 1.3 s for the first estimate.
  - Fails on textureless + occluded orientation.
  - Error evidence: median 4.4 mm / 1.9° (Sarowar & Kim); NVIDIA blog: "ineffective" on connectors; Isaac Lab budgets ±5 mm.
  - Isaac ROS recommends ≥8 GB GPU (peak ~7 GB at FP32), so not the Orin Nano.
- **RGB-only, no mm figures found:** MegaPose [abs], GigaPose and FoundPose [snip]. Coarse use only.
- **Per-object training needed:** GDR-Net. DOPE also needs a textured model; NVIDIA's DOPER is effectively its specialised successor.
- **ICG / DLR 3DObjectTracking [snip].** CAD-only, region-based (RGB) with optional depth, 1.3 ms/frame on the CPU. Insert-One uses it.
- **Fiducials.** The cheapest relative measurement, but they measure the finger, not the plug.
- **Pin/edge keypoints** (Haugaard, Mou). Best accuracy per effort when the edges are visible.

Judgement on resolution:
- cam1 is 1920 px wide (from configs/cell.yaml). If it sees ~0.6 m of table, that is ~0.3 mm/px, so the 1 mm tolerance is ~3 px.
- Sub-pixel edge fits can reach that in the image plane. They cannot where the WSG fingers hide the plug, and not along the depth axis.
- So the wrist camera is the right sensor for the last mm, as KIT-ADR-005 already says.
- Depth is not required for the relative last stage on a fixed board with a known height. It is required only for FoundationPose: then mount a D405, or add a stereo pair + FoundationStereo.

### 3.3 In-hand pose

Four routes appear in the literature:
1. **Make it known mechanically:** NVIDIA's constraining fingers, UCSD's finger depressions, O2AS's centering compliant gripper, our brainstorm's cradle.
2. **Measure at an inspection pose:**
   - Lian: a static 3D camera measures the peg in the gripper.
   - Hagelskjær: grasp-constrained template matching against a known background, plus pin inspection.
   - For us: a fixed pose in front of the wrist camera, or under cam1 against the plain table. The grasp leaves only 3 unknowns.
3. **Track object and gripper together:** Insert-One, T_EO every frame. It handled ±1 cm / ±10° perturbations.
4. **Tactile:** not available on the WSG 50. The visuo-tactile result (7.5 mm / 16.7°) shows how hard occluded in-hand pose is.

Judgement: do 1, verify with 2 (20 grasps; brainstorm test 4), and add 3 only if the spread is above ~0.5 mm.

### 3.4 Last millimetre

The pattern is always coarse pose -> relative visual correction -> compliant or contact search.

**Relative measurement:**
- Haugaard: same-image peg + hole.
- KOVIS: hole as anchor; calibration-free; >90 %.
- Insert-One: object and gripper tracked together.
- Yu et al.: 0.6 mm / 0.4° in one step; 97.5 % on a VGA connector without force sensing.
- P2HNet: DB-25, 0.2 mm clearance, 10/10.

Judgement — the cheapest variant for us is a taught reference image:
1. Insert the plug once by jogging.
2. Back off to hover and store the hover joints and a wrist image.
3. At run time, compare the current image with the reference and move by the difference.

That is Yu et al. without the network, and Insert-One's one-shot demonstration.

**Coarse-to-fine:** CFVS (sim, 4 mm clearance); EA-CTFVS (D-sub 0.92/0.89 [snip]); MCFR; Johns 2021.

**Compliance without F/T:**
- Morgan et al.: 0.25 mm with vision + passive compliance.
- Park et al. RA-L 2020 [snip]: tilted peg + partial spiral.
- Lian: spiral does not fix yaw, so correct yaw by vision first.

**Active / multi-view:** NBV pose refinement for textureless parts [snip]; a 2026 active-perception paper reports 95 % vs 25 % on tight insertion [snip]. Judgement: use a fixed close hover viewpoint, optionally two views 90° apart in yaw.

### 3.5 Trajectory and loop

- **Motion shape:** a transport move to a pre-insertion pose a few mm above the socket along its axis, then a straight-line descent along that axis. Judgement: the hover is a taught joint configuration plus the measured correction; the descent is 0.3-0.5 mm steps through the gateway IK, each followed by settle-and-read.
- **Tilted approach:** only if straight descent jams; it is a new motion to verify with someone at the e-stop.
- **cuRobo / MoveIt:** for the transport move only, when obstacles matter. cuRobo could also be used by the v3 twin. The last 10 mm stay a straight line.
- **How published loops are built:**
  - Insert-One iterates until the error is small, then searches.
  - Haugaard servos at 150 Hz.
  - b-it-bots retries with realignment.
  - ILC-style learning appears only with F/T (Jha, Aubeeluck, Ude [snip]).
- **Judgement — look-then-move on the 850, per iteration:**
  1. Stop and wait ≥0.3 s.
  2. Average 5-10 frames.
  3. Compute the relative error and command gain 0.7 × error.
  4. Repeat until below ~0.3 mm, at most 4 times.

  Keep a per-socket running mean of the final corrections as a feed-forward bias. That is the cheap ILC, and it gives Haugaard-style self-labelling data.

### 3.6 Error and success measurement

- **z-drop from proprioception:** Insert-One (>2 mm drop); Lian's force method uses a travel threshold. Works from the 850's 125 Hz state, no F/T needed.
- **Estimated wrench:** the b-it-bots pattern (low speed, moving-window mean). Shan & Pham's learned wrench estimator is a stretch option. A Lund study needed six parameters per joint for current-threshold contact detection [snip].
- **Vision seating checks:**
  - before/after image subtraction + a classifier (patent [snip]);
  - a VLM judge [snip];
  - pre-insertion pin inspection (Hagelskjær);
  - the coloured band — judgement: the cheapest robust check.
- **Pull test and depth by travel:** harness patents [snip]; the brainstorm's section 5.
- **What "get error" should return:** the relative plug-to-socket offset from the wrist image at hover. A difference of two absolute estimates keeps both ~1 mm calibration errors unless both come from the same camera and frame.

## 4. Recommendation for v2 on cell 04

**Restated v2:** absolute poses for the coarse reach, relative measurement for the fine reach, contact signals for the push. The socket pose is taught; the estimated poses only decide where the hover pose is.

**Pose estimator:**
- **Socket:** the taught pose. Optionally check for board movement with cam1 + a board ChArUco (KIT-ADR-005 point 3).
- **Plug on the table (stretch):** the constraining fingers tolerate several mm, so a coarse estimate is enough.
  - Cheapest: a fiducial near the plug, or a cam1 outline fit using the known table height.
  - NVIDIA option: MegaPose or GigaPose (RGB + CAD) on the laptop.
  - FoundationPose only if a D405 or another depth camera is mounted; never on the Orin Nano.
- **Plug in hand:**
  1. Constraining fingers or a cradle.
  2. Inspection-pose outline fit with the wrist camera (3 unknowns).
  3. ICG (CPU, CAD of the plug and fingertips) only if the spread is above ~0.5 mm or the plug slips.
- **Depth:** not required for this plan.
- **Wrist camera:** required.

**Last-mm strategy, cheapest first:**
1. **Taught reference + look-then-move** at a hover 5-10 mm along the socket axis.
2. **Passive compliance:** low grip force; printed RCC fingertips.
3. **Stepped descent (0.3-0.5 mm):** after each step, settle and read TCP z and the estimated wrench. Stop on a wrench rise vs the window mean, or on reaching the nominal depth.
4. **If stalled:** back off 1 mm, re-measure, retry. Then a wiggle or a 0.2-0.3 mm spiral, after correcting yaw by vision. The tilted approach comes last.

**Trajectory:**
- Transport: taught waypoints, or cuRobo when obstacles matter.
- Insertion: a straight line along the taught socket axis, in steps through the gateway IK.

**Error and success:**
- get error = wrist-image offset at hover (mm, yaw) + depth = TCP z vs the nominal seated z (±0.5 mm).
- Success = depth reached + pull test + band invisible.
- Log every attempt with its final correction: that log gives the feed-forward bias and, later, training data.

**Order of work, with fallbacks:**

| Step | Do | Time | Fallback |
|---|---|---|---|
| 1 | Mount and calibrate the wrist camera; teach the seated and hover poses | 1-2 h | cam1 relative check with tags on the fingertip and next to the socket |
| 2 | Grasp repeatability: 20 grasps, measure in the wrist image | 1 h | Constraining fingers or cradle regrasp |
| 3 | Look-then-move to the reference hover image (edge/outline fit; ICG if edges are ambiguous) | 2-3 h | Taught hover only + spiral with z-drop detection |
| 4 | Stepped descent, z + wrench monitoring, retry with realignment | 1-2 h | Tilted approach; lower grip force |
| 5 | Success checks: depth, pull test, band | 1 h | Depth + pull test only |
| 6 | Showcase / v3 feed: FoundationPose or MegaPose plug and socket poses shown in the twin | 3-6 h | Fiducial poses |

Step 6 is where v2's "6-DoF pose of plug and socket" lives for the pitch and for v3. Steps 1-5 make the insertion work whether or not step 6 reaches 1 mm, which the literature says it will not on small textureless connectors.

## 5. References

1. Chang, Boularias, Jain. Insert-One: One-Shot Robust Visual-Force Servoing for Novel Object Insertion with 6-DoF Tracking. https://par.nsf.gov/servlets/purl/10572363
2. Lian, Kelch, Holz, Norton, Schaal. Benchmarking Off-The-Shelf Solutions to Robotic Assembly Tasks. https://arxiv.org/abs/2103.05140
3. He et al. Industrial Dexterity Benchmark. https://arxiv.org/abs/2607.14021 ; https://github.com/analogdevicesinc/ag-industrial-dexterity-benchmarks
4. NVIDIA. The Machines that Make the Machines. https://developer.nvidia.com/blog/the-machines-that-make-the-machines/
5. Tang et al. IndustReal (RSS 2023). https://arxiv.org/abs/2305.17110 ; https://sites.google.com/nvidia.com/industreal
6. Isaac Lab gear insertion. https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/02_gear_assembly/gear_assembly_policy.html ; Isaac ROS gear assembly: https://nvidia-isaac-ros.github.io/reference_workflows/isaac_for_manipulation/tutorials/tutorial_gear_assembly.html
7. Haugaard, Langaa, Sloth, Buch. Fast robust peg-in-hole insertion with continuous visual servoing. https://arxiv.org/abs/2011.06399
8. Haugaard, Buch, Iversen. Self-supervised deep visual servoing (CASE 2022). https://arxiv.org/abs/2206.08800
9. Hagelskjær, Kraft. In-Hand Pose Estimation and Pin Inspection (CASE 2022). https://arxiv.org/abs/2208.01284
10. Yu, Cai, Pham, Pham. Siamese CNN sub-mm camera pose. https://arxiv.org/abs/1903.04713
11. Puang, Tee, Jing. KOVIS (IROS 2020). https://arxiv.org/abs/2007.13960 ; https://github.com/enyen/KOVIS_VisualServo
12. Lu, Chen, Lee, Hsu. CFVS. https://arxiv.org/abs/2209.08864
13. Shen et al. Learning-Based Visual Servoing for High-Precision Peg-in-Hole Assembly (Actuators 2023). https://www.mdpi.com/2076-0825/12/4/144
14. Morgan et al. Vision-driven Compliant Manipulation (RSS 2021). https://arxiv.org/abs/2106.14070
15. Mou, Ren, Wang, Wu. Pose estimation and robotic insertion based on YOLO and layout features (EAAI 2022). https://ouci.dntb.gov.ua/works/4NrAvox4
16. Shen, Wang, Wu. MCFR. https://arxiv.org/abs/2610.09327
17. Fu, Leong, Lian, Ji. 6D Robotic Assembly Based on RGB-only Object Pose Estimation (IROS 2022). https://arxiv.org/abs/2208.12986
18. b-it-bots Robothon 2023. https://github.com/RavisankarSelvaraju/robothon2023
19. So et al. Robothon task board. https://arxiv.org/abs/2201.09565
20. Naik, Parashar, Hu, Christensen. WRS 2020 lessons. https://arxiv.org/abs/2103.15236
21. von Drigalski et al. Team O2AS WRS 2018. https://arxiv.org/abs/2003.02427 ; O2AC code: https://github.com/o2ac/o2ac-ur
22. Wen et al. FoundationPose (CVPR 2024). https://arxiv.org/abs/2312.08344
23. Isaac ROS FoundationPose. https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_pose_estimation/isaac_ros_foundationpose/index.html
24. Sarowar, Kim. Pose accuracy is not grasp reliability. https://arxiv.org/html/2609.13235
25. Labbé et al. MegaPose (CoRL 2022). https://arxiv.org/abs/2212.06870 ; https://github.com/megapose6d/megapose6d
26. Wang et al. GDR-Net (CVPR 2021). https://arxiv.org/abs/2102.12145
27. Nguyen et al. GigaPose (CVPR 2024). https://arxiv.org/abs/2311.14155 ; https://github.com/nv-nguyen/gigaPose
28. FoundPose. https://arxiv.org/abs/2311.18809
29. Tremblay et al. DOPE (CoRL 2018). https://arxiv.org/abs/1809.10790 ; https://github.com/NVlabs/Deep_Object_Pose
30. Stoiber, Sundermeyer, Triebel. ICG (CVPR 2022). https://arxiv.org/abs/2203.05334 ; https://github.com/DLR-RM/3DObjectTracking
31. Wen et al. FoundationStereo (CVPR 2025). https://arxiv.org/abs/2501.09898
32. Park et al. Compliant Peg-in-Hole Using Partial Spiral Force Trajectory With Tilted Peg Posture (RA-L 2020), doi:10.1109/LRA.2020.3000428 [snip only]
33. Shan, Pham. Fine Robotic Manipulation without F/T Sensor (RA-L). https://arxiv.org/abs/2301.13413
34. Negi et al. Contact manifold pose estimation. https://arxiv.org/abs/2505.19215
35. Aubeeluck et al. Force-based offset GP. https://arxiv.org/abs/2608.17691
36. Jha, Romeres, Yerazunis, Nikovski. Compliance learning. https://arxiv.org/abs/2111.10488
37. Yajima, Ota, Kanezaki, Kawakami. Zero-Shot Peg Insertion with VLMs. https://arxiv.org/abs/2503.06026
38. Touch2Insert (ICRA 2026): https://arxiv.org/abs/2603.03627 ; Depth2Pose (MERL TR2025-057): https://merl.com/publications/docs/TR2025-057.pdf ; Visuo-tactile in-hand pose: https://arxiv.org/abs/2506.10787
39. Sun et al. Pose-Guided Imitation Learning for Precise Insertion. https://arxiv.org/abs/2505.09424
40. Sundaralingam et al. cuRobo. https://arxiv.org/abs/2310.17274 ; https://github.com/NVlabs/curobo
41. Rosales, Heikkilä, Suomalainen. 3D-feature visual servoing (ICIEA 2024). https://arxiv.org/abs/2405.18830
42. Johns. Coarse-to-Fine Imitation Learning (ICRA 2021). https://arxiv.org/abs/2105.06411
43. Wang et al. Vision in wire-harness assembly reviews. https://arxiv.org/abs/2309.13744 ; https://arxiv.org/abs/2309.13745
44. Yang, Yao, Waslander. NBV pose refinement for textureless parts. https://arxiv.org/abs/2308.14665 [snip only]
