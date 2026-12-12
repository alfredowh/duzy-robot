# Analysis 1: cable / connector insertion approaches, and what fits cell 04

Date: 2026-12-12. Author: Claude (research subagent), asked by alfredo. Status: literature survey, nothing decided. Input for the v1/v2 insertion loop (`docs/PLAN.md`) and a check of the round-2 brainstorm (`_analysis/2026-12-12-cable-insertion-brainstorm/design.md`).

Method: web search plus opening the arXiv abstract, HTML or project page of each work, on 2026-12-12. Numbers in "reported" columns are the papers' own claims. "Fit" columns and section 4 are my judgement. Where I saw only a search-result snippet and not the paper itself, the entry is marked **(snippet only)**. A detail I could not confirm is marked **(unverified)**.

**Cell 04 constraints used for every verdict:** UFactory 850; joint servo only through `cell_api` over Wi-Fi (~75 ms per call, up to 0.5-1 s; 0.5 rad/s cap; ~0.1 s lag); **no impedance mode**; **no F/T sensor**, only a current-based estimated joint torque / TCP wrench (noisy, frame undocumented); WSG 50 (width only); top RGB camera ~15 fps; wrist camera can be mounted; no depth. Socket pose taught by jogging (±0.02 mm repeatability), ~1 mm connector tolerance, plug at a fixed start pose, grasp repeatability is the main risk. About one day of build left.

The constraint that rules out most learned work is not the missing F/T sensor. It is the **control loop**. Nearly every learned insertion policy below sends Cartesian targets at 10-60 Hz to a 500-1000 Hz impedance controller. Cell 04 gives a non-deterministic 1-10 Hz position loop without compliance. Anything that has to *react* during contact does not carry over. Learned pieces that only *look* (offset regression at hover, success classification) do carry over, with the contact phase run as a scripted step-settle-read primitive.

---

## 1. Summary: the 5 most promising options for cell 04 (ranked)

1. **Taught pose + passive compliant fingertips + slow guarded push (step, settle, read the estimated wrench).** Literature: printed fin-ray fingers with a built-in remote centre of compliance absorb 7.5 mm of misalignment with no sensing at all (Hartisch & Haninger); compliance plus vision alone reaches 0.25 mm fits (Morgan et al.). Cheapest, and it matches the 1 mm tolerance. Effort: 2-4 h plus print time.
2. **Normalise the grasp, then check it with a wrist camera.** A cradle or a corner push makes the plug-in-hand pose repeatable (WRS team O2AS: passive compliance and self-centring; von Drigalski: "touch" in-hand estimates beat "look"). A wrist image at hover then measures what is left. Fixes the main risk without learning. Effort: 3-5 h.
3. **Relative visual correction at hover: plug tip vs socket in the same wrist image.** Closing the loop on the relative peg/hole error gave 100 % over 100 runs at 0.4-0.6 mm clearance, trained only on synthetic images (Haugaard et al.). EasyInsert does the same from two wrist RGB cameras with no F/T (>90 % on 13 of 15 unseen connectors). Start classical (marker/template), learn later. Effort: 0.5 day classical, +0.5 day learned.
4. **InsertionNet-style "backward learning" on the self-resetting loop.** Insert once at the taught pose, then move to random offsets around it, record the image and estimated wrench at first contact, and train a regressor on "correction back to the taught pose". InsertionNet: about 100 samples / 5 min per plug, 95.9 % over 10 connector types, using the *robot's estimated* force, not an F/T sensor. This is the most cell-04-shaped learning paper found. Effort: 0.5-1 day.
5. **Layered success check: depth + pull test + wrist-image classifier, with audio as a bonus.** HIL-SERL/RLDG-style binary image classifiers reach 96-97 % accuracy from a few hundred labelled frames. Audio "click" works, but reported accuracy in real noise is modest (>75 %, Skoglind et al.), so use a contact microphone and treat audio as one vote. Effort: 2-4 h.

Not for tomorrow: end-to-end sim-to-real RL (IndustReal, AutoMate, FORGE, SRSA, proprioceptive "blind" policies) and VLA + RL (HIL-SERL, RLDG, ConRFT, RL Token). They all assume a fast impedance controller, and most also use F/T. Isaac Lab Factory/FORGE is still useful as an offline parameter sandbox (fingertip stiffness, search size), not as a policy to deploy.

---

## 2. Comparison table

Legend for the fit column: **A** = usable as is, **B** = usable with the change named, **C** = not usable on cell 04 tomorrow (reason named). Effort is for this team on cell 04.

| # | Work | Authors / lab | Venue, year | Code | Robot + sensors (F/T? impedance? depth?) | Task + tolerance | Reported success | Fit for cell 04 (judgement) |
|---|---|---|---|---|---|---|---|---|
| L1 | Factory: Fast Contact for Robotic Assembly | Narang et al., NVIDIA | RSS 2022 | Yes: Isaac Gym; Isaac Lab `direct/factory` (`Isaac-Factory-PegInsert-Direct-v0`) | Simulation suite; 7 classical controllers | Nut-bolt, peg, gear; 60 assets | Sim RL proof of concept | **B** as a sim sandbox for sweeps (compliance, search size). 0.5 day to adapt to the 850 + WSG. No direct deployment |
| L2 | IndustReal | Tang et al., NVIDIA/USC | RSS 2023 | Yes: IndustRealLib, IndustRealKit (printable parts) | Franka; **no F/T** (by choice); wrist D435 RGB-D for goal; **task-space impedance** | Pegs 0.5-0.6 mm clearance; gears; NEMA connectors | Insert: pegs 76.7 %, gears 92.5 %, connectors 85 %; pick-place-insert 94.2 % | **C**: policy needs Franka impedance at high rate. Ideas to take: SDF reward, the "action integrator" (targets relative to the last *desired* pose, not the measured one) |
| L3 | AutoMate | Tang et al., NVIDIA/USC | RSS 2024 | Yes (Isaac Lab AutoMate env) | Franka, impedance; sim-trained | 100 assemblies, tight fits | Real: specialists 86.5 %, generalist 84.5 % (20 assemblies, 200 trials) | **C**: same control assumption as L2 |
| L4 | FORGE: force-guided exploration | Noseworthy et al., MIT/NVIDIA | RA-L 2025 (arXiv 2024) | Isaac Lab `Isaac-Forge-PegInsert-Direct-v0` (Isaac Lab 2.2 docs); paper "plans to release" | Franka; **no F/T**, Franka joint-torque sensors projected to EE; impedance 1 kHz, policy 15 Hz | Peg insert with 0-5 mm pose error; snap-fit buckle (15 N) | Peg 0.84 (45 trials); buckle 10/10 with auto-raised force threshold | **C** for the policy. **B** for the idea: a *force cap raised step by step until the latch goes*, usable with the estimated wrench |
| L5 | SRSA: skill retrieval and adaptation | Guo et al., NVIDIA/UW/USC | ICLR 2025 | Yes: github.com/NVlabs/SRSA | Franka, sim-trained, lead-through-taught target | AutoMate plugs/sockets | Real: 90 % vs AutoMate 54 % (5 parts x 10) | **C** for tomorrow |
| L6 | NVIDIA blog: sim-to-real industrial assembly with Isaac Lab | Omotuyi, Akinola, Saha, NVIDIA | Tech blog, May 2025 | Promised ("stay tuned") | UR10e; RGB-D + SAM + FoundationPose; custom 500 Hz impedance via UR direct torque | Gear insertion | Videos only, no rate | **C**: needs torque control. Shows the NVIDIA reference pipeline (FoundationPose -> RL insertion) |
| L7 | Blind Precise Assembly: proprioceptive sim-to-real | Bronars, Park, Kedia, Agrawal (MIT, unverified) | arXiv Oct 2026 | Project page; MuJoCo assembly generator | Proprioception only (joint pos, vel, past actions), **no vision, no F/T** | Pegs, gears, nuts | Real pegs 73 % zero-shot | **C** tomorrow (needs fast, predictable loop and sim of the 850). Shows contact can be read from joint history alone |
| L8 | RL for robotic insertion of flexible cables (FFC) | J. Park, Lee, C. Park, W. Lee, Nam | arXiv Sep 2025 | Not found | Nachi MZ07; two RGB cameras; **no F/T**; pose-delta actions; SAM2 masks prompted by GPT-4o | Flat flexible cable, both corners within 1 mm | 60-90 % per cable/view (10 trials each) | **B (idea)**: train on segmentation masks so sim and real look alike. Too long for tomorrow |
| L9 | Deep RL for industrial insertion with visual inputs and natural rewards | Schoettler, Nair, Luo, ... Levine (UC Berkeley, Siemens) | IROS 2020 / ICML-W 2019 | Project site | Sawyer (unverified); impedance; images | Connectors (unverified list) | RL + prior controller or demos learns from real interaction | **C**: impedance + long real RL. Lesson: RL *on top of* a hand controller learns; pure RL does not |
| L10 | Robust multi-modal policies for industrial assembly (NIST board) | Luo, Sushkov, Pevceviciute, ... (Google X / DeepMind) | RSS 2021 | Dataset released | Robot unverified; F/T + vision; impedance (unverified) | NIST task board insertions | 99.8 % over 13k trials | **C**: F/T + impedance. Evidence that learning on a good primitive beats an integrator baseline |
| L11 | SERL | Luo et al., UC Berkeley | ICRA 2024 | Yes: serl-robot.github.io | Franka; wrist cams; impedance; F/T in obs | PCB insertion, cable routing | 100 % PCB in ~20 min; cable routing 100 % in 31 min (secondary summary) | **C** tomorrow. Its *image-classifier reward* is reusable as our success detector |
| L12 | HIL-SERL | Luo, Xu, Wu, Levine, UC Berkeley | arXiv 2024 (journal version unverified) | Yes: hil-serl.github.io; LeRobot port | **F/T in obs**, 2 wrist + side cam; impedance | RAM, SSD, USB grasp-insert, cable clipping | 100 % on all; USB grasp-insert 2.5 h training, 20 demos, ±2 cm/±10° resets | **C**: needs impedance + 10 Hz loop + F/T. Classifier (ResNet-10 + MLP, 96-97 %) reusable |
| L13 | RLDG: generalist distillation via RL | Xu, Li, Luo, Levine | RSS 2025 | Project site; HF checkpoints (OpenVLA, Octo) | Franka; D405 wrist cam; 1 kHz impedance; RL uses wrench | USB, Ethernet, VGA; unseen Type-C, HDMI, DP, XLR | OpenVLA +23 % vs human-demo fine-tuning; VGA 100 % with 45 RL episodes vs 300 demos | **C**. Warns: VLAs fine-tuned on human demos are weak at mm insertion |
| L14 | ConRFT | Chen et al., CASIA | RSS 2025 | Project site | Franka; impedance; wrist + side cam; F/T in obs; Octo-small | 8 tasks, one insertion ("Insert Wheel") | Avg 96.3 %; Insert Wheel 80 % | **C** |
| L15 | RL Token (RLT) | Xu, Springenberg, ..., Levine, Ke | arXiv Apr 2026 | Not found | π0.6 base VLA; 2 wrist + 1 base cam; F/T not mentioned; 50 Hz | Ethernet insertion, charger insertion, screws, zip ties | Ethernet: same success, 2x fewer steps, ~40 min experiment; learned to "wiggle" | **C** tomorrow. Backs the brainstorm's wiggle idea |
| L16 | Residual RL for robot control | Johannink et al., Siemens/Berkeley | ICRA 2019 | Unverified | Hand controller + RL residual | Block assembly | Learned in < 3 h where the hand controller failed | **C** tomorrow; pattern matters for the stretch |
| L17 | GUAPO | M. Lee, Florensa, ..., NVIDIA | ICRA 2020 | Project site | Model-based controller far away, RL near contact from a local camera | Peg insertion | Beats pure RL, pure MB and residual | **B (pattern)**: model-based reach until perception is uncertain, then a local method = "learn the reach, engineer the click" split |
| L18 | Model-based control + RL for tight insertion sim2real | Marougkas, ..., Bekris (Rutgers) | arXiv May 2025 | Not found | SE(3) visual tracker; potential-field controller + residual RL | Plug into socket, < 1 mm | No numbers on abstract | **C** tomorrow |
| L19 | InsertionNet (and 2.0) | Spector, (Tchuiev), Di Castro | RA-L 2021; arXiv 2022 | No | Franka; 2 wrist D435 (one 45° on fingers); **robot's force estimator, no F/T sensor**; PD steps of 0.4 s | 10 connectors (AC, RJ45, HDMI, USB, USB-C, Aux...) 0.1-1 mm; threading | 95.9 % insertion avg over 200 trials each; 2.0: > 97.5 % | **B (best match)**: "backward learning" around a taught inserted pose, ~100 samples / 5 min per plug. Needs a wrist camera. 0.5-1 day |
| L20 | EasyInsert | G. Li, Zhao, Wang, Gao | arXiv 2025 (v2 2026) | Project page only | Franka; **2 wrist RGB (D405)**, **no F/T**; coarse -> 5 mm z-steps -> press with ±3 mm random perturbation | Plugs incl. Type-C, HDMI, Ethernet | > 90 % on 13/15 unseen zero-shot; 100 % after fine-tune | **B**: same structure as our loop. ~5 h data, too long tomorrow; take the phase structure |
| L21 | Pose-guided IL for precise insertion | Sun et al. | arXiv 2025 (v2 2026) | Promised: github.com/sunhan1997/PoseInsert | Object SE(3) poses + RGB-D | 6 tasks, down to 0.01 mm | "High performance"; USB-C hardest (snippet) | **C** (needs depth + object poses) |
| L22 | Behavioral cloning for robotic connector assembly | Kernbach, Bargmann, Kraus, Huber | arXiv Feb 2026 | No | UR5e; **F/T** + fixed camera; SpaceMouse demos | 5 connector geometries | > 90 % with up to 300 demos | **C**: F/T + 300 demos |
| L23 | Compliant Residual DAgger | X. Xu, Y. Hou, ... | NeurIPS 2025 | Unverified | Compliance controller, force input | Gear insertion, cable routing, belt | +64 % over base policy | **C** |
| L24 | ContactDP | Xing, Yao, Romeres, Jha | arXiv Sep 2026 | No | Wrist RGB + fingertip tactile + **wrist F/T** | Industrial connectors | "Significantly outperforms vision-only diffusion" | **C**; vision-only diffusion weak at tight insertion |
| L25 | VecTile (DP baseline) **(snippet only)** | — | arXiv 2026 | — | Vision-only diffusion vs +tactile | UK 3-pin plug | Vision-only 12/25, +tactile 22/25 | Evidence only |
| L26 | GR00T N1 (and N1.7 checkpoints) | NVIDIA | arXiv 2025 | Yes: Isaac-GR00T, HF weights | VLA (VLM + diffusion transformer) | Generalist; community N1.7 "tool insert" on SO-101 **(snippet only)** | No connector-insertion result found | **B** for the reach only (30k steps ≈ 18 h). No evidence for mm insertion |
| L27 | Learning-augmented robotic automation for real-world manufacturing | Kim, Nguyen, Kim, Heo, J. Lee | arXiv 2026 | No | Bimanual cobot; **2 fixed RGB cameras**, hole-mask U-Net; **load cell under the jig**; ACT policy, Δxyz only | Deformable motor-cable insertion + soldering | Insertion > 99 % in trials; 322/324 insert+solder in a 5 h factory run; 19.5 min demos | **B (strong pattern)**: learning only for the last cm, FSM + taught motions, external force sensor for "stuck -> retract 2.5-4 mm, retry" |
| L28 | Safe self-supervised visuo-tactile insertion | Fu, Huang, Berscheid, Li, Goldberg, Chitta | arXiv 2022/23 | No | Tactile for in-grasp pose, vision policy, F/T for data | NIST board USB | 45/45 over 45 grasp poses; BC 1/45; online RL 0/45 | **C** (tactile). Lesson: estimate grasp pose first |
| L29 | Tactile-sensitive NewtonianVAE | Okumura, Nishio, Taniguchi | arXiv 2022 | No | GelSight-type tactile | USB | 100 %, 0.3 mm positioning | **C** (tactile) |
| D1 | Connector assembly by structured compliance in a fin-ray gripper | Hartisch, Haninger | arXiv 2023 (AIM 2024 per snippet, unverified) | No CAD found | Printed fin-ray fingers; **no sensing** | Plug insertion | 7.5 mm tolerance window, 1.3 m/s approach, ~1.2 s per assembly; stiffness ratio 14-36 | **A/B**: print for the WSG 50. Best cheap win |
| D2 | Vision-driven compliant manipulation | Morgan, Wen, Liang, Boularias, Dollar, Bekris | RSS 2021 | No | Compliant arm + hand; RGB-D tracker; **no F/T** | Peg-in-hole 0.25 mm | "Extensive experiments" | **B (principle)** |
| D3 | Compliance-enabled contact formations | Morgan, Bateux, Hao, Dollar | ICRA 2023 | No | Compliant robot; force monitoring | < 0.25 mm, unknown hole pose | — | **B (principle)** |
| D4 | Autonomous industrial assembly using force, torque and RGB-D | Watson, Miller, Correll | arXiv 2020 (journal DOI 10.1080/01691864.2020.1715254, likely Advanced Robotics, unverified) | No | F/T thresholds + RGB-D | Spiral search vs tilt insertion, 20 trials each | Numbers not read | **B** with estimated-wrench thresholds |
| D5 | Uncertainty-driven spiral trajectory | Kang, Zang, Wang, Chen | RA-L 2022 (snippet only) | No | Vision hole estimate + spiral sized by uncertainty | Peg-in-hole | — | **B**: size the spiral from the measured error |
| D6 | POMDP-guided active force-based search | C. Wang et al. | IROS 2023 | No | Proprioception, Cartesian impedance | Search phase | Sim only | **C**. Argues blind spirals waste time |
| D7 | Contact pose identification (tilt-then-rotate) | Jin, Zhu, Wang, Tomizuka | arXiv 2021 | No | Contact measurements, admittance | Peg-in-hole | Not on abstract | **B (idea)** |
| D8 | Team O2AS at WRS 2018 | von Drigalski et al. | Advanced Robotics 2020 | Unverified | Precision gripper with **passive compliance + self-centring** | WRS kitting + taskboard | 4th place, SICE award | **A (idea)** |
| D9 | In-hand pose estimation (contact particle filter; multi-modal look/touch) | von Drigalski et al. | ICRA 2020; ICRA 2021 (slides) | Unverified | Camera + F/T | Post-grasp pose | Touch more precise than look | **B**: push held plug against a fixed edge |
| D10 | NIST assembly task boards + protocols | Kimble et al. (NIST) | RA-L 2020 | Board CAD at nist.gov | — | Pegs, gears, connectors; 2022 adds wires | Benchmark | **A** for evaluation scoring |
| D11 | Vibration-assisted peg-in-hole **(snippet only)** | various 1991-2011 | — | — | Vibration of peg or hole | Peg-in-hole | Avoids jamming without sensing | **B**: supports the wiggle |
| M1 | FoundationPose | Wen, Yang, Kautz, Birchfield (NVIDIA) | CVPR 2024 | Yes | **RGB-D** + CAD | 6D pose/tracking | BOP #1 model-based novel objects (Mar 2024, README) | **B** for v2 reach with a depth cam; **C** without depth; error > 1 mm tolerance |
| M2 | Fast robust peg-in-hole with continuous visual servoing | Haugaard, Langaa, Sloth, Buch (SDU) | CoRL 2020 | Unverified | 2 UR5 (one carries 2 D435, RGB only); F/T only for final push on some parts | Pegs 0.4-0.6 mm clearance, M4 bolt | **100 % over 100 runs**/part, avg 2.3 s, synthetic training only | **B (key evidence)**: needs close (wrist) camera |
| M3 | Multi-view peg insertion trained on synthetic data | Triyonoputro, Wan, Harada | arXiv 2019 | No | 2 in-hand cams + **F/T**, impedance | Peg-in-hole | Not on abstract | **B (pattern)**: learned servo coarse, spiral fine |
| M4 | KOVIS | Puang, Tee, Jing (A*STAR) | IROS 2020 | Yes: github.com/enyen/KOVIS_VisualServo | UR5 + eye-in-hand stereo | Peg 4 mm clearance, M13 screw | Not on abstract | **B**: coarse alignment only |
| M5 | Zero-shot peg insertion with VLMs | Yajima, Ota, Kanezaki, Kawakami | arXiv 2025 | No | Vision + VLM, spiral after contact | PC back-panel connectors | Hole ID 90.2 %; insertion 88.3 % | **B** stretch (socket choice) |
| M6 | Pose estimation from simulated depth (Siemens challenge) | Litvak, Biess, Bar-Hillel | arXiv 2018 | No | KUKA iiwa; depth | Siemens gear set | 2.16 mm / 0.64° -> 91 % (58 attempts) | Evidence: pose estimation alone leaves ~2 mm |
| C1 | Cable manipulation with a tactile-reactive gripper | She et al. (MIT) | IJRR 2021 | Project page | GelSight fingers | Cable following + headphone-jack insertion | Insertion only 85 % over 20 (snippet) | **C**; lesson: estimate plug pose in fingers |
| C2 | Cable routing and assembly with tactile primitives | Wilson, Jiang, Lian, Yuan (CMU) | ICRA 2023 | Benchmark released | GelSight; state machines | USB on NIST-board-3-like board | Tactile beats vision-only | **C**; rotary search fails if first contact too far |
| C3 | Multi-stage cable routing via hierarchical IL | Luo et al. | T-RO 2024 | Yes | Wrist + side cam | Routing through clips | — | **C** |
| C4 | DLO insertion with flexibility estimation | Li, Choi | ICRA 2024 | Project page | Vision; RL | Wire/rope insertion | 85.6 % sim, 66.7 % real | **C** |
| C5 | Model-based connector mating in wire harness installation | Kienle et al. | CASE 2025 | No | Force control + visuotactile transformer | Harness connector mating | No numbers on abstract | **C** |
| N1 | Fine robotic manipulation without F/T sensor | Shan, Pham (NTU Singapore) | RA-L 2024 | No | **Denso VS060, position-controlled**, NN on **motor currents** + joint states | 20 mm pin, 0.1 mm clearance | Force RMSE ~1-2 N in insertion; one run 18 mm deep; no success rate | **B (closest hardware analogue)**; kitchen scale = ground truth |
| N2 | Physics-data hybrid model for sensorless manipulation | Yang, Liao, Lin | arXiv 2024 | No | Torque minus modelled losses = virtual force sensor | Peg-in-hole demo | Not on abstract | **B (method)** |
| N3 | UFactory collision detection from current + dynamic model | UFactory docs | Vendor doc | — | Model current vs measured | — | No accuracy; false triggers from wrong friction / payload / mounting | **A**: set payload + mounting before trusting the wrench |
| N4 | Vibrotactile and auditory cues in teleoperated assembly | Ohno, Nagano, Yokokohji | Robotics (MDPI) 2026 | — | Finger accelerometer + mic (+F/T) | Connector mating detection (humans) | 100 % with all cues; audio ≈ vibration | **B**: click is a real high-freq transient |
| N5 | Localized acoustic-event probe | Skoglind et al. | MSEC 2020 (arXiv 2025) | No | Mic + noise mitigation | Automotive connectors | > 75 % in plant noise | Warning: audio alone unreliable |
| N6 | Fraunhofer IDMT click detection | Fraunhofer IDMT | Product page | — | Acoustic, robot-mountable | Snap-in QA | No numbers | Industry uses it |
| N7 | MicCheck | Oh, Inui, Kuan, Lin | arXiv 2025 | No | Pin mic in printed finger insert | Unplugging, pouring | Pouring 0.40 -> 0.80 with audio | **A**: cheap contact mic |
| N8 | ManiWAV | Liu et al. | CoRL 2024 | Yes: github real-stanford/maniwav | Piezo contact mic in finger + GoPro | Contact-rich tasks | — | **B**: mic mounting + noise augmentation |

45 rows (some rows group two papers).

---

## 3. Families

### 3.1 Learned policies

**NVIDIA sim-to-real assembly line (L1-L6).**
- Factory provided the contact simulation.
- IndustReal transferred pick, place and insert policies to a Franka, with 76.7-92.5 % insert success, and released the code and a printable kit.
- AutoMate scaled to 100 assemblies (86.5 % real).
- FORGE added a force cap the policy respects. It showed safe search under up to 5 mm pose error (0.84 peg success) and snap-fit insertion with an auto-raised threshold (10/10).
- SRSA retrieves and adapts skills (90 % real vs 54 %).
- The 2025 NVIDIA blog shows the same recipe on a UR10e, with FoundationPose for perception.

All of these send small pose targets at 15-60 Hz to an impedance controller at 500-1000 Hz. IndustReal says its policy does not use F/T or joint torque in the actor. So the missing F/T sensor is not the blocker; the missing compliant controller and the slow, jittery loop are. FORGE reads force from the Franka's link-side torque sensors, which are much better than the 850's current-based estimate.

Verdict: not deployable on cell 04. Isaac Lab's `Isaac-Factory-PegInsert-Direct-v0` and `Isaac-Forge-PegInsert-Direct-v0` (both in the Isaac Lab 2.2 docs) are a ready sandbox to sweep fingertip stiffness and search size before printing (brainstorm section 6).

**Proprioceptive and vision-only sim-to-real (L7, L8).**
- "Blind Precise Assembly" (2026) inserts pegs from joint history alone, with no vision, force or touch (73 % real). Contact information is in the joint signals, but the policy relies on a fast, predictable loop.
- The FFC paper trains on segmentation masks so sim and real look the same (SAM2 prompted by GPT-4o). It reaches 60-90 % with a 1 mm success window.

Neither is a one-day job.

**Real-world RL and VLA + RL (L9-L16).** The Berkeley line (Schoettler 2019, SERL, HIL-SERL, RLDG, RL Token) and ConRFT all run on Franka-class arms with impedance control, wrist cameras and usually F/T in the observation.
- They report very high success (HIL-SERL: 100 % on RAM and USB insertion after 1-2.5 h).
- They need tens of thousands of real transitions, human interventions and scripted resets.
- RLDG warns that VLAs fine-tuned on human demos are clearly worse at connector insertion than the same VLAs fine-tuned on RL-generated data.
- RL Token learned to press and wiggle Ethernet plugs.

Reusable tomorrow: the binary success classifier on a wrist/side image (HIL-SERL: ResNet-10 + 2-layer MLP, 96-97 %), and the scripted-reset pattern.

**Hybrids that put learning only near contact (L17-L20, L27).**
- **GUAPO** uses model-based motion until perception is uncertain, then hands over to a local policy.
- **InsertionNet** treats insertion as regression: from a wrist image and the estimated force at first contact, predict the correction to the inserted pose. Its data trick, "backward learning", is the most useful single idea for us:
  - insert once and record that pose;
  - move to random offsets around it (±10 mm, ±10°) and stop at first contact (low force threshold);
  - save the image, the force and the known offset.
  - About 100 samples per plug in ~5 min. 95.9 % over 10 connectors with 0.1-1 mm clearance. Commands run as 0.4 s PD steps. Force comes from the robot's estimator.
- **EasyInsert** works without any force signal: two wrist RGB cameras, diffusion-predicted Δpose, coarse alignment, then 5 mm z-steps, then a press with ±3 mm random perturbation. Over 90 % on 13 of 15 unseen connectors.
- **Kim et al. (2026)** ran this in a factory:
  - an ACT policy on hole-centred crops from two fixed RGB cameras does only the last centimetre (19.5 min of demos);
  - a state machine with taught moves does the rest;
  - a load cell under the jig triggers "retract 2.5-4 mm and retry";
  - result: over 99 % insertion; 322/324 insert-and-solder operations over a 5 h shift.

**Imitation learning (L21-L26).**
- Behaviour cloning works with F/T and enough demos (Kernbach 2026: over 90 % with up to 300 demos).
- Vision-only diffusion policies do poorly on tight plugs: VecTile baseline 12/25 (snippet only); ContactDP and pose-guided IL agree.
- I found no published GR00T connector-insertion result.
- GR00T for the reach is defensible (GUAPO/Kim pattern). GR00T for the click is not backed by any evidence found.

**Tactile (L28, L29, C1, C2).** These methods reach 45/45 or 100 % mostly because they measure the plug's pose in the fingers. We have no tactile sensor. The lesson that carries over: measure or normalise the grasp before inserting.

### 3.2 Deterministic / classical

**Passive compliance (D1-D3, D8).**
- Printed fin-ray fingers with a remote centre of compliance absorb 7.5 mm of misalignment at 1.3 m/s with no sensing. Putting the compliance at the fingertips keeps the gripper mass out of the sprung part.
- A 2024 paper (snippet only) warns that fingertip compliance sags when the hand is not vertical, so insert vertically.
- Yale/Rutgers reach 0.25 mm fits with compliance plus vision only.
- O2AS won awards at WRS 2018 using passive compliance and self-centring instead of sensing.

This is the strongest evidence for "engineer the click" on a stiff, slow, position-controlled arm.

**Search primitives (D4-D7, D11).**
- Spiral search and tilt insertion are the two canonical primitives (Watson et al.). Both use force thresholds.
- Kang et al. size the spiral from the visual uncertainty.
- Wang et al. argue blind spirals waste time.
- Tilt-then-rotate is published (Jin et al.).
- Vibration reduces jamming without sensing (snippet only).

On cell 04 a continuous spiral under constant contact force is not possible. Run it as discrete points instead: lift 0.5 mm, move, lower, read.

**In-hand pose (D9).** "Look" with the camera and "touch" by pushing against the environment. Touch is more precise; a cradle regrasp or corner push is the mechanical version.

**Benchmarks (D10).** The NIST task boards come with scoring (completion %, time). Use it for our A/B tests.

### 3.3 Modular pipelines

**Pose estimation (M1, M6).**
- FoundationPose needs RGB-D, and cell 04 has no depth camera.
- Litvak et al. show that even depth-based pose estimation leaves ~2 mm / 0.6° of error, which is more than our tolerance.
- So pose estimation can drive the reach (v2) but never the final 1 mm. This agrees with the brainstorm: the socket pose is taught, never measured.

**Relative visual servoing (M2-M4).**
- Haugaard et al. track peg and hole points in the same images and servo on their difference: 100 % over 100 runs at 0.4-0.6 mm clearance, ~2.3 s, synthetic training only.
- Their cameras sit on a second robot near the hole. A top camera at 15 fps far above the board will not resolve 0.1-0.2 mm; a wrist camera at hover will.
- KOVIS is open code (sim-trained keypoint servo), but tested only at 4 mm clearance.

**VLM socket choice (M5).** Picks the right hole 90 % of the time, with 88 % insertion. Only relevant for the stretch where the target socket is chosen rather than taught.

### 3.4 Deformable cable issues

Works on cable-attached connectors (C1, C2, C5, L8, L27) report two problems: the cable pulls the plug in the grasp, and the cable deforms on contact.

What they do:
- grasp near the plug body;
- re-estimate the grasp after picking;
- crop images around the hole so cable clutter does not confuse the policy;
- retract and retry when stuck.

For cell 04:
- grasp the rigid plug body, not the cable;
- let the cable hang slack during the insert;
- check the grasp after the pull-out, because that pull is when the plug is most likely to rotate in the fingers.

### 3.5 Insertion without an F/T sensor

- **Current-based force:**
  - Shan & Pham (Denso VS060, position-controlled, like the 850) estimate force from motor currents with a NN. Error is ~2 N RMSE in free motion and 1-2 N in insertion after fine-tuning with ground truth.
  - UFactory's own collision detection uses the same model-vs-measured-current idea, and fails with wrong payload, mounting or friction parameters.
  - Expect a noise floor of a few newtons: enough for "contact" and "stuck", probably not enough to see the latch.
- **Robot force estimators:** InsertionNet and FORGE use the robot's estimated wrench, but on a Franka with joint torque sensors. Expect cell 04's estimate to be worse.
- **External force at the fixture:** Kim et al. put a load cell under the jig. This is the kitchen-scale idea, used live during runs.
- **Audio:**
  - The click is a real high-frequency transient (Ohno et al.).
  - Automatic detection reached over 75 % in plant noise (Skoglind).
  - Industry products exist (Fraunhofer IDMT).
  - Contact mics in the finger (ManiWAV, MicCheck) reject noise in the air better.
- **Vision-only success:**
  - Image classifiers reach 96-97 % (HIL-SERL).
  - Kim et al.'s only failures were early success calls.
  - Always add a mechanical check (depth or pull test) on top.

---

## 4. Recommendation

### 4.1 Cheapest-first ladder for tomorrow (rule 01 applies to every new motion)

| Step | What | Why (literature) | Time | Success check |
|---|---|---|---|---|
| 0 | Set TCP payload (WSG + plug) and mounting in the controller. Measure estimated-wrench noise on the kitchen scale; log 20 grasps with the wrist camera | N3, N1 | 1 h | Noise floor in N; grasp spread mm/deg |
| 1 | **Teach the insert pose with the plug as grasped** (jog until seated, record joints, record a hover pose 10-20 mm above). Straight descent in 0.3-0.5 mm steps, settle, read wrench; stop at depth or force cap | InsertionNet records the inserted pose the same way; FORGE force cap; step-settle-read suits the laggy servo | 1-2 h | Depth ±0.5 mm + 1 mm pull test |
| 2 | **Compliant printed fingertips** (fin-ray or small RCC flexure) + low grip force; insert vertically | D1, D2, D8 | 2 h + print | A/B vs step 1 on the same 20 offsets |
| 3 | **Wiggle + discrete spiral** when step 1 stalls above depth: ±2-3° on the last joint, then a few spiral points (lift, move 0.3 mm, lower, read) | D4/D5, D11, L15, L20 | 1-2 h | As step 1 |
| 4 | **Grasp normalisation**: cradle regrasp or corner push after pick/pull-out | D8, D9, C1/L28 | 2-3 h | Grasp spread from step 0 shrinks |
| 5 | **Wrist-camera relative check at hover**: marker/template on plug tip and socket edge; correct x/y/yaw by pixel difference (1-2 iterations) | M2, L20 | 3-5 h | Residual < 0.3 mm |
| 6 | **Success stack**: depth + pull test + wrist/side image classifier; contact mic as extra vote | L12, N4-N8, L27 | 2-4 h | Agreement with hand labels over 30 attempts |
| Stretch A | **Backward-learning regressor**: sample offsets around the taught pose, stop at first contact, save image + wrench + offset; train a small CNN; run it at hover | L19, L20, L27 | 0.5-1 day | A/B vs step 5 |
| Stretch B | Sweep fingertip stiffness and search size in the Isaac Lab Factory/FORGE peg env | L1, L4 | 0.5 day | Sim success vs stiffness |
| Not tomorrow | Real-world RL, VLA + RL, deploying IndustReal/AutoMate/FORGE policies, GR00T for the insert itself | Need impedance ≥ 10 Hz, mostly F/T, hours of real RL | — | — |

Key point of step 1: when the socket pose is taught with the plug in the gripper, that grasp's offset is already inside the taught pose. Only the difference between grasps is left, and steps 0, 4 and 5 measure and remove it. This is why grasp repeatability is the real risk, as the brainstorm says.

### 4.2 Brainstorm ideas: backed or warned against

| Brainstorm idea | Literature | Verdict |
|---|---|---|
| Relative visual alignment | Strongly backed (M2, L20, M3, M4), but always with close cameras | Use the wrist camera; top camera for the reach only |
| Cradle / corner regrasp | Backed (D8, D9, L28/C1) | Do it |
| Tilted approach | Published (D4, D7), uses force thresholds | Fallback after wiggle |
| Printed RCC fingertips | Strongly backed (D1, D2/D3) | Highest value per hour; insert vertically |
| Floating socket [ask] | Same principle as RCC | Only if allowed |
| Low grip force as a fuse | Not found in the literature | Plausible; check that cable pull does not rotate the plug |
| Wiggle instead of spiral | Backed (L15, L20, D11) | Do it |
| Joint-current residual | Backed (N1 ~1-2 N after calibration, N3); payload/friction warning | Use for contact/stuck, not for the latch |
| Kitchen scale | Same role as F/T ground truth (N1) and the load cell (L27) | Do it; consider leaving it in live |
| Vision-measured flexure deflection | Not found | Low priority |
| Step, settle, read | Consistent with InsertionNet and EasyInsert | Do it |
| Listen for the click | Backed as a cue (N4), weak alone (N5) | Contact mic, one vote |
| Band / depth / pull test | L27: vision success fires early | Keep depth + pull as the hard check |
| Self-resetting data loop | Strongly backed (InsertionNet backward learning, SERL resets) | Best route to any learned piece |
| Classifier on current traces | Image classifiers standard (L12); current-trace classifiers not found | Image classifier first |
| Learned offset from hover image | Strongly backed (L19, L20, L27) | Stretch A |
| GR00T for reach, scripted contact | Pattern backed (L17, L27, L15); no GR00T mm-insertion evidence; RLDG warning | Reach only |
| Isaac Lab Factory/FORGE to tune the RCC | Envs exist | Good stretch; don't deploy the policies |
| Residual RL on the search [FT] | All use impedance + F/T | Agree: not for the hackathon |
| v3 twin rehearse-then-replay | Contact sim-to-real needs Factory-grade sim + fast compliant control | Rehearse the free-space reach; keep the insert as a real closed-loop primitive |

---

## 5. References

Learned:
- L1 Narang et al., Factory, RSS 2022. https://arxiv.org/abs/2205.03532
- L2 Tang et al., IndustReal, RSS 2023. https://arxiv.org/abs/2305.17110 ; https://sites.google.com/nvidia.com/industreal
- L3 Tang et al., AutoMate, RSS 2024. https://arxiv.org/abs/2407.08028
- L4 Noseworthy et al., FORGE, RA-L 2025. https://arxiv.org/abs/2408.04587 ; https://noseworm.github.io/forge ; Isaac Lab envs: https://isaac-sim.github.io/IsaacLab/v2.2.0/source/overview/environments.html
- L5 Guo et al., SRSA, ICLR 2025. https://arxiv.org/abs/2503.04538 ; https://github.com/NVlabs/SRSA
- L6 NVIDIA blog 2025. https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/
- L7 Bronars et al. 2026. https://arxiv.org/abs/2610.23849
- L8 Park et al. 2025. https://arxiv.org/abs/2509.13731
- L9 Schoettler et al. https://arxiv.org/abs/1906.05841
- L10 Luo et al., RSS 2021. https://arxiv.org/abs/2103.11512
- L11 SERL, ICRA 2024. https://arxiv.org/abs/2401.16013 ; https://serl-robot.github.io/
- L12 HIL-SERL. https://arxiv.org/abs/2410.21845 ; https://hil-serl.github.io/
- L13 RLDG, RSS 2025. https://arxiv.org/abs/2412.09858
- L14 ConRFT, RSS 2025. https://arxiv.org/abs/2502.05450
- L15 RL Token 2026. https://arxiv.org/abs/2604.23073
- L16 Johannink et al. https://arxiv.org/abs/1812.03201
- L17 GUAPO. https://arxiv.org/abs/2005.10872
- L18 Marougkas et al. https://arxiv.org/abs/2505.11858
- L19 InsertionNet. https://arxiv.org/abs/2104.14223 ; 2.0: https://arxiv.org/abs/2203.01153
- L20 EasyInsert. https://arxiv.org/abs/2505.16187 ; https://easyinsert.github.io/
- L21 Sun et al. https://arxiv.org/abs/2505.09424
- L22 Kernbach et al. https://arxiv.org/abs/2602.22100
- L23 CR-DAgger. https://arxiv.org/abs/2506.16685
- L24 ContactDP. https://arxiv.org/abs/2609.23800
- L25 VecTile (snippet only). https://arxiv.org/pdf/2610.31472
- L26 GR00T N1. https://arxiv.org/abs/2503.14734 ; https://huggingface.co/pravsels/groot1.7_tool_insert_20k (snippet only)
- L27 Kim et al. 2026. https://arxiv.org/abs/2604.22235
- L28 Fu et al. https://arxiv.org/abs/2210.01340
- L29 Okumura et al. https://arxiv.org/abs/2203.05955

Deterministic:
- D1 Hartisch & Haninger. https://arxiv.org/abs/2307.15589 ; https://arxiv.org/abs/2301.08431
- D2 Morgan et al., RSS 2021. https://arxiv.org/abs/2106.14070
- D3 Morgan et al., ICRA 2023. https://arxiv.org/abs/2303.05565
- D4 Watson et al. https://arxiv.org/abs/2002.02580
- D5 Kang et al., RA-L 2022 (snippet only). https://researchprofiles.canberra.edu.au/en/publications/uncertainty-driven-spiral-trajectory-for-robotic-peg-in-hole-asse/
- D6 Wang et al. https://arxiv.org/abs/2404.03943
- D7 Jin et al. https://arxiv.org/abs/2101.12467
- D8 O2AS. https://arxiv.org/abs/2003.02427
- D9 von Drigalski, ICRA 2020 (DOI 10.1109/ICRA40945.2020.9196640); ICRA 2021 slides: https://speakerdeck.com/osx/precise-multi-modal-in-hand-pose-estimation-using-low-precision-sensors-for-robotic-assembly-icra-21
- D10 Kimble et al. https://www.nist.gov/document/benchmarking-protocols-evaluating-small-parts-robotic-assembly-systems
- D11 (snippet only) https://core.ac.uk/download/232275843.pdf

Modular:
- M1 FoundationPose. https://arxiv.org/abs/2312.08344 ; https://nvlabs.github.io/FoundationPose
- M2 Haugaard et al. https://arxiv.org/abs/2011.06399
- M3 Triyonoputro et al. https://arxiv.org/abs/1902.09157
- M4 KOVIS. https://arxiv.org/abs/2007.13960 ; https://github.com/enyen/KOVIS_VisualServo
- M5 Yajima et al. https://arxiv.org/abs/2503.06026
- M6 Litvak et al. https://arxiv.org/abs/1809.10699

Deformable:
- C1 She et al. https://arxiv.org/abs/1910.02860
- C2 Wilson et al. https://arxiv.org/abs/2303.11765
- C3 Luo et al. https://arxiv.org/abs/2307.08927
- C4 Li & Choi. https://arxiv.org/abs/2410.23428
- C5 Kienle et al. https://arxiv.org/abs/2503.09409

No F/T:
- N1 Shan & Pham. https://arxiv.org/abs/2301.13413
- N2 Yang et al. https://arxiv.org/abs/2405.04503
- N3 UFactory. https://docs.supportarticle.ufactory.cc/support_articles/developer/collision-detection-in-ufactory-robotic-arms-current-and-dynamic-model-based-feature.html
- N4 Ohno et al. https://www.mdpi.com/2218-6581/15/2/39
- N5 Skoglind et al. https://arxiv.org/abs/2510.24017
- N6 Fraunhofer IDMT. https://www.idmt.fraunhofer.de/en/use-cases/click-detection.html
- N7 MicCheck. https://arxiv.org/abs/2511.18299
- N8 ManiWAV. https://arxiv.org/abs/2406.19464 ; https://github.com/real-stanford/maniwav
