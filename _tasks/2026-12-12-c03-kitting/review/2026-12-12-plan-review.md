# C03 plan review: feasibility, ordering, work packages

> **Open (2026-12-12):** BB's [KIT-ADR-003](../architecture/adr/KIT-ADR-003-c03-runs-two-tracks-scripted-kitting-for-the-demo-and-a-gr00t-policy-for-the-nvidia.md) (PROPOSED, for the team to decide) plans GR00T as its own track B, not a stretch goal. If the team accepts it, it replaces this review's GR00T recommendations (sections 5 and 11). The official brief says a solution without a learned policy will score poorly ([kitting_description.md](../task-design/inputs/kitting_description.md), "Policy").

Status: **In the deck (v2, 2026-12-12).** The open decisions in §11 are on the deck's last slide.
Inputs: two independent reviews (feasibility/judge review, real2sim research) + `_analysis/2026-12-12-c03-research/`. Written 2026-12-12.
Time box: **Sat 09:00 → Sun 17:00** (judging 17:30). Day 1 = one complete E2E solution + first demo. Day 2 = finalise, optimise, rehearse.

---

## 1. Verdict on your idea

**"Simple first, then add difficulty, split into work packages, cover real-world failure cases": right, keep it.**
Three corrections:

1. **Order.** Your step 0 "mount sensors first" can't come first: we don't know the camera fields of view or whether the 850 even works with `cell-api` (it was only tested on UR12e). Smoke-test the API first, mount second.
2. **Bin picking is the critical path, not inspection.** RGB-only picking of thin parts is the riskiest step (6–10 h, high risk). Inspection can be stubbed (`inspect()` returns OK) and built in parallel on captured images.
3. **As written, the plan scores ~0 on the "Pipeline" criterion** (~20% of the score, in front of an NVIDIA panel). A fix is needed: see §5.

Odds of full cluttered-bin E2E by Saturday evening: ~50%. Odds of E2E on a **sparse** bin by 16:00: good, if the API drives the arm by 11:00.

## 2. Reworked order

| # | Step | Hours | Risk | Note |
|---|---|---|---|---|
| 0 | **API smoke test**: `capabilities()`, `state()`, move, gripper, camera names + FOV, latency | 1–3 | **High** | blocks everything; all hands if broken |
| 1 | **Setup + calibration**: pixel → table mapping (ArUco / ChArUco, `calibrate()`), bin-floor Z by jogging, mount own camera/light if allowed, print nest + fingertips | 2–3 | Med | sensors mounted *after* seeing FOVs |
| 2 | **Walking skeleton**: state machine with stubs + pick/place at a known pose via named waypoints | 1–2 | Low | E2E runs at 13:00, even if dumb |
| 3 | **Bin picking, sparse** → then **clutter** | 6–10 | **High** | critical path |
| 4 | **Inspection v1** (parallel, on captured images) → v2 | 4–6 | Med | see §3 |
| 5 | **Instruction understanding** | 1 (simple) | Low | harder variants in §6 |
| 6 | Orchestrator + UI + logging | 4 | Low | log = our run-quality evidence |

**RGB-only picking trick:** only pick parts whose silhouette is complete and matches the expected footprint (±10%): a complete silhouette means nothing lies on top. Z = bin floor + known part height. Print thin chamfered fingertips (we have no gripper force reading, so a 2–3 mm Z error = crash or miss). If nothing is pickable: "stir" move, re-image. Skip parts within 15 mm of a bin wall.

## 3. Judge on point 2: is "reference matching against a database of perfect parts" enough?

**Not as written.** "Reference matching" is three different techniques:

| Meaning | How | Strong at | Breaks on |
|---|---|---|---|
| Pixel / template diff | align to a golden image, subtract | big, high-contrast defects | pose shifts, lighting, 3D-print layer lines, JPEG noise. Needs < 0.5 mm registration |
| **Golden silhouette** | backlit mask, XOR vs golden mask + dimensions | shape defects: chips, missing features, holes, warp. Very robust | blind to surface marks, colour, cracks |
| **Embedding kNN** (PatchCore, AnomalyDINO) | DINOv2 patch features vs memory bank of 10–30 good images | surface + shape, gives heatmap, tolerates small pose shifts | lighting/background changes; threshold from few samples is noisy |

**Failure modes you must design against:**
- **Free pose** changes the image more than a defect does → a fixed nest or fixed hold pose is mandatory.
- **Resolution:** the overview camera (~700 mm FOV on 1024 px) gives ~0.7 mm/px → a 2 mm defect ≈ 3 px, gone after JPEG. Need ≤ 0.3 mm/px (FOV ≤ 300 mm) → **dedicated close-up view**.
- **Hidden faces:** one view sees ~50% of the surface.
- **Black parts:** no texture under front light, specular glints.
- **Grey vs black** confusion under warm venue light.
- **Threshold** from 10 good parts is noisy.

**Asymmetric cost:** a false accept fails the kit; a false reject costs one part (only bad if we run out of that colour). Bias to reject, and track the spare count.

**Day 1 minimal (works, explainable):**
1. Printed nest at a fixed spot + backlight (LED panel or a tablet showing white) + camera at ~200 mm FOV.
2. Silhouette → align (minAreaRect + ECC) → XOR vs golden mask per colour → morphological opening → reject if defect area > 1.5 × worst good score on 15 good parts.
3. **Gripper-width gauge**: measured width outside nominal ±0.5 mm → reject (catches broken edges on the grasp axis, double picks, wrong orientation).
4. Colour: front-lit crop, LAB distance to per-colour references.

**Day 2 upgrade:**
1. Robot rotates the wrist 180° in front of the camera → both faces, no extra hardware.
2. AnomalyDINO per colour per face, OR-fused with the silhouette check.
3. Heatmap in the UI.
4. **Measured false-accept / false-reject table** on held-out printed defects → slide for judges.

**Never-seen defects (stretch):** this is exactly where reference-based (one-class) methods win, since a supervised classifier can't flag what it never saw. Demo: a judge damages a part live (pliers, marker, knife) and it goes to reject with a heatmap.

**Your point 2 becomes:** "golden reference database, used three ways (silhouette, width, embedding kNN), at a fixed close-up pose, with a threshold calibrated on printed defects."

## 4. Real2sim: realtime vs non-realtime

### Realtime (runs during the demo)
| Idea | Value | Hours | Verdict |
|---|---|---|---|
| **Live digital twin**: Isaac Sim mirrors joint states (~10 Hz) + detected blocks as coloured cuboids, streamed into our UI | strongest *visible* NVIDIA element; shows what the robot believes; debugging | 5–7 (URDF via `xarm_ros2` xacro `robot_type:=uf850` → Isaac Sim 6.2 URDF importer, 2–3 h) | **Do** |
| **Sim pre-check before each move**: cuRobo collision check against cuboid bins/table, ghost arm in the twin, then execute | catches bin-wall / finger collisions; clear safety story | +3–4 | **Do (lite)** |
| Cosmos Reason 2 second opinion on each rejected part | explanation text in UI; never the decider (1–3 s latency, can hallucinate) | 2–3 | Stretch |
| Policy running in sim loop | none at this scale | — | Skip |

### Non-realtime (offline, before the demo)
| Idea | Value | Hours | Verdict |
|---|---|---|---|
| **Replicator synthetic data** from our own block CAD (we print them, so we have STLs): random bin clutter, pose, colour, lighting → masks + labels → train the **picking detector** (YOLO-seg/OBB), + ~100 real labelled frames, sim→real evaluation | **the honest "NVIDIA tool feeds the final system" link** | 6–8, ~1 h render on L40S | **Do** |
| **AnomalyGen** (Cosmos 3 inpainting) expands our printed defect set | calibrates inspection threshold + reports recall; NVIDIA defect-data story | 5–8 (~140 GB download, new tool) | Stretch; drop if not installed by Sat 20:00 |
| CutPaste / NSA synthetic anomalies | cheap threshold calibration | 1–2 | Do (inside inspection WP) |
| NuRec phone scan of the cell → twin backdrop | photoreal visual, feeds nothing | 3–4 | Stretch (only if ahead Sun 08:00) |
| Sim teleop → AutoData → GR00T | in theory a learned policy | 25–40+ | **Skip** (no 850/WSG asset, thin-part grasp physics, RGB-only gap) |
| Isaac Lab-Arena evaluation, Cosmos Transfer sim→real | only useful with a learned policy / visible gap | 8+ | Skip |

**GPU note:** Isaac Sim 6.2 needs RT cores: **A100/H100 do not work**. Rent an **L40S or RTX PRO 6000**, or use a local RTX ≥ 16 GB.

## 5. Your stretch / optimisation ideas, judged

**Synthetic defect generation ("defects are costly and endless"): yes, but know what it's for.**
- A **one-class** detector (AnomalyDINO, PatchCore) trains on good parts only. Synthetic defects do **not** train it; they **calibrate its threshold and measure recall**. That is still the most valuable use, since the threshold is where these detectors fail live.
- A **supervised** detector (YOLO, TAO) needs defect examples, so synthetic data helps there, but with few real defects it's less robust than one-class in 32 h.
- **Cheapest honest base:** print real defect variants (chipped, cracked groove, missing feature, warped STL) with the same print settings as the good parts. 1 h of CAD. Do this whatever else we choose.
- Pitch: printed defects → AnomalyGen (Cosmos 3) multiplies them → threshold and recall table. Cosmos Reason explains each reject.

**Collision-free with cuRobo + nvblox: cuRobo yes, nvblox no.**
- nvblox needs **depth**; our cameras are RGB only. Stereo from two unsynchronised JPEG cameras gives several mm error: too coarse. A monocular depth estimate has no metric scale.
- Static cell → model table + bins as cuboids (1 h) → cuRobo v2 (`RobotBuilder` from URDF, 1–2 h + 1–2 h validation, joint velocity ≤ 0.5 rad/s) → use for transit moves and as a **collision check** of every move. Runs on a laptop RTX.
- nvblox only if we add our own RealSense *and* want a live voxel map for show. Stretch.

**Pipeline criterion, cheapest credible fix:** Replicator SDG → picking detector (+ live twin + cuRobo check + AnomalyGen defects). GR00T only if everything is solid by Sun 12:00, which realistically won't happen.
⚠️ **Ask the organisers at 09:00 whether this counts as "NVIDIA tools that feed into the final policy"**, or whether they expect GR00T/Cosmos policy. This decides a lot.

## 6. Instruction understanding: simple vs harder use cases

| Level | Example | Engineering |
|---|---|---|
| L1 | UI form: grey 2, black 2, blue 1 | none |
| L2 | free text "two grey, two black and a blue" (also German "zwei graue…") | regex → Cosmos Reason / LLM, validate sum = 5 |
| L3 | **paper job card / QR code in front of the camera** ("Cabinet variant B") → look up the BOM → counts | OCR/VLM + tiny BOM table. Most realistic for a panel shop. Strong creativity point |
| L4 | **order matters**: blocks must sit in kit slots in DIN-rail sequence (grey, grey, black, blue, black) | slot poses in kit bin, place by index |
| L5 | **infeasible / ambiguous**: "3 red", counts ≠ 5, not enough good blue left | refuse or ask, with a clear message, before moving |
| L6 | **multi-kit / continue**: "make 3 kits", resume a half-finished kit after a stop | persistent kit state from the log |
| L7 | voice command | speech-to-text in front of L2 |

Day 1: L1 + L5 checks. Day 2: L2 + L3 (job card) is the best value per hour.

## 7. Failure cases we must handle (likelihood × impact)

| # | Case | Mitigation |
|---|---|---|
| 1 | cell-api doesn't work on 850/WSG | smoke test in hour 1; fallback xArm SDK if allowed |
| 2 | Grasp miss in clutter (expect 20–40%) | width check after closing; retry another part; after 3 fails, stir |
| 3 | Grey/black misclassified under venue light | own lamp + shroud, white-balance card in view |
| 4 | Calibration/Z error → fingers hit bin floor | 30 s ArUco re-check at startup; alarm on reprojection error |
| 5 | Not enough good parts of a colour | track inventory; stop with "kit impossible: need 1 blue" |
| 6 | Double pick | width ≈ 2× / side view → drop back |
| 7 | Drop in transit | width check before place; re-image source |
| 8 | Part bounces out of kit bin | release 10 mm above floor; kit-bin count check |
| 9 | Stale frame / network drop | frame timestamp check, timeouts, state on disk, resume |
| 10 | Judge interference | re-perceive every cycle; never cache world state |
| 11 | Instruction edge cases | validate, refuse clearly |
| 12 | Blocking moves can't be cancelled; no software e-stop | UI stop acts after the current move; one person always at the hardware e-stop; reduced speed |
| 13 | Collisions near bin walls | skip parts < 15 mm from a wall; cuRobo check |

Log every cycle (JSONL + images) → "47 runs, 41 perfect" is our run-quality evidence.

## 8. Work packages (4 builders + 1 PM)

| WP | Owner | Interface (frozen Sat 11:00) | Day 1 done | Day 2 | Deps |
|---|---|---|---|---|---|
| **A Robot & motion** | robotics | `pick(x,y,yaw,z)->{holding,width}`, `place(bin)`, `goto(name)`, `stop()`, `calibrate()` | 5/5 isolated picks; sparse-bin picking | clutter, stir, recovery, speed; **cuRobo collision check** | — |
| **B Scene perception + SDG** | CV 1 | `detect(img)->[Part{color,xy_mm,yaw,unoccluded,conf}]` | HSV/LAB + footprint check, sparse + cluttered | **Replicator SDG → YOLO-seg**, A/B vs classical on 50 real frames | A calibration |
| **C Inspection + defects** | CV 2 | `inspect(imgs,color,width)->{ok,score,heatmap,reason}` + nest + light | silhouette + width + colour; printed defect set | AnomalyDINO, 2 faces, FA/FR table, CutPaste/AnomalyGen threshold | A inspection pose |
| **D Orchestrator, UI, twin** | SW | state machine; `parse(text)->{grey:2,...}`; web UI | stub E2E 13:00, real E2E 16:00; start/stop/instruction/live view/log | **live Isaac Sim twin** in UI, job-card instructions (L3), Cosmos Reason explanations | all interfaces |
| **PM** | PM | — | organiser Qs, interface freeze, run log + metrics sheet, backup video, printing queue | rehearsals, pitch, pipeline self-assessment | — |

## 9. Timeline and gates

**Saturday**
- 09:00 Organiser questions, look at the cell.
- 09:30–11:00 API smoke test (all builders if broken).
- **11:00 G0** API + cameras OK, **interfaces frozen**.
- **13:00 G1** isolated part → kit bin; skeleton runs with stubs.
- 13:00–16:00 sparse-bin detection; capture ~30 good parts per colour + all defects; inspection v1.
- **16:00 G2** E2E on sparse bin.
- 16:00–19:00 clutter, recovery, UI.
- **19:00 G3** first full run → **recorded as backup video**.
- 19:00–23:00 harden; B builds Replicator scene, D starts twin.
- 23:00 cloud training starts. Sleep in shifts: two people 23:00–04:00, two 03:00–08:00.

**Sunday**
- **08:00 G4** synthetic-trained detector vs classical, A/B on a fixed test set.
- 08:00–12:00 AnomalyDINO + multi-view, new-instruction + unseen-defect demos, twin in UI.
- **12:00 feature freeze.**
- 12:00–15:00 reliability: ≥ 10 consecutive runs, bug fixes only.
- 15:00–16:30 three full 10-minute rehearsals.
- 16:30 code and lighting frozen.

## 10. Ask the organisers at 09:00

1. Can we add cameras, lights, printed nests and fingertips? Where are the existing cameras and what is their FOV? Is judging on the same cell under the same light?
2. Defect spec: which types, minimum size, which faces? How many good / defective parts per colour? Will judges bring unseen defects?
3. Is cell-api confirmed on the 850 / WSG 50, or may we use the xArm SDK? Speed limits? Who owns the e-stop?
4. Cell access hours: overnight? shared with other teams?
5. **Does Replicator-trained perception count for "Pipeline", or do they expect GR00T/Cosmos?** How is the instruction given (text, voice, card)? Fixed kit slots or orientation?

## 11. What changes in the deck once we agree

The current deck (`docs/deck/`) recommends a **hybrid with GR00T pick/place skills** and **5 builder roles**. Based on this review:
- Slide "Option 1: how the robot moves" → recommendation moves to **engineered skills + NVIDIA-trained perception**, GR00T as Sunday stretch.
- Pipeline slide → Replicator SDG, live twin, cuRobo, AnomalyGen, Cosmos Reason. GR00T/Flora/Cosmos Transfer → "considered, skipped, here's why".
- Roles → 4 WPs + PM. Timeline → gates G0–G4.
- New slides: inspection Day 1 vs Day 2, instruction levels L1–L7, real2sim realtime vs offline.

**Decisions needed from the team:** (1) accept the reworked order, (2) accept dropping GR00T to stretch (pending organiser answer Q5), (3) WP owners, (4) do we build the live twin (D) or put that time into reliability.
