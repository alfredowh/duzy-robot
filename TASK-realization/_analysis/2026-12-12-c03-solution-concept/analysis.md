# C03 switchgear kitting: solution concept (PROPOSAL for the team of five)

Status: PROPOSED, for team discussion (owner BB asked for it, 2026-12-12 ~11:00). Nothing here is decided. KIT-ADR-003 (two tracks) is also PROPOSED.
Written: Sat 2026-12-12 ~11:00, Zurich. Demo freeze Sun 2026-12-13 15:00, judging after.
Tags: [measured] = we measured it on cell 04; [read] = in a document (path given); [inferred] = our own reasoning or general knowledge, not from a source here; ESTIMATE = a number we guessed.
All paths are relative to `TASK-realization/` unless they start with `/`.

## 1. Question

Which solution concept maximises the total judging score (Demonstration, Run quality, Pipeline, UI, Creativity) within about 28 h,
with five people and one cell (UFactory_850_3, label 04), and what does each person do until Sun 15:00?

## 2. Evidence

### 2.1 What the judges score [read]
Source: `local-only/inputs/forgis-drive/Challenge_3_Switchgear_kitting/kitting_description.docx`.
- Kit check: exactly five blocks in the kit bin, colours as the instruction (e.g. 2 blue, 2 black, 1 beige).
- Defect check: "Puts every defective block **it picks up** into the reject bin". The robot does NOT have to clear the source bin; it only has to inspect what it picks.
- "A good block placed in the reject bin is noted, but does not fail the try if the kit is correct." So a false reject is cheap; a defect in the kit fails the try.
- Pipeline: "A learned policy (VLA and/or RL) is not required, but a solution without one will score poorly: the pipeline score is based on the NVIDIA tools that feed into a learned policy."
- Stretch goal: a correct kit on a new instruction, and/or rejecting a defect the robot has never seen. Judges may drop a block with a new defect during a run.
- 10 min demo, fully autonomous, unlimited tries, teleoperation or touching a part disqualifies that run; judges record best result per instruction plus tries and successful tries.
- Parts: 20 blocks (10 blue, 8 black, 2 beige), 7 defective (3 blue, 3 black, 1 beige): missing clamp screw, cracked side, snapped rail foot. Three bins: source (jumbled), kit, reject. CAD of two block types (RS PRO 878-7496, housing X = 5.1 mm; Wieland WTN 4, X = 6.1 mm): `.../Challenge_3_Switchgear_kitting/README.md`.
- Brief says each team gets "two cameras". Cell 04 shows cam1 only [measured, NOTES.md 09:38]. Discrepancy: ask the desk.

### 2.2 Cell 04 facts
| Fact | Tag | Source |
|---|---|---|
| UFactory 850, 6 joints; WSG 50-110 (0-110 mm, 5-80 N); reported gripper force is not grip force | read + measured | `configs/cell.yaml`, `_research/2026-12-12-ufactory-850-cell3-docs/extracts/grippers-summary.md` |
| Joint speed refused above 1.0 rad/s; J5 peaks at 0.61 rad/s | measured | NOTES.md 10:05, `runs/RUNS.md` runs 01-07 |
| Gripper open 1.2-1.6 s, close 1.1 s, ends ~4.8 mm short; `grip_detected` is the held-part signal | measured | NOTES.md 10:12, `docs/cell04-gripper.md` |
| `state()` at 18-31 Hz over Wi-Fi, effort (Nm, estimated) only; joint current at 125 Hz only inside recorded episodes; no wrench | measured | NOTES.md 10:05 |
| cam1 Basler 1920x1200 live, top view, no depth; episodes at 15 fps cut to 640x480; image polling ~3 fps over Wi-Fi | measured / read | NOTES.md 10:40, `code/cell/forgisx-cell-api/docs/guide.md` "Recording demonstrations" |
| cam1 frame 0: the arm hides the left third of the top view; strong sunlight overexposes part of the table | measured | NOTES.md 10:40, run 2026-12-12-08-cam-state-30s |
| Recording: `record_start/stop(outcome, score)`, also from a gamepad/SpaceMouse via `jog_start` (Start = new episode, Start again = success, Select = failure); upload to `gs://hackathon-nvidia/<cell>/` | read | guide.md, `code/cell/forgisx-december-docs/docs/recording.md` |
| Policy runs on our side (laptop or a GPU machine it talks to), servo with timed joint batches, late targets dropped, servo stops 1 s after the last batch | read | guide.md "The servo", "Running a policy" |
| Jetson Orin Nano 8 GB at the cell is the organisers' gateway; GR00T 3B needs 16 GB+ for inference, 40 GB+ for fine-tuning | read | `_research/2026-12-12-nvidia-toolchain-c03/index.md` section 0 |
| Brev instances cannot reach the cell LAN; laptops can; `brev port-forward` for the policy server | read | `_research/2026-12-12-nvidia-brev-access/index.md` section 3 |
| Brev credits: the code shows as already used; nothing GPU runs until this is solved | read | same, section 1 |
| GR00T N1.7 backbone is Cosmos-Reason2-2B; Flora (TempSeg, Captioner, Rewarder) is the cheapest "prepare data" step; Cosmos Transfer 2.5 needs 65 GB VRAM (80 GB card); Isaac Sim has no UF850/WSG50 assets | read | toolchain index sections 0-2 |

### 2.3 Cycle-time estimate [inferred, ESTIMATE]
Per block: camera-clear pose + snapshot ~1 s, approach and descend ~3-4 s at <=1 rad/s, close 1.1 s, lift to inspect pose ~2 s,
inspect (2 views, full-res frames at ~3 fps) ~2-3 s, place in kit/reject ~3-4 s, open 1.2-1.6 s: about 12-20 s per block.
A try needs 5 good blocks plus about 1-3 defects picked on the way (7/20 are defective) = 6-8 picks = about 1.5-2.5 min.
With resets: 3-5 tries in 10 min. A GR00T grasp is slower (closed loop at ~3 fps observations): add 5-10 s per pick.

## 3. Options compared

Scores: 0-10 per area, equal weights assumed because the sheet's weights are not published [inferred, ESTIMATE].

| Option | What it is | Demo | Run quality | Pipeline | UI | Creativity | Sum | Effort | Risk |
|---|---|---|---|---|---|---|---|---|---|
| **A. Hybrid** (recommended) | Scripted orchestrator (instruction parser, colour perception, inspect pose, place, recovery, counting) + **GR00T N1.7 as the language-conditioned grasp skill** ("pick a blue block") + separate defect model on full-res frames; data via teleop -> Flora -> (Transfer) -> GR00T | 7 | 6 | 7 | 7 | 7 | **34** | high: all 5 busy | medium: Brev credits, converter, closed-loop latency |
| B. End-to-end GR00T | One VLA does pick, count, inspect and place for the whole kit, from one-day demos at 640x480 | 2 | 3 | 9 | 6 | 7 | 27 | very high | very high: long horizon, defects invisible at 640x480, <100 demos |
| C. Scripted + defect model + Cosmos only | No learned policy; Cosmos Transfer/Reason used beside the system | 8 | 7 | 2 | 7 | 5 | 29 | medium | low; brief: "a solution without one will score poorly" |
| D. Two tracks not joined | Scripted demo leads; GR00T trained and shown on its own (pick-only demo try) | 8 | 7 | 5 | 7 | 5 | 32 | high | low-medium; this is A's fallback |

Why A wins [inferred]: it keeps the scoring parts that a scripted system does best (counting, colours, defects, recovery, speed)
and puts the learned policy exactly where a scripted system is weakest (grasping thin touching blocks from a jumbled bin), so the
GR00T policy is part of the final policy in every judged try. B loses the Demonstration score; C loses the Pipeline score; D is what
A becomes if GR00T is not good enough by Sun 12:00.

## 4. Recommendation (PROPOSED)

**Option A, hybrid, with a hard switch rule.**

1. **Orchestrator (scripted, BB):** instruction (5 blocks by colour) -> camera-clear pose -> snapshot -> choose next needed colour ->
   grasp (GR00T skill, scripted pick as retry) -> width / `grip_detected` check -> inspect pose -> defect verdict -> kit or reject ->
   recount the kit bin from the camera -> repeat until 5 good blocks of the right colours. Recovery: empty grasp, double grasp (width
   out of band), drop, block lost in kit count.
2. **GR00T N1.7-3B grasp skill (alfredo):** short horizon only: from a pre-grasp pose above the source bin to "block lifted 5 cm".
   Language: "pick a blue block" / "pick a black block" / "pick a beige block". Joint-space actions, cam1 + joints + gripper width.
   Served on Brev, driven by the laptop through `policy_loop.py` (execute only the first 4-8 of the 16 steps per query, ESTIMATE).
3. **Defect model (Michal):** NOT GR00T. Full-resolution 1920x1200 frames from `image()` with the block held close to cam1 at 2-3
   poses (front face, side, rail foot), crop by known TCP pose. Two heads: a supervised classifier (good / screw missing / cracked /
   foot snapped) and an anomaly score trained on good blocks only (for "a defect never seen"). **Reject when unsure**: a false reject
   costs little, a defect in the kit fails the try (brief).
4. **Perception (Kosma):** cam1 calibration (`cell.calibrate`), colour segmentation and block pose in the source bin, kit/reject bin
   counts, GR00T observation preprocessing (`as_recorded` crop, same as training).
5. **Data, infra, UI, pitch (fifth member, "P5"):** Brev credits first, then episode bookkeeping, Flora/Transfer runs with alfredo,
   operator UI, demo script and pitch.
6. **Switch rule Sun 12:00 (sharpened):** 10 closed-loop GR00T grasps on mixed colours between Sun 10:00 and 12:00. >= 7/10 (block of
   the asked colour lifted and held): the hybrid leads the demo. < 7/10: the scripted pick leads, and GR00T still runs in at least one
   judged try (the first or a dedicated "learned grasp" try), because the Pipeline score depends on GR00T feeding the final policy.
7. **Creativity:** active inspection (the robot shows the block to the camera like a human inspector), unseen-defect detection by
   anomaly score, DAgger round on Sunday morning (alfredo), lighting robustness via Cosmos Transfer (sunlight measured on the table).

**Drop now:** end-to-end VLA (B), Isaac Lab RL, residual RL, Cosmos Policy, a full Isaac Sim twin of the cell, GR00T on the Orin
Nano, Cosmos Curator beyond a 1 h timebox (Flora covers the same blueprint step 2), defect detection by the VLA.

## 5. NVIDIA pipeline

| Level | Step | Tool | Runs on | Time (ESTIMATE) | Output into the final policy |
|---|---|---|---|---|---|
| MUST | M1 Demos: 80-120 single-pick episodes, 3 colour prompts, outcome set by the controller | cell teleop (`jog_start`, gamepad/SpaceMouse), recorder | cell / Jetson (organisers) | 2-3 h cell time incl. resets | raw MCAP in GCS |
| MUST | M2 Convert MCAP -> GR00T-flavoured LeRobot v2 (`modality.json`, parquet, H.264 mp4) | own converter from `examples/read_episode.py` | laptop CPU | 3-4 h to write + validate | training set |
| MUST | M3 Filter and annotate: Rewarder drops failed/odd episodes; Captioner/TempSeg trims to the grasp segment and writes the instruction | **Flora** | Brev H100/A100 80 GB | 1-1.5 h incl. setup | clean labelled set |
| MUST | M4 Post-train, NEW_EMBODIMENT, cam1 only, 5-8k steps, colour jitter | **GR00T N1.7-3B** (backbone **Cosmos-Reason2-2B**) | Brev H100/A100 80 GB (L40S 48 GB floor) | smoke 0.5 h + run 3-4 h | checkpoint |
| MUST | M5 Serve policy, laptop drives servo via `brev port-forward` | GR00T policy server + `policy_loop.py` adapter | Brev L40S/L4 24 GB+ ; laptop | 2 h integration | the grasp skill |
| MUST | M6 Defect classifier + anomaly score on full-res crops (ResNet-18 / PatchCore-style) | PyTorch, ONNX | train laptop CPU or Brev L4/T4; run laptop CPU | 4-6 h incl. data | kit/reject decision |
| SHOULD | S1 Lighting/table variants of 20-30 grasp clips, merged into M4 | **Cosmos Transfer 2.5** distilled edge (93-frame clips) | Brev H100/A100 80 GB | 2-3 h | augmented training set |
| SHOULD | S2 DAgger round: 20-30 corrected episodes from GR00T failures, resume fine-tune 1-2k steps | GR00T | cell + Brev H100 | Sun 07:00-10:00 | better checkpoint |
| SHOULD | S3 Open-loop eval per checkpoint | `gr00t/eval/open_loop_eval.py` | Brev | 0.5 h | checkpoint choice |
| STRETCH | X1 Defect "second opinion" with a written rationale shown in the UI | **Cosmos-Reason2-2B** zero-shot | Brev L40S (24 GB+) | 2 h | UI + creativity |
| STRETCH | X2 Synthetic block crops from the supplied CAD (colours, broken foot, missing screw) for M6 | **Isaac Sim** Replicator (block-only scene, no robot) | Brev L40S (RT cores) | 4-6 h | more defect data |
| STRETCH | X3 Defect model as TensorRT engine at the cell | TensorRT | Jetson Orin Nano (only if organisers allow) | 2 h | faster inspect |

GPU budget if credits appear (ESTIMATE): one H100/A100 80 GB for Flora + GR00T + Transfer (8-10 h total, Sat 15:00 -> Sun 03:00), one
L40S or L4 for serving Sun 07:00-15:00. Stop instances when idle; push checkpoints to HF/Git (Brev deletes on credit end).

## 6. Team split

| Person | Work package | Tools | Inputs from | Outputs to |
|---|---|---|---|---|
| BB | WP1 Cell runtime: orchestrator state machine, scripted pick/place, inspect poses, grasp check (width, `grip_detected`, effort steps), recovery, safety, servo bridge for GR00T; drives the cell | cell_api, `docs/cell04-gripper.md`, jogger | Kosma (block poses, bin ROIs), Michal (verdict API), alfredo (policy client) | running demo; scripted pick episodes to alfredo |
| Kosma | WP2 Perception: cam1 calibration, camera-clear pose, colour segmentation, block pose and orientation, kit/reject counts, sunlight handling (fixed exposure, masks), GR00T frame preprocessing | OpenCV, `cell.calibrate`, ChArUco | BB (poses, TCP), P5 (UI hooks) | BB, UI, alfredo (preprocessing) |
| Michal | WP3 Defects: inspect-pose capture script (with BB), labelled crop dataset of all 20 blocks x 3 views x lighting, classifier + anomaly score, threshold "reject when unsure"; stretch Cosmos Reason judge | PyTorch, ONNX, (Cosmos-Reason2) | BB (inspect poses, held block), Kosma (crop geometry) | BB (verdict + confidence), UI |
| alfredo | WP4 Learned grasp: recording protocol, converter, Flora, GR00T fine-tune on Brev, policy server, open-loop and closed-loop eval, DAgger round | Isaac-GR00T, Flora, LeRobot v2, Brev | P5 (episodes, GPU), BB (servo bridge, cell slots), Kosma (preprocessing) | BB (policy client), P5 (metrics for pitch) |
| P5 (fifth, generalist) | WP5 Infra + data ops + UI + pitch: Brev credits (hour 0), GCS sync, episode log, teleop operator, Cosmos Transfer batch with alfredo, operator UI (start, stop, instruction entry, live view, counters, verdicts, policy status), run log, demo script, slides/video | brev CLI, gcloud, FastAPI/HTML or Foxglove | everyone (status, metrics) | judges (UI, pitch); alfredo (GPU, data) |

Teleop operators: alfredo + P5 + Kosma rotate (one at the controller, one at the e-stop, one resetting the bin).

## 7. Timeline Sat 11:00 -> Sun 15:00

| When | Cell (one) | Off-cell | Checkpoint |
|---|---|---|---|
| Sat 11:00-12:00 | BB + Kosma: cam1 calibration, camera-clear pose, bin ROIs | Team reads this proposal, decides; P5 Brev credits at the desk; alfredo GR00T install on any GPU / converter skeleton; Michal inspect-pose plan | decision on concept |
| 12:00-14:00 | BB: scripted pick/place of one block; Michal: first inspect frames | alfredo converter on the 30 s test episode; P5 UI skeleton; Kosma colour detection on saved frames | Brev credits deadline 14:00 |
| 14:00-16:30 | Teleop block 1: 40-60 grasp episodes (alfredo, P5, Kosma) | BB orchestrator code; Michal labels crops; alfredo: GR00T smoke test on demo data | first episodes in GCS |
| 16:30-18:00 | BB + Michal: one-block pick -> inspect -> kit/reject, autonomous | alfredo converts block 1, validates loader | **M1 Sat 18:00**: one block end-to-end autonomous (scripted) + converter validated |
| 18:00-21:00 | Teleop block 2: 40-60 episodes, lighting varied; Michal: 20 blocks x 3 views crop capture | alfredo + P5 Flora on Brev; Kosma kit counting | dataset frozen 21:00 |
| 21:00-Sun 03:00 | BB: full-kit scripted runs (if venue open) | GR00T fine-tune (H100) + Transfer batch; Michal trains defect model; P5 UI | checkpoint 1 by ~01:00 |
| Sun 07:00-10:00 | alfredo + BB: GR00T closed loop, DAgger episodes | resume fine-tune with DAgger set; UI final | checkpoint 2 |
| 10:00-12:00 | 10-trial GR00T grasp test, then hybrid full-kit runs | P5 rehearsal script, video capture | **Switch rule Sun 12:00** |
| 12:00-14:30 | Rehearsals of the 10 min demo (both instructions, new instruction, unseen defect) | pitch, slides, recorded backup video | runs logged in `runs/RUNS.md` |
| 14:30-15:00 | Freeze checks, reset kit | | **Freeze Sun 15:00** |

Note: `_tasks/2026-12-12-c03-kitting/task.md` says "Sun 17:00 demo"; the freeze is 15:00 [read]. Overnight venue access is unknown.

## 8. Cell-time rotation (one cell, five people)

Rule: the cell has one owner per slot, written on a shared board; BB is the safety lead and is at the e-stop or names who is.
Off-cell work uses saved frames and recorded episodes, never the live cell. A slot overrun moves the next slot, not the checkpoint.

| Slot | Owner at the cell | Purpose |
|---|---|---|
| Sat 11:00-14:00 | BB (+Kosma 11-12, Michal 13-14) | calibration, scripted pick, first inspect frames |
| Sat 14:00-16:30 | alfredo (P5, Kosma operators) | teleop block 1 |
| Sat 16:30-18:00 | BB + Michal | M1 integration |
| Sat 18:00-21:00 | alfredo (operators) 18-20; Michal 20-21 | teleop block 2; crop capture |
| Sat 21:00-late | BB | scripted full-kit runs (recorded: free extra grasp episodes) |
| Sun 07:00-10:00 | alfredo + BB | GR00T closed loop, DAgger |
| Sun 10:00-12:00 | BB + alfredo | switch-rule test, hybrid runs |
| Sun 12:00-15:00 | whole team | rehearsals |

## 9. Risks and fallbacks

| Risk | Evidence | Fallback |
|---|---|---|
| R1 No Brev credits | research brev-access section 1 | deadline Sat 14:00; desk + brev-support in parallel; then team decides: pay for one H100 for ~10 h, or Option C and accept a low pipeline score; a CPU policy (ACT/SmolVLA) would not carry the pipeline score [read, toolchain index risk 1] |
| R2 Thin touching blocks hard to grasp (5.1/6.1 mm housings; WSG 5 N floor) | CAD README, grippers summary | GR00T skill + scripted retry; separate blocks by a push move; width band check; reject double grasps |
| R3 Defects not visible at 640x480 or from the top | guide.md, toolchain risk 2 | full-res `image()` at inspect poses; reject when unsure |
| R4 Arm hides a third of the view; sunlight overexposes the table | NOTES 10:40 [measured] | camera-clear pose before every snapshot; fixed exposure; ask for shade; Transfer lighting variants |
| R5 Closed loop slow (~3 fps images over Wi-Fi, Brev tunnel) | NOTES, guide.md | slow approach, execute part of each chunk, wired laptop to Jetson if allowed (192.168.16.30) |
| R6 Converter errors (stamps, joint order, `modality.json`) | toolchain risk 4 | validate with GR00T loader on the 30 s episode before block 1 ends |
| R7 GR00T < 7/10 at Sun 12:00 | switch rule | scripted pick leads; GR00T runs in at least one judged try |
| R8 One cell, five people | - | fixed rotation (section 8) |
| R9 A human touch disqualifies a run | brief | operators stay away during runs; reset only between tries |
| R10 Fatigue, overnight access unknown | - | night shift of two (alfredo + P5 on Brev, remote); BB sleeps before Sunday cell work |

## 10. Open questions for the team
1. Who holds the Brev credits, and is the team willing to pay for GPU time if the code is not re-issued by 14:00?
2. Is a teleop controller (gamepad or SpaceMouse) at cell 04 (`jog_start`)? Freedrive by hand puts the operator's arm in the top view.
3. The brief promises two cameras; cell 04 has cam1 only. Ask the desk for a second (ideally wrist) camera today: it helps both GR00T and defects.
4. Can we deploy anything on the Jetson (organisers' account)? Can a laptop be wired to it?
5. Is the venue open overnight? Who runs the night training?
6. GR00T scope: grasp only (proposed) or grasp + place?
7. Are scoring weights per area published?
8. Who is the fifth member, and do they take WP5?

## 11. What the team must decide (today, by 12:00)
1. Adopt Option A with the Sun 12:00 switch rule, or another option.
2. Owners of WP1-WP5 (section 6) and the cell rotation (section 8).
3. Brev: deadline 14:00 and the money decision if credits stay missing.
4. The drop list (section 4), so nobody spends time on Isaac Lab, Cosmos Policy or a full twin.
5. Defect policy "reject when unsure" and the GR00T scope.
6. Turn KIT-ADR-003 from PROPOSED into a decision (or amend it) after the discussion.

## Sources
- `local-only/inputs/forgis-drive/Challenge_3_Switchgear_kitting/kitting_description.docx`, `README.md`, CAD folders
- `_research/2026-12-12-nvidia-toolchain-c03/index.md` (GR00T, Flora, Cosmos, Isaac pages under `pages/`)
- `_research/2026-12-12-nvidia-brev-access/index.md`
- `_research/2026-12-12-ufactory-850-cell3-docs/extracts/ufactory-850-summary.md`, `grippers-summary.md`
- `configs/cell.yaml`, `NOTES.md`, `runs/RUNS.md`
- `_tasks/2026-12-12-c03-kitting/task.md`, `task-design/README.md`, `architecture/adr/KIT-ADR-003-*.md`
- `code/cell/forgisx-cell-api/docs/guide.md`, `code/cell/forgisx-december-docs/docs/recording.md`
- https://github.com/NVIDIA/Isaac-GR00T, https://github.com/NVlabs/Flora, https://github.com/nvidia-cosmos/cosmos-transfer2.5, https://docs.nvidia.com/brev/latest/ (as captured in the research tasks)
