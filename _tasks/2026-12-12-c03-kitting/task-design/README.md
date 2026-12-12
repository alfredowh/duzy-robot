# task-design - C03 switchgear kitting with defect rejection

Status: DRAFT. "not known yet" = no answer; PROPOSED = proposal, not a decision.

## 1. Purpose
Autonomous 10-minute demo: detect switchgear blocks in a crate, reject defective ones, place good ones into the kit. Judged on
Demonstration, Run quality, Pipeline (NVIDIA tools), UI, Creativity. Source: `../../../../_analysis/2026-12-11-hackathon-challenges/00-presentation/analysis.md` (BB's workspace, not in this repo).

## 2. Cell
| item | value | state |
|---|---|---|
| cell / robot / gripper | not known yet (request: Nova 5 + Hand-E, or UFactory 850 + RG2-FT) | |
| interface | `cell_api` 0.4.0 via Jetson gateway, Wi-Fi, team token | known |
| measured state fields | `capabilities()["measured"]`: not known yet | check with check_cell.py |
| cameras | names, count, wrist/fixed, depth: not known yet | |

## 3. Parts and defects
Blocks: thin plates ~10-15 mm (photo estimate). Defects seen: bare housing without metal parts, dark faceless block (PROPOSED reading). Exact defect list: not known yet (08:30 announcement).

## 4. Pipeline (PROPOSED)
perception (Kosma) -> pick primitive + grasp check by width/force (BB) -> inspect pose -> anomaly model (Michal, TensorRT on Jetson if allowed) -> place kit / reject -> UI counters. Learned policy (alfredo) as stretch.

## 5. Team and PCs
BB, Michal Wojcik, alfredo, Kosma (+ fifth TBC). PC2 and PC2B each drive one cell or role: `../../../by-pc/`.

## 6. Milestones
MVD Sat 18:00: pick one block to kit, manual reject path, UI start/stop. Stretch Sun 14:00: full kit with defect model. Freeze Sun 15:00.

## 7. Run names
`YYYY-MM-DD-NN-<short>` (e.g. `2026-12-12-03-first-pick`), folder `part-N/runs/<run id>/` with `README.md` (goal, code version, cell, result), logs, video link.
