# Task: C03 switchgear kitting with defect rejection (Forgis x NVIDIA hackathon)

Author: claude session forgis-hackathon (f0cb6898), pc1-wsl (ROB-BUKRYJ-B), user bartlomiejbukryj, model unknown, 2026-12-12T04:09:07Z

Task: 2026-12-12-c03-kitting
Created: 2026-12-12
Goal: Autonomous 10-minute demo on the Forgis cell: detect blocks, reject defective ones, kit the good ones, with an NVIDIA pipeline and a UI
Done criterion: Sun 2026-12-13 17:00 demo runs autonomously; runs logged; pitch ready
Home repo: .
Task path: _tasks/2026-12-12-c03-kitting
ADR folder: architecture/adr (in this task, prefix KIT)

## Milestones

| Id | Text | State |
|---|---|---|
| M1 | MVD Sat 18:00 - one block pick, inspect, kit/reject autonomously on the cell | open |
| M2 | demo Sun 15:00 freeze - full kit with defect model, UI, recorded runs | open |

## Topics

| Topic | Part | Milestone | Session | Host | State |
|---|---|---|---|---|---|
| 01-cell-grasp | 3 | M2 | - | - | open |
| 02-perception | 3 | M2 | - | - | open |
| 03-defects | 3 | M2 | - | - | open |
| 04-data-policy | 3 | M2 | - | - | open |
| 05-ui-demo-pitch | 3 | M2 | - | - | open |

## Guideline

How this task is run. Living text, written by the coordinator only; every change goes into the change log below.
A milestone passes when all its topic parts are done and the integration test in `coord/integration/<Mn>/` passes.
Only the topics that failed get a new part under the same milestone; the others move on.

Owner guideline (BB, 2026-12-12): BB coordinates this task and gives Claude sessions their parts (topic NN, part 1, part 2, ...).
The task folder holds coordination and design: task.md, coord/, task-design/, preview/, architecture/ (adr KIT-ADR, tools), review/, and the topics with their parts. All work lives in the project
TASK-realization (two levels up): `requirements/` (KIT-REQ),
`_analysis/`, `_research/`, `code/`, `configs/`, `data/`, `models/`, `notebooks/`, `docs/`, `runs/RUNS.md`, `by-pc/<PC>/`, `local-only/`.
Team: BB (01), Kosma (02), Michal (03), alfredo (04), 05 shared. Each PC (PC2, PC2B) drives one cell or role.

## Change log

- 2026-12-12: task created
- 2026-12-12: topic 01-cell-grasp added (milestone M1)
- 2026-12-12: topic 02-perception added (milestone M1)
- 2026-12-12: topic 03-defects added (milestone M1)
- 2026-12-12: topic 04-data-policy added (milestone M1)
- 2026-12-12: topic 05-ui-demo-pitch added (milestone M1)
- 2026-12-12: conductor owner -> Przygotowujemy sie do hackathonu Forgis x NVIDIA Physical AI (Schlieren/Zurych, 11-13.12.2026, start (Branch) (sm task take)
- 2026-12-12: conductor Przygotowujemy sie do hackathonu Forgis x NVIDIA Physical AI (Schlieren/Zurych, 11-13.12.2026, start (Branch) -> forgis-hackathon-pc2b (sm task conductor, set by the owner)
- 2026-12-12: topic 01-cell-grasp: part 2 opened (milestone M2)
- 2026-12-12: topic 01-cell-grasp: part 3 opened (milestone M2)
- 2026-12-12: topic 02-perception: part 2 opened (milestone M2)
- 2026-12-12: topic 02-perception: part 3 opened (milestone M2)
- 2026-12-12: topic 03-defects: part 2 opened (milestone M2)
- 2026-12-12: topic 03-defects: part 3 opened (milestone M2)
- 2026-12-12: topic 04-data-policy: part 2 opened (milestone M2)
- 2026-12-12: topic 04-data-policy: part 3 opened (milestone M2)
- 2026-12-12: topic 05-ui-demo-pitch: part 2 opened (milestone M2)
- 2026-12-12: topic 05-ui-demo-pitch: part 3 opened (milestone M2)
