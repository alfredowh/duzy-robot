# Realization - C03 Switchgear kitting with defect rejection (Sat 09:00 - Sun 17:00)

The working folder for the build: code, configs, data, models, notebooks, run logs. Synced two-way between PC1, PC2 and PC2B
(SharePoint), every 5 min. Analysis behind the choices: `../_analysis/2026-12-11-hackathon-challenges/` (C03 and cell_api facts).

| Folder | What goes here |
|---|---|
| `code/cell/` | `cell_api` wrappers: connect, state, gripper, safe moves, pick/place primitives, the kitting state machine |
| `code/perception/` | camera capture, calibration (camera -> robot), block detection and pose |
| `code/defects/` | defect classifier / anomaly model (Michal), gripper width and force check (BB) |
| `code/ui/` | demo UI: start/stop, counters, live verdict per block |
| `configs/` | per-cell settings (address placeholder, joint poses, bin positions); NO tokens - keep the token in env var `CELL_TOKEN` |
| `data/episodes/`, `data/images/` | recorded episodes (`record_start/stop`) and labelled images (small sets; big sets go to `local-only/`) |
| `models/` | trained weights (small; anything over ~200 MB goes to `local-only/`) |
| `notebooks/` | analysis and plots for the judges |
| `docs/` | decisions, pitch notes, demo script |
| `runs/` | one line per run in `runs/RUNS.md`: time, PC, cell, code version, result, video file |
| `by-pc/<PC>/` | per-PC area (PC1-WSL, PC2, PC2B): Claude session notes, own notes, data, policies, logs - each PC writes only its own |
| `local-only/` | NOT synced: big datasets, model checkpoints, venvs |

Team code is best shared through one git repo (GitHub, private) that teammates clone into `code/`; this folder keeps the rest.
Each laptop drives one cell: note which in `../PCs/<PC>/README.md`.

## Task structure (like ROBOT `_tasks/.../15-weld-test`, `11-pick-place`)
| Path | What |
|---|---|
| `CLAUDE.md`, `.claude/rules/`, `NOTES.md` | project rules and facts of the day |
| `_tasks/2026-12-12-c03-kitting/` | the task: `task.md`, `coord/`, `task-design/` (README, briefs, inputs, scripts, _review), `preview/`, `architecture/` (ARCHITECTURE.md, adr KIT-ADR, tools), `review/` (GO / NO-GO), topics 01-05 each with its own CLAUDE.md, NOTES.md, architecture, preview, task-design, tools and part-N (plan, analysis, runs) |
| `requirements/` | KIT-REQ requirements |
| `code/ configs/ data/ models/ notebooks/ docs/ runs/ by-pc/ local-only/` | shared work |
| `_analysis/ _research/ _plans/ _knowledge/` | folder policy |
BB coordinates in task.md and coord/ and gives each Claude session one topic part (part-1, part-2, ...).
