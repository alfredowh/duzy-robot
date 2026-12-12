# TASK-realization

TASK-realization - realization project of the Forgis x NVIDIA hackathon (C03 switchgear kitting). First task: `_tasks/2026-12-12-c03-kitting/` (read its task.md).

<!-- SKILL-create-folder-policy:begin -->
## Folder policy (managed by SKILL-create-folder-policy)

This project uses the canonical workspace folder convention. Downstream skills MUST honor these locations:

- **Brainstorming output** (`superpowers:brainstorming`) MUST land at:
  `_analysis/YYYY-MM-DD-<slug>-brainstorm/design.md`
- **Plans** (`superpowers:writing-plans`) MUST land at:
  `_plans/YYYY-MM-DD-<slug>/{plan.md, spec.md, status.md, subtasks/, reports/, adr-task-map.md}`
  (Plan package - see `_plans/CLAUDE.md`. One package per line of work; new tasks are appended, never a second plan.)
- **Swarm runs** (`SKILL-swarm`) MUST land at:
  `_analysis/YYYY-MM-DD_swarm_<slug>/`
- **Auditors** (any `SKILL-*-auditor`) MUST land at:
  `_analysis/audit-YYYY-MM-DD/audit-report.md`

- **Daily session work** is routed with `/SKILL-session-tasks`: bullet tasks go to the open plan package (`status.md`),
  analyses to an open analysis package (same topic, same package), decisions to the ADR folder named in
  `.claude/session-tasks.yaml`, reports to `<plan package>/reports/`. Reminder hooks only remind, they never block.

Per-folder convention details:
- `_analysis/CLAUDE.md` - dated-subfolder analysis runs
- `_knowledge/CLAUDE.md` - evergreen knowledge (>=2 sources)
- `_plans/CLAUDE.md` - implementation plans (4-artefact layout)
- `_research/CLAUDE.md` - raw input material (if present)
- `_PM/CLAUDE.md` - progress reports (if present)

Master reference: `~/.claude/skills/SKILL-create-folder-policy/policy/MASTER-POLICY.md`.
<!-- SKILL-create-folder-policy:end -->

Note for other PCs: `SKILL-*` / `st` / `sm` and `~/.claude/skills/...`, wherever they are named in this repo, are BB's own Claude skills and exist only on BB's machine. Without them, follow the folder layout above by hand.

## Working rules (from the task, 2026-12-12)
Rules for every Claude session working here (short; detail in the ADRs, `_tasks/2026-12-12-c03-kitting/architecture/adr/`):
0. Read `docs/PLAN.md` at the start of every session: the team's high-level plan (current version, work packages, owners, open questions). Work that does not fit the current version's plan: say so before starting. When the team agrees a new version, add it there (newest on top, older versions untouched); keep methods out of it.
1. Read first: `_tasks/2026-12-12-c03-kitting/task-design/README.md` (what we build), `NOTES.md` (newest facts), `_tasks/2026-12-12-c03-kitting/task.md` and the topics' `part-N/plan/status.md` (who does what).
2. Robot access only through `cell_api` (the `code/cell/forgisx-cell-api` submodule, 0.5.0rc1). Someone at the cell's emergency stop the first time and every time a program moves the arm in a new way. STOP is free for everybody, never gated.
3. Never write the team token into a file; use the env var `CELL_TOKEN`. Cell addresses go into `configs/`.
4. Each PC writes only to its own `by-pc/<PC>/`; shared code, runs and results go to the shared folders, shared through this git repo (commit and push; no OneDrive sync, per BB's FNZ-ADR-002).
5. Every run: a folder `_tasks/2026-12-12-c03-kitting/<topic>/part-N/runs/<run id>/` named by `_tasks/2026-12-12-c03-kitting/task-design/README.md` section "Run names", plus one line in `runs/RUNS.md`.
6. Decisions go to `_tasks/2026-12-12-c03-kitting/architecture/adr/` as KIT-ADR-NNN (owner decisions quoted, others marked PROPOSED or "team, not BB").
7. Reviews of a design or a run go to `_tasks/2026-12-12-c03-kitting/review/` (controller review) before the next big step.
8. Facts of the day go to `NOTES.md`, newest first, with time.
9. Big files (datasets, checkpoints, videos over ~200 MB) go to `local-only/` (git-ignored), never into git.
