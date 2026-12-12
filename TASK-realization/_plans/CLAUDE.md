# CLAUDE.md - `_plans/`

Workspace-level implementation, evaluation, and research-driven plans. **One folder per plan package - never a flat `.md` file.**

## When `/writing-plans` is invoked in this workspace

The resulting plan MUST be saved as a new directory here. The skill must create the folder and populate plan.md, spec.md, status.md and subtasks/ (see Folder layout below). Prefer SKILL-session-tasks for creating packages and adding tasks. Do not return a plan inline only.

## Folder layout (plan package)

```
_plans/YYYY-MM-DD-<purpose-slug>/
  plan.md          # MASTER. Goal, Architecture, Tech Stack, File structure, Tasks, Reference spec, Self-review.
  spec.md          # SPEC. What to build (plan = how, spec = what). Copy of or link to the analysis design.md.
  status.md        # PROGRESS. Front-matter + one line per task (markers below).
  subtasks/        # One file per substantial subtask (>1h work or >1 code file): NN-<purpose-slug>.md
  reports/         # One file per finished piece of work: YYYY-MM-DD-<topic>.md (what was done, evidence, open items).
  adr-task-map.md  # | ADR | title | tasks | status |  - which decision is carried by which task.
  notes/           # OPTIONAL. Subagent transcripts, synthesis notes.
  merged/          # OPTIONAL. Older plans folded into this one (kept for history).
```

### One plan package per line of work

- One plan package per line of work. New tasks are APPENDED to the open package's `status.md` (and `plan.md`); never start a
  second plan for the same line of work. Close a package (`state: closed`) only when no `[ ]` / `[~]` line is left.
- Do not delete completed plans - they are the audit trail.

### status.md required structure

`status.md` starts with front-matter:

```
---
state: open            # open | closed
title: <one line>
started: YYYY-MM-DD
last_report: YYYY-MM-DD | none
---
```

Task lines: `- [ ] **<ID>** <text>`. IDs are `T<n>` (or the package's own scheme, e.g. `P7.3`). Markers:

| Marker | Meaning |
|--------|---------|
| `[x]` | done, with evidence (commit, test count, log, report) |
| `[~]` | built, a check is still owed |
| `[ ]` | open |
| `[=]` | merged into the task it names (closes with it) |
| `[-]` | obsolete, with the reason |

### reports/ and adr-task-map.md

- After finished work write `reports/YYYY-MM-DD-<topic>.md` (what was done, evidence, open items) and set `last_report` in
  the status front-matter. SKILL-session-tasks does this (`st report`).
- Every decision (ADR) that a task carries gets a row in `adr-task-map.md`.

### subtasks/ required content

One file per substantial subtask. Each file:

- States the goal in 1-2 sentences.
- Lists scope and out-of-scope items.
- Points back to the relevant `plan.md` Task numbers for full step-by-step detail (do not duplicate the steps).
- Lists verification criteria specific to the subtask.

## Naming

`YYYY-MM-DD-<purpose-slug>` where slug describes the purpose of the work (2-5 words, lowercase, hyphenated).

Subtask files: `NN-<purpose-slug>.md` where `NN` is a zero-padded 2-digit number.

## Workflow

1. Brainstorming produces `_analysis/<date>-<slug>-brainstorm/design.md`.
2. `/writing-plans` produces `_plans/<date>-<slug>/{plan.md, spec.md, status.md, subtasks/}`.
3. Track execution in `status.md`. Mark each Task complete only when its verification step passes.
4. Write a report in `reports/` after each finished piece of work.
5. When the plan is done, set `state: closed` in the status front-matter.

## Plain plan or task?

This folder is for a single plan. Work that spans several sessions or plans toward one result is a task in `_tasks/` (layout D, see
`_tasks/CLAUDE.md`); an open plan here can be moved into a task part with `st adopt`. Both layouts are valid.

## See also

- `_analysis/CLAUDE.md` for the brainstorm/spec convention.
- Project root `CLAUDE.md` for the broader workspace conventions.
- `SKILL-session-tasks` (daily routing of tasks, reports, ADR links into these packages).
- Master policy: `~/.claude/skills/SKILL-create-folder-policy/policy/MASTER-POLICY.md`.

<!-- Managed by SKILL-create-folder-policy. Sync to overwrite. -->
