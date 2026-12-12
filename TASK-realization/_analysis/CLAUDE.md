# CLAUDE.md - `_analysis/`

Workspace-level analysis, brainstorm, audit, and pre-implementation design output. **One folder per analysis package - never a flat `.md` file.**

## What lands here

- Brainstorming sessions (output of `superpowers:brainstorming`).
- Audit reports (output of any `SKILL-*-auditor`).
- Cross-cutting analyses (comparisons, coverage reports, trade-off studies).
- Pre-implementation design documents that informed a plan in `_plans/`.
- Swarm-run outputs (output of `SKILL-swarm`).

## Folder layout

```
_analysis/YYYY-MM-DD-<purpose-slug>/
  README.md        # front-matter: state open|closed, title, started, topics: [k1, k2]
  design.md        # for brainstorm output - the spec
  analysis.md      # for analytical runs - the main report
  audit-report.md  # for auditor runs
  data/            # supporting CSV/JSON
  notes/           # transcripts, intermediate dumps
```

Use `design.md` for brainstorm specs (so plans can reliably link back), `audit-report.md` for auditor output, `analysis.md` otherwise.

## Open and closed packages

`README.md` of a package starts with front-matter:

```
---
state: open            # open | closed
title: <one line>
started: YYYY-MM-DD
topics: [k1, k2]
---
```

- The SAME topic goes into the SAME open package: later analyses are added as `analysis-<n>-<subtopic>.md` (or as an appended
  section), not as a new folder. A new package is for a new topic.
- Close a package (`state: closed`) when its analysis is finished; a closed package is never extended, start a new one that
  links to it.
- SKILL-session-tasks asks which open package a session works on and routes new analyses there (`st add-analysis`).

## Naming

`YYYY-MM-DD-<purpose-slug>` where slug describes the purpose of the work (2-5 words, lowercase, hyphenated).

- Brainstorms that fed a plan: append `-brainstorm` -> `2026-05-08-tender-markets-research-brainstorm/`
- Auditor runs: prepend `audit-` -> `_analysis/audit-2026-05-09/audit-report.md`
- Swarm runs: infix `_swarm_` -> `2026-05-09_swarm_tender_workspace_audit/`

## Plain analysis or task?

This folder is for a single analysis. Analyses that belong to a long task (several sessions or plans toward one result) live inside
the task's topic parts under `_tasks/` (layout D, see `_tasks/CLAUDE.md`). Both layouts are valid.

## Cross-references with `_plans/`

A brainstorm folder here and its companion plan under `_plans/` SHARE the same date prefix and core slug:

| `_analysis/` | `_plans/` |
|--------------|-----------|
| `2026-05-08-foo-brainstorm/design.md` | `2026-05-08-foo-phase1/plan.md` |

Both files MUST cross-link in their headers (Status / Companion plan / Reference spec).

## See also

- `_plans/CLAUDE.md` for the plan convention.
- `_knowledge/CLAUDE.md` for the evergreen-knowledge convention.
- `SKILL-session-tasks` (daily routing of analyses and plan tasks).
- Master policy: `~/.claude/skills/SKILL-create-folder-policy/policy/MASTER-POLICY.md`.

<!-- Managed by SKILL-create-folder-policy. Sync to overwrite. -->
