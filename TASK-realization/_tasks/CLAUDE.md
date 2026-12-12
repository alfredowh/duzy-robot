# CLAUDE.md - `_tasks/`

Task folders for work that spans several sessions or plans toward one result (layout D, SKILL-session-tasks ADR-010). A single
analysis or a single plan does NOT belong here: it keeps the plain folders `_analysis/<date>-<slug>/` and `_plans/<date>-<slug>/`.
Both layouts are valid; pick by the size of the work.

## Folder layout (one task)

```
_tasks/YYYY-MM-DD-<task-slug>/
  task.md           goal, done criterion, home repo, ADR folder, milestones M1..Mn, topics table, living guideline, change log
  coord/            coordinator only: coord.md, decisions.md, handoff/, integration/M<n>/ (whole-system tests per milestone)
  NN-<topic>/       one folder per topic and session; number and name, no date (short paths on Windows drives)
    part-<N>/
      analysis/     README.md (header block, Findings, Recommendations), analysis files
      plan/         plan.md (header block), status.md, subtasks/, reports/
  results.md        links to results and logs
```

## Rules

- A part names its milestone in its header block (Task, Topic, Part, Milestone, Previous part, Session, Host, ADR folder). A
  milestone passes when all its topic parts are done and the integration test in `coord/integration/M<n>/` passes; when it fails,
  only the failed topics get a new part under the same milestone. The last milestone is the task's done criterion.
- One writer per topic (its session). `task.md` and `coord/` are written by the coordinator only. A topic changes hands only with a
  handoff note in `coord/handoff/`.
- Task IDs inside a part plan are `<NN>.<part>.T<n>` (for example `02.1.T4`).
- A task has one home repo; commits in other repos name it with a `Task: <repo-relative task path>` line.
- Knowledge: `st harvest <task>` proposes candidates into `_knowledge/inbox/<task-name>.md`; the coordinator or the owner accepts them.
- Create and change everything through SKILL-session-tasks (`st task new`, `st topic add`, `st part new`, `st adopt`, `st milestone`,
  `st harvest`), not by hand. Do not delete finished tasks: they are the audit trail.

## See also

- `_plans/CLAUDE.md` and `_analysis/CLAUDE.md` for the plain single-work folders.
- `SKILL-session-tasks` (`st`), SKILL-session-manager (`sm task`, `sm topic`, `sm board`).

<!-- Managed by SKILL-create-folder-policy. Sync to overwrite. -->
