# CLAUDE.md - `_knowledge/`

Distilled, project-wide evergreen knowledge, **synthesised from the contents of `_analysis/`, `_plans/`, and `_research/`**. Stable, reusable, not tied to any single session.

## What this folder is

Project memory: what we have learned, durable across sessions, reusable across plans.

## What this folder is NOT

- A generic knowledge base copied from the internet.
- A dumping ground for single-source observations - those stay in `_analysis/`.

## `inbox/`

`_knowledge/inbox/<task-name>.md` holds knowledge CANDIDATES that `st harvest` proposes from the parts of a task (findings,
recommendations, first lines of reports, each with a link back). They are not knowledge yet: the coordinator or the owner accepts a
candidate by moving it into a `_knowledge/<topic>.md` entry (the two-source rule below still applies). Harvest never blocks.

## When to add an entry

An entry is justified when **the same finding has shown up across at least two prior runs** (analyses, plans, or research) **OR** an explicit project-level rule was settled by a documented decision.

The flow is one-way:

```
_analysis/<X>/  -+
_plans/<Y>/     -+--> _knowledge/<topic>.md
_research/<Z>/  -+
```

If you have only one source for a finding, leave it in the source folder. Promote to `_knowledge/` only after corroboration (>=2 sources).

## Entry format

```markdown
# Title

## Finding
The distilled rule or fact.

## Why it matters
What decision or design choice this drives.

## Sources
- `_analysis/<slug-1>/` - what it contributed
- `_plans/<slug-2>/` - what it contributed
- (at least two sources before this entry can exist)

## Updated
YYYY-MM-DD - what changed and why
```

**Exceptions** for registry/playbook files where tabular or runbook format is more useful (e.g. `buyer-registry.md`, `auth-playbook.md`). These can use their own structure but must still reference >=2 source runs in a Sources section at the end.

## Editing existing entries

When a new run refines a previous finding, **update the entry in place**. Add to `## Updated` with the date. If a previously-recommended approach becomes obsolete, revise; do not accumulate stale advice.

## Naming

Lowercase, hyphenated, topic-first: `cpv-map.md`, `buyer-registry.md`. **No date prefix** - knowledge is evergreen.

## See also

- `_analysis/CLAUDE.md` for source-of-finding runs.
- Master policy: `~/.claude/skills/SKILL-create-folder-policy/policy/MASTER-POLICY.md`.

<!-- Managed by SKILL-create-folder-policy. Sync to overwrite. -->
