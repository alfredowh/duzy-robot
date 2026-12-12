# CLAUDE.md - `_research/`

Raw input material: web scrapes, PDFs, datasheets, screenshots, transcripts, dumps from external sources.

**This is pure input.** Anything analytical or synthesised belongs in `_analysis/`.

## Folder layout

```
_research/YYYY-MM-DD-<purpose-slug>/
  README.md      # what this run was, source URLs, what was captured
  raw/           # untouched downloaded artefacts (PDFs, HTML, JSON)
  extracts/      # optional - parsed-but-not-analyzed CSV/JSON
```

## README.md required content

- **Source** - URL(s), tool used, date of capture.
- **Scope** - what was attempted, what was excluded.
- **Captured files** - list with one-line description each.
- **Next steps** - what `_analysis/` run should consume this.

## Naming

`YYYY-MM-DD-<purpose-slug>`. The slug should describe the source or topic captured, not the tool used.

Good: `2026-05-09-marketplanet-vendor-list-scrape/`
Bad: `2026-05-09-crawl4ai-run-42/`

## What does NOT belong here

- Analyses or reports - those go to `_analysis/`.
- Knowledge synthesis - those go to `_analysis/` or `_knowledge/`.
- Plans referencing the research - those go to `_plans/`.

## See also

- `_analysis/CLAUDE.md` for analytical output that consumes this research.
- Master policy: `~/.claude/skills/SKILL-create-folder-policy/policy/MASTER-POLICY.md`.

<!-- Managed by SKILL-create-folder-policy. Sync to overwrite. -->
