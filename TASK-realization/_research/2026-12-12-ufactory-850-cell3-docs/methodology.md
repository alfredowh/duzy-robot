# Methodology — fetch cascade & artefact contract

Escalate per URL from cheap/static to expensive/interactive. Stop at the first tier that returns usable content.

| Tier | When | Command |
|------|------|---------|
| 1 | static HTML / docs / datasheets | `~/.claude/tools/python-scraping/scripts/extract.sh <URL>` |
| 1b | PDF | `~/.claude/tools/python-scraping/scripts/pdf_extract.sh <URL>` |
| 2 | SPA / JS / want clean markdown | `~/.claude/tools/crawl4ai/scripts/crawl.sh <URL>` |
| 3 | anti-bot / Cloudflare / marketplace | `~/.claude/tools/playwright-stack/scripts/fetch.sh <URL>` |
| one-shot | bootstrap a folder fast | `~/.claude/tools/page-harvester/scripts/harvest.sh <URL> <SLUG> "<purpose>"` |
| 4 | login wall / captcha | `mcp__claude-in-chrome__*` (real Chrome; user solves the wall) |

In practice, prefer the skill's dispatcher: `scripts/fetch.sh <URL> --task <this-folder> --purpose "<why>"` (auto-escalates tiers 1→3 and logs a `sources.md` row).

## Artefact contract (mandatory)
- **Every URL touched** → one row in `sources.md` (or `notes/sources-T<N>.md` when running as an agent).
- **Raw captures** → `pages/` (web `.md`), `pdfs/` (binaries), `screenshots/` (png).
- **Parsed/structured data** → `extracts/` (csv/json/yaml/txt). This is the distilled output, not the raw page.
- **One evaluated item** → one file in `candidates/`.
- **Per-agent working files** → `notes/` only. Never hand-edit `sources.md`/`findings.csv`/`INDEX.md` (merge/reindex own them).
