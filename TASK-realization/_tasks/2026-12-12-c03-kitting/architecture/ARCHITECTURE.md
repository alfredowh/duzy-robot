# TASK-realization architecture

Created 2026-12-12. This is the one document that describes the whole; the parts, decisions and file map hang off it.
Keep it short and true: when the project changes, this file changes in the same commit.

## 0. The principles every part answers to

State the few rules every part must obey (3-8 lines), each pointing at the ADR that decided it. Until the first ones exist:
`KIT-ADR-001` (this folder and its rules).

## 1. What TASK-realization is

Purpose in a paragraph: who uses it, what it does, what it does not do. Name the main runtime or deliverable and where it runs.

## 2. The parts

| part | name | folder | what it owns |
|---|---|---|---|
| 01 | core | [parts/01-core](parts/01-core/README.md) | |

Each part README holds the inventory of its files with a STATUS (DEPLOYED, EXPERIMENTAL, REFERENCE, GENERATED, RETIRED).

## 3. How the parts depend on each other

### 3.1 The architecture in one picture

A diagram (mermaid or ASCII) of the parts and the direction of every dependency.

### 3.2 The dependency rules

Numbered rules such as "part 01 imports nothing from the others", each with the ADR id that decided it and, if possible, the
test or check that enforces it.

### 3.3 Runtime sequence

The main flow from start to end (start-up, a request, shutdown), step by step, naming the part that acts in each step.

## 4. The rules that decide where a file lives

How a new file finds its part: by purpose, by layer, by owner. A file that fits no part means a new part (see README rule 5).

## 5. Where things land

| kind of thing | folder | part |
|---|---|---|
| source code | | |
| tests | | |
| configuration | | |
| generated output | | |

## 6. How this folder stays current

- Decisions: `adr/` is written at once (`SKILL-session-adr-write`), the index is generated (`tools/adr-index.py`).
- Files: every tracked file is in one part inventory (`tools/check-inventory.py`).
- Optional hard check: `tools/pre-commit-snippet.sh` (install it in the project's hooks path).
- A global reminder of the owner's toolkit points at a stale index, non-standard status words and an outdated ADR count.

## 6a. The documents in this folder

`README.md` (rules), `ARCHITECTURE.md` (this), `FILE-MAP.md`, `architecture.json`, `parts/`, `adr/`, `functions-wishlist/`, `tools/`.

## 7. The wishlist

Wishes: `functions-wishlist/` (`WISH-NNN`). One line here per promoted wish.

## 8. Sub-architectures

Applications with their own `architecture/` folder and prefix. One row each, linked relatively; the ADRs stay where they are.

| application | folder | prefix |
|---|---|---|

## 9. Glossary

| term | meaning |
|---|---|
