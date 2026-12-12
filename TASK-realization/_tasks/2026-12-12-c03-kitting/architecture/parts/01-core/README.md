# 01 - Core

Created 2026-12-12. Paths are relative to the project tree (the parent of `architecture/`, see `tree` in `architecture.json`).
"Evidence" is the commit or test that covers the row. Ownership rule of the inventories: the most specific token wins
(`tools/check-inventory.py`), so a folder row here covers only what no other part names by a longer path.

## 1. What this part is

What the part is responsible for, in a paragraph; what it does not do; which other parts it depends on.

## 2. How it works

The essentials a newcomer needs: the main flow, the key files, the invariants.

## 3. Inventory

One row per file, folder or glob. The first column holds backticked tokens: `path/file.ext` (one file), `path/dir/` (every file
below), `path/*.h` (a glob, `*` also crosses `/`). STATUS is one of DEPLOYED, EXPERIMENTAL, REFERENCE, GENERATED, RETIRED.
Rows inside a fenced block (like this example) are ignored by the checker.
A unit's `docs/` folder (SKILL-docs) is registered here too, as the row `| `docs/` | EXPERIMENTAL | unit documentation | docs_tool.py validate |`;
the pre-commit hook refuses files that no part inventory names.

```
| path | STATUS | what | evidence |
|---|---|---|---|
| `src/core/` | EXPERIMENTAL | the core library | tests/core/ |
| `src/main.py` | DEPLOYED | entry point | commit abc1234 |
```

| path | STATUS | what | evidence |
|---|---|---|---|
