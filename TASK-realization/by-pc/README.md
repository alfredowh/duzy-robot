# Per-PC work areas

Each PC writes ONLY into its own folder, so the two-way sync never collides; everybody reads all of them (PC1, PC2, PC2B).

| Subfolder | What |
|---|---|
| `claude-sessions/` | Claude session notes from this PC: one file per session `YYYY-MM-DD-HHMM-<topic>.md` (goal, what was done, results, next step); export of a whole conversation with `/export` goes here too |
| `notes/` | own notes, decisions, observations at the cell |
| `data/` | small datasets recorded on this PC (big ones: `../../local-only/`) |
| `policies/` | trained policies / model checkpoints made or tested here (small; big ones in `local-only/`) with a README line each |
| `logs/` | run logs, `check_cell.py` output, sync problems |

Shared results (the final code, the demo, `runs/RUNS.md`) stay in the shared folders of `TASK-realization/`.
Tell Claude on each PC at session start: "write your session notes to by-pc/<this PC>/claude-sessions/".
