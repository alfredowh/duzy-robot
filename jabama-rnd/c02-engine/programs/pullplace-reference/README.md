# Reference program: pull the plug out and insert it into port 2 (cell 04)

Status: REFERENCE for now (owner BB, 2026-12-12 ~16:45, KIT-ADR-004 amendment). Use this program as the template for replays and
for the next touch-ups; newer runs are compared against it.

- Source teaching: `_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-16-teach-run5/` (freedrive by BB, 28 steps, narration in `narration-BB.md`).
- Proven: replayed end to end without a stop in `runs/2026-12-12-21-replay-run5` (grasp 11.9 mm holding, inserted into port 2 at 5 mm/s, released, home reached).
- Files: `key_poses.json` (named stage poses), `trajectory.json` / `.csv` (recorded trajectory), `manifest.json`, `replay-run5-README.md`.
- Replay: `code/cell/tools/replay.py` with this folder's files (see the replay run README for the exact command); someone at the E-stop; pedal / SpaceMouse = STOP.
- Later touch-up `runs/2026-12-12-23-touchup-run5b` (+ replays 24, 25) is NOT the reference until BB says so.
