# autorun: automatic pull-out + insert runs (C02, cell 04)

`auto_run.py` runs a taught program stage by stage through `replay.py` (proven settings `--speed 0.15 --lin-speed 0.01 --force-limit 1000000
--force-jump 0`), looks with cam2 at two poses and judges every run. `analyse_run.py` builds the per-run analysis and the session summary
from `runs.jsonl`. Design: `../DESIGN.md`; goal-image code: `../servo/`.

## Real run (the person: E-stop in reach, `export CELL_TOKEN=...`, cell in mode ready)

    ~/venvs/cell/bin/python code/vision/autorun/auto_run.py --program programs/pullplace-reference --runs 5 --offsets none
    # both cable ends in ONE run and ONE recording (end A first, then end B), once programs/<end B> is taught:
    ~/venvs/cell/bin/python code/vision/autorun/auto_run.py --program programs/pullplace-reference --program programs/<end B> --runs 5

Options: `--dry-run` (plans only, no cell call, no token passed on), `--offsets none|small`, `--seed S`, `--pause-between` (dry run also prompts).
No `--yes` question per stage: the runner passes `--yes` to replay.py; the person at the E-stop is the gate.

## What one run does (per program; `--program` is repeatable, the programs run in order inside ONE record_start / record_stop)
Stage map from `stages.json` next to `key_poses.json` (keys `grasp`, `pull_out_end`, `pre_insert`, `insert`; a missing file or key falls back to
the run 5 names `approach1`, `lift_up`, `lin_at_port2`, `insert`).

| stage | replay.py | after it |
|---|---|---|
| grasp | start -> grasp look pose | cam2 CHECK vs goal frame (logged, nothing is corrected) |
| pull_out | grasp look pose -> pull_out_end (grasp, close, pull out) | gripper check: holding and width 10-14 mm, else stop the run |
| transit | pull_out_end -> pre-insert look pose | cam2 CHECK |
| insert | pre-insert look pose -> last pose (insert, release, retreat, home) | gripper must NOT hold |

Outcome per end and per run; a failing stage is named `end:stage` (`A:pull_out`, `B:insert`). Any replay rc != 0 aborts the whole run (replay
already sent stop()). Per stage: duration, rc, summary.json path, max |current| per joint and max tracking error (own 2 Hz state reads while the
stage runs; replay's poll_samples.csv has positions only, its row count is kept as `csv_rows`).

## Between runs, and after a failure: what the person does
- Between runs the script prompts: reset the plug into the lower socket, Enter to continue, `q` to quit. A failed run stops the session.
- After a failed run: look at the arm and the plug, `recover()` the cell (mode is disabled after a STOP), `gripper_move(0.1, 20)` if the gripper holds
  something (`gripper_open()` fails at full stroke), reset the plug, start again.
- Motion lock `local-only/vision/motion.lock` exists while a real run moves (removed on exit and Ctrl-C); a live viewer pauses its cam2 grabs then.

## --offsets small
Random offset per end within +-3 mm x/y, +-2 mm z (base frame) and +-3 deg about the tool z axis, written as `tcp_pose` into a modified copy of
`key_poses.json` in the run folder. The joints of an offset pose are NOT recomputed, so offsets apply only to straight `lin_*` poses (replay moves
them with move_l to the tcp_pose): `lin_at_port2` (end of the transit stage, the pre-insert look pose). `approach1` is a move_j pose and stays
unchanged. The insert stage starts with a move_j to the unchanged joints of `lin_at_port2`, so the offset exists only while cam2 looks.

## Run folder
`_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/<date>-NN-autorun-<programs>/`: `runs.jsonl` (one line per run), `run-NN/` (`run.json`,
`analysis.md`, cam2 check frames `cam2-end<A>-<check>.jpg`, per-stage replay run folders and logs), `README.md` (session summary), one line in
`TASK-realization/runs/RUNS.md`.

## Tests
`cd code/vision/autorun && ~/venvs/cell/bin/python -m unittest test_auto_run` (outcome rules, offset bounds, stage map fallback, fake cell flows:
one recording for two ends, abort on a failed stage, no `--yes` and no token in a dry run).

## Dry-run evidence (2026-12-12, no cell call)
Command: `auto_run.py --program programs/pullplace-reference --runs 3 --dry-run --seed 1` (rc 0), head:

```
autorun: 1 program(s) ['pullplace-reference'], 3 run(s), offsets none, seed 1, DRY RUN (no cell call)
  folder: <temporary folder>
=== run 1/3 ===
  [A:grasp] start -> approach1  (dry run)
      replay --dry-run rc 0: 4 steps, estimated 41 s
      dry run: would check cam2 at approach1 against 06_approach1_t0505522ms_cam2.jpg
  [A:pull_out] approach1 -> lift_up  (dry run)
      replay --dry-run rc 0: 5 steps, estimated 7 s
  [A:transit] lift_up -> lin_at_port2  (dry run)
      replay --dry-run rc 0: 4 steps, estimated 55 s
      dry run: would check cam2 at lin_at_port2 against 13_lin_at_port2_t0822459ms_cam2.jpg
  [A:insert] lin_at_port2 -> end  (dry run)
      replay --dry-run rc 0: 18 steps, estimated 98 s
  END A: success
RUN 1: SUCCESS  (dry run: plans only, nothing moved)
=== run 2/3 ===
  [A:grasp] start -> approach1  (dry run)
```

Command: `auto_run.py --program programs/pullplace-reference-run5b --runs 1 --dry-run --offsets small --seed 7` (rc 0):

```
autorun: 1 program(s) ['pullplace-reference-run5b'], 1 run(s), offsets small, seed 7, DRY RUN (no cell call)
  folder: <temporary folder>
=== run 1/1 ===
  offsets end A: dx -1.1 dy -2.1 dz +0.6 mm yaw -2.6 deg -> applied to ['lin_at_port2'], unchanged (move_j) ['approach1']
  [A:grasp] start -> approach1  (dry run)
      replay --dry-run rc 0: 4 steps, estimated 41 s
      dry run: would check cam2 at approach1 against 06_approach1_t0505522ms_cam2.jpg
  [A:pull_out] approach1 -> lift_up  (dry run)
  ...
```

Two ends in one run (run 5 as end A, run 5b standing in for end B), `--runs 1 --dry-run --seed 2` (rc 0), tail:

```
autorun: 2 program(s) ['pullplace-reference', 'pullplace-reference-run5b'], 1 run(s), offsets none, seed 2, DRY RUN (no cell call)
  folder: <temporary folder>
=== run 1/1 ===
  ...
  [B:insert] lin_at_port2 -> end  (dry run)
      replay --dry-run rc 0: 23 steps, estimated 108 s
  END B: success
RUN 1: SUCCESS  (dry run: plans only, nothing moved)
done: 1/1 runs successful; summary /tmp/autorun-dry-1qf1w8fy/README.md
(dry run: temporary folder /tmp/autorun-dry-1qf1w8fy)
```

## Per-operation checks (KIT-ADR-008 am.5): op_check.py, cycle_pull_v2.sh
`cycle_pull_v2.sh N` = the motions of `cycle_pull.sh`, with `op_check.py` after every operation (proceed / retry / abort, exit 0 / 10 / 20),
`<set>/ops.jsonl` per check and `<set>/rounds.md` at the end. Checks: `after_approach` (cam2 goal offset in mm with the nominal,
UNCALIBRATED 3 px/mm unless `local-only/vision/jacobians/approach1.json` exists; view scale; plug between the fingers by template NCC),
`after_grasp_pull` (gripper 10-14 mm + grip_detected, Cosmos holder EMPTY, column test not UPRIGHT), `after_put_back` / `before_round`
(numeric upright column test on cam1 at pre_connector1; Cosmos FULL/EMPTY logged as a warning), `after_move` (joint error < 0.05 deg,
force > 1.5x the set median = warning). Stills come from `op_check.py grab` (waits for 2 new stream frames of both cameras).
Offline validation on the real frames: `validate_ops.py --out <scratch dir>` (labels and their reasons in the file).
Tests: `cd code/vision/autorun && ~/venvs/cell/bin/python -m unittest test_op_check`.
