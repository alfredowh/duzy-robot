# C02 runtime (c02_run.py)

One state machine for the full end-A pass on cell 04 with a vision check at every stop (KIT-ADR-013 amendment 1 and its addition).
It sequences the proven tools and never re-implements them: `replay.py` (approach, pull, insert), `retreat_home.py` (side vias, home),
`move_l_to.py` (vertical descent), `servo/first_plug.py` (`FirstPlug` methods: correction loop, jacobian test moves, grasp, pull with the
carried delta), `guard.py` (every correction), `c1/c1_client.py` (500 ms client, None -> goal-image servo).

Files: `c02_run.py` (state machine, CLI), `seg_check.py` (cam1 plug-in-holder and path-free checks), `refs/` (four cam1 reference frames of
repeat-pull-2239, full and empty holder), `test_c02_run.py` (15 offline tests with a fake cell and fake images).

## States

| state | what | vision check |
|---|---|---|
| S0 PRECHECK | mode ready (recover() + enable(True) once), stills | cam1: plug in holder, board region free. No plug: `ABORT_PRECONDITION` "plug not in holder"; run 2 or later with an empty holder: stop, "reset the plug into the holder" |
| S1 APPROACH | replay to approach1 | - |
| S2 LOOK | cam2 still, goal-image offset vs run 5 approach1 frame; `--correct goal` uses `local-only/vision/jacobians/approach1.json` (measured first_plug-style when missing) and corrects through the guard; `--correct c1` asks the Jetson first | decision correct / proceed / retry (up to 2) / abort |
| S3 GRASP+PULL | plain replay approach1 -> lift_up, or after a correction first_plug's grasp + pull_out/lift_up with the same delta | grip width 10-14 mm + grip_detected, re-read up to 3 times |
| S4 SIDE APPROACH | retreat_home --via side vias | - |
| S5 DESCEND | move_l_to lin_pre_insert | cam2 offset vs run 5 lin_pre_insert frame, logged |
| S6 INSERT | replay lin_pre_insert -> lin_retreat | stall: force peak, final joint tracking error, TCP gap per insert step |
| S7 VERIFY | cam2 still after the release | offset and confidence vs run 5 lin_retreat frame (seated) and vs the insert_deep frame |
| S8 RETREAT | side path, home | cam1 + cam2 stills at home |

Rules built in: `image()` only through `still()` (waits for `moving == False`, re-checks, refuses otherwise); `state()` and `gripper_state()`
retried 5 times (`RetryCell`); one cell episode per state group (S1-S3, S4-S5, S6 by replay's own recording, S7-S8) after `record_status()`
says no recording is open (waits up to 60 s); motion lock `local-only/vision/motion.lock`; Ctrl-C / SIGTERM: the child gets SIGINT, then `stop()`;
after any STOP the mode is disabled and the next S0 calls `recover()`. Each pass writes `<runs>/<date>-NN-c02run/` with `cam1/`, `cam2/`,
`states.jsonl`, `report.md`, the replay run folders and one line in `TASK-realization/runs/RUNS.md`.

Exit codes: 0 ok, 1 abort after motion, 2 finished but stall flagged, 3 refused / precondition, 4 reset needed.

## cam1 segmentation (re-derived from repeat-pull-2239, cam1 as moved)

Holder ROI (1230, 290)-(1440, 500) px of the 1920x1200 frame. The plug does not sit the same way twice, so a FULL reference is unreliable
(full vs full 16.9 grey levels); the distance to the nearest EMPTY reference is not: empty 0-1.8, full 12.7-13.9, threshold 6.5.
Board region (900, 360)-(1560, 1120) minus the holder ROI: largest blob of |diff| > 35 px is 0-248 px at home and 2200-2340 px with the arm
inside; foreign object above 1500 px. Calibrated on 4 frames from 2 passes: re-check when the lighting or cam1 changes.

## Stall thresholds

`poll_samples.csv` has no joint-current column (only joints, TCP, `force_n`, mode); `force_n` is the TCP force estimated from joint torque and is
the current proxy. Limits = 1.5 x the largest value over the insert steps (lin_at_port2, insert, lin_insert_final, lin_insert_deep) of all
earlier runs with result ok (`summary.json`), fallback 100 N / 0.1 deg. Today that is 1 run (run 21): force 99.4 N, tracking error 0.05 deg.
The TCP gap of 5 mm to the taught pose at the end of a step is a fixed limit.

## Tests

```
cd TASK-realization
~/venvs/cell/bin/python -m unittest discover -s code/vision/solution/runtime -t code/vision/solution/runtime -v   # pc1-test-ok: offline unit suite, cell client laptop
```

## Live command (someone at the E-stop; token only in the environment)

```
cd TASK-realization
export CELL_TOKEN=<team token>
~/venvs/cell/bin/python code/vision/solution/runtime/c02_run.py --runs 1 --correct goal --yes
```

`--correct c1` after the Jetson server runs (falls back to goal by itself); `--correct off` logs the offsets and uses the plain replay.
Without `--yes` it asks for a typed "go". First live use with `--correct goal` measures the approach1 Jacobian (four +-2 mm moves) when the
file is missing.

## Dry run (no cell call, no CELL_TOKEN)

`~/venvs/cell/bin/python code/vision/solution/runtime/c02_run.py --dry-run`

```
DRY RUN: no cell call, no motion, no lock, no run folder, no CELL_TOKEN needed.
taught poses of pullplace-reference outside the workspace box: none
side vias (guard kind look, TCP from the numeric FK, nominal = itself):
           side_w1_retreat FK (450, 70, 350) mm in the workspace box: yes
          side_w2_reorient FK (450, 40, 350) mm in the workspace box: yes
   side_v_above_pre_insert FK (620, 37, 317) mm in the workspace box: yes
  lin_pre_insert target guard: OK
cam1 segmentation self-test on the reference frames (offline):
  cam1_r1_0_start.jpg: plug_present True (d_empty 13.62), path_free True  ok
  cam1_r2_0_start.jpg: plug_present True (d_empty 12.72), path_free True  ok
  cam1_r1_1_lift_up.jpg: plug_present False (d_empty 0.0), path_free True  ok
  cam1_r2_1_lift_up.jpg: plug_present False (d_empty 0.0), path_free True  ok
saved Jacobian approach1: MISSING: S2 would measure it (four +-2 mm test moves) when --correct goal|c1
stall limits for S6 (from 1 successful earlier runs, x1.5; fallback when none): {'force_n': 99.4, 'final_err_deg': 0.05, 'tcp_gap_mm': 5.0}
S1 APPROACH: replay.py --to-pose approach1 --dry-run rc 0
    |  3. move_j pre_connector1: cell.move_j(joints, speed=0.25)  ~19.5 s
    |       J deg [10.1, 37.2, -14.6, -82.0, -0.7, 358.0] -> [9.6, 6.7, -40.4, -176.3, -21.7, 93.7]  TCP mm [390, 57, 364] -> [606, 85, 476]
    |  4. move_j approach1: cell.move_j(joints, speed=0.25)  ~4.5 s
    |       J deg [9.6, 6.7, -40.4, -176.3, -21.7, 93.7] -> [9.5, -42.9, -54.0, -182.6, -2.3, 97.8]  TCP mm [606, 85, 476] -> [548, 80, 5]
    | estimated total 26 s
    | dry run: no motion and no gripper call was made
S3 GRASP+PULL (plain): replay.py --from-pose approach1 --to-pose lift_up --dry-run rc 0
    |  4. move_j pull_out: cell.move_j(joints, speed=0.25)  ~1.4 s
    |       J deg [9.5, -42.9, -54.0, -182.6, -2.3, 97.8] -> [9.6, -37.7, -49.3, -182.6, -2.2, 97.8]  TCP mm [548, 80, 5] -> [526, 77, 30]
    |  5. move_j lift_up: cell.move_j(joints, speed=0.25)  ~1.8 s
    |       J deg [9.6, -37.7, -49.3, -182.6, -2.2, 97.8] -> [9.6, -26.3, -52.7, -182.6, -2.2, 97.8]  TCP mm [526, 77, 30] -> [613, 93, 167]
    | estimated total 7 s
    | dry run: no motion and no gripper call was made
S6 INSERT: replay.py --from-pose lin_pre_insert --to-pose lin_retreat --dry-run rc 0
    | 17. move_l lin_retreat_up2: cell.move_l([0.7196, 0.1182, 0.1798, -0.8627, 0.0232, -0.0294, 0.5043], speed=0.01)  ~3.2 s
    |       J deg [-8.6, -60.5, -95.9, -291.6, -67.5, 308.8] -> [-9.1, -59.5, -96.3, -291.6, -69.7, 308.8]  TCP mm [719, 120, 158] -> [720, 118, 180]
    | 18. move_l lin_retreat: cell.move_l([0.6489, -0.1817, 0.2827, -0.8262, 0.1156, -0.0972, 0.5427], speed=0.01)  ~33.5 s
    |       J deg [-9.1, -59.5, -96.3, -291.6, -69.7, 308.8] -> [-35.7, -52.6, -95.0, -298.1, -84.6, 308.8]  TCP mm [720, 118, 180] -> [649, -182, 283]
    | estimated total 87 s
    | dry run: no motion and no gripper call was made
S4 SIDE: retreat_home.py --speed 0.15 --via side_w1_retreat side_w2_reorient side_v_above_pre_insert
S5 DESCEND: move_l_to.py lin_pre_insert --speed 0.01
S8 RETREAT: retreat_home.py --speed 0.15 --via side_v_above_pre_insert side_w2_reorient side_w1_retreat start
correct mode goal; runs 1
DRY RUN OK
```
