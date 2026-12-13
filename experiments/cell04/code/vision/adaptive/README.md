# code/vision/adaptive: adaptive pull-out rounds (KIT-ADR-008 am.5, am.6, am.9)

Each round looks, estimates, corrects, acts and learns; the put-back is vision-aligned centre over centre (am.9).

Board gate (KIT-ADR-012 am.3, team): every mode refuses before any motion, cell and sim, when the program's board (`programs/<p>/board_ref.json`, none = the OLD run-5 board) is more than 10 mm / 2 deg from the world board of cell04_world.yaml; retarget with code/vision/retarget/retarget_program.py --to-world and rehearse in the sim first (code/vision/board_ref.py).

```
cd TASK-realization
bash code/vision/adaptive/cycle_adaptive.sh 2 --dry-run --no-vlm --no-op-check \
     --frames _tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-13-cycle-pull-0022/cam2/r1_1_approach1.jpg   # no robot
CELL_TOKEN=... bash code/vision/adaptive/cycle_adaptive.sh 5                                                                  # live
python code/vision/adaptive/offline_check.py [--goal teach]                                                                   # saved frames
CELL_TOKEN=... bash code/vision/adaptive/cycle_adaptive.sh 1 --diagnose     # put-back separating experiment: --no-align, stills S1-S6, no learning
CELL_TOKEN=... bash code/vision/adaptive/cycle_adaptive.sh 1 --to-port      # am.13: grasp + pull, carry to Port A pre-insert, stop, carry back held
CELL_TOKEN=... bash code/vision/adaptive/cycle_adaptive.sh 1 --insert       # am.14: grasp + pull, carry, aim (all axes), insert in 1 mm FK steps, verify, release; retry / put back
~/venvs/ml/bin/python code/vision/adaptive/rounds.py --insert --dry-run --no-vlm --no-op-check                              # insert stage, no robot
~/venvs/sim/bin/python -m pytest code/vision/adaptive/test_insert_stage.py -q                                                # insert stage (8 tests)
~/venvs/sim/bin/python -m pytest code/vision/adaptive/test_adaptive.py -q                                                     # 49 tests
~/venvs/sim/bin/python -m pytest code/vision/adaptive/test_recover_plug.py -q                                                 # recovery (am.11)
~/venvs/sim/bin/python code/vision/adaptive/rounds.py --recover-plug --dry-run --no-vlm                                       # recovery, no robot
```

| File | What |
|---|---|
| `rounds.py` | the round and the cycle (docstring: the sequence, hard / soft decisions, dry-run) |
| `cycle_adaptive.sh` | wrapper: python `~/venvs/ml`, PYTHONPATH, refuses a live run without CELL_TOKEN |
| `correct.py` | tool-frame delta -> joints (DLS + Newton on the FK, 0.2 mm round trip), clamps, guard.check_target on the real tcp poses |
| `prior.py` | EW mean / variance of the applied total of successful rounds -> the next round's start correction; failures apart |
| `learnlog.py` | `rounds.jsonl` lines with per-look C1 labels |
| `align.py` | put-back alignment at pull_out, seat check, release check (seated reference), holder numeric |
| `estimators.py` | benchmark adapters behind one interface (goal_image default; c1 / c2 when present) |
| `checks.py` | op_check.py CLI (`autorun/op_check.py`), Cosmos fallback |
| `cells.py` | monitored move_j (STOP on envelope / mode), FakeCell, fresh stream frames |
| `recover_plug.py` | KIT-ADR-008 am.11: a dropped plug is located (cam1, classical detector), refined (cam2 + hand-eye), picked with a slow monitored descent (guard.check_pick_target: lowered floor only for kind pick, cam2-confirmed, 30 mm radius, <= 5 mm/s), lifted, then handed to the put-back only when held along the tool axis, else parked held at lift_up. `rounds.py --recover-plug [--dry-run]`; a put-back hard fail with the plug not held calls it (`--no-recover` keeps the hard stop). Docstring: sequence, measured vs assumed |
| options | `--no-align` seat at the grasp total (no put-back alignment); `--diagnose` one round, `--no-align`, all stills, no retrain, no prior update; `--to-port` KIT-ADR-008 am.13 (side vias to lin_pre_insert, op at_pre_insert, back to the hover holding the plug, no insert) |
| diagnostics | stills S1 (approach1, closed) S2 (pull_out, lift_up) S3 (seat closed) S4 (seat open) S5 (3 s later) S6 (after the leave): fresh cam1 + cam2, gripper width, currents, tracking error; up to 3 grabs, a missing still never passes; ops `still_S<n>` in `adaptive_ops.jsonl`. The S1 cam2 frame is the held-plug reference: S2 / S3 report the plug in the fingers in two channels (am.15): lateral (plug-core template, NCC >= 0.85, > 5 mm = implausible) and the axial slip along the tool axis (plug strip, mm by the cam2 calibration at the TCP, never the scene Jacobian); unmeasured is a value, never an exception. Seat: slip > 1.5 mm (or a plug view that no longer matches S1, `--seat-slip-unmeasured`) = not entered: back out 5 mm, above, push again, never release. Seat: advisory jam indication (currents and tracking vs the approach1 baseline), the TCP check decides. Release: fail-closed (no cam2 and no cam1 estimate after 3 grabs = abort). A put-back hard fail with the plug not held: open, slow leave to above the holder, path-checked hover (am.11 addition) |
| `insert_stage.py` | KIT-ADR-008 am.14 (+ additions 1, 2): the Port A insert as a stage of the round (`--insert`): carry, per-axis aim at the port look pose (x, y, yaw goal image + `jacobians/<pose>.json`; tilt plug edge vs S1; z not observable), FK steps (transfer 2 mm at 5 mm/s, insert axis 1 mm at 3 mm/s) with checks after each step, verify, release, leave; back out and retry (3), else carry back and put back; `prior_port.json`. Docstring: sequence, ASSUMED limits. Options `--port-look-pose`, `--port-goal`, `--insert-axis taught|pull`, `--insert-tries`, `--no-port-cam2-steps` |
| `recover_plug_labels.json` | the 52 labelled real cam1 frames for `recover_plug.py --eval-locate` |
| `refs_seated/` | seated references captured on the arm by the main session (cam1 / cam2 at approach1 and pull_out) |

Measured yaw response (KIT-ADR-008 am.15, am.16): the probe at a look pose is six guarded test moves (+-2 mm tool x / y, +-1 deg about the
tool z) and fits [dx px, dy px, rot deg] = J3 @ [x mm, y mm, yaw deg] with the cross terms (servo/jacobian.py fit_response3; stored as J3 / J3inv
/ cond3 / yaw_ok in `jacobians/<pose>.json`, the 2x2 J kept). The look loop and the put-back alignment correct x, y and yaw by -J3inv @ image only
when yaw_response_ok(); otherwise translation only, reason logged. Both converge on 0.5 mm AND 1.0 deg, keep the best pose and stop when a step
does not improve. It is measured automatically at approach1 when the file lacks J3; `--measure-response` re-measures at approach1 and, with the
plug held, at pull_out (the put-back stays the straight reverse of the pull, am.16).

State (main checkout, not in git): `local-only/vision/adaptive/{prior.json, rounds.jsonl, failures.jsonl}`, Jacobians
`local-only/vision/jacobians/{approach1,pull_out}.json` (measured by the first live round: four +-2 mm move_j test moves each).
Run folder: `runs/<date>-adaptive-<HHMM>/` with `report.md`, `adaptive_ops.jsonl`, op_check's `ops.jsonl`, stills.

## Backend: real cell or Isaac Sim (KIT-ADR-015 am.1)

One switch, no code fork: `VISION_BACKEND=cell|sim` (default `cell`) or `--backend cell|sim` (rounds.py, cycle_adaptive.sh, c02_run.py,
pose_service.py, policy_client.py, retreat_home.py, move_l_to.py, workspace_clear.py). `code/vision/backend.py` holds it:
`backend.cell()` is a cell_api `Cell` on the real cell (CELL_HOST / CELL_TOKEN, port 5560) or on the SimCell (same ZMQ protocol);
`backend.frames()` / `backend.stream_url()` is the Jetson stream (127.0.0.1:8091) or the SimCell frame server (same HTTP shape).

SimCell (sim-world session, Brev vision-servo-l40s; interface agreed 2026-12-13): control on port 5561, frames on 8092
(`/stats.json` with per-camera `frames` / `age_ms`, `/cam1.jpg` 960x600, `/cam2.jpg` 1024x768, a new render after every move).
Env: `SIM_HOST` (127.0.0.1), `SIM_PORT` (5561), `SIM_STREAM_PORT` (8092), `SIM_TOKEN` (sim). Tunnel from this PC:

    ssh -N -L 5561:127.0.0.1:5561 -L 8092:127.0.0.1:8092 vision-servo-l40s

Sim safety and data: in sim `CELL_TOKEN` / `CELL_HOST` are removed from the process (children never see them), `CAM_STREAM` is ignored,
an endpoint at the real cell's address is refused; guard.py is identical for both (box, max jump, fingertip floor). Sim data never mixes
with real data: run folders `runs/<date>-adaptive-sim-<HHMM>/`, `c02run-sim`, state `local-only/vision/{adaptive-sim,jacobians-sim,pose-sim}`,
episodes `local-only/episodes_own-sim`, every jsonl line has `"backend"`, rounds.jsonl / C1 samples / episode metadata carry `source`.
Sim rounds never start retrain.sh. The workspace check uses `autorun/refs/cam1_clear_<backend>.jpg` (cell falls back to `cam1_clear.jpg`);
the sim reference does not exist until the SimCell renders an empty work area: create it once with
`VISION_BACKEND=sim ~/venvs/ml/bin/python code/vision/autorun/workspace_clear.py --write-ref` (until then the sim check exits 3: fail closed).

One-time sim references (the committed ones are photos of the real cell; a render will not match them, and the checks then abort, fail
closed): (1) empty work area -> `workspace_clear.py --write-ref` (above); (2) goal frame: put the plug seated, move the sim arm to approach1,
save `/cam2.jpg` of the frame server and pass it as `--goal <file>` to rounds.py / cycle_adaptive.sh; (3) the holder column test of op_check
compares against `autorun/refs/holder_column_bg.png` (real cell, empty holder): until a sim background exists, op_check's holder checks read
the render as OCCLUDED / NOT_UPRIGHT and abort the round, so add a render-based background before relying on them in sim.
c02_run in sim runs replay.py with `--no-cell-record` (the SimCell has no record_start / record_stop).

Commands against the sim (from TASK-realization/, tunnel up):

    VISION_BACKEND=sim bash code/vision/adaptive/cycle_adaptive.sh 1 --no-vlm             # adaptive loop (add --estimator c1 etc.)
    VISION_BACKEND=sim ~/venvs/ml/bin/python code/vision/solution/runtime/c02_run.py --yes --correct goal
    VISION_BACKEND=sim bash code/vision/pose_service/start.sh --duration 60               # pose service, http://127.0.0.1:8095/latest
    VISION_BACKEND=sim ~/venvs/hack/bin/python code/vision/vla/policy_client.py --task "<task>" --host <gr00t host>   # one guarded chunk

Before the SimCell exists, `code/vision/sim_fake.py` (FakeSimCell: kinematic, world.py FK, saved frames, same interface) stands in:

    ~/venvs/ml/bin/python code/vision/sim_fake.py --port 15561 --stream-port 18092 &
    SIM_PORT=15561 SIM_STREAM_PORT=18092 WORKSPACE_REF=$PWD/code/vision/autorun/refs/cam1_clear.jpg VISION_BACKEND=sim \
      bash code/vision/adaptive/cycle_adaptive.sh 1 --no-vlm --no-jacobian-measure --state-dir /tmp/simstate --set /tmp/simset

Tests: `~/venvs/ml/bin/python -m unittest discover -s code/vision -p test_backend.py -t code/vision`.

## Insert stage: port-local aim and jam watch (coordinator decisions 2026-12-13, all numbers PROVISIONAL)

- Port aim at the look pose: x / y by ECC on the port ROI only (the NIC card box around `port_a` of `code/sim/world/cell04_world.yaml`,
  projected into cam2 through the hand-eye and K / rational D, +15 px; fallback `autorun/refs/<backend>/port_roi_<backend>.json`), with a
  Jacobian ANALYTIC at the port depth (the card points projected through the hand-eye and K / D under +-1 mm tool moves): the +-2 mm probe
  J on the ROI blends the near card with the far background (parallax) and over-estimated a real port shift 1.3-1.45 x (B-real 0451: probe
  J y 1.00 vs analytic 1.82 px/mm; analytic: (+1.39, -0.96) mm vs the true (+1.500, -1.001)). The probe J (`jacobians[-sim]/<look>_port.json`)
  is the logged cross-check and the fallback; a diagonal difference > 50 % logs a calibration warning. Yaw from the whole scene; the
  whole-scene x / y are logged.
  |port - scene| > 1 mm: UNSURE, one re-look without motion; the port-local estimate decides only when it repeats within 0.3 mm. Why: on a
  real port shift in the sim the whole-scene registration saw ~45 % of x and ~26 % of y (runs insert-sim-0427 / 0441 / 0451).
- Jam watch (load signal `current`, A; polled every 0.1 s): before the last 3 mm of the planned depth a joint change > 0.25 A against the end
  of the previous insert step, or a J2-J5 rise > 0.4 A since the first insert step, stops the arm; inside the last 3 mm the load is compared
  with the seated profile `autorun/refs/<backend>/seat_profile_<backend>.json` (+0.3 A) and a TCP stall > 0.3 mm short stops it; the 3 x
  free-space ratio stays as a second rule. Thresholds to be calibrated on the sim jam test and clean insert (after sim-world's contact-poller
  fix) and on the real cell's first `--insert-aim-only` and insert runs. `effort` (Nm) keeps the ratio rules only.

## Station now (board moved 2026-12-13 morning): goals, programs, holder-local look (coordinator decisions 2026-12-13)

- Programs: `programs/pullplace-reference-world-1020` = j6short retargeted by `code/vision/retarget/retarget_program.py --to-world
  --anchor-groups --old-world <cell04_world.yaml at 0b6e299^>` (holder group with holder_sfp, port group with port_a; board_ref.json for the
  board gate; trajectory.json NOT for replay: replay.py refuses it except move_j to key poses). Sim truth: approach1 vs holder_sfp 0.03 mm,
  port 0.00.
- Goals are per scene, not only per backend: an old-scene cam2 goal drove the sim look at approach1 to (+6.4, -2.4) mm / -5.3 deg against a
  truth of 0 (run adaptive-sim-1010 H2). Sim: new seated refs in `refs_seated_sim/` (approach1, pull_out; plug seated, truth 0), the old ones
  in `refs_seated_sim/oldscene-0520/`. REAL CELL: the old real cam2 goals (`refs_seated/`, run-5 teach frames) are stale too. The first real
  run at the new station must capture a new cam2 goal at the new approach1 AFTER the stepped, contact-checked descent (with the plug seated,
  the jaws open), before any goal-image correction is trusted.
- Approach1 look: holder-local x / y (`feature_local.py`: holder_sfp + plug box projected through the cam2 hand-eye and K / D, +15 px; analytic J
  at the holder depth), the whole scene logged; > 1 mm apart -> one re-look, decides only when it repeats within 0.3 mm, else UNSURE; yaw from
  the scene. `--no-holder-local` for comparison runs; `--look-max-total-mm X` stops at the look (sim rehearsal with a known truth).
- `--no-op-check` on a live SIM run (refused on the cell): the cam1 ROIs (op_check holder column, seg_check, workspace ROI) belong to the old cam1
  mount and must be re-derived for the new top-down view; until then the cam1 numeric holder verdict is logged, not deciding.
- Depth, stall and deviation are RELATIVE (coordinator 2026-12-13, decision (b)): insert depth = the TCP travel along the axis from the
  MEASURED entry; a step's stall / tracking = its measured TCP delta against its commanded delta (the previous commanded target); the
  put-back seat depth and seat deviation use the travel from the measured push start (`set_seat_offset`). Absolute values are logged only
  (`*_abs_mm`). Why: in the station-now sim the reported TCP sat up to 3.4 mm off the program's TCP at the port (the SimCell anchored to the
  nearest OLD taught pose) while the plug seated normally: I1 read 25.29 / 21.78 mm and backed out; H3's seat read tcp_dev 3.35 mm.
- REAL ARM at the new station: the controller's kinematic correction at the retargeted joints (24-33 deg from any taught pose) is UNKNOWN;
  the own-old-anchor model predicts ~1.8 mm z / ~0.8 mm xy at the port poses (1-4 mm elsewhere). The cam2 port-local aim corrects x / y; z is
  governed by the stepped approach, the contact stop and the relative depth, never by absolute z.
