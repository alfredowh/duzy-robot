# code/vision/adaptive: adaptive pull-out rounds (KIT-ADR-008 am.5, am.6, am.9)

Each round looks, estimates, corrects, acts and learns; the put-back is vision-aligned centre over centre (am.9).

```
cd TASK-realization
bash code/vision/adaptive/cycle_adaptive.sh 2 --dry-run --no-vlm --no-op-check \
     --frames _tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-13-cycle-pull-0022/cam2/r1_1_approach1.jpg   # no robot
CELL_TOKEN=... bash code/vision/adaptive/cycle_adaptive.sh 5                                                                  # live
python code/vision/adaptive/offline_check.py [--goal teach]                                                                   # saved frames
CELL_TOKEN=... bash code/vision/adaptive/cycle_adaptive.sh 1 --diagnose     # put-back separating experiment: --no-align, stills S1-S6, no learning
CELL_TOKEN=... bash code/vision/adaptive/cycle_adaptive.sh 1 --to-port      # am.13: grasp + pull, carry to Port A pre-insert, stop, carry back held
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
| diagnostics | stills S1 (approach1, closed) S2 (pull_out, lift_up) S3 (seat closed) S4 (seat open) S5 (3 s later) S6 (after the leave): fresh cam1 + cam2, gripper width, currents, tracking error; up to 3 grabs, a missing still never passes; ops `still_S<n>` in `adaptive_ops.jsonl`. The S1 cam2 frame is the held-plug reference: S2 / S3 report the plug shift in the fingers (px, mm via the approach1 Jacobian). Seat: advisory jam indication (currents and tracking vs the approach1 baseline), the TCP check decides. Release: fail-closed (no cam2 and no cam1 estimate after 3 grabs = abort). A put-back hard fail with the plug not held: open, slow leave to above the holder, path-checked hover (am.11 addition) |
| `recover_plug_labels.json` | the 52 labelled real cam1 frames for `recover_plug.py --eval-locate` |
| `refs_seated/` | seated references captured on the arm by the main session (cam1 / cam2 at approach1 and pull_out) |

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
