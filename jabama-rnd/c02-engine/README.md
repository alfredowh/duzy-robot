# C02 engine kit (JabamaRnD): adaptive pull-out + Port A insert, Cosmos Reason, Isaac Sim SimCell

The engine we used on cell 04 (UFactory 850) for the C02 task: pull the SFP plug out of its holder and insert it into a port,
with vision correction from both cameras, Cosmos Reason as a second opinion and an Isaac Sim rehearsal on NVIDIA Brev.
Source: our working repo at sha 6ffcadd (2026-12-13 13:42), trimmed to what the task needs. Run everything from this folder.

## FIRST: hand-teach port_a / port_b
`port_a` and `port_b` in `code/sim/world/cell04_world.yaml` are CAD positions on the board, NEVER measured on the real NIC. The
world-frame programs aim at them, so on the real cell they miss Port A by roughly 15-25 mm plus a yaw (two real tries hit the NIC
at the same transfer step, see docs/). Hand-teach the port poses (freedrive, `code/cell/tools/teach_record.py`) before any real insert.
- The "24 mm in +y" stop pose of the 13:07 / 13:14 runs is a collision rebound (J1 +2.9 deg after the controller stop), NOT the
  port offset. Do not use that number (coordinator report 0867d15) as a correction.
- `--insert-search-base DX,DY` is silently clamped to 8 mm total (`correct.py` MAX_TOTAL_MM) - a larger port error cannot be fixed with it.

## Quickstart
```
git submodule update --init                     # cell_api (Hackathon-NvidiaxForgis-CellsAPI)
python3 -m venv ~/venvs/c02 && ~/venvs/c02/bin/pip install -r requirements.txt
export ADAPTIVE_PY=~/venvs/c02/bin/python
PY=$ADAPTIVE_PY bash smoke_test.sh              # offline: gate tests + one dry-run round with the insert stage
```
1. Cell (real arm; person at the E-stop; CELL_HOST / CELL_TOKEN in the environment, see env.example; Jetson stream 127.0.0.1:8091):
   `bash code/vision/adaptive/cycle_adaptive.sh 1 --program programs/pullplace-reference-world-1020 --approach-standoff 20 --capture-goal --insert --look-max-total-mm 3`
   (add `--dry-run` first: FakeCell, every target printed with its guard result).
2. Sim (Isaac Sim SimCell on Brev): on the L40S `bash code/sim/brev/install_isaacsim.sh`, then `sim_server.py` + `simcell_gateway.py`;
   laptop tunnel `ssh -N -L 5561:127.0.0.1:5561 -L 8092:127.0.0.1:8092 <brev-instance>`; then the SAME command with `VISION_BACKEND=sim`
   (SimCell 5561, frames and status page 8092; the sim never sees CELL_TOKEN; the SimCell is shared, it takes a lease by token - ask its holder first).
3. Cosmos Reason: on the L40S `bash code/vision/supervisor/serve_cosmos_reason.sh start` (vLLM, nvidia/Cosmos-Reason1-7B, not gated;
   MODEL=nvidia/Cosmos-Reason2-8B needs HF_TOKEN), laptop `bash code/vision/supervisor/tunnel.sh` (127.0.0.1:8000). `--no-vlm` switches it off.

## Architecture
- Cameras: cam1 overview above the board (calibration `configs/calibration/cell04_cam1_20261213-0539.json`), cam2 fisheye on the gripper.
- Cell: the Jetson `cell_api` (ZMQ, token) drives the arm; frames come from the Jetson MJPEG stream.
- Adaptive round (`code/vision/adaptive/rounds.py`, wrapper `cycle_adaptive.sh`): standoff look, stepped contact-stopped descent, grasp,
  pull, carry via the side vias, port aim (`insert_stage.py`: port-local look, analytic port Jacobian), insert with the jam watch
  (current-based seat window), release, leave; put-back on failure. World/FK: `code/sim/world/world.py`.
- Cosmos Reason: `code/vision/supervisor/cosmos_check.py` (checkpoints K0-K4, OpenAI-compatible endpoint COSMOS_ENDPOINT / COSMOS_MODEL;
  K0 holder state can use the LoRA via COSMOS_HOLDER_MODEL=k0-holder-v1) and the Cosmos calls in `code/vision/autorun/op_check.py`.
  Cosmos never commands motion and never overrules a hard numeric check.
- Sim: `code/sim/brev/sim_server.py` (Isaac Sim 6.2, our world, calibrated cam1/cam2) + `simcell_gateway.py` (cell_api-compatible SimCell).

## Model
- Base: nvidia/Cosmos-Reason1-7B served by vLLM v0.35.0 on the Brev L40S (`serve_cosmos_reason.sh`).
- LoRA k0-holder-v1 (holder FULL/EMPTY): trained with `code/vision/supervisor/finetune/` (data card and labels: README.md, labels_real.csv,
  build_dataset.py, train_lora.py; results reports/). The adapter (161 MB) is NOT in this repo: it lives on our Brev L40S under
  /adapters/k0-holder-v1 and on our laptop; ask JabamaRnD for it. Served with `--enable-lora --max-lora-rank 16 --lora-modules k0-holder-v1=<dir>`.
- Hosted nvidia/cosmos-reason2-8b (build.nvidia.com, NVIDIA_API_KEY): decided (our ADR KIT-ADR-008 am.23) but NOT wired in this code:
  cosmos_check.py sends `Authorization: Bearer none`; point COSMOS_ENDPOINT at the hosted URL and send the key from NVIDIA_API_KEY there.

## Safety layer
`code/vision/guard.py` (workspace + step-size guard on every target), `board_ref.py` (refuses a program taught on another board pose),
`simgate.py` (no real run of a plan without a passed sim run; owner exception files per plan), workspace_clear.py (cam1 check before
each segment), jam watch and contact stops in rounds / insert_stage, pedal STOP on the cell. Gripper force never above 40 N.

## Proven numbers
- Real (old board, 03:10-03:25): adaptive grasp, one correction 1.1-1.8 -> 0.03-0.37 mm; straight put-back 4/6 seated.
- Real (new board, 12:40-12:52): standoff look, stepped descent and grasp (30.5 mm held), pull and carry through the vias. Port A: missed (CAD port).
- Sim (Isaac Sim, station-now scene): Port A insert 22.01 / 21.78 mm, port aim 0.03 mm, seat 36.7 N, release and leave clear (I2, M4c).

## Best runs (RUNS-INDEX.md (,) metadata + key frames)
| run | what it showed | code sha | replay |
|---|---|---|---|
| 2026-12-12-21-replay-run5 | taught pull-out + Port A insert, OLD board (will not hit Port A on the current board) | 339fd87 | `python code/cell/tools/replay.py programs/pullplace-reference --speed 0.15 --lin-speed 0.01 --force-limit 1000000 --force-jump 0` (program not in this kit: experiments/cell04/programs/pullplace-reference on jabama-rnd) |
| 2026-12-13-adaptive-0310 / 0314 / 0320-resume / 0325 | adaptive grasp 0.03-0.37 mm + put-back (old board; 0314 / 0325 r2 hard fails kept for the record) | ~bc404a7 / 4636c68 / b38ace3 / f96dfc5 (last commit before start) | `cycle_adaptive.sh 1` (default program, old board) |
| 2026-12-13-look-real-1240, grasp-real-1242 | new board: standoff look, 4 x 5 mm descent, grasp 30.5 mm | 6ffcadd-era (scripts in the run folder) | `look.py` / `grasp.py` in the folder |
| adaptive-sim-1010-station-now/try_I2 | sim Port A insert 22.01 mm, aim 0.03 mm | c88558f | `run_station.sh <folder> I2 programs/pullplace-reference-world-1020 --insert` with VISION_BACKEND=sim |
| 2026-12-13-adaptive-sim-1247 (M4c) | the exact live M4 command in sim: PASS, insert 22.01 mm (folder was untracked in our repo) | d6f5c56 | `VISION_BACKEND=sim bash code/vision/adaptive/cycle_adaptive.sh 1 --program programs/pullplace-reference-world-1020 --approach-standoff 20 --capture-goal --capture-refs --insert --look-max-total-mm 3` |

## SC into Port B
`programs/scportb-world-1311-live` (world-frame poses, untaught) with `TEACH.md` (teach checklist, from the 1235-sim draft; build a
program from the teach with `code/vision/retarget/sc_program.py from-teach`).

## Tests
`smoke_test.sh` (offline). Result at this commit, 2026-12-13, python 3.12 venv:
- dry-run of one full adaptive round with the Port A insert on world-1020 (FakeCell, sim goal frames): ROUND 1 OK.
- test_adaptive + test_insert_stage: 89 passed, 58 failed, all 58 listed in `known_red.txt` (they fail at the source sha 6ffcadd too;
  most assert `after_grasp: width ...`, which points at the per-backend grip window of plug_profile.py vs the test fake cell - not yet fixed).
- gate suites (guard, board_ref, simgate, cosmos_check, op_check, sc_program): 121 passed, 22 failed in this trimmed layout
  (guard and board_ref tests read programs that were left out; op_check tests not yet checked). Treat the kit as not fully test-green.

## Left out
Fusion networks (team code, reuse pending Kosma's and Michal's OK), trajplan search, board_find, recover/teach utilities not on the path,
old programs (except small test fixtures), videos, trajectories over 1 MB, the LoRA weights, anything from local-only.

## Docs
`docs/2026-12-13-real-runs-1240-1333-postmortem.md` (what failed on the real arm and the fixes) and
`docs/2026-12-13-m4-port-a-miss-review.md` (root-cause review; the post-mortem corrects two of its points).
