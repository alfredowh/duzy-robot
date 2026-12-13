# cell04: teach, replay, guarded auto-run, vision servo, VM training (BB)

Working pipeline scripts of the Cell 04 (UFactory 850) pull-and-place of a cable plug, as used at the hackathon: teach the
motion by hand, replay it with an anomaly guard, run it automatically with a camera check at every stop, correct the target
with a goal-image servo, and train the C1 offset regressor and an ACT policy on a GPU VM (NVIDIA Brev), then deploy to the Jetson.

The tree mirrors our working repo (`code/`, `programs/`, `configs/`) because several scripts find their siblings by relative
path (`ROOT / "code" / ...`). Run everything from `experiments/cell04/`. Runtime data goes to `local-only/` (git-ignored here).
Scripts import `cell_api` from the Hackathon-NvidiaxForgis-CellsAPI submodule: use an environment that has it
(`scripts/setup.sh` of this repo, or `scripts/new-experiment.sh`). Scripts print `~/venvs/cell/bin/python` in their docstrings: use your own interpreter.

## Safety rules (read first)
1. One program commands the arm at a time (motion lock `local-only/vision/motion.lock`; live views pause their camera grabs while it exists).
2. A person stands at the E-stop for every real motion. Every replay asks for `go` unless `--yes` is given deliberately.
3. Every vision or model target goes through `code/vision/guard.py` (KIT-ADR-012, workspace and step-size guard) before the arm moves; a refused target aborts the stage.
4. No camera image grab while the arm moves (cam2 takes about 3 s over Wi-Fi): stop, look, correct, move.
5. The cell token only lives in the environment: `export CELL_TOKEN=...` (and `CELL_HOST` if not the default gateway). It is never passed as an argument, never printed, never written. `cell.env` is git-ignored.
6. The policy and the Jetson servers never get the token; the Jetson server only receives frames and never talks to the cell.
7. After any STOP: recover() first. The gripper at full stroke: `gripper_move(0.1, 20)`, not `gripper_open()`.

## How to run, stage by stage
Stage 0, check (read only): `python code/cell/tools/cell_probe.py`.

Stage 1, teach (freedrive, you guide the arm; Enter marks a key pose):
`python code/cell/tools/teach_record.py --name pullplace --run-dir runs/<id>`; clean up with `teach_touchup.py`, `smooth_program.py`, `teach_report.py`.
Reference programs we taught are in `programs/pullplace-reference*` (`key_poses.json`, `stages.json`, `side_approach.json`; the large
`trajectory.json/csv` are left out, only the key poses are needed by the default replay).

Stage 2, replay: `python code/cell/tools/replay.py programs/pullplace-reference --dry-run` first, then without `--dry-run`.
Settings proven for the reference run: `--speed 0.15 --lin-speed 0.01 --force-limit 1000000 --force-jump 0`.

Stage 3, guarded auto-run (several passes, cam2 check at grasp and pre-insert, per-run analysis):
`python code/vision/autorun/auto_run.py --program programs/pullplace-reference --runs 5 --offsets none --dry-run`, then live. See `code/vision/autorun/README.md`.
Goal-image servo and correction: `code/vision/servo/` (`stage_servo.py`, `first_plug.py`); full end-A state machine: `code/vision/solution/runtime/`.

Stage 4, data and training on the VM (GPU, NVIDIA Brev; `brev login` is done by a person):
- Collect C1 data at the arm: `python code/vision/c1/collect_c1.py --live ...` (self-labelled offsets, motion lock, someone at the E-stop).
- C1 regressor: `code/vision/c1/train_c1.py` (+ `preprocess.py`, `requirements-brev.txt`), wrapped by `code/vision/solution/pipeline/41_train_c1.sh`.
- ACT policy: episodes to LeRobot with `code/vision/act/episodes_to_lerobot.py`, train and ONNX export with `train_act.py` + `act_config.yaml`, wrapper `42_train_act.sh`.
- GR00T fine-tune and serving scripts: `code/vision/vla/` (`setup_brev.sh`, `finetune.sh`, `serve_policy.sh`).
- The whole chain, each stage printing MISSING with the person step when a prerequisite is absent: `code/vision/solution/pipeline/run_all.sh --dry-run`.
- Episode download needs the organisers' read key through `GOOGLE_APPLICATION_CREDENTIALS` (not in this repo).

Stage 5, deploy to the Jetson: `code/vision/c1/jetson/deploy.sh --check`, then `deploy.sh --model <dir with c1.onnx c1.json>`; TensorRT engine with
`build_engine.sh`; server `infer_server.py` (onnxruntime or TensorRT, port 5591; client `code/vision/c1/c1_client.py`, env `C1_HOST`/`C1_PORT`).
The camera stream from the Jetson: `code/cell/jetson_stream/`. Host alias via env `JETSON` (default `cell04-jetson`, set it in your ssh config).

## Tests (no cell needed)
`cd code/vision && python -m unittest test_guard` (13 tests). Others: `test_replay`, `test_teach_record`, `test_joint_jog_log` in `code/cell/tools/`
(stdlib only); the vision, c1, autorun, sim tests need numpy, opencv, matplotlib or scipy.

## Left out on purpose and dependencies
- No images, datasets, checkpoints, ONNX/engine files, USD layers, glb meshes or trajectories above 1 MB. `code/sim/world/trajectories/pullplace_ref.json` is regenerated by `code/sim/world/make_trajectories.py`; the viewer needs the glb meshes from the cell CAD (not included).
- `code/sim/world/world.py` (FK of the arm, board and camera model, `cell04_world.yaml`) is included because `servo/plan_side_approach.py`, the calibration planner and the retarget tool import it.
- `configs/calibration/cell04_cameras.yaml` is our calibration result (same as `experiments/calibration/results/`).
- Several tools default to our run folders (`_tasks/...`): pass `--run-dir` / `--out`.
