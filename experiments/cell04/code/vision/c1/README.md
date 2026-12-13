# c1 - cam2 offset regressor (KIT-ADR-008 items 2-3, KIT-ADR-010)

A small CNN that looks at cam2 at a look pose (`approach1` = stage grasp, `lin_at_port2` = stage pre_insert) and says how far the tool is
from the taught pose: `dx_mm, dy_mm, dz_mm, dyaw_deg` (tool frame, the move that brings the arm BACK, see `geometry.py`) plus a confidence.
It is a second opinion next to the goal-image servo (`../servo/`); a confidence below the threshold, a timeout or a missing server falls back to
the goal-image servo. The model never moves the arm: the laptop applies the (clamped) correction with `move_l` and looks again.

| File | Where it runs | What |
|---|---|---|
| `collect_c1.py` | laptop (cell) | self-labelled dataset: known random offset, grab, label = way back, return |
| `train_c1.py`, `requirements-brev.txt` | Brev L40S | ResNet-18 regressor, ONNX export, onnxruntime check |
| `jetson/infer_server.py`, `deploy.sh`, `build_engine.sh` | Jetson | HTTP JSON server `~/team04/vision/`, port 5591 |
| `c1_client.py` | laptop | `infer(...)` with a 500 ms timeout, None on any failure |
| `preprocess.py`, `geometry.py` | everywhere | one crop / pose algebra for train, server and laptop |
| `build_real_c1.py` | laptop | real approach1 cam2 stills -> C1 folders (label from tcp_pose vs taught pose), split by run |
| `eval_c1.py` | anywhere (onnxruntime) | several ONNX models on the same frames: MAE, bias, sd, slope, next to the null row |
| `setup_a100.sh`, `run_c1_v2_a100.sh` | Brev A100 | v2 retrain: synth / +Cosmos / +real, 3 seeds, one eval (`reports/2026-12-13-c1-v2/report.md`) |

## 1. Collect (laptop, someone at the E-stop)
```
~/venvs/cell/bin/python code/vision/c1/collect_c1.py --samples 150                       # DRY RUN: prints the planned target poses
export CELL_TOKEN=...                                                                       # never write it into a file
~/venvs/cell/bin/python code/vision/c1/collect_c1.py --live --samples 150                  # one "go", then it moves
```
The arm must stand at the look pose first (the tool refuses when it is further than 3 mm / 3 deg; `--goto-pose` does a slow move_j there).
Offsets +-6 mm x/y, +-3 mm z, +-5 deg yaw (hard max 8 mm / 8 deg), move_l at 0.01 m/s, about 8-10 s per sample (cam2 grab 3 s over Wi-Fi):
150 samples = 20-25 min per pose. Output `local-only/datasets/c1-<pose>-<stamp>/` of the MAIN checkout: `images/`, `labels.jsonl`, `meta.json`.
Check a few images by eye and the label sign (`label` = minus the commanded offset rotated into the displaced tool frame; both are in each row).

## 2. Train (Brev L40S)
```
# on the laptop: pack and copy (names are examples; the instance name comes from `brev ls`)
cd <main checkout>/TASK-realization/local-only/datasets && tar czf c1.tgz c1-approach1-* c1-lin_at_port2-*
brev login                                            # the person logs in; nothing is stored here
brev ls                                               # the instance name
brev copy c1.tgz <instance>:~/c1/                     # or: scp c1.tgz <instance>:~/c1/ after `brev shell` has written the ssh config
brev copy <repo>/TASK-realization/code/vision/c1 <instance>:~/c1/code     # train_c1.py, preprocess.py, requirements-brev.txt
# on the instance
cd ~/c1 && tar xzf c1.tgz && python3 -m pip install -r code/c1/requirements-brev.txt   # skip torch lines if the image has CUDA torch
python3 code/c1/train_c1.py --data c1-approach1-* c1-lin_at_port2-* --out out/c1-v1 --epochs 40
```
Expect 10-20 min on an L40S for ~300 samples. It prints held-out MAE in mm / deg next to the "do nothing" baseline, then
`ONNX CHECK OK: onnxruntime vs torch, max abs diff ...` (must be < 1e-3; rc 1 otherwise).
A model that is not clearly better than the baseline on the held-out part is not deployed.

## 3. Bring the ONNX back and put it on the Jetson
```
brev copy <instance>:~/c1/out/c1-v1 ./c1-v1            # c1.onnx, c1.json (sidecar), metrics.json
code/vision/c1/jetson/deploy.sh --check                # read-only versions first
code/vision/c1/jetson/deploy.sh --model ./c1-v1        # copies server + model to ~/team04/vision/, starts it (stub backend if no runtime)
code/vision/c1/jetson/build_engine.sh                  # on the Jetson via ssh: trtexec --fp16 -> ~/team04/vision/models/c1.engine
```
Validate before any motion uses it: send the same 20 held-out cam2 frames through `c1_client.infer` (engine on the Jetson) and compare with the
onnxruntime outputs from Brev: within 1 %. Not automated; the server answers `"backend": "tensorrt"|"onnx"|"stub"` so you see which one ran.

## 4. Use (laptop)
```python
from c1.c1_client import infer, correction_pose
r = infer("grasp", jpeg_bytes_of_cam2)          # dict or None (500 ms timeout, any error -> None)
if r and r["conf"] >= 0.6 and r["model"] != "stub":
    target = correction_pose(tcp_pose, r)        # clamped (3 mm / 3 deg) pose to move_l to; then look again, at most 3 times
else:
    ...                                          # goal-image servo (servo/stage_servo.py)
```
Not done: ending the loop on the real arm (needs a model), per-end (A/B) separate models (the stage one-hot has two entries; end B datasets can be
pooled or trained separately), undistortion in the crop (the model learns it).
