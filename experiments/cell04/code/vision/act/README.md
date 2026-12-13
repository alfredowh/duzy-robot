# act - ACT policy from the organisers' episodes (KIT-ADR-010, C3 stretch)

Goal: a LeRobot ACT policy (ResNet-18 backbone, chunk 50) that takes cam2 (224) + 6 joints + gripper width and returns the next joint targets and
gripper widths, trained on the Brev L40S from episodes the cell itself recorded (`record_start` in `autorun/auto_run.py`, outcome and score set from the
run checks), exported to ONNX for the Jetson. The goal-image servo (`../servo/`) and the C1 regressor (`../c1/`) stay the working path; ACT is the go / no-go item.

## What the people must provide
- **The team's READ key** `team_key.json` from the organisers: STILL MISSING. Only via `GOOGLE_APPLICATION_CREDENTIALS=/abs/path`; never in the repo.
- **Brev login** (`brev login` by the person) and an L40S instance; the dataset folder and `act_config.yaml` are copied there.
- **Organisers' OK** before any server of ours runs on the Jetson (the ONNX / TensorRT inference), and the check that the recordings carry cam2 (analysis Q7).

## Steps
```
# 1. laptop: download (read only; gcloud with its own config dir, or python google-cloud-storage)
export GOOGLE_APPLICATION_CREDENTIALS=/abs/path/team_key.json
code/vision/act/fetch_episodes.sh                       # -> local-only/episodes/UFactory_850_3/<episode>/ (complete = has uploaded.json)

# 2. laptop: episodes -> documented intermediate (needs mcap: ~/venvs/cell) -> LeRobot dataset (needs lerobot[dataset]: ~/venvs/hack or the Brev instance)
~/venvs/cell/bin/python code/vision/act/episodes_to_lerobot.py extract --episodes local-only/episodes/UFactory_850_3 --out local-only/datasets/c02-intermediate
#    success only by default; --outcomes success null  or  --outcomes any  and --min-score 0.8 change that
~/venvs/hack/bin/python code/vision/act/episodes_to_lerobot.py lerobot --intermediate local-only/datasets/c02-intermediate --out local-only/datasets/lerobot-c02 --cams cam2
#    --cams cam1 cam2 for the two-camera model; --images stores frames as images instead of mp4

# 3. Brev: copy, train, export
brev copy local-only/datasets/lerobot-c02 <instance>:~/c02/ ; brev copy code/vision/act <instance>:~/c02/act
pip install "lerobot[dataset]" onnx onnxruntime pyyaml                                   # on the instance
python ~/c02/act/train_act.py train --config ~/c02/act/act_config.yaml                   # prints and runs the lerobot-train command
python ~/c02/act/train_act.py export --checkpoint outputs/act-c02-v1/checkpoints/last/pretrained_model --dataset-root ~/c02/lerobot-c02 --out act.onnx
brev copy <instance>:~/c02/act.onnx .                                                    # then: trtexec on the Jetson (see train_act.py docstring)
```
Episode contract (from the organisers' `read_episode.py`): one step per camera frame (cameras ~15 fps), joints, gripper width, action = the next step's joints.
The intermediate keeps that as `steps.npz` + resized JPEGs per camera, so the LeRobot step can be redone (or replaced by the organisers' `cell-datasets`) without the mcap files.

## Verified here / not verified
- Verified (offline): the outcome / incomplete / camera filters, the action = next joints + next width, resize, file layout (fake reader, `test_episodes.py`);
  LeRobot `create` + `add_frame` with 0.7.1 run; the CLI line from the yaml; a tiny random ACT (64 px, chunk 10) wrapped with normalisation and exported
  to ONNX opset 17, ONNX vs torch within 1e-3 (`test_train_act.py`, needs `onnx` + `onnxruntime` next to lerobot).
- Not verified: reading a real episode (no key, no files), `LeRobotDataset.save_episode` to the end (it failed inside `datasets` pickling in the ad-hoc
  test environment: pyarrow / dill versions; the test skips on that and says so), any training run, TensorRT on the Jetson, the closed loop on the arm.
