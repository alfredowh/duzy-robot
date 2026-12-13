# Pose service (KIT-ADR-008 amendment 10)

Runs the pose models on every fresh frame of the Jetson stream and publishes the latest estimate. The round logic (code/vision/adaptive)
and the VLA client read it instead of asking for a separate look.

The service never commands the arm and never calls cell_api `image()`:
- it holds the cell only through `ReadOnlyCell`, which exposes `state()` and `gripper_state()` and nothing else;
- it reads the robot at most once per poll tick (default every 0.25 s or less often), shared by the cameras of that tick;
- frames come from http://127.0.0.1:8091 only.

## Start

```bash
L=~/.claude/skills/SKILL-software-expert/scripts/live-host.sh
$L open local -s cc-live-pose -C <TASK-realization>/code/vision/pose_service
$L send local -s cc-live-pose -- './start.sh 2>&1 | tee -a /tmp/pose_service.log; echo "DONE-pose rc=${PIPESTATUS[0]}"'
# optional second opinion on the holder:  ./start.sh --cosmos      (Cosmos at http://127.0.0.1:8000/v1, at most one call every 15 s)
# smoke test:                              ./start.sh --duration 60
$L keys local -s cc-live-pose -- C-c       # stop
```

`start.sh` sources `~/.config/forgis/cell.env` (CELL_TOKEN, CELL_HOST) and runs `pose_service.py` with `~/venvs/ml/bin/python`, the venv
that has cv2, onnxruntime and cell_api (`~/venvs/cell` has no onnxruntime). Without CELL_TOKEN, or with `--no-cell`, it still runs, but the
pose is always none, so cam2 estimators do not run.

Options: `--stream URL`, `--out DIR`, `--port 8095`, `--poll 0.25`, `--min-robot-s 0.25`, `--cosmos`, `--cosmos-period 15`, `--c1-threads 2`,
`--duration S`.

## What runs where

Each tick polls `/stats.json`. For every camera whose frame counter advanced, the service does the following in order:
1. Fetches the JPEG, then reads `/stats.json` again.
2. Reads the robot state once for the tick: joints, tcp_pose, moving, mode and the gripper.
3. Matches the look pose.
4. Runs the estimators for that camera and pose.

Pose matching is done in `poses.py`.
- The arm is at the nearest taught pose of `programs/pullplace-reference-j6short/key_poses.json` when the max abs per-joint difference
  is at most 3 deg. There is no angle wrapping. A moving arm, an unknown state or a far pose all give `pose: null`.
- Several taught poses have the same joints (`approach1` = `grasp1`, `home` = `start`, ...). The preferred name wins, so cam2 at
  approach1 gets `approach1`. The others are listed in `pose_aliases`.

| camera | pose | estimators | chosen |
|---|---|---|---|
| cam2 | approach1, pull_out | `goal_image` (servo/offset.py against adaptive/refs_seated/cam2/seated_at_<pose>.jpg), `c1` (ONNX) | `goal_image`, unless `winner.json` names c1 |
| cam2 | any other / none | none (record with frame number, age, robot state only) | null |
| cam1 | any (also none) | `holder_numeric` (seg_check nearest reference), `workspace_clear`; `cosmos` with --cosmos | `holder_numeric` (am.7) |

goal_image is a CORRECTION in mm: `[dx_mm, dy_mm] = Jinv @ -[dx_px, dy_px]`, `dyaw_deg = -rot_deg`.
- It uses `local-only/vision/jacobians/<pose>.json` of the main checkout when that file exists and its `pixel_frame` is the
  reference size. Otherwise it uses NOMINAL 3 px/mm, which is uncalibrated.
- The `jacobian` field of each output says which one was used.

C1 uses stage `grasp`, the same crop as bench/pullout/adapters/c1.py.
- Its known real-frame bias, about -1.3 / -5.9 mm and +2.8 deg (bench P.T5), is logged in `known_real_bias`. It is NOT subtracted.
- At pull_out, C1's output is flagged `out_of_training_pose`, because it was trained at approach1.

Cosmos runs in a worker thread and takes the newest cam1 frame when it is free. Its answer carries its own `frame` and `capture_t`,
so it can be older than the cam1 record it is attached to. `decides` is always false.

## Output

- `<main checkout>/TASK-realization/local-only/vision/pose/latest.json`: written atomically (tmp, fsync, os.replace) after every
  tick that produced a record. `--out` changes the directory.
- `estimates.jsonl` next to it: one line per camera record. At 50 MB it rotates to `estimates.1.jsonl`.
- `GET http://127.0.0.1:8095/latest` serves the same JSON; `GET /health` serves counters. The server binds to 127.0.0.1 only.
- `winner.json` (written by whoever decides the benchmark): `{"cam2": "c1"}` makes C1 the chosen cam2 estimate. Without the file,
  goal_image decides.

Schema `pose-service/1`:

```
{ "schema": "pose-service/1", "updated_t": <unix s>, "winner_cam2": "goal_image"|"c1",
  "service": {"pid", "started_t", "stream", "cosmos"},
  "cams": { "cam1"|"cam2": {
      "cam", "frame", "frame_after_fetch", "frame_changed_during_fetch", "age_ms", "fetch_t", "fetch_ms",
      "capture_t",                      # fetch start - age_ms: when the frame was taken (the client's age check uses this)
      "shape": [h, w],
      "pose": name|null, "pose_aliases": [...], "pose_nearest", "pose_dist_deg", "pose_reason" (when null),
      "robot": {"t", "joints", "tcp_pose", "moving", "mode", "state_age_s", "gripper": {"width", "grip_detected", "busy"}} | {"t", "error"} | null,
      "estimators": { "<name>": {"ok", ..., "ms"} },
      "chosen": cam2 {"source", "ok", "dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "conf"} | cam1 {"source", "ok", "holder", "margin", "workspace_clear"} | null,
      "process_ms" } } }
```

`cams` keeps the last record of each camera, so one camera can be newer than the other. Always check `capture_t`.

## Client

```python
sys.path.insert(0, "<TASK-realization>/code/vision")
from pose_service.client import latest
e = latest(max_age_s=5, require_pose="approach1", cam="cam2")   # dict or None
```

`latest()` returns None in these cases: the newest frame is older than `max_age_s`, the arm is not at `require_pose` (aliases count),
or the service is down and there is no file.
- With `cam=None` it returns the document, with only the usable cameras left in `cams`.
- It tries HTTP first (`POSE_SERVICE_URL`), then the file (`POSE_LATEST`).

## Tests

```bash
cd <TASK-realization>
~/venvs/cell/bin/python -m unittest discover -s code/vision/pose_service   # pc1-test-ok: offline unit suite
```

The tests use a fake HTTP stream, a recording fake cell and fake estimators. They cover:
- new-frame detection;
- pose matching, aliases and the tolerance;
- latest.json, the jsonl file, HTTP and winner.json;
- the atomic write;
- the client's age and pose checks;
- that no cell attribute other than `state` and `gripper_state` is ever touched.

The real goal_image and cam1 estimators run on the seated references. C1 is skipped where onnxruntime is missing.
