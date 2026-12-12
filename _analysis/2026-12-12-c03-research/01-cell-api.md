# cell-api: what the cell actually gives us

Source: github.com/corentinplumet/cell-api (`main` = v0.5.0rc1, docs pin cells to v0.4.0), cell-api.readthedocs.io. Read 2026-12-12.
Tested by its author only on `UR12e_1` / `UR12e_2`. **UFactory 850 and Schunk WSG 50 are not mentioned anywhere.**

## Transport
- ZeroMQ REQ/REP, JSON, gateway port 5560, token per team. SI units. Pose = `[x,y,z,qx,qy,qz,qw]` in base frame. `NaN` = not measured.
- Each call opens its own socket → thread-safe; `stop()` works from another thread. Max 32 commands in flight.
- `Cell(host, token, port=5560, timeout_s=30, move_timeout_s=600, connect_timeout_s=3)`. Errors: `CellError`, `NoAnswer`, `Unreachable`.

## Calls
| Area | Calls | Notes |
|---|---|---|
| Info | `capabilities()`, `state()` | `capabilities()["commands"]` lists what our robot supports. Check for `"servo"` in hour 1. |
| Motion (blocking) | `move_j`, `move_l`, `move_c` | speed 0 = default; out-of-range / out-of-workspace refused |
| Modes | `stop()`, `enable()`, `recover()`, `freedrive(on)`, `set_output()` | **no software e-stop**, physical e-stop only |
| Gripper | `gripper_state()` → `width`, `busy`, `grip_detected`; `gripper_open/close/stop`; `gripper_move(width, force)` → `{width, holding, reached_goal}` | **no gripper F/T reading**. Width = our gauge. Default jog grip force 20 N |
| Cameras | `image(cam)` JPEG, `image_array(cam)` BGR | pull-based, latest frame, **RGB only, no depth**. Names `cam1..camN`, organisers tell us. Full frame (e.g. 1024x768) until first recording; recordings 640x480 @ ~15 fps |
| Servo | `servo_start()`, `servo(times, positions)`, `servo_stop()` | ≤1000 joint targets, ≤3 s ahead, new batch replaces old. **0.5 rad/s cap, each target ≤0.1 rad from current**, ~0.1 s lag, auto-stop after 1 s silence. Joint targets only → own IK for Cartesian |
| Recording | `record_start(task)`, `record_stop(keep, outcome, score)`, `record_status()` | ROS 2 **MCAP**, uploaded to organisers' GCS (`gcloud` + `team_key.json`), auto-stop at 10 min, ~2 MB/s with 2 cams |
| Teleop | `jog_start(gripper_force)`, `jog_stop()`, `jog_status()` | DualShock 3 / SpaceMouse **on the cell computer**, Cartesian 3 or 10 cm/s, Start/Select label success/failure. No collision checking |
| Calibration (0.5.0rc1) | `calibrate(camera, mount)` + headless `calibration_*` | ChArUco, `mount` = "fixed" or "tool" |

## Running a learned policy
- `examples/policy_loop.py` is literally a GR00T/LeRobot loop: 16-target chunks at 1/15 s, drops late targets, clamps limits, gripper on its own thread, `as_recorded()` crops/resizes frames like training.
- Recording topics: `/robot/state` ~125 Hz, `/robot/servo_applied`, `/gripper/state` ~10 Hz, `/gripper/command`, `/cameras/<name>/image` ~15 fps, `camera_info`, `/tf_static`, `/robot_description`.
- **Not LeRobot** → we write an MCAP → LeRobot v2 converter (start from `read_episode.py` which gives `.npz`).

## Ask the organisers (hour 0)
1. Camera names, count, mount (fixed/wrist), resolution.
2. Is our WSG 50 a width/force gripper in the API? What does `state()["wrench"]` return on the 850?
3. Is `servo` in `capabilities()["commands"]` for the 850?
4. May we mount our own camera/light (inspection station) and read it from our laptop?
5. What do the real blocks and defects look like? How many of each colour? Are defects seeded by judges at demo time?
