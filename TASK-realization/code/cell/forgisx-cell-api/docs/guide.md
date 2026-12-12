# Guide

Each cell's robot, gripper and cameras answer your Python program on your laptop, over the event's Wi-Fi. No ROS on
your laptop: `cell_api` talks to the cell's **gateway** (a program on the cell's own computer), which drives the robot
for you. The same calls work on every robot; what each one can do is in its `capabilities()`.

!!! warning "Safety first"
    Someone at the cell's emergency stop, the first time and every time your program moves the arm in a new way.
    Start slow (`speed=0.1`), with small moves. `stop()` stops the arm at any time.

## Install

Python 3.10 or newer, on your laptop:

```bash
pip install "cell-api @ https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/archive/refs/tags/v0.4.0.zip"
# or, for images as arrays (+ numpy and opencv-python):
pip install "cell-api[images] @ https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/archive/refs/tags/v0.4.0.zip"
```

This is the version the cells run (0.4.0). When the organisers announce a new one, run the same command with its
number: pip replaces the old one. No git needed.

## Connect

The organisers give your team **the cell's address** and **your team's token** (only your cell answers it), and tell
you its cameras' names (`cam1`, `cam2`, ...): the cell doesn't list them.

```python
from cell_api import Cell, CellError

cell = Cell("10.0.0.20", "<your team's token>")
caps = cell.capabilities()
print(caps["robot"], caps["joint_names"], caps["commands"])
print(cell.state()["position"])
```

First, check your cell: [`examples/check_cell.py`](https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/blob/main/examples/check_cell.py)
asks it what it has and whether each part answers (the robot and its mode, the gripper, each camera, the recording,
jogging) and moves nothing. A part that isn't ready says what to do, or what to tell the organisers. Run it again
whenever something stops answering.

```bash
python examples/check_cell.py --host 10.0.0.20 --token <your team's token>
```

Then run the first program, [`examples/first_steps.py`](https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/blob/main/examples/first_steps.py):
it prints what the cell says, moves one joint 5° and back after you type `go` (the last one, at the wrist, unless you
name another), opens and closes the gripper after a second `go`, and
saves an image. It isn't installed by pip: download it ([first_steps.py](https://raw.githubusercontent.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/v0.4.0/examples/first_steps.py)) or clone the repository.

```bash
python examples/first_steps.py --host 10.0.0.20 --token <your team's token>
```

## Conventions

- **Units**: SI everywhere: radians, metres, seconds, newtons. Joint speeds in rad/s, tool speeds in m/s.
- **Joints**: every joint list is in `capabilities()["joint_names"]` order (6 on a UR, 7 on a KUKA iiwa).
- **Poses**: `[x, y, z, qx, qy, qz, qw]`, metres and a unit quaternion (x, y, z, w), in the robot's base frame.
- **Nothing measured** is `NaN` (`math.isnan`), never a made-up value; a joint without limits has `-inf` / `inf`.
- **Time**: `stamp` is the cell's own clock (seconds); `age_s` is how old the sample was when the cell answered.

## The calls

| Call | What | Returns |
| --- | --- | --- |
| `capabilities()` | what this robot and cell can do: `robot`, `joint_names`, `joint_min` / `joint_max` (rad), `joint_velocity_max`, `commands` (the robot calls it takes), `outputs` (for `set_output`), `measured` (the state's fields it measures), `state_rate_hz` | dict |
| `state()` | the latest sample: `position`, `velocity` (rad, rad/s), `effort` (Nm), `tcp_pose`, `tcp_twist`, `wrench`, `mode` (`"ready"`, `"disabled"`, `"freedrive"`, `"paused"`, `"protective_stop"`, `"emergency_stop"`, `"error"`, `"unknown"`), `moving`, `speed_scaling`, `digital_in` / `digital_out` (bit i = i/o i), `extras`, `stamp`, `age_s` | dict |
| `move_j(joints, speed=0, acceleration=0)` | to these joint positions (rad), linear in joint space; `speed` in rad/s (0: the cell's default) | the cell's message, once the arm has stopped |
| `move_l(pose, speed=0, acceleration=0)` | the tool in a straight line to `pose`; `speed` in m/s | message |
| `move_c(via, pose, speed=0, acceleration=0)` | the tool along the arc from here through `via` to `pose` | message |
| `stop()` | stops the arm; a move running ends with a `CellError` ("stopped ...") | message |
| `enable(on=True)` | power and brakes on (or off) | message |
| `recover()` | clears a protective stop; never an emergency stop: that is the people at the cell's | message |
| `freedrive(on)` | the arm guided by hand (`True`), or holding again (`False`) | message |
| `set_output(name, value)` | one of the cell's digital outputs (`capabilities()["outputs"]`) on or off | message |
| `gripper_state()` | `width` (m), `busy`, `grip_detected`, ... | dict |
| `gripper_open()`, `gripper_close()`, `gripper_stop()` | | message |
| `gripper_move(width, force)` | to `width` (m) with at most `force` (N) | `{"width", "holding", "reached_goal"}` |
| `image(camera)` | the camera's latest frame (`"cam1"`, ...): its full frame, or its smaller one once the cell has recorded ([recording](#recording-demonstrations)) | JPEG bytes |
| `image_array(camera)` | the same as a BGR array (needs `cell-api[images]`) | numpy array |
| `servo_start()`, `servo(times, positions)`, `servo_stop()` | the arm following batches of timed joint targets: [the servo](#the-servo) | message |
| `record_start(task)`, `record_stop(keep=True, outcome=None, score=None)`, `record_status()` | your demonstrations recorded on the cell and uploaded for your training: [recording](#recording-demonstrations) | the episode's id; message; dict |
| `jog_start(gripper_force=None)`, `jog_stop()`, `jog_status()` | the arm driven by a gamepad or SpaceMouse on the cell: [jogging](jogging.md) | message; message; dict |

A robot call the robot doesn't support is refused with the reason: check `capabilities()["commands"]` first. A KUKA
iiwa, for instance, takes `move_j`, `stop` and `recover` only, and each of its moves waits for the operator to hold its
enabling switch. The gripper and image calls work when the cell has a gripper and cameras; otherwise they are refused
with the reason too.

**Two kinds of gripper.** Most go to the `width` asked, with at most the `force` asked. A two-position gripper (the
SCHUNK EGP-C, the Zimmer GEP2000) only opens or closes: `gripper_move(0, force)` closes it, any other width opens it
fully, and the force asked changes nothing. Its `gripper_state()["width"]` is its open or its closed width at an end,
and `NaN` anywhere else (`math.isnan`); `grip_detected` says it closed on a part. The organisers tell your team which
kind your cell has.

Every call, its arguments and what it raises: the [reference](reference.md).

## The servo

`move_j` and the other moves are one planned motion each, waited for. A policy (a model choosing the next motion from
the cameras) or a teleoperation device drives the arm differently: with **batches of timed targets**, "in 0.05 s be
here, in 0.10 s there...", each new batch replacing the rest of the last, the arm following smoothly. That is the
servo:

```python
import math, time

cell.servo_start()                                    # the arm held where it is
start = cell.state()["position"]
times = [0.05 * (k + 1) for k in range(20)]           # the next second, 20 points
began = time.monotonic()
while (now := time.monotonic() - began) < 10.0:
    wave = [list(start) for _ in times]               # the last joint waving +-5 deg, one wave per 5 s
    for t, q in zip(times, wave):
        q[-1] += math.radians(5) * math.sin(2 * math.pi * (now + t) / 5.0)
    cell.servo(times, wave)                           # a new batch every 0.1 s
    time.sleep(0.1)
cell.servo_stop()                                     # the arm stops where it is
```

- **A batch**: `times` in seconds from when it reaches the cell (increasing, at most 3 s ahead, at most 1000 of them),
  `positions` one joint list per time (rad, `capabilities()["joint_names"]` order), inside the joint ranges. After its
  last point the arm holds there.
- **The cell keeps it safe**: at most 0.5 rad/s per joint, a capped acceleration, and its target never more than
  0.1 rad from where the arm is (an arm slowed by the pendant's speed slider waits for it: the batches still play in
  real time). A batch it refuses raises `CellError` with the reason; the last one runs on.
- **It ends** with `servo_stop()`, `stop()`, an e-stop or protective stop, and **by itself 1 s after the last batch ran
  out** (or 1 s after `servo_start()` with no batch): your program stopped, crashed or lost the cell, the arm stops. While
  it runs, moves and freedrive are refused.
- **Timing**: the cell follows the targets at its own rate (`capabilities()["servo_rate_hz"]`: 125 Hz on a UR); the
  arm is about 0.1 s behind them (the robot's smoothing). Send the next batch before the last one runs out.
- **Not every robot has it**: `"servo" in capabilities()["commands"]` first.

A complete program, with its safety prompt:
[servo_wave.py](https://raw.githubusercontent.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/v0.4.0/examples/servo_wave.py). Someone at
the emergency stop, and small motions first.

## Recording demonstrations

The cell records your demonstrations for your team's training: you guide the arm (freedrive, the servo, moves), the
cell records the robot's state, the gripper's and every camera, and uploads each episode you keep within minutes.

```python
cell.freedrive(True)                          # guide the arm by hand
episode = cell.record_start("pick the red cube and put it in the box")
input("Enter when done: ")
print(cell.record_stop())                     # kept: uploaded for your team; record_stop(keep=False) deletes it
cell.freedrive(False)
print(cell.record_status())
```

- **`record_start(task)`**: `task` is what the demonstration does, in your words (your dataset's task; at most 1000
  characters). It answers once the recording runs (a few seconds: the cameras switch to their dataset size and rate),
  with the episode's id. Refused, with the reason, while an episode records, when a camera is too slow, the robot
  silent or the cell's disk short.
- **While it records**: everything the arm does, however it moves. Start when you're ready to move and stop when the
  task is done: the frames before and after are in the episode too.
- **`record_stop(keep=True, outcome=None, score=None)`**: ends the episode, kept for upload (its id, its length, where
  it goes); `keep=False` deletes it. `outcome` labels the demonstration `"success"` or `"failure"`, and `score` is a
  number from 0 to 1 (how well it went): both are stored with the episode for your training, and each is sent only
  when you give it. Jogging's gamepad sets the outcome too ([jogging](jogging.md)).
  An episode stops itself after 10 minutes (kept).
- **`record_status()`**: `{"recorder": ..., "uploads": ...}`: recording or not (the episode, its task, its seconds so
  far, the last one ended, the cell's free disk), the episodes waiting for upload, the one uploading, the last ones
  uploaded, the last upload error.
- **The cameras stay in their dataset mode** after an episode, so the next one starts at once. `image()` then gives
  the camera's frame in that mode, which isn't always the recorded size: the recording cuts each frame to the
  dataset's shape (640 x 480 unless the organisers say otherwise) and shrinks it. A policy needs the same done to
  what it sees: [running a policy](#running-a-policy).

A complete program: [record_freedrive.py](https://raw.githubusercontent.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/v0.4.0/examples/record_freedrive.py)
(freedrive on, Enter to start, Enter to stop and keep, `d` to discard). Someone at the emergency stop.

## Getting your episodes

Each episode you keep is uploaded to your cell's folder in the organisers' cloud storage (Google Cloud). Your team
downloads its episodes with its own key.

- **Your team's key**: the organisers give your team one file, `team_key.json`. It reads your cell's episodes and
  nothing else, and can't change them. Keep it out of any repository and any shared channel, and readable by you
  only: `chmod 600 ~/team_key.json` (on Windows, keep it in your user folder: only your account and the machine's
  administrators read that).
- **Where your episodes are**: the cell says it.

    ```python
    uploads = cell.record_status()["uploads"]
    storage = uploads["store"].split()[-1]             # gs://<the storage>
    for episode in uploads["uploaded"]:                # the last ones uploaded
        print(f"{storage}/{episode['path']}")          # gs://<the storage>/<your cell>/<the episode>
    ```

- **Download them** with Google's `gcloud` ([how to install it](https://cloud.google.com/sdk/docs/install)):

    ```bash
    export CLOUDSDK_CONFIG=~/.cell-gcloud              # gcloud's settings for this, apart from your own Google login
    gcloud auth activate-service-account --key-file ~/team_key.json
    gcloud storage ls gs://<the storage>/<your cell>/                      # every episode of your cell
    gcloud storage cp -r gs://<the storage>/<your cell>/<the episode> .    # one of them, into this folder
    ```

    On Windows (PowerShell) the first two lines are these, and the `gcloud storage` ones the same:

    ```powershell
    $env:CLOUDSDK_CONFIG = "$HOME\.cell-gcloud"
    gcloud auth activate-service-account --key-file "$HOME\team_key.json"
    ```

    Listing shows the other cells' folder names too; reading their files is refused.

- **What an episode is**: a folder with `episode.json` (the task, the robot and its joint names, each camera's size
  and rate, the gripper's open and closed widths, when it started and ended, its outcome and score) and
  `bag/bag_0.mcap`, the recording itself, in ROS 2's bag format (MCAP): every message with its time.

    | In the recording | What |
    | --- | --- |
    | `/robot/state` | the arm: its joints (`position`, rad, in the episode's `joint_names` order), its tool pose, at the robot's own rate; its `mode` as a number (0 unknown, 1 disabled, 2 ready, 3 freedrive, 4 paused, 5 protective stop, 6 emergency stop, 7 error) |
    | `/robot/servo_applied` | each joint target the servo gave the arm while it ran: what the arm was told |
    | `/gripper/state`, `/gripper/command` | the gripper's width, and what it was told (open, close, grip with its width and force) |
    | `/cameras/<name>/image` | each camera's frames, as JPEGs at the dataset's size and rate |
    | `/cameras/<name>/camera_info`, `/tf_static`, `/robot_description`, `/robot/capabilities` | the cameras' calibration (zeros until a camera is calibrated), the robot's model, what the robot can do |

- **Read it** in Python, without ROS (`pip install mcap mcap-ros2-support`):

    ```python
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    def taken(msg) -> float:                           # when it was measured or taken (s, the cell's clock)
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    with open("<the episode>/bag/bag_0.mcap", "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        summary = reader.get_summary()                 # what it holds: each topic and its number of messages
        for channel in summary.channels.values():
            print(channel.topic, summary.statistics.channel_message_counts.get(channel.id, 0))

        for _, _, _, msg in reader.iter_decoded_messages(topics=["/robot/state"]):
            print(taken(msg), list(msg.position))      # the joints

        for _, _, _, msg in reader.iter_decoded_messages(topics=["/cameras/cam1/image"]):
            jpeg = bytes(msg.data)                     # one frame: cv2.imdecode(), as for image()
    ```

    A complete program: [read_episode.py](https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/blob/main/examples/read_episode.py)
    turns one episode into arrays, one step per camera frame: the joints, the tool's pose and the gripper at that
    instant, each camera's frame, and as the action where the arm and the gripper were a step later.

- **When you build on it**:
    - **Match by each message's own time** (`header.stamp`, above), not by when it was recorded: a camera frame is
      recorded several hundredths of a second after it was taken, the robot's state at once.
    - **Skip the start**: the recording takes its topics one by one, so its first second or two can lack a camera
      or the robot. Begin where everything you use has started.
    - **Size**: about 2 MB per second with two cameras, so 100 MB or more for a minute of demonstrations.

A dataset for training is built from these: for each camera frame, the robot's and the gripper's state at that
time, and as the action what the arm and the gripper were told next (`/robot/servo_applied`, `/gripper/command`) or,
for a demonstration by hand, where they were next.

## Running a policy

A trained policy runs on your side (your laptop, or a GPU machine it talks to): your program reads the cell, asks
the policy for the next targets, and sends them to [the servo](#the-servo), again and again.

```python
import time

cell.servo_start()
while running:
    began = time.monotonic()
    observation = {
        "position": cell.state()["position"],
        "gripper": cell.gripper_state()["width"],
        "cam1": as_recorded(cell.image_array("cam1")),    # BGR, at your dataset's size (below)
    }
    targets = policy(observation)                     # joint lists (rad), STEP_S apart, from the observation on
    late = time.monotonic() - began                   # reading the cell and the policy took this long
    ahead = [(k + 1) * STEP_S - late for k in range(len(targets))]
    batch = [(t, q) for t, q in zip(ahead, targets) if t > 0.02]    # the targets already due are dropped
    if batch:
        cell.servo([t for t, _ in batch], [q for _, q in batch])
cell.servo_stop()
```

- **Late targets are dropped**: by the time the policy answers, its first targets are in the past. Send the others,
  timed from now; playing the whole chunk from its start leaves the arm behind what the policy saw.
- **Ask the policy once before `servo_start()`**: a model's first answer is its slowest, and the cell ends a servo
  left 1 s without a batch. A first batch that holds the arm where it is (`cell.servo([2.0], [position])`) gives a
  slow start up to 3 s.
- **The gripper from another thread**: `gripper_move()` answers once the fingers have stopped, so in the loop it would
  hold up the batches. `Cell` is made for that: a call from one thread goes out while another waits.
- **The same frames as your training**: `image()` gives the camera's own frame, larger than the recorded ones on
  some cameras (1024 x 768 for 640 x 480 recordings), and the full sensor before the cell's first recording. Cut it
  to your dataset's shape about its centre, then shrink it, as the cell does when it records (`image_array()` and
  this need `cell-api[images]`):

    ```python
    import cv2

    def as_recorded(image, width=640, height=480):     # your episodes' size: episode.json's cameras
        h, w = image.shape[:2]
        if w * height > h * width:                     # wider than the dataset's frames: its sides cut
            keep = round(h * width / height)
            image = image[:, (w - keep) // 2 : (w - keep) // 2 + keep]
        else:                                          # taller, or the same shape: its top and bottom cut
            keep = round(w * height / width)
            image = image[(h - keep) // 2 : (h - keep) // 2 + keep]
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ```
- **Start small**: hold every target near where the arm started until your policy behaves; the cell caps the speed
  and refuses a batch outside the joint ranges, but it doesn't know what your policy meant to do.

A complete program with all of this, and a stand-in policy to replace with yours:
[policy_loop.py](https://github.com/ForgisX/Hackathon-NvidiaxForgis-CellsAPI/blob/main/examples/policy_loop.py). Someone at the
emergency stop, and small motions first.

## Calibrating a camera

A camera's calibration (its lens, and where it is: fixed in the cell, or on the gripper) comes from a ChArUco board
the robot moves in front of it. `calibrate()` opens a window with the steps' buttons, the camera's view with the board
found on it, the step's state and the calibration's log; it returns when you close it (from version 0.5.0).

```python
cell.calibrate("cam2")                  # a camera fixed in the cell: the gripper holds the board
cell.calibrate("cam1", mount="tool")    # a camera on the gripper: the board lies flat on the table
```

1. **Live view ON**: the arm goes slack (freedrive) and the view shows the board as the camera sees it, and where to
   put it. Move the arm by hand until the view says the board is placed, then **Live view OFF**: the arm holds again.
2. **1. Plan main** (a few small moves along the camera's axes, then the poses, planned around where you left the
   arm), **2. Collect main** (the robot visits them, one image each), **3. Plan val**, **4. Collect val** (a smaller
   set, to check the result), without touching the board in between. Someone at the emergency stop.
3. **5. Solve**: each check OK or FAIL, then PASSED or FAILED. **6. Save** only after PASSED: it replaces the camera's
   calibration for everyone using the cell, from the cell's next start (the organisers').

**STOP** stops the running step, and the arm. The buttons you can't use at the moment are greyed: during the live
view, the steps that move the arm (hands may be on it); during a step, all but STOP and Live view OFF. Closing the
window ends the live view, and stops a running step once you say so. The camera's view needs the images extra
([Install](#install)); without it, the buttons, the state and the log work all the same.

The same steps without the window: `calibration_select(camera, mount)`, `calibration_live(camera, on)`,
`calibration_step(camera, step)`, `calibration_stop()`, `calibration_status()` and `calibration_image()`
([reference](reference.md)).

## When something goes wrong

Every refusal or failure raises **`CellError`** with the cell's reason. A refusal (a check before anything is sent)
moved nothing; a failure says what happened (stopped, short of the target, ...):

```python
try:
    cell.move_l([0.30, 0.10, 0.20, 0.0, 1.0, 0.0, 0.0], speed=0.05)
except CellError as e:
    print("not done:", e)   # e.g. "target: z -0.050 m outside 0.000 .. 0.600 m (the cell's workspace)"
```

- **A move blocks** until the arm has stopped (or failed). `stop()` from another thread works meanwhile:

    ```python
    import threading
    threading.Timer(2.0, cell.stop).start()   # stop it after 2 s
    cell.move_j(far_away, speed=0.1)          # raises CellError "stopped ..."
    ```

    With Ctrl-C, stop the arm yourself: `except KeyboardInterrupt: cell.stop()`.

- **A cell it can't reach** within 3 s (`connect_timeout_s`) gets nothing: `Unreachable` ("nothing sent"), so a move
  never runs later, when the cell comes back.
- **No answer**: a quick call (`state()`, `image()`, `stop()`, ...) in `timeout_s` (30 s), a move, a gripper motion
  or `enable()` in `move_timeout_s` (600 s), raises `NoAnswer` (a `CellError`): `Cell(..., timeout_s=5)` gives
  quicker errors without cutting moves short. A move or gripper motion left unanswered is **stopped** first, so the
  arm never goes on unseen.
- **The cell's limits**: a speed above the cell's limit is refused; a joint move ending outside the cell's joint
  ranges is refused; where the cell has a workspace box, a target outside it (and a linear move leaving it) is
  refused. A joint move's path isn't a straight line, so only its end is checked: keep joint moves to regions you
  know are clear.

| The message | What to do |
| --- | --- |
| `the cell at <address>:5560 isn't reachable: nothing sent` | the address, your laptop on the event's Wi-Fi, the cell started |
| `no answer from the cell at <address>:5560 in ... s` | the cell is reachable but didn't answer: ask the organisers |
| `wrong token` | your team's token, for this cell |
| `no robot node running` / `no robot state yet` | the cell's robot side isn't up: ask the organisers |
| `the robot node doesn't offer ...` | the cell was started without the teams' commands: ask the organisers |
| `... went away during ...` | the robot (or gripper) side restarted during your move: check the arm, then try again |
| `no gripper node on this cell` | this cell has no gripper, or the robot drives it (`gripper_*` then not available yet) |
| `<command> needs ...`, `... must be ...` | the call's arguments (see the table above) |
| `busy: ...` | 32 commands of yours are already running: wait for them |
