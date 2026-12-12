# Jogging

Jogging drives the arm by hand from a gamepad or a SpaceMouse plugged into the cell's own computer, not
your laptop. Your laptop turns it on and off, and sets the grip force:

```python
cell.jog_start()                    # the gripper's own grip force (20 N today)
cell.jog_start(gripper_force=40)    # or a force in newtons
print(cell.jog_status())            # whether the cell is jogging, and how
cell.jog_stop()                     # the arm stops; your program drives it again
```

- **`jog_start(gripper_force=None)`**: turns jogging on. `gripper_force` is the grip's force in newtons; left out, the
  gripper uses its own default (20 N today). Refused, with the reason, when no device is plugged in, the robot is busy
  or it doesn't support jogging.
- **`jog_stop()`**: turns jogging off; the arm stops.
- **`jog_status()`**: a dict, what the cell reports about jogging.
- **While jogging**, moves, the servo and freedrive from your laptop are refused until `jog_stop()`. `stop()` ends
  jogging too.

Jogging goes well with [recording](guide.md#recording-demonstrations): the person at the controller starts and ends
each episode on the gamepad, and the outcome is stored with it. Start reuses the last task text given to
`record_start(task)` on this cell, so call `cell.record_start("<what the demonstration does>")` from your laptop once
before using Start; otherwise the cell refuses with "no task yet: record_start(task) once from the laptop".

Someone at the emergency stop, and small motions first. Nothing checks for collisions while jogging, on any cell:
the arm goes where the controller sends it. Unplugging the controller stops the motion. A frozen controller (a stuck
input) is stopped with `cell.stop()` or the robot's emergency stop.

## Directions

Pushing forward moves the tool along the robot base's +x: stand so that +x points away from you.

## The DualShock 3

Press the PS button once after plugging it in.

| Control | What it does |
| --- | --- |
| left stick | moves the tool: forward is the robot base's +x (away from you), left is +y; back and right the opposite |
| L3 (left stick pressed) | down |
| L1 + L3 | up |
| right stick | tilts the tool |
| R3, or L1 + R3 | turns the tool (yaw), one way or the other |
| Cross | slow / fast (it starts slow): slow is 3 cm/s and 10 degrees/s, fast is 10 cm/s and 30 degrees/s |
| Circle | the gripper: open / close |
| Start | starts an episode with the last task given to `record_start(task)` on this cell; pressed again, keeps it as a success |
| Select | keeps the episode as a failure |

## The SpaceMouse

| Control | What it does |
| --- | --- |
| the puck | moves and turns the tool |
| button 1 | cycles translate / rotate / both |
| button 2 | the gripper: open / close |

The SpaceMouse jogs at the slow speed only.
