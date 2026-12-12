# SpaceMouse module (KIT-ADR-005)

One interface, two back ends. A 3Dconnexion SpaceMouse gives events (button pressed / released,
optional 6-axis motion) to any part of our software. `start_stop.py` turns two buttons into
START and STOP of the robot's work (STOP = `cell.stop()`, never gated).

## Install

```
python3 -m venv ~/venvs/devices && ~/venvs/devices/bin/pip install hidapi evdev websockets pytest
```
(`hidapi` and `evdev` are only needed by `local_hid`; `websockets` only by `cell_jog`.) The modules
import each other flat: put this folder on `sys.path`.

### udev rule (Linux, otherwise "permission denied")
```
# /etc/udev/rules.d/99-spacemouse.rules ; then: sudo udevadm control --reload && sudo udevadm trigger ; replug
KERNEL=="hidraw*", ATTRS{idVendor}=="256f", MODE="0660", TAG+="uaccess"
KERNEL=="hidraw*", ATTRS{idVendor}=="046d", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", ATTRS{idVendor}=="256f", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", ATTRS{idVendor}=="046d", MODE="0660", TAG+="uaccess"
```
`LocalHidSource.start()` raises `SpaceMouseNotFound` with this text when it finds no device or no permission.

## Use in other software (3 lines)

```python
from local_hid import LocalHidSource
src = LocalHidSource().start()
src.subscribe(lambda ev: print(ev))          # ButtonEvent(button, pressed, t) / MotionEvent(x..rz, t)
```
Start/stop:
```python
from start_stop import StartStopController
StartStopController(src, on_start=my_run, on_stop=cell.stop, start_button=0, stop_button=1).attach()
```
Buttons are 0-based. A press is announced after 50 ms (debounce, like the organisers' jog); a shorter press
is dropped. STOP wins over START: a start is ignored while the stop button is held, `on_stop` runs first and
synchronously in the reader thread (keep it fast; `cell.stop()` is), `on_start` runs in its own thread.
A failing `on_stop` is logged and kept in `controller.last_stop_error`.

Example: `python examples/spacemouse_start_stop.py` prints START / STOP (dry). `--cell` calls `my_work()` on start
and `cell.stop()` on stop (credentials: `set -a; . ~/.config/forgis/cell.env; set +a`).

## Which back end

| Where the SpaceMouse is plugged | Use | Buttons |
| --- | --- | --- |
| This laptop | `LocalHidSource` (hidapi, else evdev) | yes, all, plus motion |
| The cell's Jetson | `CellJogSource(host)` | NO real buttons (below) |

For start/stop on the demo, plug the SpaceMouse into the laptop.

## What the cell publishes (probed read-only 2026-12-12, cell_api 0.4.0, Foxglove ws://<host>:8765, subprotocol foxglove.sdk.v1)

- `/jog/status` (std_msgs/String, JSON): `on`, `why`, `device`, `mode`, `speed`, `gripper_force`, `warnings`, `refused`.
  Seen with jogging off: `device: "spacemouse"`, `mode: "translate"`, `speed: "slow"`. No button field.
  `cell.jog_status()` returns the same dict. `mode` changes when button 1 is clicked, so a click can be inferred
  late (`CellJogSource(derive_clicks=True)` emits a synthetic button 0 click on a mode change); button 2 (gripper) and
  presses without effect are invisible. Not usable for STOP.
- `/jog/command` (geometry_msgs/TwistStamped, CDR): the puck as a velocity, only published while jogging is ON, i.e. after
  `jog_start()`. This module never calls `jog_start`, so it sees motion only when someone else started jogging.
- Result: the cell's SpaceMouse buttons are not readable from the laptop. Plug the SpaceMouse into the laptop.

## Limitations

- On the Jetson the organisers' jog owns the buttons while jogging: button 1 = translate / rotate / both, button 2 = gripper.
  Our start/stop must not fight it: with the SpaceMouse on the laptop there is no conflict; do not run jogging on a second SpaceMouse
  that also triggers our STOP.
- The jog and our start/stop on one device cannot coexist: only one reader owns a HID device on some systems.
- Raw axis range is device units (about +-350), no scaling or dead zone here.
- Not measured on a real device yet: the HID decoder follows the documented 3Dconnexion layout (report 1 = translation,
  2 = rotation, 3 = buttons, int16 LE) and is tested on sample reports only. Check button numbering on the real puck.

## Tests

`~/venvs/devices/bin/python -m pytest tests` (no hardware, no network, no robot motion).
