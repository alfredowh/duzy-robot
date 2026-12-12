# Pedal controller (KIT-ADR-005 amendment 3)

A STOP control for the cell: the foot pedal and the SpaceMouse buttons are read on the cell 04 Jetson
and streamed to the laptop, where they call `cell.stop()`. STOP only: there is no START.

## What each control does
| Control | Event on the Jetson | Action |
|---|---|---|
| Foot pedal (PCsensor FootSwitch) | KEY_B | STOP |
| SpaceMouse left button | BTN_0 | STOP |
| SpaceMouse right button | BTN_1 | STOP |

Mapping: `mapping.yaml` (only `stop` is accepted).

## Parts
- `jetson_server.py`: runs on the Jetson (stdlib + python3-evdev). Opens the devices without grab (the organisers'
  jog_node reads the SpaceMouse too), reconnects when a device is unplugged, streams JSON lines over TCP port 5590
  (bound to the event Wi-Fi address and 127.0.0.1, never 0.0.0.0), heartbeat every 1 s.
- `client.py`: `JetsonEventSource` (a `SpaceMouseSource`), reconnects with backoff, emits `LinkEvent` on link loss.
- `deploy.sh`: copy, start, stop, status on the Jetson (writes only under `~/team04/pedal_controller/`).
- `examples/pedal_stop.py`: dry by default.

## Deploy and run on the Jetson
```
./deploy.sh            # copy + (re)start; nohup + pid file (no tmux on the Jetson)
./deploy.sh --status   # RUNNING pid, listening ports, log tail
./deploy.sh --stop
```
Needs `ssh cell04-jetson` to work. Log: `~/team04/pedal_controller/server.log` on the Jetson. If the Jetson Wi-Fi
address changes, the server picks up the address of `wlP1p1s0` at start: re-run `./deploy.sh` and pass `--host` to the client.

## Use from Python (3 lines)
```python
from client import JetsonEventSource
from start_stop import StartStopController   # from ../spacemouse
with JetsonEventSource() as src, StartStopController(src, lambda: None, cell.stop, 0, 1): ...  # keep the program alive
```
Try it without the robot: `python examples/pedal_stop.py` (prints `STOP (dry)`; `--duration 10` ends after 10 s).
`--cell` really calls `cell.stop()` (needs CELL_HOST and CELL_TOKEN); only the operator uses it.
Tests: `python -m pytest tests` (fake TCP server, no hardware).

## Safety notes
- This is NOT a safety-rated emergency stop. It goes through USB, a Jetson process, Wi-Fi and the laptop. The cell's own
  emergency stop remains the safety device.
- Network loss: with no line from the Jetson for 2 s the client emits `LinkEvent(up=False)`. By default nothing happens to
  the robot (`stop_on_link_loss=False`). With `JetsonEventSource(stop_on_link_loss=True)` (example flag `--stop-on-link-loss`)
  a lost link counts as a STOP press, and it is released when the link is back. The operator chooses.
- The server only reports buttons; it sends no robot command.

## Troubleshooting
- `link LOST (no connection)`: server not running (`./deploy.sh --status`), laptop not on the event Wi-Fi, or the Jetson address changed.
- Heartbeat shows `devices: {"pedal": false}`: pedal unplugged; the server retries every 2 s.
- No events but heartbeat OK: `ssh cell04-jetson` and check that the user is in group `input`; look at `server.log`.
- Port in use: `./deploy.sh --stop`, then `./deploy.sh`.
