#!/usr/bin/env python3
"""Print every change of what the cell exposes about input devices and IO (read-only, moves nothing).

    set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
    ~/venvs/cell/bin/python watch_inputs.py [--hz 5]

Watches cell.jog_status() (device, mode, speed, warnings, refused) and state() digital_in / digital_out / mode,
and prints a timestamped line whenever something changes (e.g. a controller plugged in, a mode button pressed,
a button wired to the robot's digital input).
"""
import argparse, json, os, sys, time

from cell_api import Cell, CellError


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--hz", type=float, default=5.0); a = ap.parse_args()
    cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], timeout_s=8)
    last = None
    print("watching jog_status + digital IO; Ctrl-C stops", flush=True)
    try:
        while True:
            t0 = time.time()
            try:
                j = cell.jog_status(); s = cell.state()
                now = {"jog": {k: j.get(k) for k in ("on", "device", "mode", "speed", "warnings", "refused")},
                       "digital_in": s.get("digital_in"), "digital_out": s.get("digital_out"), "mode": s.get("mode")}
            except CellError as e:
                now = {"error": str(e)}
            if now != last:
                print(time.strftime("%H:%M:%S"), json.dumps(now), flush=True); last = now
            time.sleep(max(0.0, 1.0 / a.hz - (time.time() - t0)))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
