#!/usr/bin/env python3
"""Interim pedal/SpaceMouse STOP for tests (KIT-ADR-005): streams button events from the cell 04 Jetson over SSH
and calls cell.stop() on every press of the pedal (KEY_B) or a SpaceMouse button (BTN_0/BTN_1).

    set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
    ~/venvs/cell/bin/python pedal_stop_watch.py [--dry]

Logs each press, the time of the stop call and how long cell.stop() took. Not a safety-rated stop: the cell's
emergency stop stays the safety device. Replaced later by code/devices/pedal_controller.
"""
import argparse, os, subprocess, sys, time

from cell_api import Cell

PROBE = "/tmp/team04_footswitch_probe.py"


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], timeout_s=5)
    p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "cell04-jetson", f"python3 -u {PROBE} 3600"],
                         stdout=subprocess.PIPE, text=True, bufsize=1)
    print("pedal STOP watch running (Ctrl-C ends)", "DRY" if a.dry else "LIVE", flush=True)
    try:
        for line in p.stdout:
            line = line.strip()
            print(line, flush=True)
            if line.endswith(" down") and ("KEY_B" in line or "BTN_0" in line or "BTN_1" in line):
                t0 = time.time()
                if a.dry:
                    print(f"{time.strftime('%H:%M:%S')} STOP (dry)", flush=True)
                else:
                    try:
                        r = cell.stop()
                        print(f"{time.strftime('%H:%M:%S')} STOP sent: {r!r} in {1000 * (time.time() - t0):.0f} ms", flush=True)
                    except Exception as e:
                        print(f"{time.strftime('%H:%M:%S')} STOP FAILED: {e}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        p.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
