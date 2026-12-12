#!/usr/bin/env python3
"""Prints START / STOP on SpaceMouse buttons. Default is dry: print only.

  python examples/spacemouse_start_stop.py                  # button 1 = START, button 2 = STOP (indices 0, 1)
  python examples/spacemouse_start_stop.py --cell           # on START call my_work(), on STOP call cell.stop()
Needs CELL_HOST and CELL_TOKEN in the environment for --cell (set -a; . ~/.config/forgis/cell.env; set +a).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from local_hid import LocalHidSource  # noqa: E402
from start_stop import StartStopController  # noqa: E402


def my_work():
    """Put your own start action here (a replay, the kitting loop...). It must be safe to interrupt."""
    print("my_work(): replace me")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="store_true", help="really call my_work() and cell.stop()")
    ap.add_argument("--start-button", type=int, default=0)
    ap.add_argument("--stop-button", type=int, default=1)
    a = ap.parse_args()
    if a.cell:
        from cell_api import Cell
        cell = Cell(os.environ["CELL_HOST"], token=os.environ["CELL_TOKEN"])
        on_start = lambda: (print("START"), my_work())
        on_stop = lambda: (print("STOP"), cell.stop())
    else:
        on_start = lambda: print("START (dry)")
        on_stop = lambda: print("STOP (dry)")
    with LocalHidSource() as src, StartStopController(src, on_start, on_stop, a.start_button, a.stop_button):
        print("running, Ctrl-C to end")
        try:
            while src.running:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        if src.error:
            raise SystemExit(f"reader stopped: {src.error}")


if __name__ == "__main__":
    main()
