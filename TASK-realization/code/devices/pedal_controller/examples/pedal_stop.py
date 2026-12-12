#!/usr/bin/env python3
"""Prints STOP on the foot pedal or either SpaceMouse button (STOP only, no START). Default is dry: print only.

  python examples/pedal_stop.py                       # dry: prints STOP (dry)
  python examples/pedal_stop.py --duration 10         # end after 10 s (checks)
  python examples/pedal_stop.py --cell                # STOP calls cell.stop()
  python examples/pedal_stop.py --stop-on-link-loss   # a lost link counts as STOP
Needs CELL_HOST and CELL_TOKEN for --cell. --cell is for the operator only.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "spacemouse"))
from client import DEFAULT_HOST, DEFAULT_PORT, JetsonEventSource, LinkEvent  # noqa: E402
from start_stop import StartStopController  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--cell", action="store_true", help="really call cell.stop() on STOP")
    ap.add_argument("--stop-on-link-loss", action="store_true")
    ap.add_argument("--duration", type=float, default=0, help="seconds, 0 = until Ctrl-C")
    a = ap.parse_args()
    if a.cell:
        from cell_api import Cell
        cell = Cell(os.environ["CELL_HOST"], token=os.environ["CELL_TOKEN"])
        on_stop = lambda: (print("STOP"), cell.stop())
    else:
        on_stop = lambda: print("STOP (dry)")
    src = JetsonEventSource(a.host, a.port, stop_on_link_loss=a.stop_on_link_loss)
    src.subscribe(lambda ev: print(f"link {'UP' if ev.up else 'LOST'} ({ev.reason})", flush=True), kinds=(LinkEvent,))
    t_end = time.monotonic() + a.duration if a.duration else None
    with src, StartStopController(src, lambda: None, on_stop, 0, 1):
        print(f"running against {a.host}:{a.port}, Ctrl-C to end", flush=True)
        try:
            while src.running and (t_end is None or time.monotonic() < t_end):
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
    print(f"end: link_up={src.link_up} devices={src.devices}")


if __name__ == "__main__":
    main()
