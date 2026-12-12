"""Rehearse a planned pick in the twin, sim only: SimCell plays pick_plan's trajectory (its mirror moves the Isaac Sim
twin's arm over UDP), the gripper opens and closes at the plan's events, and a twin frame is saved at the end of every
segment. Never touches the real cell.

    ~/isaac-sim-6.0.0/python.sh isaac_twin.py            # the twin, in another terminal (UDP 5570, frames on :8080)
    uv run python rehearse_pick_twin.py sc --speedup 2    # or sfp

Not yet: the plug following the gripper in the twin (it stays in its holder here).
"""

from __future__ import annotations

import argparse
import threading
import time
import urllib.request
from pathlib import Path

from pick_plan import plan
from sim_cell import ROOT, SimCell, home
from trajectory import play

OUT = ROOT / "local-only/twin/pick/frames"
FRAME_URL = "http://127.0.0.1:8080/frame.jpg"


def grab(name: str) -> str:
    try:
        data = urllib.request.urlopen(FRAME_URL, timeout=2).read()
    except OSError as e:
        return f"no frame ({e})"
    path = OUT / f"{name}.jpg"
    path.write_bytes(data)
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("connector", choices=["sfp", "sc"])
    ap.add_argument("--speedup", type=float, default=1.0, help="sim only: play the plan this many times faster")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    q0 = home()
    traj, events, segments = plan(args.connector, q0)
    k = 1.0 / args.speedup
    traj = [(t * k, q) for t, q in traj]
    events = [{**e, "t": e["t"] * k} for e in events]
    segments = [{**s, "t0": s["t0"] * k, "t1": s["t1"] * k} for s in segments]
    print(f"{args.connector}: {traj[-1][0]:.1f} s at {args.speedup}x, {len(segments)} segments, {len(events)} gripper events")

    cell = SimCell(start=q0)
    began: list[float] = []

    def side_jobs() -> None:  # the gripper at its events, a frame at each segment's end
        while not began:
            time.sleep(0.01)
        jobs = sorted([(e["t"], "grip", e) for e in events] + [(s["t1"], "frame", s) for s in segments],
                      key=lambda j: j[0])
        for n, (t, kind, item) in enumerate(jobs):
            time.sleep(max(0.0, began[0] + t - time.monotonic()))
            if kind == "grip":
                width = item.get("width", 0.1)
                print(f"  t={t:5.1f} s gripper {item.get('cmd', 'move')} -> {width * 1000:.1f} mm")
                threading.Thread(target=cell.gripper_move, args=(width, item.get("force", 20.0)), daemon=True).start()
            else:
                name = f"{args.connector}_{n:02d}_" + item["name"].split(" (")[0].replace(" ", "-").replace(">", "")[:40]
                print(f"  t={t:5.1f} s {item['name']}: {grab(name)}")

    threading.Thread(target=side_jobs, daemon=True).start()
    log, outcome = play(cell, traj, on_start=began.append)
    time.sleep(0.5)
    print("rehearsal:", outcome, "| final frame:", grab(f"{args.connector}_99_end"))
    cell.close()


if __name__ == "__main__":
    main()
