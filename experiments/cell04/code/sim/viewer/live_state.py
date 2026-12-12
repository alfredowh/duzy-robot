#!/usr/bin/env python3
"""Write live.json (joints, TCP, mode, gripper) at 2 Hz from the cell: read-only state() and gripper_state() calls.

    set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
    ~/venvs/cell/bin/python live_state.py [--hz 2] [--out live.json]

Moves nothing. Tick "live" in the viewer to follow the real arm.
"""
import argparse, json, os, time
from pathlib import Path

from cell_api import Cell, CellError

ap = argparse.ArgumentParser()
ap.add_argument("--hz", type=float, default=2.0)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "live.json"))
a = ap.parse_args()
host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
if not host or not token:
    raise SystemExit("set CELL_HOST and CELL_TOKEN (set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a)")
cell = Cell(host, token, timeout_s=5)
out = Path(a.out)
while True:
    t0 = time.time()
    rec = {"time": t0, "ok": False}
    try:
        s = cell.state()
        rec.update(ok=True, joints=list(s["position"]), tcp_pose=list(s.get("tcp_pose", [])), mode=s.get("mode"))
        try:
            g = cell.gripper_state()
            w = g.get("width_m", g.get("width")) if isinstance(g, dict) else None
            if w is not None:
                rec["gripper_width_m"] = float(w)
        except CellError:
            pass
    except Exception as e:  # keep running, the viewer shows the error
        rec["error"] = str(e)
    tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
    time.sleep(max(0.0, 1.0 / a.hz - (time.time() - t0)))
