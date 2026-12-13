"""Run the m3t adapter on the real cam2 stills at approach1 and print the spread (the plug did not move between the upright-plug frames).
    python stills_m3t.py --ssh vision-servo-l40s [--init-tilts 0,-20,20] [--keep DIR] [--json FILE]"""
import argparse
import json
import pathlib
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapters"))
sys.path.insert(0, str(HERE.parent))
import m3t  # noqa: E402

RUNS = "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"
ap = argparse.ArgumentParser()
ap.add_argument("--ssh")
ap.add_argument("--init-tilts", default="0")
ap.add_argument("--init-shift", default="0,0,0")
ap.add_argument("--repeat", default="6")
ap.add_argument("--runs", nargs="*", default=["2026-12-12-repeat-pull-2239", "2026-12-12-repeat-pull-2234"])
ap.add_argument("--names", default="0b_approach1")
ap.add_argument("--root", default="TASK-realization")
ap.add_argument("--keep")
ap.add_argument("--json")
a = ap.parse_args()

m = m3t.M3T()
ctx = SimpleNamespace(options={"ssh": a.ssh, "init_tilts": a.init_tilts, "init_shift_mm": a.init_shift, "repeat": a.repeat, "keep": a.keep}, workdir=None, calibration=[], log=print, notes=[])
m.setup(ctx)
print("\n".join(ctx.notes))
rows = []
for run in a.runs:
    for rr in ("r1", "r2"):
        for n in a.names.split(","):
            f = pathlib.Path(a.root) / RUNS / run / "cam2" / f"{rr}_{n}.jpg"
            if not f.exists():
                continue
            s = SimpleNamespace(cam2=cv2.imread(str(f)), intrinsics=None)
            t = time.perf_counter()
            try:
                ans, err = m.estimate(s), None
            except Exception as e:  # noqa: BLE001
                ans, err = None, f"{type(e).__name__}: {e}"
            row = {"run": run, "frame": f"{rr}_{n}", "seconds": time.perf_counter() - t, "error": err, "answer": ans}
            if ans:
                row.update({k: m.last[k] for k in ("moved_mm", "moved_deg", "sig_t_mm", "sig_r_deg", "tilt")})
                row["T_cam_plug_mm"] = (m.last["T_cam_plug"][:3, 3] * 1000).round(2).tolist()
            rows.append(row)
            print(json.dumps(row), flush=True)
ok = [r for r in rows if r["answer"]]
print(f"\n{len(ok)}/{len(rows)} frames answered; mean time {np.mean([r['seconds'] for r in rows]):.2f} s")
for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg"):
    if ok:
        v = np.array([r["answer"][k] for r in ok])
        print(f"{k:9s} mean {v.mean():8.3f}  std {v.std():6.3f}  range {v.min():8.3f} .. {v.max():8.3f}")
if a.json:
    pathlib.Path(a.json).write_text(json.dumps(rows, indent=1))
