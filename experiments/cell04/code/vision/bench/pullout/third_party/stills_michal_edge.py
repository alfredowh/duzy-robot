"""Run the michal_edge adapter on the real cam1 stills and print the spread (the plug did not move between them).
    python stills_michal_edge.py [--mode full|fixed] [--ref nominal|first] [--overlay DIR] [--names r1_0_start,r1_0b_approach1,...] [--runs RUN ...]
"""
import argparse
import json
import pathlib
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapters"))
sys.path.insert(0, str(HERE.parent))
import michal_edge as me  # noqa: E402

RUNS = "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="window")
ap.add_argument("--part", default="SFP")
ap.add_argument("--gate", type=float, default=40.0)
ap.add_argument("--min-support", type=float, default=0.3)
ap.add_argument("--overlay")
ap.add_argument("--runs", nargs="*", default=["2026-12-12-repeat-pull-2239", "2026-12-12-repeat-pull-2234"])
ap.add_argument("--names", default="0_start,0b_approach1,2_put_back")
ap.add_argument("--root", default="TASK-realization")
ap.add_argument("--json")
a = ap.parse_args()

m = me.MichalEdge()
ctx = SimpleNamespace(options={"mode": a.mode, "part": a.part, "gate_mm": a.gate, "min_holder": a.min_support, "min_plug": a.min_support}, workdir=str(me.TASK / "local-only" / "cache"), calibration=[], log=print, notes=[])
m.setup(ctx)
rows = []
for run in a.runs:
    for rr in ("r1", "r2"):
        for n in a.names.split(","):
            f = pathlib.Path(a.root) / RUNS / run / "cam1" / f"{rr}_{n}.jpg"
            if not f.exists():
                continue
            img = cv2.imread(str(f))
            s = SimpleNamespace(cam1=img)
            t = time.perf_counter()
            try:
                ans = m.estimate(s)
                err = None
            except Exception as e:  # noqa: BLE001
                ans, err = None, f"{type(e).__name__}: {e}"
            dt = time.perf_counter() - t
            row = {"run": run, "frame": f"{rr}_{n}", "seconds": dt, "error": err, "answer": ans}
            if ans:
                H, M = m.last["holder"], m.last["plug"]
                row["holder_board_mm_yaw"] = [float(H[0, 3] * 1000), float(H[1, 3] * 1000), float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))]
                row["plug_board_mm"] = [float(v * 1000) for v in M[:3, 3]]
                row["plug_yaw_deg"] = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                row["scores"] = m.last["scores"]
                if a.overlay:
                    out = img.copy()
                    for T, pts, col in ((H, m.cad.holder, (0, 255, 0)), (M, m.cad.plug, (0, 0, 255))):
                        uv = m.mp.project(m.P, m.mp.transform(T, pts))
                        for u, v in uv.astype(int):
                            cv2.circle(out, (u, v), 1, col, -1)
                    pathlib.Path(a.overlay).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(pathlib.Path(a.overlay) / f"{run[-4:]}_{rr}_{n}.jpg"), out)
            rows.append(row)
            print(json.dumps(row), flush=True)
ok = [r for r in rows if r["answer"]]
print(f"\n{len(ok)}/{len(rows)} frames answered; mean time {np.mean([r['seconds'] for r in rows]):.2f} s")
if ok:
    for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg"):
        v = np.array([r["answer"][k] for r in ok])
        print(f"{k:9s} mean {v.mean():8.3f}  std {v.std():6.3f}  range {v.min():8.3f} .. {v.max():8.3f}")
if a.json:
    pathlib.Path(a.json).write_text(json.dumps(rows, indent=1))
