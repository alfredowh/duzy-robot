#!/usr/bin/env python3
"""Straight vertical move of the TCP by DZ metres at low speed (guarded, monitored by first_plug.FirstPlug.move_l).
Used after the put-back release so the open fingers leave the plug standing (2026-12-13: a fast joint move after opening
dragged the plug out of the holder). Usage: lift_rel.py 0.04 [--speed 0.01]"""
import argparse, os, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import first_plug as fp  # noqa: E402
from cell_api import Cell  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("dz", type=float); ap.add_argument("--speed", type=float, default=0.01)
a = ap.parse_args()
if not (0 < abs(a.dz) <= 0.10 and 0 < a.speed <= 0.02):
    sys.exit("refused: |dz| <= 0.10 m, speed <= 0.02 m/s")
c = Cell(os.environ.get("CELL_HOST", "192.168.252.29"), os.environ["CELL_TOKEN"], timeout_s=10.0)
s = c.state()
if s["mode"] != "ready":
    sys.exit(f"not ready: {s['mode']}")
tcp = list(s["tcp_pose"]); target = tcp[:2] + [tcp[2] + a.dz] + tcp[3:]
p = fp.FirstPlug(fp.parse(["--live"]), cell=c, out=None)
p.guard_report = None
st = p.move_l(f"vertical {a.dz * 1000:+.0f} mm", target, a.speed, tcp, "look")
print(f"lift_rel: z {tcp[2] * 1000:.1f} -> {st['tcp_pose'][2] * 1000:.1f} mm, mode {st['mode']}")
