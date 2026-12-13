#!/usr/bin/env python3
"""Grab cam1 + cam2 + state + gripper ONCE, only when the arm stands still (no image() during motion: it made the arm
stutter every 2-3 s on 2026-12-12 22:31). Usage: stills.py <out dir> <tag>. Exit 3 if the arm is moving or not ready."""
import json, os, pathlib, sys, time
from cell_api import Cell

out, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
c = Cell(os.environ.get("CELL_HOST", "192.168.252.29"), os.environ["CELL_TOKEN"], timeout_s=10.0)
s = c.state()
if s.get("moving"):
    print("stills: the arm is moving, no grab"); sys.exit(3)
out.mkdir(parents=True, exist_ok=True)
rec = {"tag": tag, "t": time.strftime("%H:%M:%S"), "mode": s["mode"], "tcp_pose": s["tcp_pose"], "position": s["position"],
       "gripper": {k: v for k, v in c.gripper_state().items() if isinstance(v, (int, float, bool)) and v == v}}
for cam in ("cam1", "cam2"):  # one folder per camera (BB 2026-12-12 22:45)
    (out / cam).mkdir(parents=True, exist_ok=True)
    (out / cam / f"{tag}.jpg").write_bytes(c.image(cam))
with open(out / "stills.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(f"stills {tag}: mode {s['mode']}, tcp mm {[round(v * 1000, 1) for v in s['tcp_pose'][:3]]}, width {rec['gripper'].get('width')}")
