#!/usr/bin/env python3
"""Save cam1 + cam2 from BB's Jetson stream (http://127.0.0.1:8091/camN.jpg, last frame) plus the robot state, at standstill only.
No cell_api image() call (the gateway serialises grabs; see DESIGN.md). Usage: stills_stream.py <out dir> <tag>. Exit 3 if the arm moves."""
import json, os, pathlib, sys, time, urllib.request
from cell_api import Cell

STREAM = os.environ.get("CAM_STREAM", "http://127.0.0.1:8091")
out, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
c = Cell(os.environ.get("CELL_HOST", "192.168.252.29"), os.environ["CELL_TOKEN"], timeout_s=10.0)
s = c.state()
if s.get("moving"):
    print("stills: the arm is moving, no grab"); sys.exit(3)
rec = {"tag": tag, "t": time.strftime("%H:%M:%S"), "mode": s["mode"], "tcp_pose": s["tcp_pose"], "position": s["position"],
       "gripper": {k: v for k, v in c.gripper_state().items() if isinstance(v, (int, float, bool)) and v == v}, "source": STREAM}
for cam in ("cam1", "cam2"):
    (out / cam).mkdir(parents=True, exist_ok=True)
    (out / cam / f"{tag}.jpg").write_bytes(urllib.request.urlopen(f"{STREAM}/{cam}.jpg", timeout=5).read())
with open(out / "stills.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(f"stills {tag}: mode {s['mode']}, tcp mm {[round(v * 1000, 1) for v in s['tcp_pose'][:3]]}, width {rec['gripper'].get('width')}")
