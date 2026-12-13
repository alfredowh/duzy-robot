#!/usr/bin/env python3
"""Save cam1 + cam2 from BB's Jetson stream (http://127.0.0.1:8091/camN.jpg, last frame) plus the robot state, at standstill only.
No cell_api image() call (the gateway serialises grabs; see DESIGN.md). Usage: stills_stream.py <out dir> <tag>. Exit 3 if the arm moves."""
import json, os, pathlib, sys, time, urllib.request

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  # code/vision, appended (no shadowing)
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim)

STREAM = backend.stream_url()
out, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
c = backend.cell(timeout_s=10.0)
s = c.state()
if s.get("moving"):
    print("stills: the arm is moving, no grab"); sys.exit(3)
rec = {"tag": tag, "t": time.strftime("%H:%M:%S"), "mode": s["mode"], "tcp_pose": s["tcp_pose"], "position": s["position"],
       "gripper": {k: v for k, v in c.gripper_state().items() if isinstance(v, (int, float, bool)) and v == v}, "source": STREAM, "backend": backend.name()}
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stream_fresh  # noqa: E402  (a frame captured after the stop, not a stale one)
rec["frames"] = {}
for cam in ("cam1", "cam2"):
    (out / cam).mkdir(parents=True, exist_ok=True)
    data, meta = stream_fresh.fresh_jpeg(cam)
    (out / cam / f"{tag}.jpg").write_bytes(data)
    rec["frames"][cam] = meta
with open(out / "stills.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(f"stills {tag}: mode {s['mode']}, tcp mm {[round(v * 1000, 1) for v in s['tcp_pose'][:3]]}, width {rec['gripper'].get('width')}")
