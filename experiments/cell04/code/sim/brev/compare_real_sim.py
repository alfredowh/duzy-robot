#!/usr/bin/env python3
"""Real vs sim cameras at the same arm pose (KIT-ADR-015 am.3): side-by-side, overlay and pixel offsets.

Inputs in RUN_DIR: real_cam1.jpg, real_cam2.jpg (Jetson stream, read only) and real_state.json (cell_api state(), read only).
The sim arm is set to the same joints through SimCell (token sim-world-test, lease released at the end), both sim cameras are
fetched, and:
  - cam1: board corners measured in BOTH images by line fits (code/sim/brev/board_corners.py) -> offsets in px;
  - cam1 + cam2: model points (board corners, holders, ports) projected with the calibrated model -> drawn on real and sim;
  - side-by-side and 50/50 overlay images, offsets.json.

    ~/venvs/cell/bin/python code/sim/brev/compare_real_sim.py RUN_DIR
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import zmq
from cell_api import Cell

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from board_corners import board_corners  # noqa: E402

D = Path(sys.argv[1])
real_state = json.load(open(D / "real_state.json"))
c = Cell("127.0.0.1", "sim-world-test", port=5561)
c.recover()
c.enable(True)
c.gripper_move(float(min(0.11, max(0.0, real_state.get("gripper_width") or 0.1))), 20)
c.move_j(real_state["position"][:6], speed=0.8)
time.sleep(1.5)
for cam in ("cam1", "cam2"):
    (D / f"sim_{cam}.jpg").write_bytes(urllib.request.urlopen(f"http://127.0.0.1:8092/{cam}.jpg", timeout=5).read())
s = zmq.Context.instance().socket(zmq.REQ)
s.connect("tcp://127.0.0.1:5561")
s.send(json.dumps({"token": "sim-world-test", "command": "lease_release", "args": {}}).encode())
print("lease:", s.recv_multipart()[0].decode())

out = {"real_joints_rad": real_state["position"][:6], "real_mode": real_state.get("mode")}
WIN = {"near": ("h", range(480, 740, 3), (170, 210), -1), "far": ("h", range(530, 740, 3), (535, 575), +1),
       "x_pos": ("v", range(260, 530, 3), (440, 485), -1), "x_neg": ("v", range(260, 530, 3), (735, 805), +1)}
r1, s1 = cv2.imread(str(D / "real_cam1.jpg")), cv2.imread(str(D / "sim_cam1.jpg"))
names = {(-0.10625, -0.125, 0.012): "near/NIC-side corner", (0.10625, -0.125, 0.012): "near/SC-side corner",
         (0.10625, 0.125, 0.012): "far/SC-side corner", (-0.10625, 0.125, 0.012): "far/NIC-side corner"}
Cr, fr = board_corners(r1, WIN)
try:
    Cs, fs = board_corners(s1, WIN)
    off = {names[k]: [round(float(v), 1) for v in (Cs[k] - Cr[k])] for k in Cr}
    out["cam1_board_corner_offsets_px_sim_minus_real"] = off
    out["cam1_board_corner_offset_norm_px"] = {k: round(float(np.hypot(*v)), 1) for k, v in off.items()}
except Exception as e:  # noqa: BLE001
    out["cam1_sim_corner_fit_error"] = str(e)
    Cs = {}
vis_r, vis_s = r1.copy(), s1.copy()
for k, v in Cr.items():
    cv2.circle(vis_r, tuple(int(x) for x in v), 7, (0, 0, 255), 2)
    cv2.circle(vis_s, tuple(int(x) for x in v), 7, (0, 0, 255), 2)  # real corner drawn on the sim image too
for k, v in Cs.items():
    cv2.drawMarker(vis_s, tuple(int(x) for x in v), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
cv2.putText(vis_r, "REAL cam1 (red: board corners)", (10, 25), 0, 0.7, (0, 0, 255), 2)
cv2.putText(vis_s, "SIM cam1 (green: sim corners, red: real corners)", (10, 25), 0, 0.7, (0, 255, 0), 2)
cv2.imwrite(str(D / "cam1_side_by_side.jpg"), np.hstack([vis_r, vis_s]))
cv2.imwrite(str(D / "cam1_overlay.jpg"), cv2.addWeighted(r1, 0.5, s1, 0.5, 0))
r2, s2 = cv2.imread(str(D / "real_cam2.jpg")), cv2.imread(str(D / "sim_cam2.jpg"))
cv2.putText(r2, "REAL cam2", (10, 25), 0, 0.8, (0, 0, 255), 2)
cv2.putText(s2, "SIM cam2", (10, 25), 0, 0.8, (0, 255, 0), 2)
cv2.imwrite(str(D / "cam2_side_by_side.jpg"), np.hstack([r2, s2]))
cv2.imwrite(str(D / "cam2_overlay.jpg"), cv2.addWeighted(cv2.imread(str(D / "real_cam2.jpg")), 0.5, cv2.imread(str(D / "sim_cam2.jpg")), 0.5, 0))
out["cam1_edge_fit_residual_px"] = {"real": fr}
json.dump(out, open(D / "offsets.json", "w"), indent=1)
print(json.dumps(out, indent=1))
