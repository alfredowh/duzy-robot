#!/usr/bin/env python3
"""Check the board-corner touch program (code/cell/tools/touch_board_corners.py) in the sim geometry, renderer-free.

The program's motions (from the real arm's current joints: via up, transfer, 100 / 30 / 15 mm above, steps down to the floor,
back up) become a joint path with SimCell's IK (nominal FK anchored to the taught poses, as SimCell runs it). That path then
gets checked for:
  - joint limits;
  - J5 distance from 0 (wrist singularity) and the largest joint step between samples (no wrist flips);
  - clearance of the gripper (housing + open jaws, box hulls) to the NIC, the SC adapter, both holders, both PARKED PLUGS (SFP at
    the real holder) and the board (the corner itself is the target: board contact below the floor is expected and excluded).
Writes code/sim/brev/programs/touch_near_corners.json (for a rendered replay) and RUN_DIR/touch_path_check.json.

    ~/venvs/sim/bin/python code/sim/brev/check_touch_path.py RUN_DIR [touch_board_corners.py args, e.g. --gripper-width 0.1]
"""
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
from pxr import Usd
from scipy.spatial.transform import Rotation as R, Slerp

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]
sys.modules.setdefault("zmq", types.ModuleType("zmq"))
sys.path.insert(0, str(TASK / "code/sim/world"))
sys.path.insert(0, str(HERE))
_src = (HERE / "simcell_gateway.py").read_text().split("class Refused")[0]
SC = {"__file__": str(HERE / "simcell_gateway.py")}
exec(_src.replace("args = ap.parse_args()", "args = ap.parse_args([])"), SC)  # IK, FK, anchoring, limits of SimCell
import clearance as CL  # noqa: E402
from world import World, fk_flange, make_T  # noqa: E402

out_dir = Path(sys.argv[1])
real_state = out_dir / "real_state.json"
if not real_state.exists():
    real_state = TASK / "_tasks/2026-12-12-c03-kitting/07-sim/part-1/runs/2026-12-13-06-sim-vs-real-cameras/real_state.json"
P = json.loads(subprocess.run([sys.executable, str(TASK / "code/cell/tools/touch_board_corners.py")] + sys.argv[2:],
                              capture_output=True, text=True, check=True).stdout)
HALF = float(P.get("gripper_width_m", 0.0)) / 2
q = np.array(json.load(open(real_state))["position"][:6])
samples, labels = [], []


def line_to(pose, q, step, label):
    C = SC["corr"](q)
    T1 = np.linalg.inv(C) @ SC["T7"](pose)
    T0 = SC["tcp_of"](q)
    n = max(2, int(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) / step))
    sl = Slerp([0, 1], R.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))
    for s in np.linspace(0, 1, n)[1:]:
        T = np.eye(4)
        T[:3, :3] = sl([s]).as_matrix()[0]
        T[:3, 3] = T0[:3, 3] + s * (T1[:3, 3] - T0[:3, 3])
        q, ep, er = SC["ik"](T, q)
        if ep > 1e-3 or er > 0.01:
            raise SystemExit(f"IK failed on '{label}' ({ep * 1000:.2f} mm)")
        samples.append(q.copy())
        labels.append(label)
    return q


for name, e in P["corners"].items():
    if e["status"] != "planned":
        continue
    wp0 = e["waypoints"][0]["pose"]
    cur = SC["tcp_rep"](q)[:3, 3]
    via = [*cur[:2], max(cur[2], wp0[2] + 0.15), *wp0[3:]]
    q = line_to(via, q, 0.01, f"{name} via up")
    q = line_to([*wp0[:2], via[2], *wp0[3:]], q, 0.01, f"{name} transfer")
    for wp in e["waypoints"]:
        q = line_to(wp["pose"], q, 0.002, wp["name"])
    q = line_to([*wp0[:2], e["floor_z_m"], *wp0[3:]], q, 0.001, f"{name} steps to floor")
    q = line_to([*wp0[:2], e["waypoints"][1]["pose"][2], *wp0[3:]], q, 0.002, f"{name} back to 30 mm")
S = np.array(samples)
lim = SC["LIM"]
within = bool(np.all((S >= lim[:, 0]) & (S <= lim[:, 1])))
j5 = np.degrees(np.abs(S[:, 4]))
dstep = np.degrees(np.abs(np.diff(S, axis=0))).max(axis=1) if len(S) > 1 else np.zeros(1)

# clearance in the sim scene (sim base), plugs parked, SFP plug at the real holder
stage = Usd.Stage.Open(str(HERE / "cell04_base.usda"))
w = World.load()
sb = w.data["robot"]["sim_base_in_board"]
T_wb = make_T(sb["xyz"], sb["quat_xyzw"])
shift = np.r_[np.array(w.T("board", "holder_sfp")[:2, 3]) - np.array([-0.0443, -0.0525]), 0.0]
groups = dict(CL.GROUPS)
groups["parked SFP plug"] = "/World/Station/Baseplate/ParkedSFP"
groups["parked SC plug"] = "/World/Station/Baseplate/ParkedSC"
objs = {}
for k, v in groups.items():
    pts = CL.world_points(stage, v)
    if k in ("SFP holder", "parked SFP plug"):
        pts = pts + shift
    objs[k] = pts[:: max(1, len(pts) // 20000)]
jaws = {lab: CL.jaw_box(stage, lab) for lab in ("Left", "Right")}
mins = {k: (1e9, None) for k in objs}
for i, (qq, lab) in enumerate(zip(S, labels)):
    F = T_wb @ fk_flange(qq)
    Hm = np.eye(4)
    Hm[:3, :3] = F[:3, :3] @ CL.TOOL
    Hm[:3, 3] = (F @ np.r_[CL.HOUSING_OFFSET, 1])[:3]
    boxes = [(Hm, *CL.CASE)] + [(Hm @ make_T((sg * HALF, 0, 0)), *jaws[l]) for l, sg in (("Left", -1), ("Right", 1))]
    for k, Pp in objs.items():
        if k == "task board" and "floor" in lab:
            continue  # touching the corner is the purpose
        m = min(float(CL.box_dist(Pp, *b).min()) for b in boxes)
        if m < mins[k][0]:
            mins[k] = (m, f"{i} {lab}")
rep = {"program": "touch_board_corners (planned corners)", "gripper_width_m": 2 * HALF, "samples": len(S), "joint_limits_ok": within,
       "min_abs_J5_deg": round(float(j5.min()), 1), "max_joint_step_deg": round(float(dstep.max()), 2),
       "min_clearance_mm": {k: {"mm": round(v[0] * 1000, 1), "at": v[1]} for k, v in mins.items()},
       "corners": {n: e["status"] for n, e in P["corners"].items()}}
prog = {"name": "touch_near_corners", "rate_hz": 10.0,
        "samples": [{"k": i, "joints_rad": [float(x) for x in s], "gripper_width_m": 2 * HALF, "label": l} for i, (s, l) in
                    enumerate(zip(S, labels))]}
json.dump(prog, open(HERE / "programs/touch_near_corners.json", "w"))
out_dir.mkdir(parents=True, exist_ok=True)
json.dump(rep, open(out_dir / "touch_path_check.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
