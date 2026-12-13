#!/usr/bin/env python3
"""Clearance report of a sim program: minimum distance from the gripper (WSG50 housing box + both jaws) to the NIC card and
bracket (Port A), the SC adapter (Port B), the task board and the holders, per sample. Renderer-free (usd-core, ~/venvs/sim).

Geometry: the composed scene code/sim/brev/cell04_base.usda (Michal's cable_cell.usda + our sim base pose). Objects are
the vertices of their meshes in world; the gripper is three oriented boxes: the housing collider (build_cell.py) and the
bounding box of each jaw mesh in its own frame, placed with the nominal FK of the program's joints (the same pose the sim
renders). Distance = point-to-box distance (negative = a vertex inside the box). Box hulls are conservative: the real fingers
are thinner than their boxes, so real clearance is >= the number reported. The carried plug and the cable are not checked
(the plug has to touch Port A).

    ~/venvs/sim/bin/python code/sim/brev/clearance.py code/sim/brev/programs/run5_side.json --out RUN_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]
sys.path.insert(0, str(TASK / "code/sim/world"))
from world import World, fk_flange, make_T  # noqa: E402

GROUPS = {
    "NIC (Port A card + bracket + holder)": "/World/Station/Baseplate/PortA_NIC",
    "SC adapter (Port B)": "/World/Station/Baseplate/PortB_SC",
    "SFP holder": "/World/Station/Baseplate/SFPPark",
    "SC holder": "/World/Station/Baseplate/SCPark",
    "task board": "/World/Station/Baseplate/taskboard_3_rail_version",
}
HOUSING_OFFSET = np.array([0.0, 0.0, 0.024 + 0.0725])
TOOL = R.from_euler("x", 180, degrees=True).as_matrix()
CASE = (np.array([0, 0, 0.036]), np.array([0.145, 0.049, 0.072]) / 2)
# carried SFP plug: one box over shell, latch and boots in the plug Geometry frame (build_scene.py, mm): long axis local Y,
# tip at -23.5, boots end at +51; grip point (0, 25, 0)
PLUG_GEOM = "/World/Station/Baseplate/ParkedSFP/Geometry"
PLUG_BOX = (np.array([0, 13.75, 0]) / 1000, np.array([7.4, 37.25, 5.9]) / 1000)


def world_points(stage, root):
    xc = UsdGeom.XformCache()
    pts = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.IsA(UsdGeom.Mesh):
            v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(v):
                M = np.array(xc.GetLocalToWorldTransform(p)).T
                pts.append((M @ np.c_[v, np.ones(len(v))].T)[:3].T)
    return np.vstack(pts) if pts else np.zeros((0, 3))


def jaw_box(stage, label):
    xc = UsdGeom.XformCache()
    jaw = stage.GetPrimAtPath(f"/World/Cell/UF850/{label}Jaw")
    Mj = np.linalg.inv(np.array(xc.GetLocalToWorldTransform(jaw)).T)
    pts = world_points(stage, f"/World/Cell/UF850/{label}Jaw/Geometry")
    local = (Mj @ np.c_[pts, np.ones(len(pts))].T)[:3].T
    lo, hi = local.min(0), local.max(0)
    return (lo + hi) / 2, (hi - lo) / 2


def box_dist(P, T_box, center, half):
    """Distance from points P (N x 3, world) to an oriented box (pose T_box, centre/half extents in its frame)."""
    L = (np.linalg.inv(T_box) @ np.c_[P, np.ones(len(P))].T)[:3].T - center
    q = np.abs(L) - half
    out = np.linalg.norm(np.maximum(q, 0), axis=1)
    inside = np.minimum(q.max(1), 0)
    return out + inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("--scene", default=str(HERE / "cell04_base.usda"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    stage = Usd.Stage.Open(a.scene)
    w = World.load()
    sb = w.data["robot"]["sim_base_in_board"]
    T_world_base = make_T(sb["xyz"], sb["quat_xyzw"])
    objs = {k: world_points(stage, v) for k, v in GROUPS.items()}
    objs = {k: v[:: max(1, len(v) // 20000)] for k, v in objs.items() if len(v)}
    jaws = {lab: jaw_box(stage, lab) for lab in ("Left", "Right")}
    prog = json.load(open(a.program))
    # the plug in the gripper: its parked pose in the model, moved to the REAL holder (fit_world: shift vs Michal), taken
    # rigidly with the TCP from the grasp (first close to < 20 mm) to the release (opening above 20 mm)
    xc = UsdGeom.XformCache()
    Mg = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(PLUG_GEOM))).T
    Mg[:3, :3] /= np.linalg.norm(Mg[:3, :3], axis=0)
    shift = np.r_[np.array(w.T("board", "holder_sfp")[:2, 3]) - np.array([-0.0443, -0.0525]), 0.0]
    Mg[:3, 3] += shift
    T_tcp_plug, carrying = None, False
    rows = []
    for s in prog["samples"]:
        F = T_world_base @ fk_flange(s["joints_rad"])
        H = np.eye(4)
        H[:3, :3] = F[:3, :3] @ TOOL
        H[:3, 3] = (F @ np.r_[HOUSING_OFFSET, 1])[:3]
        half = float(np.clip(s["gripper_width_m"], 0, 0.11)) / 2
        boxes = {"housing": (H, *CASE)}
        for lab, sign in (("Left", -1), ("Right", 1)):
            J = H @ make_T((sign * half, 0, 0))
            boxes[f"jaw{lab}"] = (J, *jaws[lab])
        T_tcp = T_world_base @ fk_flange(s["joints_rad"]) @ w.tcp_offset
        wd = float(s["gripper_width_m"])
        if not carrying and wd < 0.02 and T_tcp_plug is None:
            T_tcp_plug, carrying = np.linalg.inv(T_tcp) @ Mg, True
        elif carrying and wd > 0.02:
            carrying = False
        if carrying:
            boxes["plug"] = (T_tcp @ T_tcp_plug, *PLUG_BOX)
        d = {}
        for name, P in objs.items():
            best = (1e9, "")
            for bn, (T, c, h) in boxes.items():
                m = float(box_dist(P, T, c, h).min())
                if m < best[0]:
                    best = (m, bn)
            d[name] = best
        rows.append({"k": s["k"], "label": s.get("label", ""), "carrying_plug": carrying, "min_mm": {n: round(v[0] * 1000, 1) for n, v in d.items()},
                     "closest_part": {n: v[1] for n, v in d.items()}})
    # summary
    summ = {}
    for n in objs:
        r = min(rows, key=lambda x: x["min_mm"][n])
        summ[n] = {"min_mm": r["min_mm"][n], "at_k": r["k"], "label": r["label"], "gripper_part": r["closest_part"][n],
                   "contacts": sum(1 for x in rows if x["min_mm"][n] < 0)}
    side = [x for x in rows if any(t in x["label"] for t in ("side_", "lin_pre_insert"))]
    near = [x for x in rows if any(t in x["label"] for t in ("lin_pre_insert", "lin_at_port2", "insert"))]
    first_nic_contact = next((x for x in rows if x["min_mm"][list(GROUPS)[0]] < 0), None)
    nic = list(GROUPS)[0]
    transfer = [x for x in rows if x["carrying_plug"] and not any(t in x["label"] for t in ("lin_at_port2", "insert", "press", "release"))]
    tr_min = min(transfer, key=lambda x: x["min_mm"][nic]) if transfer else None
    rep = {"program": prog["name"], "samples": len(rows), "scene": a.scene, "method": __doc__.split("\n\n")[1].replace("\n", " "),
           "per_object": summ,
           "side_approach_min_mm_to_NIC": min((x["min_mm"][list(GROUPS)[0]] for x in side), default=None),
           "near_port_a_min_mm_to_NIC": min((x["min_mm"][list(GROUPS)[0]] for x in near), default=None),
           "first_NIC_contact": first_nic_contact,
           "transfer_with_plug_min_mm_to_NIC": None if tr_min is None else
           {"min_mm": tr_min["min_mm"][nic], "k": tr_min["k"], "label": tr_min["label"], "part": tr_min["closest_part"][nic]}}
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        json.dump(rep, open(Path(a.out) / f"{prog['name']}_clearance.json", "w"), indent=1)
        json.dump(rows, open(Path(a.out) / f"{prog['name']}_clearance_per_sample.json", "w"))
    print(json.dumps({k: rep[k] for k in ("per_object", "side_approach_min_mm_to_NIC", "near_port_a_min_mm_to_NIC",
                                          "transfer_with_plug_min_mm_to_NIC")}, indent=1))
    if first_nic_contact:
        print("first NIC contact:", first_nic_contact["k"], first_nic_contact["label"], first_nic_contact["min_mm"])


if __name__ == "__main__":
    main()
