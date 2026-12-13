#!/usr/bin/env python3
"""Place the task board (and cam1) in cell04_world.yaml for the station as it is NOW (KIT-ADR-015 am.3, 2026-12-13).

Inputs: the cam1 eye-to-hand calibration of the re-mounted cam1 (configs/calibration/cell04_cam1_20261213-0539.json, 49 views,
~4 mm / 1.3 deg), a live cam1 frame (board corners by edge-line fits, code/sim/brev/board_corners.py), the table plane
(z fixed, measured), and optionally a TCP datum: TCP above the SFP holder's grip point, placed by BB in freedrive.
Fit: board flat on the table, free x, y, yaw; minimises the corner reprojection (calibrated K, D at 960x600) plus the datum
(weight 1/5 mm). Writes: frames.board (x, y, yaw) (cam1 and its intrinsics belong to calib: cell04_world.yaml cam1 is a child of base),
robot.sim_base_in_board (refit: the nominal-FK -> controller rigid fix over
the taught poses, composed with the new board). Other board-anchored frames keep their board coordinates (the layout on the
board was checked from the live frame within mm, run 2026-12-13-08).

    ~/venvs/sim/bin/python code/sim/world/place_board_now.py FRAME.jpg [--datum 0.3971 0.0166 0.0244]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TASK / "code/sim/brev"))
from board_corners import board_corners  # noqa: E402
from fit_world import plain  # noqa: E402
from world import World, fk_flange, inv, make_T  # noqa: E402

CAL = TASK / "configs/calibration/cell04_cam1_20261213-0539.json"
WIN = {"near": ("v", range(95, 245, 2), (388, 425), -1), "far": ("v", range(150, 245, 2), (630, 665), +1),
       "x_neg": ("h", list(range(420, 492, 2)) + list(range(515, 535, 2)), (60, 92), -1),
       "x_pos": ("h", list(range(420, 492, 2)) + list(range(515, 540, 2)) + list(range(600, 640, 2)), (245, 280), +1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame")
    ap.add_argument("--datum", type=float, nargs=3, default=None, help="TCP (m) above the SFP holder's grip point")
    a = ap.parse_args()
    cal = json.load(open(CAL))
    K = np.array(cal["intrinsics"]["K"], float)
    K[:2] *= 0.5
    D = np.array(cal["intrinsics"]["D"], float)
    T_base_cam = np.array(cal["base_from_camera"]["matrix"], float)
    yml = HERE / "cell04_world.yaml"
    data = yaml.safe_load(open(yml))
    w = World(data)
    table_z = float(w.T("base", "table")[2, 3])
    C, fits = board_corners(cv2.imread(a.frame), WIN)
    O, I = np.array(list(C.keys())), np.array(list(C.values()))
    g = w.T("board", "sfp_grip_parked")[:3, 3]

    def Tb_(x):
        return make_T((x[0], x[1], table_z), R.from_euler("z", x[2]).as_quat())

    def proj(Tb, P):
        pb = (Tb @ np.c_[P, np.ones(len(P))].T)[:3].T
        pc = (inv(T_base_cam) @ np.c_[pb, np.ones(len(pb))].T)[:3].T
        return cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)

    def res(x):
        r = (proj(Tb_(x), O) - I).ravel()
        if a.datum:
            r = np.r_[r, ((Tb_(x) @ np.r_[g, 1])[:2] - np.array(a.datum[:2])) / 0.005]
        return r

    T_old = w.T("base", "board")
    x0 = [T_old[0, 3], T_old[1, 3], float(np.arctan2(T_old[1, 0], T_old[0, 0]))]
    s = least_squares(res, x0)
    T_new = Tb_(s.x)
    corner_px = np.linalg.norm(proj(T_new, O) - I, axis=1)
    datum_mm = ((T_new @ np.r_[g, 1])[:2] - np.array(a.datum[:2])) * 1000 if a.datum else None

    # sim base: rigid fix nominal FK -> controller over the taught poses, then into the new board frame
    kp = [i for i in json.load(open(TASK / "programs/pullplace-reference/key_poses.json"))["items"] if i["kind"] == "pose"]
    tz = float(w.tcp_offset[2, 3])
    P_fk = np.array([(fk_flange(i["joints"]) @ np.r_[0, 0, tz, 1])[:3] for i in kp])
    P_ct = np.array([i["tcp_pose"][:3] for i in kp])

    def rfix(v):
        Tf = make_T(v[:3], R.from_rotvec(v[3:]).as_quat())
        return ((Tf @ np.c_[P_fk, np.ones(len(P_fk))].T)[:3].T - P_ct).ravel()
    f = least_squares(rfix, np.zeros(6))
    T_fix = make_T(f.x[:3], R.from_rotvec(f.x[3:]).as_quat())
    fix_err = np.linalg.norm(f.fun.reshape(-1, 3), axis=1) * 1000
    T_board_base_sim = inv(T_new) @ T_fix

    when = dt.datetime.now().isoformat(timespec="seconds")
    # frames anchored by the calibration / solve.py keep their base pose; cam1 gets the NEW extrinsic
    keep = {n: w.T("base", n) for n, fr in data["frames"].items()
            if fr.get("parent") == "board" and "solve.py" in str(fr.get("source", "")) and n != "cam1"}
    b = data["frames"]["board"]
    old_xy, old_yaw = T_old[:2, 3].round(4).tolist(), round(float(np.degrees(x0[2])), 2)
    b["xyz"] = [round(float(v), 5) for v in T_new[:3, 3]]
    b["quat_xyzw"] = [round(float(v), 6) for v in R.from_matrix(T_new[:3, :3]).as_quat()]
    b["source"] = (f"place_board_now.py {when}: board flat on the table (z {table_z}), x/y/yaw fitted to the board corners in a live "
                   f"cam1 frame through the eye-to-hand cam1 calibration {CAL.name}" + (" + BB's SFP-holder TCP datum" if a.datum else ""))
    b["confidence"] = "medium-high (x, y, yaw: cam1 calibration ~4 mm / 1.3 deg); high (z)"
    b["note"] = (f"corner reprojection {np.round(corner_px, 2).tolist()} px; SFP grip point - TCP datum "
                 f"{None if datum_mm is None else np.round(datum_mm, 1).tolist()} mm; previous board {old_xy} m, yaw {old_yaw} deg "
                 "(moved ~16 cm towards the robot on 2026-12-13 morning). Origin = centre of the board's bottom face = Michal's /World.")
    if data["frames"]["cam1"].get("parent") != "base":  # calib (b24fe30) owns cam1 as a child of base; only fill it in when it is not
        T_board_cam = inv(T_new) @ T_base_cam
        c1 = data["frames"]["cam1"]
        c1["xyz"] = [round(float(v), 5) for v in T_board_cam[:3, 3]]
        c1["quat_xyzw"] = [round(float(v), 6) for v in R.from_matrix(T_board_cam[:3, :3]).as_quat()]
        c1["source"] = f"eye-to-hand calibration {CAL.name}; OpenCV axes"
    for n, Tb in keep.items():
        Tr = inv(T_new) @ Tb
        data["frames"][n]["xyz"] = [round(float(v), 5) for v in Tr[:3, 3]]
        data["frames"][n]["quat_xyzw"] = [round(float(v), 6) for v in R.from_matrix(Tr[:3, :3]).as_quat()]
    sb = data["robot"]["sim_base_in_board"]
    sb["xyz"] = [round(float(v), 5) for v in T_board_base_sim[:3, 3]]
    sb["quat_xyzw"] = [round(float(v), 6) for v in R.from_matrix(T_board_base_sim[:3, :3]).as_quat()]
    sb["source"] = (f"place_board_now.py {when}: inv(T_base_board) @ T_fix, T_fix = rigid nominal-FK -> controller fit over "
                    f"{len(kp)} taught poses (residual mean {fix_err.mean():.1f} mm, max {fix_err.max():.1f} mm); USD layer only")
    sb.pop("diff_vs_real_mm", None)
    data["notes"] = [n for n in data["notes"] if "place_board_now" not in n] + [
        f"{when}: board and cam1 placed for the station NOW by place_board_now.py (cam1 re-mounted ~05:00; board moved ~16 cm)."]
    with open(yml, "w") as fh:
        fh.write("# cell 04 world model (Challenge C02). fit_world.py, refit_board_z.py, place_board_now.py; cameras from "
                 "configs/calibration; see README.md and checks/.\n")
        yaml.safe_dump(plain(data), fh, sort_keys=False, width=140)
    rep = {"written": when, "frame": a.frame, "board_xy_m": s.x[:2].round(4).tolist(), "board_yaw_deg": round(float(np.degrees(s.x[2])), 2),
           "corner_px": corner_px.round(2).tolist(), "edge_fits": fits, "datum_mm": None if datum_mm is None else datum_mm.round(1).tolist(),
           "previous_board_xy_m": old_xy, "previous_board_yaw_deg": old_yaw, "T_fix_residual_mm": {"mean": round(float(fix_err.mean()), 2),
           "max": round(float(fix_err.max()), 2)}, "sim_base_in_board": sb["xyz"]}
    json.dump(plain(rep), open(HERE / "checks/place_board_now.json", "w"), indent=1)
    print(json.dumps(plain(rep), indent=1))


if __name__ == "__main__":
    main()
