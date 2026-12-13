#!/usr/bin/env python3
"""Frame check of Kosma's fused insertion network against our world (KIT-ADR-008 am.21 add.1, task 2 of the duzy-robot plan).

Kosma's `fusion_frames.json` (duzy-robot insertion-net 9f056f9, vendored in vendor_duzy/insertion_net/) gives the socket frames of the
targets in the robot base, exported from the CAD at HIS board pose: board bottom 30 mm above the tabletop (base z -0.030). Ours
(code/sim/world/cell04_world.yaml) has the board bottom on the measured ChArUco table plane, base z -0.0418 (KIT-ADR-011). Both ports
come out 11.8 mm higher in his export.

The re-export moves his whole export rigidly onto our board pose: T_fix (a yaw about base z plus a translation) is the least-squares fit
that maps his two port origins (SFP = Port A, SC = Port B) onto ours (port_a, port_b). Applied to every entry:
    base_p_socket_m   <- T_fix @ p
    base_R_socket     <- R_fix @ R          (his socket x / y axis convention is KEPT: the network's dx, dy, rx, ry are in it)
    base_R_tool_seated<- R_fix @ R
    tool_p_tip_m      unchanged (tool frame; the TCP length question 0.160 vs 0.172 m is separate, real2sim ff2c9cb)
We never replace his socket rotation by our port quaternion: ours uses the board axes, his has a turn about the socket axis
(FLIP_ABOUT_AXIS_DEG in fusion_render); swapping them would rotate every correction.

    ~/venvs/sim/bin/python frames_check.py            # print the report, write fusion_frames_cell04.json + frames_check_report.json
    ~/venvs/sim/bin/python frames_check.py --check    # print only

Also compares the cam1 calibrations (his calibrations/cam1_20261213.json, read from the clone if given with --their-cam1, vs ours
configs/calibration/cell04_cam1_20261213-0539.json). Moves nothing, talks to nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
WORLD_DIR = TASK / "code" / "sim" / "world"
THEIRS = HERE / "vendor_duzy" / "insertion_net" / "fusion_frames.json"
OUT = HERE / "fusion_frames_cell04.json"
REPORT = HERE / "frames_check_report.json"
OUR_CAM1 = TASK / "configs" / "calibration" / "cell04_cam1_20261213-0539.json"
PAIRS = (("SFP", "port_a"), ("SC", "port_b"))     # his entry -> our world frame (Port A = the SFP cage, Port B = the SC adapter)


def our_world():
    if str(WORLD_DIR) not in sys.path:
        sys.path.insert(0, str(WORLD_DIR))
    from world import World
    return World.load()


def fit_yaw_translation(src, dst):
    """T (4x4) with a rotation about z only: dst ~ T @ src (least squares over the x / y of the points; z = mean difference)"""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src[:, :2].mean(0), dst[:, :2].mean(0)
    a, b = src[:, :2] - cs, dst[:, :2] - cd
    yaw = math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])))
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:2, 3] = cd - R[:2, :2] @ cs
    T[2, 3] = float(np.mean(dst[:, 2] - src[:, 2]))
    return T


def reexport(theirs: dict, T_fix: np.ndarray) -> dict:
    out = json.loads(json.dumps(theirs))
    R = T_fix[:3, :3]
    for key, d in out.items():
        if not isinstance(d, dict) or "base_p_socket_m" not in d:
            continue
        d["base_p_socket_m"] = [round(float(v), 5) for v in (T_fix @ np.r_[d["base_p_socket_m"], 1.0])[:3]]
        d["base_R_socket"] = (R @ np.array(d["base_R_socket"])).round(6).tolist()
        if "base_R_tool_seated" in d:
            d["base_R_tool_seated"] = (R @ np.array(d["base_R_tool_seated"])).round(6).tolist()
        d["socket_z_in_base"] = np.array(d["base_R_socket"])[:, 2].round(4).tolist()
    out["reexport"] = {"by": "code/vision/estimators/frames_check.py (KIT-ADR-008 am.21 add.1)",
                       "T_fix_base": T_fix.round(6).tolist(),
                       "note": "his export moved rigidly onto cell04_world.yaml port_a / port_b; socket axis convention kept; tool_p_tip_m unchanged"}
    return out


def angle_deg(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))))


def compare_cam1(their_path):
    ours = json.loads(OUR_CAM1.read_text())
    rep = {"ours": str(OUR_CAM1.relative_to(TASK)), "ours_created": ours.get("created"), "ours_session": ours.get("session")}
    if not their_path or not pathlib.Path(their_path).is_file():
        rep["theirs"] = "not given (--their-cam1)"
        return rep
    th = json.loads(pathlib.Path(their_path).read_text())
    rep.update(theirs_created=th.get("created"), theirs_session=th.get("session"),
               max_abs_diff_K=float(np.abs(np.array(ours["intrinsics"]["K"]) - np.array(th["intrinsics"]["K"])).max()),
               max_abs_diff_D=float(np.abs(np.array(ours["intrinsics"]["D"]) - np.array(th["intrinsics"]["D"])).max()),
               max_abs_diff_base_from_camera=float(np.abs(np.array(ours["base_from_camera"]["matrix"])
                                                          - np.array(th["base_from_camera"]["matrix"])).max()))
    rep["same"] = rep["max_abs_diff_K"] == 0 and rep["max_abs_diff_D"] == 0 and rep["max_abs_diff_base_from_camera"] == 0
    return rep


def check(theirs_path=THEIRS, their_cam1=None):
    w = our_world()
    theirs = json.loads(pathlib.Path(theirs_path).read_text())
    src, dst, rows = [], [], []
    for key, frame in PAIRS:
        T_ours = w.T("base", frame)
        p_t = np.array(theirs[key]["base_p_socket_m"], float)
        p_o = T_ours[:3, 3]
        z_t = np.array(theirs[key]["base_R_socket"])[:, 2]
        src.append(p_t)
        dst.append(p_o)
        rows.append({"entry": key, "ours_frame": frame, "ours_base_m": p_o.round(5).tolist(), "theirs_base_m": p_t.round(5).tolist(),
                     "delta_theirs_minus_ours_mm": ((p_t - p_o) * 1000).round(2).tolist(),
                     "socket_z_angle_deg": round(angle_deg(z_t, T_ours[:3, 2]), 3)})
    T_fix = fit_yaw_translation(src, dst)
    new = reexport(theirs, T_fix)
    for r, (key, frame) in zip(rows, PAIRS):
        r["after_reexport_residual_mm"] = ((np.array(new[key]["base_p_socket_m"]) - w.T("base", frame)[:3, 3]) * 1000).round(2).tolist()
    board = w.T("base", "board")
    rep = {"ports": rows,
           "T_fix": {"yaw_deg": round(math.degrees(math.atan2(T_fix[1, 0], T_fix[0, 0])), 3),
                     "translation_mm": (T_fix[:3, 3] * 1000).round(2).tolist()},
           "board_bottom_z_m": {"ours": round(float(board[2, 3]), 5), "theirs": -0.030, "difference_mm": round((-0.030 - float(board[2, 3])) * 1000, 1)},
           "cam1_calibration": compare_cam1(their_cam1)}
    return rep, new


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--theirs", default=str(THEIRS))
    ap.add_argument("--their-cam1", default=None, help="their calibrations/cam1_20261213.json (e.g. extracted from the duzy-robot clone)")
    ap.add_argument("--check", action="store_true", help="print only, write nothing")
    a = ap.parse_args(argv)
    rep, new = check(a.theirs, a.their_cam1)
    print(json.dumps(rep, indent=1))
    if not a.check:
        OUT.write_text(json.dumps(new, indent=1) + "\n")
        REPORT.write_text(json.dumps(rep, indent=1) + "\n")
        print(f"wrote {OUT.relative_to(TASK)} and {REPORT.relative_to(TASK)}")


if __name__ == "__main__":
    main()
