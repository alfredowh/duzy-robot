#!/usr/bin/env python3
"""Refit the board pose in cell04_world.yaml with the table height fixed by a measurement, keeping everything else.

fit_world.py had to assume the board height (Michal's 65.7 mm SFP grip height); the camera calibration (KIT-ADR-011,
configs/calibration/cell04_cameras.yaml) measured the table plane with a ChArUco board lying on it. This script:
  - fixes board z (= table plane in base) to --table-z,
  - refits x, y, yaw from the two taught contacts of run 5 with two free nuisance values: where along the SFP plug axis
    BB gripped (s) and how deep the plug went into port A (depth),
  - refits robot.sim_base_in_board the same way on nominal FK,
  - keeps every frame that the calibration wrote (cam1 and any board-parented frame with a 'solve.py' source) at the
    SAME pose in base, by re-expressing it relative to the new board,
  - updates sfp_grip_parked to the grip point found, and writes the result into checks/refit_board_z.json.
It never touches camera intrinsics or the calibration block. Does not run fit_world.py.

    ~/venvs/sim/bin/python code/sim/world/refit_board_z.py --table-z -0.0418 --source "<where the value comes from>"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_world import SCENE, plain  # noqa: E402
from world import World, fk_flange, inv, make_T  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
YAML = HERE / "cell04_world.yaml"


def yawT(x, y, z, yaw):
    return make_T((x, y, z), R.from_euler("z", yaw).as_quat())


def solve(p_grasp, p_ins, grip0, z, yaw0, xy0):
    mouth = np.array(SCENE["port_a_mouth"]["xyz"])
    axis = np.array(SCENE["port_a_mouth"]["z_axis"])
    u = np.array(SCENE["sfp_tip_parked"]) - np.array(SCENE["sfp_grip_parked"])
    u /= np.linalg.norm(u)  # grip -> tip along the parked plug (45 deg down into the holder)
    g2t = SCENE["sfp_grip_to_tip"]

    def res(x):
        T = yawT(x[0], x[1], z, x[2])  # base <- board
        grip = grip0 + u * x[3]
        r1 = (T @ np.r_[grip, 1])[:3] - p_grasp
        # the plug is gripped s further down its axis, so its tip-to-grip length in the port shrinks by s
        r2 = (T @ np.r_[mouth + axis * (g2t - x[3] - x[4]), 1])[:3] - p_ins
        return np.r_[r1, r2]

    s = least_squares(res, np.r_[xy0, yaw0, 0.0, 0.02])
    return s, yawT(s.x[0], s.x[1], z, s.x[2]), grip0 + u * s.x[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-z", type=float, required=True, help="table / board-bottom plane in the robot base frame [m]")
    ap.add_argument("--source", required=True)
    a = ap.parse_args()

    data = yaml.safe_load(open(YAML))
    w = World(data)
    T_base_board_old = w.T("base", "board")
    kp = {i["name"]: i for i in json.load(open(ROOT / "programs/pullplace-reference/key_poses.json"))["items"] if i["kind"] == "pose"}
    # the grip point fit_world.py found, before its slide along the plug axis
    grip0 = np.array(SCENE["sfp_grip_parked"]) + np.r_[np.array(w.T("board", "holder_sfp")[:2, 3]) - np.array(SCENE["sfp_park"][:2]), 0]

    # frames whose pose in base must stay (written by the calibration)
    keep = {n: w.T("base", n) for n, f in data["frames"].items()
            if f.get("parent") == "board" and "solve.py" in str(f.get("source", ""))}

    yaw_old = float(R.from_matrix(T_base_board_old[:3, :3]).as_euler("xyz")[2])
    s, T_new, grip = solve(np.array(kp["grasp1"]["tcp_pose"][:3]), np.array(kp["lin_insert_deep"]["tcp_pose"][:3]),
                           grip0, a.table_z, yaw_old, T_base_board_old[:2, 3])
    tz = float(w.tcp_offset[2, 3])
    fk = lambda n: (fk_flange(kp[n]["joints"]) @ np.r_[0, 0, tz, 1])[:3]  # noqa: E731
    T_sb_old = make_T(data["robot"]["sim_base_in_board"]["xyz"], data["robot"]["sim_base_in_board"]["quat_xyzw"])
    T_bb_sim_old = inv(T_sb_old)  # base <- board in the sim
    ss, T_new_sim, _ = solve(fk("grasp1"), fk("lin_insert_deep"), grip0, a.table_z,
                             float(R.from_matrix(T_bb_sim_old[:3, :3]).as_euler("xyz")[2]), T_bb_sim_old[:2, 3])
    T_board_base_sim = inv(T_new_sim)

    J = s.jac
    sd = np.sqrt(np.diag(np.linalg.pinv(J.T @ J))) * 0.006  # 6 mm per contact (grip point, plug seat)
    d = inv(T_base_board_old) @ T_new
    when = dt.datetime.now().isoformat(timespec="seconds")
    b = data["frames"]["board"]
    b["xyz"] = [round(float(v), 5) for v in T_new[:3, 3]]
    b["quat_xyzw"] = [round(float(v), 6) for v in R.from_matrix(T_new[:3, :3]).as_quat()]
    b["source"] = (f"x, y, yaw: refit_board_z.py {when} from taught contacts grasp1 + lin_insert_deep (run 5); z: {a.source}")
    b["confidence"] = "medium (x, y, yaw); high (z, measured table plane)"
    b["note"] = (f"z fixed {a.table_z} m (was {T_base_board_old[2, 3]:.4f}, an assumption). Fitted grip slide along the SFP axis "
                 f"{s.x[3] * 1000:.1f} mm, SFP depth in port A {s.x[4] * 1000:.1f} mm (only their sum {(s.x[3] + s.x[4]) * 1000:.1f} mm is determined); residual {np.round(s.fun * 1000, 2).tolist()} mm; "
                 f"1-sigma (6 mm per contact) x {sd[0] * 1000:.1f} mm, y {sd[1] * 1000:.1f} mm, yaw {np.degrees(sd[2]):.2f} deg. "
                 "Origin = centre of the board's bottom face = Michal's /World origin; +X NIC->SC rail, +Y to the foot/camera post.")
    data["frames"]["table"]["source"] = f"board bottom lies on the tabletop; plane measured: {a.source}"
    data["frames"]["table"]["confidence"] = "high (z)"
    g = data["frames"]["sfp_grip_parked"]
    g["xyz"] = [round(float(v), 5) for v in grip]
    g["source"] = "Michal ParkedSFP/Grip moved with the real holder, slid along the plug axis to BB's grip (refit_board_z.py); = grasp1 TCP"
    for n, Tb in keep.items():  # calibration frames: same pose in base, new parent pose
        Tr = inv(T_new) @ Tb
        data["frames"][n]["xyz"] = [round(float(v), 5) for v in Tr[:3, 3]]
        data["frames"][n]["quat_xyzw"] = [round(float(v), 6) for v in R.from_matrix(Tr[:3, :3]).as_quat()]
    sb = data["robot"]["sim_base_in_board"]
    sb["xyz"] = [round(float(v), 5) for v in T_board_base_sim[:3, 3]]
    sb["quat_xyzw"] = [round(float(v), 6) for v in R.from_matrix(T_board_base_sim[:3, :3]).as_quat()]
    sb["source"] = f"fit on nominal FK(q)+offset with table z {a.table_z} (refit_board_z.py {when}); USD layer only"
    sb["diff_vs_real_mm"] = [round(float(v) * 1000, 1) for v in (T_board_base_sim[:3, 3] - inv(T_new)[:3, 3])]
    data["notes"] = [n for n in data["notes"] if "refit_board_z" not in n] + [
        f"{when}: board z fixed to the measured table plane {a.table_z} m by refit_board_z.py ({a.source}); was {T_base_board_old[2, 3]:.4f} (assumed)."]
    with open(YAML, "w") as fh:
        fh.write("# cell 04 world model (Challenge C02). Generated by fit_world.py, board z refit by refit_board_z.py, cameras by "
                 "code/vision/calibration (KIT-ADR-011); see README.md and checks/.\n")
        yaml.safe_dump(plain(data), fh, sort_keys=False, width=140)
    w2 = World(yaml.safe_load(open(YAML)))
    kept = {n: float(np.abs(w2.T("base", n) - Tb).max()) for n, Tb in keep.items()}
    T_board_base = inv(T_new)
    rep = {"written": when, "table_z_m": a.table_z, "source": a.source, "old_board_in_base": T_base_board_old[:3, 3].round(4).tolist(),
           "new_board_in_base": T_new[:3, 3].round(4).tolist(), "yaw_change_deg": round(float(np.degrees(np.arctan2(d[1, 0], d[0, 0]))), 3),
           "xy_change_mm": (d[:2, 3] * 1000).round(1).tolist(), "grip_slide_mm": round(s.x[3] * 1000, 1), "sfp_depth_mm": round(s.x[4] * 1000, 1),
           "grip_slide_plus_depth_mm_determined": round((s.x[3] + s.x[4]) * 1000, 1),
           "residual_mm": (s.fun * 1000).round(2).tolist(), "sigma_xy_mm_yaw_deg": [round(sd[0] * 1000, 1), round(sd[1] * 1000, 1), round(float(np.degrees(sd[2])), 2)],
           "base_in_board_xyz_m": T_board_base[:3, 3].round(4).tolist(),
           "base_yaw_in_board_deg": round(float(np.degrees(np.arctan2(T_board_base[1, 0], T_board_base[0, 0]))), 2),
           "sim_base_in_board_xyz_m": T_board_base_sim[:3, 3].round(4).tolist(),
           "sim_base_yaw_in_board_deg": round(float(np.degrees(np.arctan2(T_board_base_sim[1, 0], T_board_base_sim[0, 0]))), 2),
           "sim_residual_mm": (ss.fun * 1000).round(2).tolist(), "calibration_frames_kept_max_abs_diff": kept,
           "michal_base_in_board_xyz_m": list(SCENE["robot_base"]["xyz"]), "michal_base_yaw_deg": SCENE["robot_base"]["yaw_deg"]}
    json.dump(plain(rep), open(HERE / "checks/refit_board_z.json", "w"), indent=1)
    print(json.dumps(plain(rep), indent=1))


if __name__ == "__main__":
    main()
