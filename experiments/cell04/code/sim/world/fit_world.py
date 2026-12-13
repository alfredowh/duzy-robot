#!/usr/bin/env python3
"""Fit the world model of cell 04 from recorded data and write cell04_world.yaml + checks/.

Inputs (all read-only, already in the repo):
  - programs/pullplace-reference/ (key_poses.json, trajectory.csv): joints + controller TCP, robot base frame.
  - cam1 frames of teach run 5 (frames/02_start: board unoccluded; all key-pose frames for the closure check).
  - Michal's scene geometry (board, ports, holders, plug grip/tip frames), copied as constants below from
    local-only/team-repo/cable-sim/cable_cell.usda (branch feature/cable-insertion-sim); see SCENE.

Method (most constrained first):
  1. FK check: URDF FK of the recorded joints vs the controller TCP -> TCP offset and FK residual.
  2. cam1 <- board: sub-pixel line fit of the 4 edges of the black task board in frame 02, PnP against the CAD
     size 212.5 x 250 mm (top face z = 12 mm), fx = 1365 px nominal (8 mm lens / 5.86 um). ChArUco on the table
     (5x7, DICT_4X4_50) as a scale check.
  3. Real SFP holder: its pixel ray intersected at the holder height found from the SC holder (which matches
     Michal's model).
  4. base <- board: least squares from two taught contacts: grasp1 TCP = SFP plug grip point in its holder,
     lin_insert_deep TCP = port A mouth + plug axis * (grip-to-tip - insertion depth). Unknowns x, y, z, yaw,
     depth (base assumed level with the table).
  5. Closure: every key-pose TCP projected into its own cam1 frame (overlay images) and a top view.

    ~/venvs/sim/bin/python code/sim/world/fit_world.py [--fx 1365] [--live]

--live adds ONE read-only cell_api state() call (needs CELL_TOKEN and ~/venvs/cell) to record the current joints.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world import T_from_pose7, fk_flange, inv, make_T, pose7_from_T  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # TASK-realization
REF = ROOT / "programs/pullplace-reference"
RUN5 = ROOT / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-16-teach-run5"
FRAMES = RUN5 / "frames"
CHECKS = HERE / "checks"

# Michal's scene (/World = board frame: origin at the centre of the board's bottom face, +X from the NIC rail to
# the SC rail, +Y towards the aluminium foot / camera post, z up, metres). Read with usd-core on 2026-12-12 from
# cable_cell.usda (ComputeLocalToWorldTransform at time 0).
SCENE = {
    "board_size": (0.2125, 0.25, 0.012),
    "port_a_mouth": {"xyz": (-0.0395, 0.0471, 0.1812), "z_axis": (0.0135, 0.0, 0.9999)},  # SFPSocketMouth (NIC)
    "port_b_mouth": {"xyz": (0.0438, 0.0550, 0.0302), "z_axis": (0.0, 0.0, 1.0)},          # SCSocketMouth (blue)
    "sfp_park": (-0.0443, -0.0525, 0.012),     # SFPPark (holder base)
    "sc_park": (0.0658, -0.0975, 0.012),       # SCPark
    "sfp_grip_parked": (-0.0443, -0.0867, 0.0657),  # ParkedSFP/Geometry/Grip
    "sfp_tip_parked": (-0.0443, -0.0524, 0.0314),
    "sc_grip_parked": (0.0658, -0.1115, 0.0435),
    "sc_tip_parked": (0.0658, -0.0948, 0.0268),
    "sfp_grip_to_tip": 0.0485,                 # |Grip - Tip| along the SFP plug axis (local Y: 25 + 23.5 mm)
    "robot_base": {"xyz": (0.05375, -0.665, 0.030), "yaw_deg": 90.0},  # build_cell.py base_position, base_rotation
    "post_cam_usd": {"xyz": (0.09, 0.034, 0.87), "quat_xyzw": (0.0304, 0.0579, 0.8833, 0.4641)},
    "link6_to_wristcam_usd": {"xyz": (0.0514, -0.0607, 0.0773), "quat_xyzw": (0.914, -0.3265, 0.0811, -0.2267)},
}
USD_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # USD camera looks down -Z with +Y up; OpenCV looks down +Z, +Y down

# Pixels picked by eye on cam1 frame 02 (1920x1200), 3x zoom with a 10 px grid; +-6 px.
PICKS = {
    "sc_holder_disc": (980.0, 662.0),
    "sfp_holder_disc": (1131.0, 663.0),
}
CAM1_SIZE = (1920, 1200)


# ------------------------------------------------------------------ data
def key_poses():
    d = json.load(open(REF / "key_poses.json"))
    poses = [it for it in d["items"] if it["kind"] == "pose"]
    return {p["name"]: p for p in poses}, poses


def frame_for(name):
    hits = sorted(FRAMES.glob(f"*_{name}_t*_cam1.jpg"))
    if not hits:  # teach_record frame names drop the lin_ prefix
        hits = sorted(FRAMES.glob(f"*_{name.replace('lin_', '')}_t*_cam1.jpg"))
    return hits[0] if hits else None


# ------------------------------------------------------------------ 1. FK check
def fk_check():
    rows = list(csv.DictReader(open(REF / "trajectory.csv")))
    q_all, T_all = [], []
    for r in rows:
        if max(abs(float(r[f"vel{i}_rad_s"])) for i in range(1, 7)) > 1e-3:
            continue
        q_all.append([float(r[f"pos{i}_rad"]) for i in range(1, 7)])
        T_all.append(T_from_pose7([float(r[k]) for k in ("tcp_x", "tcp_y", "tcp_z", "tcp_qx", "tcp_qy", "tcp_qz", "tcp_qw")]))
    D = np.array([inv(fk_flange(q)) @ T for q, T in zip(q_all, T_all)])
    off = D[:, :3, 3].mean(0)
    rot = R.from_matrix(D[:, :3, :3]).mean()
    T_off = make_T(off, rot.as_quat())
    T_off_z = make_T((0, 0, off[2]))
    err = np.array([np.linalg.norm((fk_flange(q) @ T_off)[:3, 3] - T[:3, 3]) for q, T in zip(q_all, T_all)])
    err_z = np.array([np.linalg.norm((fk_flange(q) @ T_off_z)[:3, 3] - T[:3, 3]) for q, T in zip(q_all, T_all)])
    ang = np.array([np.degrees((R.from_matrix((fk_flange(q) @ T_off)[:3, :3]).inv() * R.from_matrix(T[:3, :3])).magnitude())
                    for q, T in zip(q_all, T_all)])
    kp, _ = key_poses()
    per_pose = {}
    for n, p in kp.items():
        e = (fk_flange(p["joints"]) @ T_off_z)[:3, 3] - np.array(p["tcp_pose"][:3])
        per_pose[n] = round(float(np.linalg.norm(e)) * 1000, 2)
    return {
        "n_static_samples": len(q_all),
        "tcp_offset_mean_xyz_m": off.round(5).tolist(),
        "tcp_offset_spread_std_m": D[:, :3, 3].std(0).round(5).tolist(),
        "tcp_offset_rot_mean_deg": np.degrees(rot.as_rotvec()).round(3).tolist(),
        "pos_err_mm_full_offset": {"mean": round(err.mean() * 1000, 2), "p95": round(np.percentile(err, 95) * 1000, 2), "max": round(err.max() * 1000, 2)},
        "pos_err_mm_z_only_offset": {"mean": round(err_z.mean() * 1000, 2), "p95": round(np.percentile(err_z, 95) * 1000, 2), "max": round(err_z.max() * 1000, 2)},
        "rot_err_deg": {"mean": round(ang.mean(), 3), "max": round(ang.max(), 3)},
        "per_key_pose_err_mm_z_only": per_pose,
        "tcp_offset_z_m": round(float(off[2]), 4),
    }


# ------------------------------------------------------------------ 2. cam1 <- board
def board_edges(path):
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY).astype(float), (5, 5), 1.5)

    def fit(axis, rng, search, sign):
        pts = []
        for s in rng:
            prof = g[s, search[0]:search[1]] if axis == "v" else g[search[0]:search[1], s]
            d = np.diff(prof) * sign
            i = int(np.argmax(d))
            if d[i] < 8:
                continue
            x = float(i)
            if 0 < i < len(d) - 1:
                x += 0.5 * (d[i - 1] - d[i + 1]) / (d[i - 1] - 2 * d[i] + d[i + 1])
            pts.append((search[0] + x + 0.5, s) if axis == "v" else (s, search[0] + x + 0.5))
        P = np.array(pts, np.float32)
        ln = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        n = np.array([-ln[1], ln[0]])
        return ln, float(np.abs((P - ln[2:]) @ n).mean())

    # image: board near edge (holders, robot side) at the top, NIC (board -X) on the right
    L = {"x_neg": fit("v", range(640, 770, 3), (1235, 1290), +1), "x_pos": fit("v", range(660, 1000, 4), (895, 950), -1),
         "y_neg": fit("h", range(940, 1230, 4), (595, 645), -1), "y_pos": fit("h", range(940, 1180, 4), (1005, 1055), +1)}

    def inter(a, b):
        p, d, q, e = a[2:], a[:2], b[2:], b[:2]
        t = np.linalg.solve(np.array([d, -e]).T, q - p)
        return p + t[0] * d

    W, H, Tz = SCENE["board_size"]
    corners = {(-W / 2, -H / 2, Tz): inter(L["y_neg"][0], L["x_neg"][0]), (W / 2, -H / 2, Tz): inter(L["y_neg"][0], L["x_pos"][0]),
               (W / 2, H / 2, Tz): inter(L["y_pos"][0], L["x_pos"][0]), (-W / 2, H / 2, Tz): inter(L["y_pos"][0], L["x_neg"][0])}
    return corners, {k: round(v[1], 3) for k, v in L.items()}


def K_of(fx):
    return np.array([[fx, 0, CAM1_SIZE[0] / 2], [0, fx, CAM1_SIZE[1] / 2], [0, 0, 1.0]])


def cam_from_board(corners, fx):
    O = np.array(list(corners.keys()), float)
    I = np.array(list(corners.values()), float)
    ok, rv, tv = cv2.solvePnP(O, I, K_of(fx), None, flags=cv2.SOLVEPNP_IPPE)
    pr = cv2.projectPoints(O, rv, tv, K_of(fx), None)[0].reshape(-1, 2)
    T_cam_board = make_T(tv.ravel(), R.from_rotvec(rv.ravel()).as_quat())
    return T_cam_board, np.linalg.norm(pr - I, axis=1)


def charuco_check(path, fx, T_cam_board):
    g = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
    D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((5, 7), 0.030, 0.022, D)
    x0, y0, s = 1250, 550, 3
    crop = cv2.resize(g[y0:y0 + 500, x0:x0 + 400], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    c, ids, _ = cv2.aruco.ArucoDetector(D).detectMarkers(crop)
    if ids is None or len(ids) < 2:
        return {"found": False}
    bid = board.getIds().ravel()
    objp, imgp = [], []
    for cc, i in zip(c, ids.ravel()):
        k = np.where(bid == i)[0]
        if len(k):
            objp += list(board.getObjPoints()[k[0]][:, :2])
            imgp += list(cc[0] / s + np.array([x0, y0], np.float32))
    Hm, _ = cv2.findHomography(np.array(objp), np.array(imgp))
    ch = board.getChessboardCorners()[:, :2]
    pred = cv2.perspectiveTransform(ch.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 1, 2).astype(np.float32)
    ref = cv2.cornerSubPix(g, pred.copy(), (9, 9), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)).reshape(-1, 2)
    O = np.c_[ch, np.zeros(len(ch))]
    ok, rv, tv = cv2.solvePnP(O, ref, K_of(fx), None)
    pr = cv2.projectPoints(O, rv, tv, K_of(fx), None)[0].reshape(-1, 2)
    Rm = R.from_rotvec(rv.ravel()).as_matrix()
    h_paper = abs((-Rm.T @ tv.ravel())[2])
    h_table = (inv(T_cam_board) @ np.array([0, 0, 0, 1.0]))[2]  # camera height above board bottom = table
    return {"found": True, "markers": sorted(int(i) for i in ids.ravel()), "corners": int(len(ref)),
            "reproj_px_mean": round(float(np.linalg.norm(pr - ref, axis=1).mean()), 3),
            "cam_height_above_paper_if_30mm_squares_m": round(float(h_paper), 4),
            "cam_height_above_table_from_board_m": round(float(h_table), 4),
            "implied_square_mm_if_board_is_right": round(30.0 * h_table / h_paper, 2)}


def ray_hit_z(T_cam_board, fx, uv, z):
    """Board-frame point where the pixel ray meets the plane z (board frame)."""
    T_b_c = inv(T_cam_board)
    d_cam = np.linalg.inv(K_of(fx)) @ np.array([uv[0], uv[1], 1.0])
    o, d = T_b_c[:3, 3], T_b_c[:3, :3] @ d_cam
    return o + d * (z - o[2]) / d[2]


# ------------------------------------------------------------------ 4. base <- board
def yawT(x, y, z, yaw):
    return make_T((x, y, z), R.from_euler("z", yaw).as_quat())


def solve_base_board(kp, sfp_grip_real, tcp_z=None):
    """tcp_z None: contacts = controller TCP (the real cell). tcp_z given: contacts = nominal FK(q) + offset, the TCP the
    simulation (NVIDIA UF850 asset = URDF chain) will put there; used only for the USD layer."""
    if tcp_z is None:
        p_grasp = np.array(kp["grasp1"]["tcp_pose"][:3])
        p_ins = np.array(kp["lin_insert_deep"]["tcp_pose"][:3])
    else:
        p_grasp = (fk_flange(kp["grasp1"]["joints"]) @ np.r_[0, 0, tcp_z, 1])[:3]
        p_ins = (fk_flange(kp["lin_insert_deep"]["joints"]) @ np.r_[0, 0, tcp_z, 1])[:3]
    mouth = np.array(SCENE["port_a_mouth"]["xyz"])
    axis = np.array(SCENE["port_a_mouth"]["z_axis"])
    g2t = SCENE["sfp_grip_to_tip"]

    def res(x):
        T = yawT(*x[:4])  # base <- board
        r1 = (T @ np.r_[sfp_grip_real, 1])[:3] - p_grasp
        r2 = (T @ np.r_[mouth + axis * (g2t - x[4]), 1])[:3] - p_ins
        return np.r_[r1, r2]

    yaw0 = np.radians(-SCENE["robot_base"]["yaw_deg"])
    x0 = np.r_[inv(yawT(*SCENE["robot_base"]["xyz"], -yaw0))[:3, 3], yaw0, 0.02]
    s = least_squares(res, x0)
    J = s.jac
    cov = np.linalg.pinv(J.T @ J) * max(float(np.sum(s.fun ** 2)) / max(len(s.fun) - len(s.x), 1), (0.006) ** 2)
    return s, np.sqrt(np.diag(cov))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx", type=float, default=1365.0)
    ap.add_argument("--live", action="store_true", help="one read-only cell_api state() call for the current joints")
    a = ap.parse_args()
    CHECKS.mkdir(exist_ok=True)
    rep = {"written": dt.datetime.now().isoformat(timespec="seconds"), "fx_cam1": a.fx}
    kp, poses = key_poses()

    rep["fk"] = fk = fk_check()

    f02 = sorted(FRAMES.glob("02_start_t*_cam1.jpg"))[0]
    corners, edge_res = board_edges(f02)
    T_cam_board, reproj = cam_from_board(corners, a.fx)
    T_board_cam = inv(T_cam_board)
    sens = {}
    for fx in (1300.0, 1365.0, 1400.0):
        Tcb, _ = cam_from_board(corners, fx)
        sens[str(int(fx))] = (inv(Tcb)[:3, 3]).round(4).tolist()
    rep["cam1_from_board"] = {
        "frame": f02.name, "edge_line_resid_px": edge_res, "corner_px": {str(k): np.round(v, 2).tolist() for k, v in corners.items()},
        "reproj_px": reproj.round(3).tolist(), "cam_in_board_m": T_board_cam[:3, 3].round(4).tolist(),
        "tilt_deg": round(float(np.degrees(np.arccos(abs(T_board_cam[2, 2])))), 2),
        "cam_in_board_by_fx": sens, "michal_post_cam_in_board_m": list(SCENE["post_cam_usd"]["xyz"]),
    }
    rep["charuco_check"] = charuco_check(sorted(FRAMES.glob("01_start_t*_cam1.jpg"))[0], a.fx, T_cam_board)

    # 3. real SFP holder: the height at which the SC holder pixel ray meets Michal's SC holder xy
    sc_xy = np.array(SCENE["sc_park"][:2])
    zs = np.linspace(0.0, 0.08, 801)
    hz = zs[np.argmin([np.linalg.norm(ray_hit_z(T_cam_board, a.fx, PICKS["sc_holder_disc"], z)[:2] - sc_xy) for z in zs])]
    sc_miss = np.linalg.norm(ray_hit_z(T_cam_board, a.fx, PICKS["sc_holder_disc"], hz)[:2] - sc_xy)
    sfp_holder = ray_hit_z(T_cam_board, a.fx, PICKS["sfp_holder_disc"], hz)
    shift = np.r_[sfp_holder[:2] - np.array(SCENE["sfp_park"][:2]), 0.0]
    sfp_grip_real = np.array(SCENE["sfp_grip_parked"]) + shift
    rep["holders"] = {"disc_height_m": round(float(hz), 4), "sc_holder_model_miss_m": round(float(sc_miss), 4),
                      "sfp_holder_real_xy_m": sfp_holder[:2].round(4).tolist(), "sfp_holder_michal_xy_m": list(SCENE["sfp_park"][:2]),
                      "sfp_holder_shift_vs_michal_m": shift[:2].round(4).tolist()}

    # 4. base <- board
    s, sd = solve_base_board(kp, sfp_grip_real)
    T_base_board = yawT(*s.x[:4])
    r = s.fun.reshape(2, 3) * 1000
    rep["base_from_board"] = {
        "xyz_m": s.x[:3].round(4).tolist(), "yaw_deg": round(float(np.degrees(s.x[3])), 2), "sfp_insert_depth_m": round(float(s.x[4]), 4),
        "std_xyz_m": sd[:3].round(4).tolist(), "std_yaw_deg": round(float(np.degrees(sd[3])), 2),
        "resid_mm_grasp": r[0].round(2).tolist(), "resid_mm_insert": r[1].round(2).tolist(),
        "table_z_in_base_m": round(float(s.x[2]), 4),
    }
    T_board_base = inv(T_base_board)
    s_sim, _ = solve_base_board(kp, sfp_grip_real, fk["tcp_offset_z_m"])
    T_board_base_sim = inv(yawT(*s_sim.x[:4]))
    dsim = inv(T_board_base) @ T_board_base_sim
    rep["base_from_board_sim"] = {
        "note": "base pose for the USD layer: fitted on nominal FK(q)+offset, so the simulated gripper lands on the holder and port",
        "base_in_board_xyz_m": T_board_base_sim[:3, 3].round(4).tolist(),
        "base_yaw_in_board_deg": round(float(np.degrees(np.arctan2(T_board_base_sim[1, 0], T_board_base_sim[0, 0]))), 2),
        "resid_mm": (s_sim.fun * 1000).round(2).tolist(), "depth_m": round(float(s_sim.x[4]), 4),
        "diff_vs_real_fit_mm": (dsim[:3, 3] * 1000).round(1).tolist(),
        "diff_vs_real_fit_yaw_deg": round(float(np.degrees(np.arctan2(dsim[1, 0], dsim[0, 0]))), 2),
    }
    mb = SCENE["robot_base"]
    T_board_base_michal = yawT(*mb["xyz"], np.radians(mb["yaw_deg"]))
    dT = inv(T_board_base_michal) @ T_board_base
    rep["vs_michal_robot_base"] = {
        "ours_base_in_board_xyz_m": T_board_base[:3, 3].round(4).tolist(),
        "ours_base_yaw_in_board_deg": round(float(np.degrees(np.arctan2(T_board_base[1, 0], T_board_base[0, 0]))), 2),
        "michal_base_in_board_xyz_m": list(mb["xyz"]), "michal_base_yaw_deg": mb["yaw_deg"],
        "difference_xyz_m_in_board": (T_board_base[:3, 3] - np.array(mb["xyz"])).round(4).tolist(),
        "difference_yaw_deg": round(float(np.degrees(np.arctan2(dT[1, 0], dT[0, 0]))), 2),
    }
    T_base_cam1 = T_base_board @ T_board_cam

    # 5. closure: project key-pose TCPs into their own cam1 frames
    fx = a.fx
    Kc = K_of(fx)

    def proj(p_base):
        pc = (inv(T_base_cam1) @ np.r_[p_base, 1])[:3]
        return (Kc @ (pc / pc[2]))[:2]

    clos = {}
    tiles = []
    for p in poses:
        f = frame_for(p["name"])
        if f is None:
            continue
        T = T_from_pose7(p["tcp_pose"])
        uv_tcp = proj(T[:3, 3])
        uv_fl = proj((T @ np.r_[0, 0, -fk["tcp_offset_z_m"], 1])[:3])
        clos[p["name"]] = {"frame": f.name, "tcp_px": uv_tcp.round(1).tolist(), "flange_px": uv_fl.round(1).tolist()}
        im = cv2.imread(str(f))
        cv2.line(im, tuple(int(v) for v in uv_fl), tuple(int(v) for v in uv_tcp), (255, 0, 255), 2)
        cv2.circle(im, tuple(int(v) for v in uv_tcp), 9, (0, 0, 255), 2)
        cv2.circle(im, tuple(int(v) for v in uv_fl), 9, (255, 0, 0), 2)
        cu, cv_ = int(np.clip(uv_tcp[0], 250, 1670)), int(np.clip(uv_tcp[1], 250, 950))
        t = im[cv_ - 250:cv_ + 250, cu - 250:cu + 250].copy()
        cv2.putText(t, p["name"], (8, 24), 0, 0.8, (0, 0, 255), 2)
        tiles.append(t)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    mosaic = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
    cv2.imwrite(str(CHECKS / "cam1_keypose_projection.jpg"), cv2.resize(mosaic, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
    rep["closure_projection"] = clos

    # board model overlay on frame 02 (all scene points through base -> cam1)
    im = cv2.imread(str(f02))
    for name, pt in [("port_a", SCENE["port_a_mouth"]["xyz"]), ("port_b", SCENE["port_b_mouth"]["xyz"]), ("sc_holder", SCENE["sc_park"]),
                     ("sfp_holder_real", (*sfp_holder[:2], hz)), ("sfp_holder_michal", SCENE["sfp_park"]), ("sfp_grip_real", sfp_grip_real)]:
        uv = proj((T_base_board @ np.r_[pt, 1])[:3])
        cv2.circle(im, tuple(int(v) for v in uv), 7, (0, 0, 255), 2)
        cv2.putText(im, name, (int(uv[0]) + 9, int(uv[1]) + 4), 0, 0.5, (0, 0, 255), 1)
    for k, v in corners.items():
        cv2.circle(im, tuple(int(x) for x in v), 6, (255, 0, 0), 2)
    for k in ("grasp1", "lin_insert_deep"):
        uv = proj(np.array(kp[k]["tcp_pose"][:3]))
        cv2.drawMarker(im, tuple(int(v) for v in uv), (0, 160, 0), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(im, k + " TCP", (int(uv[0]) + 9, int(uv[1]) - 8), 0, 0.5, (0, 160, 0), 1)
    cv2.imwrite(str(CHECKS / "cam1_board_model_overlay.jpg"), im[450:1120, 800:1450], [cv2.IMWRITE_JPEG_QUALITY, 90])

    # home: the program's home (= start) and optionally the live joints
    home = kp["home"]
    live = None
    if a.live:
        code = ("import json, os, time; from cell_api import Cell; c = Cell(os.environ['CELL_HOST'], os.environ['CELL_TOKEN'], timeout_s=8); "
                "s = c.state(); g = (lambda k: s.get(k) if isinstance(s, dict) else getattr(s, k, None)); "
                "print(json.dumps({'position': [float(v) for v in g('position')], 'tcp_pose': [float(v) for v in g('tcp_pose')], "
                "'mode': str(g('mode')), 'read_at': time.strftime('%Y-%m-%dT%H:%M:%S')}))")
        try:
            out = subprocess.run([str(Path.home() / "venvs/cell/bin/python"), "-c", code], capture_output=True, text=True, timeout=20)
            live = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else {"error": out.stderr[-300:]}
        except Exception as e:  # noqa: BLE001
            live = {"error": str(e)}
    rep["home"] = {"program_home_joints_rad": home["joints"], "live_state": live}

    write_yaml(rep, T_base_board, T_base_cam1, sfp_holder, hz, sfp_grip_real, home, fk, s, T_board_base_sim)
    json.dump(plain(rep), open(CHECKS / "fit_report.json", "w"), indent=1)
    print(json.dumps({k: plain(rep[k]) for k in ("fk", "cam1_from_board", "charuco_check", "holders", "base_from_board", "vs_michal_robot_base")}, indent=1))


def plain(o):
    """numpy scalars/arrays -> plain Python for yaml/json."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    return o


def frame_entry(parent, T, source, confidence, note=None):
    e = {"parent": parent, "xyz": [round(float(v), 5) for v in T[:3, 3]],
         "quat_xyzw": [round(float(v), 6) for v in R.from_matrix(T[:3, :3]).as_quat()], "source": source, "confidence": confidence}
    if note:
        e["note"] = note
    return e


def write_yaml(rep, T_base_board, T_base_cam1, sfp_holder, hz, sfp_grip_real, home, fk, s, T_board_base_sim):
    def axisT(xyz, z_axis):
        z = np.array(z_axis, float) / np.linalg.norm(z_axis)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        Rm = np.c_[x, np.cross(z, x), z]
        return make_T(xyz, R.from_matrix(Rm).as_quat())

    bf = rep["base_from_board"]
    frames = {
        "base": {"parent": None, "xyz": [0, 0, 0], "quat_xyzw": [0, 0, 0, 1],
                 "source": "cell_api tcp_pose frame (UF850 base); root of this file", "confidence": "definition"},
        "board": frame_entry("base", T_base_board,
                             "fit_world.py step 4: taught contacts grasp1 + lin_insert_deep against Michal's CAD frames, real SFP holder from cam1",
                             "medium (xy, yaw); low (z: set by Michal's 65.7 mm grip height and the unknown grip point on the plug)", f"std xyz {bf['std_xyz_m']} m, yaw {bf['std_yaw_deg']} deg; residual grasp {bf['resid_mm_grasp']} mm, insert {bf['resid_mm_insert']} mm. "
                             "Origin = centre of the board's bottom face = Michal's /World origin; +X NIC->SC rail, +Y to the foot/camera post."),
        "table": frame_entry("board", np.eye(4), "board bottom lies on the tabletop", "medium"),
        "scene_world": frame_entry("board", np.eye(4), "Michal's cable_cell.usda /World = board frame", "definition"),
        "port_a": frame_entry("board", axisT(SCENE["port_a_mouth"]["xyz"], SCENE["port_a_mouth"]["z_axis"]),
                              "Michal SFPSocketMouth (NIC, CAD cross section); z out of the socket; projects onto the upper NIC cage in cam1",
                              "medium", "the program's 'port 2' = this cage (insert_deep TCP fits it)"),
        "port_b": frame_entry("board", axisT(SCENE["port_b_mouth"]["xyz"], (0, 0, 1)),
                              "Michal SCSocketMouth (blue SC adapter); z out of the socket; projects onto the blue adapter in cam1", "medium"),
        "holder_sfp": frame_entry("board", make_T((sfp_holder[0], sfp_holder[1], 0.012)),
                                  "cam1 frame 02, pixel pick of the holder disc, ray at the SC-holder height", "medium",
                                  f"REAL position; Michal's model has it at {list(SCENE['sfp_park'][:2])} (shift {rep['holders']['sfp_holder_shift_vs_michal_m']} m)"),
        "holder_sc": frame_entry("board", make_T(SCENE["sc_park"]), "Michal SCPark; matches cam1 within " + str(rep["holders"]["sc_holder_model_miss_m"]) + " m", "medium"),
        "sfp_grip_parked": frame_entry("board", make_T(sfp_grip_real),
                                       "Michal ParkedSFP/Grip moved with the real holder; = grasp1 TCP by construction", "medium"),
        "sc_grip_parked": frame_entry("board", make_T(SCENE["sc_grip_parked"]), "Michal ParkedSC/Grip (not taught yet)", "low"),
        "cam1": frame_entry("board", inv(T_base_board) @ T_base_cam1,
                            "PnP of the 4 board edges in cam1 frame 02 (fx nominal); OpenCV axes (z forward, y down)", "medium",
                            f"camera {rep['cam1_from_board']['cam_in_board_m']} m in board, tilt {rep['cam1_from_board']['tilt_deg']} deg; "
                            f"Michal: {SCENE['post_cam_usd']['xyz']}. Height scales with fx (see fit_report cam_in_board_by_fx)."),
        "flange_mount": {"parent": None, "xyz": [0, 0, 0], "quat_xyzw": [0, 0, 0, 1],
                         "source": "placeholder for the moving flange (link6); multiply by fk_flange(q)", "confidence": "definition"},
        "cam2": frame_entry("flange_mount", make_T(SCENE["link6_to_wristcam_usd"]["xyz"], SCENE["link6_to_wristcam_usd"]["quat_xyzw"]) @ USD_TO_CV,
                            "Michal's estimated WristCamera on the WSG50 (link6 frame), converted to OpenCV axes", "low",
                            "never calibrated; fisheye; mounted rotated 180 deg (cell04-hardware.md)"),
    }
    w = {
        "schema": "cell04-world/1",
        "written": rep["written"],
        "units": "metres, radians; quaternions x,y,z,w; T(parent, child)",
        "root": "base",
        "notes": [
            "Written by fit_world.py; numbers with confidence 'medium' or 'low' are estimates, see checks/fit_report.json.",
            "base is assumed level with the table (no tilt fitted).",
            "Michal's scene (cable_cell.usda) has the robot base at board (0.0537, -0.665, 0.030) yaw 90 deg; ours is in vs_michal of fit_report.json.",
        ],
        "frames": frames,
        "robot": {
            "model": "UFactory 850 (cell 04, UFactory_850_3)",
            "kinematics": "UF850 URDF chain in world.py (UF850_CHAIN)",
            "tcp_offset": {"xyz": [0.0, 0.0, fk["tcp_offset_z_m"]], "quat_xyzw": [0, 0, 0, 1],
                           "source": "mean of inv(FK(q)) * controller tcp over static samples of the reference program", "confidence": "medium",
                           "fk_err_mm": fk["pos_err_mm_z_only_offset"]},
            "home": {"joints_rad": [round(v, 6) for v in home["joints"]], "tcp_pose": home["tcp_pose"],
                     "source": "programs/pullplace-reference key pose 'home' (= 'start', taught by BB 2026-12-12)", "confidence": "high",
                     "live_state_not_home": rep["home"]["live_state"]},
            "gripper": "Weiss WSG 050-110-P, stroke 0-0.110 m",
            "sim_base_in_board": {"xyz": [round(float(v), 5) for v in T_board_base_sim[:3, 3]],
                                  "quat_xyzw": [round(float(v), 6) for v in R.from_matrix(T_board_base_sim[:3, :3]).as_quat()],
                                  "source": "fit on nominal FK(q)+offset (no factory kinematic calibration in the sim asset); USD layer only",
                                  "confidence": "medium", "diff_vs_real_mm": rep["base_from_board_sim"]["diff_vs_real_fit_mm"]},
        },
        "cameras": {
            "cam1": {"mount": "fixed", "frame": "cam1", "model": "Basler acA1920-40uc, ~8 mm C-mount", "size": list(CAM1_SIZE),
                     "intrinsics": {"fx": rep["fx_cam1"], "fy": rep["fx_cam1"], "cx": CAM1_SIZE[0] / 2, "cy": CAM1_SIZE[1] / 2, "dist": [0, 0, 0, 0, 0],
                                    "source": "nominal 8 mm / 5.86 um, not calibrated (camera_info all zeros)", "confidence": "low"}},
            "cam2": {"mount": "flange", "frame": "cam2", "model": "likely Lucid PHX032S-CC + ~180 deg fisheye", "size": [1024, 768],
                     "intrinsics": {"fx": 407.0, "fy": 407.0, "cx": 512.0, "cy": 384.0, "model": "equidistant fisheye guess (r = f*theta, 90 deg at the half diagonal)",
                                    "source": "guess; recorded frames are 1024x768 (sensor 2048x1536)", "confidence": "low"}},
        },
    }
    with open(HERE / "cell04_world.yaml", "w") as fh:
        fh.write("# cell 04 world model (Challenge C02). Generated by fit_world.py; see README.md and checks/fit_report.json.\n")
        yaml.safe_dump(plain(w), fh, sort_keys=False, width=140)


if __name__ == "__main__":
    main()
