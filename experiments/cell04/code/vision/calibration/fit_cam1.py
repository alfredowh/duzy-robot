#!/usr/bin/env python3
"""cam1 pose from two far-apart constraints (KIT-ADR-011): the ChArUco corners (board pose in base from robot + cam2 hand-eye)
and the 4 task-board corners (sim-world's edge-line fit), the task board lying FLAT on the table (top 12 mm above it) with unknown
x, y, yaw. One small ChArUco patch at the image edge left ~4-5 deg of pitch/roll in the cam1 rotation (sim-world, 2026-12-13);
the far-away flat board fixes it. Unknowns: cam1 pose (6), task board x, y, yaw (3), fx (1, optional). Reads files only.

    ~/venvs/sim/bin/python fit_cam1.py [--fix-fx] [--write]
"""
import argparse, json, math, pathlib, sys, time

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(ROOT / "code" / "sim" / "brev"))
import solve as S  # noqa: E402
from board_corners import board_corners  # noqa: E402

RUN2 = ROOT / "local-only" / "calibration" / "20261212-run2"
SIMRUN = ROOT / "_tasks" / "2026-12-12-c03-kitting" / "07-sim" / "part-1" / "runs" / "2026-12-13-06-sim-vs-real-cameras"
WIN = {"near": ("h", range(480, 740, 3), (170, 210), -1), "far": ("h", range(530, 740, 3), (535, 575), +1),
       "x_pos": ("v", range(260, 530, 3), (440, 485), -1), "x_neg": ("v", range(260, 530, 3), (735, 805), +1)}   # as compare_real_sim.py
TABLE_Z = -0.0418


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fix-fx", action="store_true"); ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cal = yaml.safe_load((ROOT / "configs" / "calibration" / "cell04_cameras.yaml").read_text())
    c1 = cal["cam1"]; K0 = np.array(c1["K"], float)
    Tbc0 = S.T_from_pose7(c1["T_base_cam"]["xyz"] + c1["T_base_cam"]["quat_xyzw"])
    sol = json.loads((RUN2 / "solve.json").read_text()); Bb = S.T_from_pose7(sol["board"]["T_base_board"]["xyz"] + sol["board"]["T_base_board"]["quat_xyzw"])
    views, obj_all = S.load(RUN2)
    v = [v for v in views if v["cam1"] is not None][0]
    P_ch = (Bb @ np.c_[v["cam1"][0], np.ones(len(v["cam1"][0]))].T)[:3].T; uv_ch = v["cam1"][1].astype(float)
    real = cv2.imread(str(SIMRUN / "real_cam1.jpg")); s = 1920 / real.shape[1]
    C, fits = board_corners(real, WIN)
    Pb_tb = np.array(list(C.keys())); uv_tb = (np.array(list(C.values())) + 0.5) * s - 0.5
    print(f"task-board corners (1920 px): {np.round(uv_tb, 1).tolist()}, edge fits {fits}")
    # initial task-board pose in base: back-project its centre with the current cam1 pose
    def proj(T_base_cam, P, fx):
        K = K0.copy(); K[0, 0] = K[1, 1] = fx
        Pc = (S.inv(T_base_cam) @ np.c_[P, np.ones(len(P))].T)[:3].T
        return cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, np.zeros(5))[0].reshape(-1, 2)

    def board_T(x, y, yaw):
        T = np.eye(4); c_, s_ = math.cos(yaw), math.sin(yaw); T[:2, :2] = [[c_, -s_], [s_, c_]]; T[:3, 3] = [x, y, TABLE_Z]; return T

    def unpack(p):
        Tc = S.T_rt(p[:3], p[3:6]); x, y, yaw = p[6:9]; fx = K0[0, 0] if a.fix_fx else p[9]
        return Tc, board_T(x, y, yaw), fx

    def res(p):
        Tc, Tt, fx = unpack(p)
        P_tb = (Tt @ np.c_[Pb_tb, np.ones(4)].T)[:3].T
        return np.r_[(proj(Tc, P_ch, fx) - uv_ch).ravel(), (proj(Tc, P_tb, fx) - uv_tb).ravel()]

    wb = yaml.safe_load((ROOT / "code" / "sim" / "world" / "cell04_world.yaml").read_text())["frames"]["board"]
    Tw = S.T_from_pose7(wb["xyz"] + wb["quat_xyzw"]); yaw0 = math.atan2(Tw[1, 0], Tw[0, 0])
    p0 = np.r_[cv2.Rodrigues(Tbc0[:3, :3])[0].ravel(), Tbc0[:3, 3], Tw[0, 3], Tw[1, 3], yaw0]
    if not a.fix_fx:
        p0 = np.r_[p0, K0[0, 0]]
    r0 = res(p0).reshape(-1, 2)
    print(f"before: ChArUco {np.sqrt(np.mean(np.sum(r0[:len(uv_ch)]**2, 1))):.2f} px, task board {np.sqrt(np.mean(np.sum(r0[len(uv_ch):]**2, 1))):.2f} px")
    r = least_squares(res, p0, loss="soft_l1", f_scale=2.0)
    Tc, Tt, fx = unpack(r.x); rr = res(r.x).reshape(-1, 2)
    e_ch = np.sqrt(np.mean(np.sum(rr[:len(uv_ch)] ** 2, 1))); e_tb = np.sqrt(np.mean(np.sum(rr[len(uv_ch):] ** 2, 1)))
    rot = S.rot_deg(Tbc0[:3, :3].T @ Tc[:3, :3]); dt = np.linalg.norm(Tc[:3, 3] - Tbc0[:3, 3]) * 1000
    print(f"after: ChArUco {e_ch:.2f} px, task board {e_tb:.2f} px; fx {fx:.1f}; cam1 moved {dt:.1f} mm / {rot:.2f} deg; "
          f"cam1 xyz {np.round(Tc[:3,3],4).tolist()}, height above table {Tc[2,3]-TABLE_Z:.3f} m")
    print(f"task board in base: xyz {np.round(Tt[:3,3],4).tolist()} yaw {math.degrees(math.atan2(Tt[1,0],Tt[0,0])):.2f} deg "
          f"(world model: {np.round(Tw[:3,3],4).tolist()} yaw {math.degrees(yaw0):.2f})")
    # robot-only check: the touch-check TCP projected into the touch image (fingertips)
    for name, T in (("before", Tbc0), ("after", Tc)):
        u = proj(T, np.array([[0.4181, 0.1255, -0.0261]]), K0[0, 0] if name == "before" else fx)[0]
        print(f"  touch TCP projects to ({u[0]:.0f}, {u[1]:.0f}) px with the {name} pose")
    if a.write:
        c1["K"] = [[fx, 0, K0[0, 2]], [0, fx, K0[1, 2]], [0, 0, 1]]
        c1["T_base_cam"] = dict(xyz=Tc[:3, 3].round(5).tolist(), quat_xyzw=np.round(S.quat(Tc[:3, :3]), 6).tolist())
        c1["intrinsics_source"] = (f"fx {fx:.1f} fitted with the pose (fit_cam1.py {time.strftime('%Y-%m-%d')}): ChArUco corners + the flat task board's 4 corners; "
                                   "principal point at the centre, no distortion")
        c1["fit_cam1"] = dict(charuco_rms_px=round(float(e_ch), 3), task_board_rms_px=round(float(e_tb), 3), moved_mm=round(float(dt), 1), rotated_deg=round(float(rot), 2),
                              task_board_in_base=dict(xyz=Tt[:3, 3].round(5).tolist(), yaw_deg=round(math.degrees(math.atan2(Tt[1, 0], Tt[0, 0])), 3)))
        c1["height_above_table_m"] = round(float(Tc[2, 3] - TABLE_Z), 4)
        p = ROOT / "configs" / "calibration" / "cell04_cameras.yaml"; txt = p.read_text()
        hdr = "".join(l + "\n" for l in txt.splitlines() if l.startswith("#")); cal["cam1"] = c1
        p.write_text(hdr + yaml.safe_dump(json.loads(json.dumps(cal, default=float)), sort_keys=False, width=140))
        w = yaml.safe_load((ROOT / "code" / "sim" / "world" / "cell04_world.yaml").read_text())
        T_wb_c1 = S.inv(Tw) @ Tc
        w["frames"]["cam1"].update(xyz=T_wb_c1[:3, 3].round(5).tolist(), quat_xyzw=np.round(S.quat(T_wb_c1[:3, :3]), 6).tolist(),
                                   source=f"fit_cam1.py {time.strftime('%Y-%m-%d')}: ChArUco (robot + cam2 chain) + flat task board corners", confidence="medium")
        w["cameras"]["cam1"]["intrinsics"].update(fx=round(float(fx), 2), fy=round(float(fx), 2), source=c1["intrinsics_source"])
        (ROOT / "code" / "sim" / "world" / "cell04_world.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(w, default=float)), sort_keys=False, width=140))
        print("wrote cell04_cameras.yaml cam1 and cell04_world.yaml cam1")


if __name__ == "__main__":
    main()
