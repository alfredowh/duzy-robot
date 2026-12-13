#!/usr/bin/env python3
"""Task board pose in the robot base from ONE live cam1 frame of the re-mounted cam1 (read-only).

Calibration: configs/calibration/cell04_cam1_20261213-0539.json (eye-to-hand, 49 views, base_from_camera ~4 mm / 1.3 deg); the stream
frame is 960x600 = the 1920x1200 calibration halved (K / 2, D unchanged). The frame is undistorted first, the four board edges are
line-fitted (code/sim/brev/board_corners.py, windows in 960x600 px of THIS mount), the corners are back-projected onto the board-top
plane z = TABLE_Z + 12 mm, and x, y, yaw are fitted to them (corner order: near = holders = robot side, x_neg = NIC side).
    board_cam1.py <cam1 960x600 jpg> [--windows JSON] [--overlay out.jpg]"""
import argparse, json, math, pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "sim" / "brev"))
from board_corners import board_corners, W, H, T as TOP  # noqa: E402

CAL = ROOT / "configs" / "calibration" / "cell04_cam1_20261213-0539.json"
TABLE_Z = -0.0418
# re-mounted cam1, 960x600: near (holders) edge = left, far = right, x_neg (NIC) = top, x_pos (SC rail) = bottom
WIN = {"near": ("v", range(95, 250, 3), (388, 422), -1), "far": ("v", range(150, 250, 3), (628, 668), +1),
       "x_neg": ("h", range(412, 492, 3), (60, 95), -1), "x_pos": ("h", range(418, 638, 3), (245, 282), +1)}


def calib(width=960):
    c = json.loads(CAL.read_text())
    s = width / c["image_size"][0]
    K = np.array(c["intrinsics"]["K"], float); K[:2] *= s
    return K, np.array(c["intrinsics"]["D"], float), np.array(c["base_from_camera"]["matrix"], float)


def backproject_undist(uv, K, Tbc, z):
    r = np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T
    d = Tbc[:3, :3] @ r; o = Tbc[:3, 3]
    t = (z - o[2]) / d[2]
    return (o[:, None] + d * t).T


def fit(img, win=WIN):
    K, D, Tbc = calib(img.shape[1])
    und = cv2.undistort(img, K, D)
    C, fits = board_corners(und, win)
    names = list(C.keys()); uv = np.array([C[n] for n in names])
    P = backproject_undist(uv, K, Tbc, TABLE_Z + TOP)[:, :2]
    B = np.array([n[:2] for n in names])
    # 2D Procrustes: P = R B + t
    bc, pc = B.mean(0), P.mean(0)
    M = (B - bc).T @ (P - pc); U, S, Vt = np.linalg.svd(M); R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = (U @ Vt).T
    t = pc - R @ bc
    res = P - (B @ R.T + t)
    side = {"near": np.linalg.norm(P[0] - P[1]), "far": np.linalg.norm(P[2] - P[3]), "x_pos": np.linalg.norm(P[1] - P[2]), "x_neg": np.linalg.norm(P[3] - P[0])}
    return {"x": float(t[0]), "y": float(t[1]), "yaw_deg": math.degrees(math.atan2(R[1, 0], R[0, 0])), "corners_base_mm": (P * 1000).round(1).tolist(),
            "corners_px_undist": uv.round(1).tolist(), "resid_mm": (np.linalg.norm(res, axis=1) * 1000).round(1).tolist(),
            "sides_mm": {k: round(v * 1000, 1) for k, v in side.items()}, "model_sides_mm": {"near/far": W * 1000, "x_pos/x_neg": H * 1000},
            "edge_fits": fits}, und, uv


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("img"); ap.add_argument("--overlay"); a = ap.parse_args()
    img = cv2.imread(a.img)
    r, und, uv = fit(img)
    print(json.dumps(r, indent=1))
    if a.overlay:
        for i in range(4):
            cv2.line(und, tuple(int(v) for v in uv[i]), tuple(int(v) for v in uv[(i + 1) % 4]), (0, 0, 255), 1)
        cv2.imwrite(a.overlay, und)


if __name__ == "__main__":
    main()
