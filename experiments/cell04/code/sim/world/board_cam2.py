#!/usr/bin/env python3
"""Task board in the robot base from ONE cam2 still at a known TCP pose (read-only; no arm command).

cam2 = the flange fisheye with its own intrinsics (rational) and hand-eye (configs/calibration/cell04_cameras.yaml, leave-one-out 2.3 mm rms).
  project(still, T_base_board)  -> pixels of the board model (top corners, holder bases, parked grip points) for an overlay
  backproject(still, px, z)     -> base xy of raw stream pixels on the horizontal plane z (base frame)
  fit_board(still, obs)         -> board x, y, yaw in base from observed raw pixels of known board points (least squares on the
                                   reprojection error, z fixed to the table plane)
The stream frames are 960x720 = the 2048x1536 calibration scaled by 0.46875 (plug_axis.scaled_K)."""
import json, math, pathlib, sys

import cv2
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
CAL = yaml.safe_load((ROOT / "configs" / "calibration" / "cell04_cameras.yaml").read_text())["cam2"]
WORLD = yaml.safe_load((ROOT / "code" / "sim" / "world" / "cell04_world.yaml").read_text())["frames"]
W, H, TOP = 0.2125, 0.25, 0.012       # board size and top-face height (code/sim/brev/board_corners.py)
TABLE_Z = -0.0418


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def T(xyz, q):
    M = np.eye(4); M[:3, :3] = quat_R(q); M[:3, 3] = xyz; return M


def board_T(x, y, yaw):
    M = np.eye(4); c, s = math.cos(yaw), math.sin(yaw); M[:2, :2] = [[c, -s], [s, c]]; M[:3, 3] = [x, y, TABLE_Z]; return M


def board_old():
    b = WORLD["board"]; R = quat_R(b["quat_xyzw"]); return b["xyz"][0], b["xyz"][1], math.atan2(R[1, 0], R[0, 0])


# board-frame points (m): top corners and the holder bases on the board top; names used for the overlay and the observations
PTS = {"c_near_xneg": (-W / 2, -H / 2, TOP), "c_near_xpos": (W / 2, -H / 2, TOP), "c_far_xpos": (W / 2, H / 2, TOP), "c_far_xneg": (-W / 2, H / 2, TOP),
       "holder_sfp": tuple(WORLD["holder_sfp"]["xyz"]), "holder_sc": tuple(WORLD["holder_sc"]["xyz"]),
       "port_b": tuple(WORLD["port_b"]["xyz"])}


def cam(still, width=960):
    he = CAL["hand_eye"]["T_tcp_cam"]
    Tbt = T(still["tcp_pose"][:3], still["tcp_pose"][3:7])
    Tbc = Tbt @ T(he["xyz"], he["quat_xyzw"])
    K = np.asarray(CAL["K"], float).copy(); K[:2] *= width / float(CAL["size"][0])
    return Tbc, K, np.asarray(CAL["D"], float)


def project(still, Tbb, names=PTS, width=960):
    Tbc, K, D = cam(still, width)
    P = np.array([list(names[n]) + [1] for n in names]).T
    Pc = (np.linalg.inv(Tbc) @ Tbb @ P)[:3].T
    uv = cv2.projectPoints(Pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    return {n: (uv[i], Pc[i, 2] > 0) for i, n in enumerate(names)}


def backproject(still, px, z, width=960):
    Tbc, K, D = cam(still, width)
    u = cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    rays = Tbc[:3, :3] @ np.c_[u, np.ones(len(u))].T
    o = Tbc[:3, 3]
    t = (z - o[2]) / rays[2]
    return (o[:, None] + rays * t).T


def fit_board(still, obs, x0, width=960):
    """obs: {name: (u, v)} raw pixels -> (x, y, yaw), rms px"""
    from scipy.optimize import least_squares
    names = {n: PTS[n] for n in obs}
    tgt = np.array([obs[n] for n in obs], float)

    def res(p):
        pr = project(still, board_T(*p), names, width)
        return (np.array([pr[n][0] for n in names]) - tgt).ravel()
    r = least_squares(res, x0)
    return r.x, float(np.sqrt(np.mean(r.fun ** 2))), r


def overlay(img, still, Tbb, color=(0, 0, 255)):
    out = img.copy()
    pr = project(still, Tbb, width=img.shape[1])
    for n, (uv, ok) in pr.items():
        if ok and np.all(np.isfinite(uv)):
            cv2.circle(out, tuple(int(v) for v in uv), 6, color, 2)
            cv2.putText(out, n, (int(uv[0]) + 6, int(uv[1]) - 4), 0, 0.45, color, 1)
    cs = [pr[n][0] for n in ("c_near_xneg", "c_near_xpos", "c_far_xpos", "c_far_xneg")]
    for i in range(4):
        a, b = cs[i], cs[(i + 1) % 4]
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), color, 1)
    return out


if __name__ == "__main__":
    # overlay the OLD board model on a cam2 still: python board_cam2.py <stills.jsonl> <tag> <cam2 jpg> <out jpg> [x y yaw_deg]
    st = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    still = [s for s in st if s["tag"] == sys.argv[2]][-1]
    img = cv2.imread(sys.argv[3])
    x, y, yaw = board_old() if len(sys.argv) < 8 else (float(sys.argv[5]), float(sys.argv[6]), math.radians(float(sys.argv[7])))
    cv2.imwrite(sys.argv[4], overlay(img, still, board_T(x, y, yaw)))
    print("board", round(x, 4), round(y, 4), round(math.degrees(yaw), 2))
