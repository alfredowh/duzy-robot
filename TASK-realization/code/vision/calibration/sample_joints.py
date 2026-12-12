#!/usr/bin/env python3
"""Joint-space calibration poses by sampling around the start (KIT-ADR-011): each candidate is kept only if the board,
projected into cam2 through FK + a first hand-eye estimate, is fully in the image above the gripper, |J5| >= 15 deg
(same sign as the start), the TCP is in the safe box, and it adds rotation diversity. Writes <run>/joints.json.

    ~/venvs/sim/bin/python sample_joints.py <run> <first-solve.json> [--n 10]
"""
import argparse, json, math, pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "sim" / "world"))
import world as W  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import board as B  # noqa: E402
from capture import X_MAX, Z_MIN  # noqa: E402


def T7(d):
    return W.T_from_pose7([*d["xyz"], *d["quat_xyzw"]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("solve"); ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    run = pathlib.Path(a.run); pl = json.loads((run / "plan.json").read_text()); s = json.loads(pathlib.Path(a.solve).read_text())
    w = W.World.load(); q0 = np.array(pl["start"]["position"])
    K = np.array(s["cam2"]["K"]); D = np.array(s["cam2"]["D"]); Wd, Hd = s["cam2"]["size"]
    X = T7(s["cam2"]["hand_eye"]["T_tcp_cam"]); Bb = T7(s["board"]["T_base_board"])
    obj = B.make_board().getChessboardCorners()
    pb = (Bb @ np.c_[obj, np.ones(len(obj))].T)[:3].T
    rng = np.random.default_rng(7)
    span = np.radians([12, 8, 8, 25, 18, 75])
    kept, Rs = [], []
    for _ in range(20000):
        q = q0 + rng.uniform(-1, 1, 6) * span
        j5 = math.degrees(q[4])
        if abs(j5) < 15 or np.sign(q[4]) != np.sign(q0[4]):
            continue
        Tt = w.fk_tcp(q)
        if Tt[0, 3] > X_MAX or Tt[2, 3] < Z_MIN + 0.03 or abs(Tt[1, 3]) > 0.2:
            continue
        Tc = Tt @ X
        pc = (W.inv(Tc) @ np.c_[pb, np.ones(len(pb))].T)[:3].T
        if (pc[:, 2] < 0.12).any() or (pc[:, 2] > 0.45).any():
            continue
        uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D); uv = uv.reshape(-1, 2)
        if (uv[:, 0] < 150).any() or (uv[:, 0] > Wd - 150).any() or (uv[:, 1] < 100).any() or (uv[:, 1] > 0.55 * Hd).any():
            continue
        R = Tt[:3, :3]
        if Rs and min(math.degrees(math.acos(np.clip((np.trace(R.T @ r) - 1) / 2, -1, 1))) for r in Rs) < 14:
            continue
        kept.append({"joints": q.tolist(), "fk_tcp": Tt[:3, 3].tolist(), "j5": j5, "dist_m": float(pc[:, 2].mean())}); Rs.append(R)
        if len(kept) >= a.n:
            break
    # visit order: nearest neighbour in joint space from the start
    order, cur, left = [], q0, kept[:]
    while left:
        k = min(range(len(left)), key=lambda i: np.abs(np.array(left[i]["joints"]) - cur).max()); cur = np.array(left[k]["joints"]); order.append(left.pop(k))
    for o in order:
        print(f"J {np.round(np.degrees(o['joints']),1).tolist()} tcp {np.round(o['fk_tcp'],3).tolist()} dist {o['dist_m']:.2f} m")
    (run / "joints.json").write_text(json.dumps(order, indent=1)); print(len(order), "poses ->", run / "joints.json")


if __name__ == "__main__":
    main()
