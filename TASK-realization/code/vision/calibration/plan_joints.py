#!/usr/bin/env python3
"""Joint-space calibration poses for cell 04 (KIT-ADR-011): numeric IK on the world model's UF850 FK, so every pose's J5
is known before the arm moves (|J5| >= J5_MIN, same sign as the start: no move_j crosses the wrist singularity).

    ~/venvs/sim/bin/python plan_joints.py <run>   # reads <run>/plan.json (start pose, pivot), writes <run>/joints.json

Rotation diversity comes mostly from roll about the tool axis (J6), which does not move J5.
"""
import json, math, pathlib, sys

import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "sim" / "world"))
import world as W  # noqa: E402
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from capture import TABLE_Z, X_MAX, Z_MIN, align, axis_angle, q2m  # noqa: E402

J5_MIN = 15.0
LIM = [(-2 * math.pi, 2 * math.pi), (-2.30, 2.30), (-4.22, 0.06), (-2 * math.pi, 2 * math.pi), (-2.16, 2.16), (-2 * math.pi, 2 * math.pi)]
# (L, tilt deg, azimuth offset deg, roll deg)
SPEC = [(L, t, az, r) for L, t, az in ((0.20, 30, 0), (0.24, 26, -30), (0.22, 32, 30), (0.26, 30, -10), (0.21, 34, 15), (0.25, 28, -45),
                                          (0.23, 35, 45), (0.27, 32, 0))
        for r in (-70, 70)]


def ik(w, T, seed, q0):
    def res(q):
        F = w.fk_tcp(q)
        e_p = (F[:3, 3] - T[:3, 3]) * 10
        Rerr = F[:3, :3].T @ T[:3, :3]
        e_r = np.array([Rerr[2, 1] - Rerr[1, 2], Rerr[0, 2] - Rerr[2, 0], Rerr[1, 0] - Rerr[0, 1]]) / 2
        return np.r_[e_p, e_r, 0.003 * (q - q0)]
    lo, hi = np.array(LIM, float).T.copy()
    # keep the wrist near the start (no cable wrap): J4 +-45 deg, J6 +-100 deg, J1 +-40 deg
    for j, span in ((0, 40), (3, 45), (5, 100)):
        lo[j] = max(lo[j], q0[j] - math.radians(span)); hi[j] = min(hi[j], q0[j] + math.radians(span))
    r = least_squares(res, np.clip(seed, lo + 1e-6, hi - 1e-6), bounds=(lo, hi))
    F = w.fk_tcp(r.x)
    return r.x, np.linalg.norm(F[:3, 3] - T[:3, 3]) * 1000


def main():
    run = pathlib.Path(sys.argv[1]); pl = json.loads((run / "plan.json").read_text())
    w = W.World.load()
    p0 = pl["start"]["tcp_pose"]; q0 = np.array(pl["start"]["position"]); Q = np.array(pl["pivot"])
    # the FK and the controller differ by ~1.5 cm: plan in FK space around FK(start) so the offsets cancel
    T0 = w.fk_tcp(q0); R0 = T0[:3, :3]; z0 = R0[:, 2]
    s = (TABLE_Z - T0[2, 3]) / z0[2]; Qf = T0[:3, 3] + s * z0
    az0 = math.atan2(z0[1], z0[0])
    out, seed = [], q0
    for L, tilt, daz, roll in SPEC:
        t, a = math.radians(tilt), az0 + math.radians(daz)
        d = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
        T = np.eye(4); T[:3, :3] = align(z0, d) @ R0 @ axis_angle([0, 0, 1], math.radians(roll)); T[:3, 3] = Qf - L * d
        q, err = ik(w, T, q0, q0)
        j5 = math.degrees(q[4]); ok = abs(j5) >= J5_MIN and np.sign(j5) == np.sign(q0[4]) and err < 1.0
        ok &= T[0, 3] <= X_MAX and T[2, 3] >= Z_MIN
        print(f"spec {(L, tilt, daz, roll)} tcp {np.round(T[:3,3],3).tolist()} J {np.round(np.degrees(q),1).tolist()} ik err {err:.2f} mm {'ok' if ok else 'DROP'}")
        if ok:
            out.append({"spec": [L, tilt, daz, roll], "joints": q.tolist(), "fk_tcp": T[:3, 3].tolist()}); seed = q
    (run / "joints.json").write_text(json.dumps(out, indent=1))
    print(len(out), "poses ->", run / "joints.json")


if __name__ == "__main__":
    main()
