#!/usr/bin/env python3
"""Nonlinear cam2 hand-eye refinement over one or more capture runs (KIT-ADR-011 am. 3). Reads local files only.

Unknowns: X = T_tcp_cam2 (6) and one board pose in base per run (6 each; a board moved between runs is fine). Residual: the
cam2 reprojection of every ChArUco corner, pixel = proj(inv(T_base_tcp_i @ X) @ T_base_board_run @ corner), with fixed
intrinsics. Started from the closed-form solution (cv2.calibrateHandEye, Daniilidis) of the first run. A run whose own board
spread (closed form) is above 5 mm is flagged (board moved during it) and left out unless --keep-moved.
Reports the reprojection RMS, per-run board, leave-one-pose-out prediction (px, mm), and the distance to another calibration.

    ~/venvs/sim/bin/python refine.py <run> [<run> ...] [--intrinsics-from <run> ...] [--compare other.json] [--write]
"""
import argparse, json, math, pathlib, sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import solve as S  # noqa: E402


def T_of(p):
    return S.T_rt(p[:3], p[3:6])


def p_of(T):
    return np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]


def project(K, D, Pc):
    p, _ = cv2.projectPoints(Pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return p.reshape(-1, 2)


def residuals(x, views, K, D, n_runs):
    X = T_of(x[:6]); out = []
    for v in views:
        Tb = T_of(x[6 + 6 * v["run"]: 12 + 6 * v["run"]])
        T_c_b = S.inv(v["tcp"] @ X) @ Tb
        o, im = v["cam2"][0], v["cam2"][1]
        Pc = (T_c_b[:3, :3] @ o.T).T + T_c_b[:3, 3]
        out.append((project(K, D, Pc) - im).ravel())
    return np.concatenate(out)


def solve(views, K, D, X0, boards0):
    x0 = np.r_[p_of(X0), *[p_of(B) for B in boards0]]
    r = least_squares(residuals, x0, args=(views, K, D, len(boards0)), loss="huber", f_scale=2.0, x_scale="jac")
    X = T_of(r.x[:6]); boards = [T_of(r.x[6 + 6 * k: 12 + 6 * k]) for k in range(len(boards0))]
    res = residuals(r.x, views, K, D, len(boards0)).reshape(-1, 2)
    return X, boards, float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--intrinsics-from", nargs="*", default=[]); ap.add_argument("--compare")
    ap.add_argument("--keep-moved", action="store_true")
    a = ap.parse_args()
    runs = [pathlib.Path(r).resolve() for r in a.runs]
    per_run = [S.load(r)[0] for r in runs]
    extra = [v for d in a.intrinsics_from for v in S.load(pathlib.Path(d).resolve())[0]]
    allv = [v for vs in per_run for v in vs]
    _, cals, best = S.calib_cam2(allv, extra)
    K, D = cals["rational"]["K"], cals["rational"]["D"]
    print(f"intrinsics (rational) rms {cals['rational']['rms']:.3f} px over {cals['rational']['n_views_intrinsics']} views, fx {K[0,0]:.1f}")
    views, boards0, X0 = [], [], None
    for k, (run, vs) in enumerate(zip(runs, per_run)):
        vs = [v for v in vs if v["cam2"] is not None]
        rv, tv = [], []
        for v in vs:
            ok, r, t = cv2.solvePnP(v["cam2"][0], v["cam2"][1], K, D); rv.append(r); tv.append(t)
        he, hb = S.hand_eye(vs, dict(rvecs=rv, tvecs=tv))
        h = he.get("daniilidis") or he[hb]
        flag = h["pos_rms_mm"] > 5
        print(f"run {run.name}: {len(vs)} poses, closed-form board spread {h['pos_rms_mm']:.2f} mm{'  MOVED -> left out' if flag and not a.keep_moved else ''}")
        if flag and not a.keep_moved:
            continue
        if X0 is None:
            X0 = h["X"]
        rk = len(boards0); boards0.append(h["board"])
        for v in vs:
            v = dict(v); v["run"] = rk; views.append(v)
    X, boards, rms = solve(views, K, D, X0, boards0)
    print(f"refined: reprojection rms {rms:.3f} px over {len(views)} poses; X t {np.round(X[:3,3]*1000,2).tolist()} mm")
    for k, B in enumerate(boards):
        print(f"  board {k}: {np.round(B[:3,3],4).tolist()}")
    # leave one pose out: refit without pose j, predict its corners from its robot pose
    px, mm = [], []
    for j in range(len(views)):
        vj = views[j]; rest = views[:j] + views[j + 1:]
        Xj, Bj, _ = solve(rest, K, D, X, boards)
        T_c_b = S.inv(vj["tcp"] @ Xj) @ Bj[vj["run"]]
        o, im = vj["cam2"][0], vj["cam2"][1]
        Pc = (T_c_b[:3, :3] @ o.T).T + T_c_b[:3, 3]
        px.append(float(np.sqrt(np.mean(np.sum((project(K, D, Pc) - im) ** 2, axis=1)))))
        ok, r, t = cv2.solvePnP(o, im, K, D); mm.append(float(np.linalg.norm(t.ravel() - T_c_b[:3, 3]) * 1000))
    print(f"leave-one-pose-out: {np.sqrt(np.mean(np.square(px))):.2f} px rms (max {max(px):.2f}), board position {np.sqrt(np.mean(np.square(mm))):.2f} mm rms (max {max(mm):.2f})")
    out = dict(X=dict(xyz=X[:3, 3].tolist(), quat_xyzw=S.quat(X[:3, :3])), reproj_rms_px=rms, loo_px_rms=float(np.sqrt(np.mean(np.square(px)))),
               loo_mm_rms=float(np.sqrt(np.mean(np.square(mm)))), boards=[dict(xyz=B[:3, 3].tolist(), quat_xyzw=S.quat(B[:3, :3])) for B in boards],
               runs=[str(r) for r in runs], K=K.tolist(), D=np.ravel(D).tolist())
    if a.compare:
        out["compare"] = S.compare_other(a.compare, X, K); print("vs other:", out["compare"])
    (runs[-1] / "refine.json").write_text(json.dumps(out, indent=1, default=float)); print("wrote", runs[-1] / "refine.json")


if __name__ == "__main__":
    main()
