"""Gear pose from the visible tooth-tip arc in a wrist frame (works when the near half is washed out).

Mask: Lab b* > T (yellow vs white). Tips: the farthest mask pixel in each 15 deg bin (= the tooth pitch) around the blob
centre, kept if > 0.88 of the largest. Model: the 3D tip circle (dia 51.0 mm, horizontal, at the top face) projected
through K, rational D, T_tcp_cam from the frame's joints; fit (x, y, z_top) by damped Gauss-Newton on the pixel
distance tip -> projected circle. Also the fit with z fixed at the measured table + h (x, y only).
Run from code/twin's venv:  .venv/bin/python <this> FRAME-cam2.jpg FRAME.json [--b 6]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/eeschner/duzy-robot/code/twin")
sys.path.insert(0, str(Path(__file__).parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import gear_probe as g  # noqa: E402
from trajectory import tcp_pose  # noqa: E402

TH = np.linspace(0, 2 * np.pi, 1440, endpoint=False)


def proj(Tc, P):
    pc = (Tc[:3, :3] @ np.asarray(P, float).T).T + Tc[:3, 3]
    px, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), g.K, g.D)
    return px.reshape(-1, 2)


def curve(Tc, p, r):
    return proj(Tc, np.c_[p[0] + r * np.cos(TH), p[1] + r * np.sin(TH), np.full(TH.size, p[2])])


def resid(Tc, p, r, tips):
    c = curve(Tc, p, r)
    d = np.linalg.norm(tips[:, None, :] - c[None, :, :], axis=2)
    return d.min(1)


def solve(Tc, p0, r, tips, free_z=True, iters=60):
    p = np.array(p0, float)
    idx = [0, 1, 2] if free_z else [0, 1]
    lam = 1e-3
    cost = (resid(Tc, p, r, tips) ** 2).sum()
    for _ in range(iters):
        r0 = resid(Tc, p, r, tips)
        J = np.zeros((len(r0), len(idx)))
        for k, i in enumerate(idx):
            dp = p.copy()
            dp[i] += 1e-5
            J[:, k] = (resid(Tc, dp, r, tips) - r0) / 1e-5
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -J.T @ r0)
        pn = p.copy()
        pn[idx] += step
        cn = (resid(Tc, pn, r, tips) ** 2).sum()
        if cn < cost:
            p, cost, lam = pn, cn, lam * 0.3
            if np.abs(step).max() < 1e-7:
                break
        else:
            lam *= 10
    rr = resid(Tc, p, r, tips)
    # 1-sigma from the Jacobian at the optimum
    J = np.zeros((len(rr), len(idx)))
    for k, i in enumerate(idx):
        dp = p.copy()
        dp[i] += 1e-5
        J[:, k] = (resid(Tc, dp, r, tips) - rr) / 1e-5
    s2 = (rr ** 2).sum() / max(1, len(rr) - len(idx))
    try:
        sig = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2))
    except np.linalg.LinAlgError:
        sig = np.full(len(idx), np.nan)
    return p, rr, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img")
    ap.add_argument("json")
    ap.add_argument("--b", type=float, default=6.0)
    ap.add_argument("--tip-d", type=float, default=51.0)
    ap.add_argument("--h", type=float, default=16.0)
    a = ap.parse_args()
    r, h = a.tip_d / 2000, a.h / 1000
    q = json.loads(Path(a.json).read_text())["q"]
    T = tcp_pose(q)
    Tbc = T @ g.T_TCP_CAM
    Tc = np.linalg.inv(Tbc)
    img = cv2.imread(a.img)
    exp = proj(Tc, [[T[0, 3], T[1, 3], g.TABLE_Z + h]])[0]
    b = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 2].astype(int) - 128
    m = ((b > a.b) * 255).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
    k = 1 + int(np.argmin([np.linalg.norm(cen[i] - exp) if st[i, 4] > 300 else 1e9 for i in range(1, n)]))
    # the gear = every yellow component near the chosen one (close up, the white top face splits the tooth ring from
    # the lit bore wall); centre = their enclosing circle's
    near = [i for i in range(1, n) if st[i, 4] > 30 and np.linalg.norm(cen[i] - cen[k]) < 0.6 * max(st[k, 2], st[k, 3]) + 120]
    ys, xs = np.nonzero(np.isin(lab, near) & (m > 0))
    (cx, cy), _ = cv2.minEnclosingCircle(np.c_[xs, ys].astype(np.float32))
    c0 = np.array([cx, cy])
    ang = np.arctan2(ys - c0[1], xs - c0[0])
    dist = np.hypot(xs - c0[0], ys - c0[1])
    tips = []
    for lo in np.arange(-np.pi, np.pi, np.radians(15)):
        sel = (ang >= lo) & (ang < lo + np.radians(15))
        if sel.any():
            j = np.argmax(np.where(sel, dist, -1))
            tips.append((xs[j], ys[j], dist[j]))
    tips = np.array(tips, float)
    tips = tips[tips[:, 2] > 0.88 * tips[:, 2].max()][:, :2]
    p0 = [T[0, 3], T[1, 3], g.TABLE_Z + h]
    pf, rf, sf = solve(Tc, p0, r, tips, True)
    pm, rm, sm = solve(Tc, [pf[0], pf[1], g.TABLE_Z + h], r, tips, False)
    vis = img.copy()
    for (u, v) in tips:
        cv2.circle(vis, (int(u), int(v)), 4, (0, 0, 255), -1)
    cv2.polylines(vis, [curve(Tc, pf, r).astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 1)
    cv2.polylines(vis, [curve(Tc, pm, r).astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 1)
    u0, v0 = int(c0[0]), int(c0[1])
    out = Path(a.img).with_name(Path(a.img).stem + "-arcfit.jpg")
    cv2.imwrite(str(out), cv2.resize(vis[max(0, v0 - 120):v0 + 120, max(0, u0 - 160):u0 + 160], None, fx=3, fy=3,
                                     interpolation=cv2.INTER_NEAREST))
    res = {"tips": len(tips), "arc_deg": len(tips) * 15,
           "free": {"x": round(pf[0], 4), "y": round(pf[1], 4), "z_top": round(pf[2], 4),
                    "sigma_mm": (sf * 1000).round(1).tolist(), "rms_px": round(float(np.sqrt((rf ** 2).mean())), 2),
                    "table_z": round(pf[2] - h, 4), "table_vs_measured_mm": round(1000 * (pf[2] - h - g.TABLE_Z), 1)},
           "z_fixed_measured": {"x": round(pm[0], 4), "y": round(pm[1], 4), "z_top": round(pm[2], 4),
                                "sigma_mm": (sm * 1000).round(1).tolist(),
                                "rms_px": round(float(np.sqrt((rm ** 2).mean())), 2)},
           "camera_range_m": round(float(np.linalg.norm(pf - Tbc[:3, 3])), 3),
           "tcp": T[:3, 3].round(4).tolist(),
           "gear_minus_tcp_mm": (1000 * (pm[:2] - T[:2, 3])).round(1).tolist(), "overlay": str(out)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
