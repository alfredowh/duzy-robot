"""Fit the yellow sun gear's pose (x, y, top-face z in the base frame) to its outline in a wrist frame.

The 3D tip circle (dia 51.0 mm, flat, top face) is projected through the full camera model (K, rational D, T_tcp_cam)
and its outline compared with the observed one: centre (2 px) and size (major axis) give x, y and z together, without
assuming the table height. Then: table z = top z - 16.0 mm, compared with the measured -24 mm.
Run from code/twin's venv:  .venv/bin/python <this> FRAME-cam2.jpg FRAME.json [--tip-d MM] [--h MM]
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


def project(T_cam_base, P):
    pc = (T_cam_base[:3, :3] @ np.asarray(P).T).T + T_cam_base[:3, 3]
    px, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), g.K, g.D)
    return px.reshape(-1, 2)


def circle(c, r, n=180):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th), np.full(n, c[2])]


def outline(img, expect_px):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (12, 35, 120), (40, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if cv2.contourArea(c) > 300]
    c = min(cs, key=lambda c: np.linalg.norm(c.reshape(-1, 2).mean(0) - expect_px))
    return c, m


def fit(img_path, json_path, tip_d=g.GEAR["tip_d"], h=g.GEAR["h"]):
    rec = json.loads(Path(json_path).read_text())
    q = rec["q"]
    T_base_cam = tcp_pose(q) @ g.T_TCP_CAM
    Tc = np.linalg.inv(T_base_cam)
    p_tcp = tcp_pose(q)[:3, 3]
    expect = project(Tc, [[p_tcp[0], p_tcp[1], g.TABLE_Z + h]])[0]
    img = cv2.imread(str(img_path))
    c, mask = outline(img, expect)
    obs = c.reshape(-1, 2).astype(np.float64)
    (ou, ov), (oa, ob), _ = cv2.fitEllipse(c)
    o_major = max(oa, ob) / 2
    o_ctr = np.array([ou, ov])

    def model(x, y, z):
        pts = project(Tc, circle((x, y, z), tip_d / 2))
        (u, v), (a, b), _ = cv2.fitEllipse(pts.astype(np.float32))
        return np.array([u, v]), max(a, b) / 2

    # solve (x, y, z): centre by Newton on (x, y) per z, then z from the size by bisection
    def xy_for(z, x0, y0):
        x, y = x0, y0
        for _ in range(20):
            ctr, _ = model(x, y, z)
            e = ctr - o_ctr
            if np.hypot(*e) < 0.05:
                break
            J = np.zeros((2, 2))
            for k, d in enumerate(((1e-4, 0), (0, 1e-4))):
                J[:, k] = (model(x + d[0], y + d[1], z)[0] - ctr) / 1e-4
            dx = np.linalg.lstsq(J, -e, rcond=None)[0]
            x, y = x + dx[0], y + dx[1]
        return x, y

    lo, hi = g.TABLE_Z + h - 0.15, g.TABLE_Z + h + 0.15
    x, y = p_tcp[0], p_tcp[1]
    for _ in range(40):
        z = (lo + hi) / 2
        x, y = xy_for(z, x, y)
        _, maj = model(x, y, z)
        if maj > o_major:  # too big -> too close to the camera -> gear lower than z (camera above)
            hi = z
        else:
            lo = z
    z = (lo + hi) / 2
    x, y = xy_for(z, x, y)
    # also: x, y if the top face is exactly at the measured table + h
    zm = g.TABLE_Z + h
    xm, ym = xy_for(zm, x, y)
    _, maj_m = model(xm, ym, zm)
    vis = img.copy()
    cv2.drawContours(vis, [c], -1, (0, 0, 255), 2)
    cv2.polylines(vis, [project(Tc, circle((x, y, z), tip_d / 2)).astype(np.int32).reshape(-1, 1, 2)], True,
                  (0, 255, 0), 2)
    cv2.polylines(vis, [project(Tc, circle((xm, ym, zm), tip_d / 2)).astype(np.int32).reshape(-1, 1, 2)], True,
                  (255, 0, 255), 2)
    out = Path(img_path).with_name(Path(img_path).stem + "-fit.jpg")
    u0, v0 = int(o_ctr[0]), int(o_ctr[1])
    cv2.imwrite(str(out), vis[max(0, v0 - 250):v0 + 250, max(0, u0 - 350):u0 + 350])
    cam_rng = float(np.linalg.norm(np.array([x, y, z]) - T_base_cam[:3, 3]))
    return {"observed_px": {"centre": o_ctr.round(1).tolist(), "major_semi_px": round(o_major, 1),
                            "outline_pts": len(obs)},
            "fit_free_z": {"x": round(x, 4), "y": round(y, 4), "z_top": round(z, 4), "table_z": round(z - h, 4),
                           "table_vs_measured_mm": round(1000 * (z - h - g.TABLE_Z), 1), "range_m": round(cam_rng, 3)},
            "fit_at_measured_table": {"x": round(xm, 4), "y": round(ym, 4), "z_top": round(zm, 4),
                                      "major_semi_px_model": round(maj_m, 1)},
            "tcp": p_tcp.round(4).tolist(),
            "gear_vs_tcp_xy_mm": [round(1000 * (xm - p_tcp[0]), 1), round(1000 * (ym - p_tcp[1]), 1)],
            "overlay": str(out)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("img")
    ap.add_argument("json")
    ap.add_argument("--tip-d", type=float, default=51.0)
    ap.add_argument("--h", type=float, default=16.0)
    a = ap.parse_args()
    print(json.dumps(fit(a.img, a.json, a.tip_d / 1000, a.h / 1000), indent=1))
