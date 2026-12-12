#!/usr/bin/env python3
"""Live robot view: joint positions, TCP pose and a 3D stick model of the UFactory 850 (moves nothing).

    set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
    ~/venvs/cell/bin/python live_robot.py [--hz 5]

Kinematics from the organisers' URDF (cell_description/urdf/uf850.urdf.xacro, joint origins J1..J6).
The window shows the arm from the side and from above, the joint angles in degrees, the TCP reported by the
controller and the one computed here (a check of the model), and the gripper width.
"""
import argparse, math, os, sys, time

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from cell_api import Cell, CellError

# (xyz, rpy) of each joint's origin in its parent, URDF uf850.urdf.xacro; every joint turns about its local z
CHAIN = [
    ((0, 0, 0.364), (0, 0, 0)),
    ((0, 0, 0), (1.5708, -1.5708, 0)),
    ((0.39, 0, 0), (-3.1416, 0, -1.5708)),
    ((0.15, 0.426, 0), (-1.5708, 0, 0)),
    ((0, 0, 0), (-1.5708, 0, 0)),
    ((0, -0.09, 0), (1.5708, 0, 0)),
]


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rz(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk(q):
    """Points of base, J1..J6 and flange in the base frame."""
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for (xyz, ang), qi in zip(CHAIN, q):
        A = np.eye(4); A[:3, :3] = rpy(*ang); A[:3, 3] = xyz
        R = np.eye(4); R[:3, :3] = rz(qi)
        T = T @ A @ R
        pts.append(T[:3, 3].copy())
    return np.array(pts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=5.0)
    a = ap.parse_args()
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        print("set CELL_HOST and CELL_TOKEN first"); return 2
    cell = Cell(host, token, timeout_s=8)
    plt.ion()
    fig = plt.figure("Cell 04 - UFactory 850 live", figsize=(11, 6))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    axt = fig.add_subplot(1, 2, 2); axt.axis("off")
    while plt.fignum_exists(fig.number):
        t0 = time.time()
        try:
            s = cell.state()
            try:
                g = cell.gripper_state()
            except CellError:
                g = {}
        except CellError as e:
            axt.clear(); axt.axis("off"); axt.text(0, 0.5, f"cell: {e}", fontsize=11); plt.pause(1.0); continue
        q = s["position"]
        pts = fk(q)
        ax3.clear()
        ax3.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", lw=4, ms=6, color="tab:blue")
        ax3.scatter(*pts[-1], s=80, color="tab:red")
        tcp = s.get("tcp_pose") or [float("nan")] * 3
        ax3.scatter(tcp[0], tcp[1], tcp[2], s=60, marker="x", color="black")
        ax3.set_xlim(-0.6, 0.9); ax3.set_ylim(-0.75, 0.75); ax3.set_zlim(0, 1.2)
        ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
        ax3.set_title("blue: model from joints, x: controller TCP")
        lines = [f"mode: {s.get('mode')}   moving: {s.get('moving')}", ""]
        cur = s.get("current") or s.get("extras", {}).get("current") or []
        for i, qi in enumerate(q):
            c = f"   current {cur[i]:+6.2f}" if i < len(cur) and cur[i] is not None else ""
            lines.append(f"J{i + 1}: {math.degrees(qi):+8.2f} deg{c}")
        lines += ["", "TCP (controller) [m]: x {:.3f}  y {:.3f}  z {:.3f}".format(*tcp[:3]),
                  "flange (model)   [m]: x {:.3f}  y {:.3f}  z {:.3f}".format(*pts[-1])]
        if g:
            w = g.get("width")
            lines += ["", f"gripper width: {w * 1000:.1f} mm" if w == w and w is not None else "gripper width: unknown",
                      f"grip detected: {g.get('grip_detected')}"]
        ex = s.get("extras") or {}
        if "estimated_tcp_wrench_0" in ex:
            f = [ex.get(f"estimated_tcp_wrench_{i}", float("nan")) for i in range(3)]
            lines += ["", "est. TCP force [N]: {:+.1f} {:+.1f} {:+.1f}".format(*f)]
        lines += ["", time.strftime("%H:%M:%S")]
        axt.clear(); axt.axis("off")
        axt.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=11)
        plt.pause(max(0.01, 1.0 / a.hz - (time.time() - t0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
