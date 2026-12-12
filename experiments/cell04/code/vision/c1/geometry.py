"""Tool-frame pose algebra for the C1 offset regressor (KIT-ADR-010). numpy only.

Pose = [x, y, z, qx, qy, qz, qw] (m, unit quaternion), the cell's tcp_pose. An offset or a correction is (dx_mm, dy_mm, dz_mm, dyaw_deg) in the
TOOL frame of the pose it is applied to: translation along the tool axes, rotation about the tool z axis.

Sign convention (the one the label and the server answer use):
    displace(T, o)        pose reached from T by the offset o                  (what collect_c1 commands)
    correction(cur, T)    the tool-frame move that brings cur back to T         (the LABEL; what the model predicts)
    displace(cur, correction(cur, T)) == T
So a label is minus the commanded offset, rotated into the displaced tool frame (a yaw offset turns the frame).
"""
from __future__ import annotations

import math

import numpy as np

KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")


def rot_from_quat(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def displace(pose, off):
    """pose moved by off (dict with KEYS, or a 4-sequence) in its own tool frame"""
    o = off if isinstance(off, dict) else dict(zip(KEYS, off))
    R = rot_from_quat(pose[3:7])
    d = R @ np.array([o["dx_mm"], o["dy_mm"], o["dz_mm"]], float) / 1000.0
    h = math.radians(o["dyaw_deg"]) / 2.0
    q = quat_mul([float(v) for v in pose[3:7]], [0.0, 0.0, math.sin(h), math.cos(h)])
    n = math.sqrt(sum(v * v for v in q))
    return [float(pose[i] + d[i]) for i in range(3)] + [v / n for v in q]


def correction(cur, target):
    """tool-frame move (dict with KEYS) that brings `cur` to `target`; also tilt_deg = the part of the rotation that is NOT about z (must be ~0)"""
    Rc, Rt = rot_from_quat(cur[3:7]), rot_from_quat(target[3:7])
    d = Rc.T @ (np.array(target[:3], float) - np.array(cur[:3], float)) * 1000.0
    Rr = Rc.T @ Rt
    yaw = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, Rr[2, 2]))))
    return {"dx_mm": float(d[0]), "dy_mm": float(d[1]), "dz_mm": float(d[2]), "dyaw_deg": float(yaw), "tilt_deg": float(tilt)}


def distance(a, b):
    """(translation mm, rotation deg) between two poses"""
    t = float(np.linalg.norm(np.array(a[:3], float) - np.array(b[:3], float))) * 1000.0
    Rr = rot_from_quat(a[3:7]).T @ rot_from_quat(b[3:7])
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1.0) / 2.0))))
    return t, ang


def clamp_correction(c, max_xy_mm=3.0, max_z_mm=3.0, max_yaw_deg=3.0):
    """per-axis clamp of a model answer before it is sent as a move (keeps the direction of nothing: a safety cap, not a projection)"""
    return {"dx_mm": max(-max_xy_mm, min(max_xy_mm, c["dx_mm"])), "dy_mm": max(-max_xy_mm, min(max_xy_mm, c["dy_mm"])),
            "dz_mm": max(-max_z_mm, min(max_z_mm, c["dz_mm"])), "dyaw_deg": max(-max_yaw_deg, min(max_yaw_deg, c["dyaw_deg"]))}
