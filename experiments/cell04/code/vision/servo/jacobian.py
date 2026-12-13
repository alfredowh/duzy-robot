"""Per-pose image Jacobian of cam2 (KIT-ADR-010): how many pixels the scene shifts per mm of tool motion.

Four test moves at the look pose: +2 / -2 mm along tool x and tool y (the tool frame from the tcp_pose quaternion, orientation held).
After each move cam2 is compared with the image taken at the look pose (estimate_offset(after, before)); the four (move mm, shift px) pairs
give a least-squares 2x2 J with [dx_px, dy_px] = J @ [tx_mm, ty_mm]. The correction for an offset (current vs goal) is
    move_mm = Jinv @ (-[dx_px, dy_px])      (tool x, tool y)
J is stored PER POSE NAME and never reused across poses (the camera is not on the tool axis and the scene depth differs).
Files: local-only/vision/jacobians/<pose>.json of the MAIN checkout (not synced).
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import time

import numpy as np

STEP_MM = 2.0


def local_only_root():
    """local-only/ of the MAIN checkout; env VISION_LOCAL_ONLY overrides it (offline tests point it at a tmp dir)"""
    import os
    if os.environ.get("VISION_LOCAL_ONLY"):
        return pathlib.Path(os.environ["VISION_LOCAL_ONLY"])
    here = pathlib.Path(__file__).resolve().parent
    try:
        common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        root = pathlib.Path(common).parent / "TASK-realization"
        if root.is_dir():
            return root / "local-only"
    except (OSError, subprocess.CalledProcessError):
        pass
    return here.parents[2] / "local-only"


def rot_from_quat(q):
    x, y, z, w = q
    n = (x * x + y * y + z * z + w * w) ** 0.5
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tool_to_base(tcp_pose, tool_xy_mm):
    """a displacement (tx, ty) mm in the tool frame -> the new tcp_pose (position moved, orientation unchanged)"""
    R = rot_from_quat(tcp_pose[3:7])
    d = R @ np.array([tool_xy_mm[0], tool_xy_mm[1], 0.0]) / 1000.0
    return [float(tcp_pose[i] + d[i]) for i in range(3)] + [float(v) for v in tcp_pose[3:7]]


def plan_test_moves(tcp_pose, step_mm=STEP_MM):
    """the four target tcp_poses (dry: nothing is sent): +x, -x, +y, -y in the tool frame"""
    out = []
    for name, t in (("+x", (step_mm, 0)), ("-x", (-step_mm, 0)), ("+y", (0, step_mm)), ("-y", (0, -step_mm))):
        out.append({"name": name, "move_mm": list(t), "tcp_pose": tool_to_base(tcp_pose, t)})
    return out


def fit_jacobian(moves_mm, shifts_px):
    """least squares J (2x2, px per mm) from N >= 2 (move, shift) pairs; returns dict(J, Jinv, cond, rms_px)"""
    M = np.array(moves_mm, float)  # N x 2
    P = np.array(shifts_px, float)  # N x 2
    if len(M) < 2:
        raise ValueError("need at least two moves")
    X, *_ = np.linalg.lstsq(M, P, rcond=None)  # M @ X = P  ->  J = X.T
    J = X.T
    cond = float(np.linalg.cond(J))
    res = P - M @ X
    out = {"J": J.tolist(), "cond": cond, "rms_px": float(np.sqrt((res ** 2).mean())),
           "px_per_mm_x": float(np.linalg.norm(J[:, 0])), "px_per_mm_y": float(np.linalg.norm(J[:, 1]))}
    out["Jinv"] = np.linalg.inv(J).tolist() if cond < 1e3 else None
    return out


def px_to_mm(offset_px, J_inv):
    """tool x, y move in mm that cancels the offset (current vs goal), from the inverse Jacobian"""
    v = np.asarray(J_inv, float) @ (-np.asarray(offset_px, float))
    return float(v[0]), float(v[1])


def jacobian_path(pose, root=None):
    """default root: local-only/vision/jacobians, or jacobians-sim under VISION_BACKEND=sim (KIT-ADR-015 am.1: the sim never overwrites
    the real arm's measured Jacobian)"""
    if not root:
        import os
        root = local_only_root() / "vision" / ("jacobians-sim" if os.environ.get("VISION_BACKEND", "cell").strip().lower() == "sim" else "jacobians")
    return pathlib.Path(root) / f"{pose}.json"


def save_jacobian(pose, fit, extra=None, root=None):
    p = jacobian_path(pose, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"pose": pose, "saved": time.strftime("%Y-%m-%dT%H:%M:%S"), **fit, **(extra or {})}, indent=1) + "\n")
    return p


def load_jacobian(pose, root=None):
    p = jacobian_path(pose, root)
    return json.loads(p.read_text()) if p.is_file() else None
