"""Per-pose image Jacobian of cam2 (KIT-ADR-010): how many pixels the scene shifts per mm of tool motion.

Four test moves at the look pose: +2 / -2 mm along tool x and tool y (the tool frame from the tcp_pose quaternion, orientation held).
After each move cam2 is compared with the image taken at the look pose (estimate_offset(after, before)); the four (move mm, shift px) pairs
give a least-squares 2x2 J with [dx_px, dy_px] = J @ [tx_mm, ty_mm]. The correction for an offset (current vs goal) is
    move_mm = Jinv @ (-[dx_px, dy_px])      (tool x, tool y)
J is stored PER POSE NAME and never reused across poses (the camera is not on the tool axis and the scene depth differs).
Files: local-only/vision/jacobians/<pose>.json of the MAIN checkout (not synced).

Measured yaw response (KIT-ADR-008 am.15). Two more test moves, +-1 deg about the tool z, give the 3x3 response
    [dx_px, dy_px, rot_deg] = J3 @ [tx_mm, ty_mm, yaw_deg]
with the cross terms: a rotation about the TCP shifts the far board features (about 150 mm ahead) in the image, which a 2x2 J plus an
assumed "image deg = tool deg" reads partly as translation; and the sign of the image rotation is measured, not assumed (on the arm the
assumed sign made every grasp yaw step double the yaw: -0.35 -> -0.50 -> -0.90 -> -1.74 deg, run 0251). The correction is
    move = -J3inv @ [dx_px, dy_px, rot_deg]      (tool x mm, tool y mm, yaw deg)
It is used only when yaw_response_ok() says the fit is well conditioned (row-equilibrated condition number, a visible rotation gain, a
small fit residual); otherwise the caller stays translation-only and logs why. Fields added to <pose>.json: J3, J3inv, cond3, rms3_px,
rms3_deg, moves3, shifts3, yaw_step_deg, yaw_ok, yaw_why. Files without them (older measurements) keep working: no J3 = translation only.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import time

import numpy as np

STEP_MM = 2.0
YAW_STEP_DEG = 1.0
COND3_MAX = 20.0        # condition number of the row-equilibrated J3 (each row divided by its norm: units do not matter)
ROT_GAIN_MIN = 0.3      # |image deg per tool deg|: below it the yaw is not observable in cam2
RMS3_PX_MAX, RMS3_DEG_MAX = 1.5, 0.2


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


def plan_yaw_moves(step_deg=YAW_STEP_DEG):
    """the two rotation test moves (tool-frame deltas about the tool z at the look pose)"""
    return [{"name": "+yaw", "move": [0.0, 0.0, step_deg]}, {"name": "-yaw", "move": [0.0, 0.0, -step_deg]}]


def fit_response3(moves, shifts):
    """least-squares 3x3 J3 from N >= 3 (move [tx mm, ty mm, yaw deg], image [dx px, dy px, rot deg]) pairs, cross terms included.
    -> dict(J3, J3inv, cond3, rms3_px, rms3_deg, yaw_ok, yaw_why)"""
    M = np.array(moves, float)
    P = np.array(shifts, float)
    if M.ndim != 2 or M.shape[1] != 3 or len(M) < 3 or np.linalg.matrix_rank(M) < 3:
        return {"J3": None, "J3inv": None, "yaw_ok": False, "yaw_why": "fewer than 3 independent moves (x, y, yaw)"}
    X, *_ = np.linalg.lstsq(M, P, rcond=None)
    J3 = X.T
    res = P - M @ X
    out = {"J3": J3.tolist(), "rms3_px": float(np.sqrt((res[:, :2] ** 2).mean())), "rms3_deg": float(np.sqrt((res[:, 2] ** 2).mean()))}
    rn = np.linalg.norm(J3, axis=1)
    out["cond3"] = float(np.linalg.cond(J3 / np.where(rn > 0, rn, 1.0)[:, None])) if rn.min() > 0 else float("inf")
    try:
        out["J3inv"] = np.linalg.inv(J3).tolist()
    except np.linalg.LinAlgError:
        out["J3inv"] = None
    ok, why = yaw_response_ok(out)
    out["yaw_ok"], out["yaw_why"] = ok, why
    return out


def yaw_response_ok(j):
    """(ok, reason): may the measured 3x3 drive a yaw correction?"""
    if not j or not j.get("J3") or not j.get("J3inv"):
        return False, "no measured yaw response (J3) at this pose: translation only"
    J3 = np.asarray(j["J3"], float)
    if not np.isfinite(J3).all():
        return False, "J3 not finite"
    c = j.get("cond3", float("inf"))
    if not c < COND3_MAX:
        return False, f"J3 ill conditioned (row-equilibrated cond {c:.1f} >= {COND3_MAX})"
    if abs(J3[2, 2]) < ROT_GAIN_MIN:
        return False, f"image rotation per tool deg {J3[2, 2]:+.2f}: |.| < {ROT_GAIN_MIN}, the yaw is not observable"
    if j.get("rms3_px", 0.0) > RMS3_PX_MAX or j.get("rms3_deg", 0.0) > RMS3_DEG_MAX:
        return False, f"J3 fit residual {j.get('rms3_px'):.2f} px / {j.get('rms3_deg'):.3f} deg over {RMS3_PX_MAX} px / {RMS3_DEG_MAX} deg"
    return True, None


def correction3(image_vec, J3inv):
    """tool x mm, y mm, yaw deg that cancel the image offset [dx px, dy px, rot deg] (current vs goal)"""
    v = np.asarray(J3inv, float) @ (-np.asarray(image_vec, float))
    return float(v[0]), float(v[1]), float(v[2])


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
