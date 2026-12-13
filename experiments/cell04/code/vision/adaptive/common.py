"""Shared helpers of code/vision/adaptive: paths, the program's taught poses, pose <-> matrix (numpy only).

Paths: the learning state lives in local-only/vision/adaptive/ of the MAIN checkout (servo.jacobian.local_only_root), so it survives
worktrees: prior.json, rounds.jsonl, failures.jsonl, retrain.jsonl, retrain.log. Tests and the dry-run pass their own folder.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
TASK = HERE.parents[2]
for p in (str(VISION), str(TASK / "code" / "c1"), str(VISION / "c1"), str(TASK / "code" / "sim" / "world")):
    if p not in sys.path:
        sys.path.insert(0, p)

from servo import jacobian as _jac  # noqa: E402

PROGRAM = "programs/pullplace-reference-j6short"
HOVER, LOOK, PULL, LIFT = "pre_connector1", "approach1", "pull_out", "lift_up"


def local_only_root() -> pathlib.Path:
    return _jac.local_only_root()


def adaptive_dir(root=None) -> pathlib.Path:
    """default: local-only/vision/adaptive, or adaptive-sim under VISION_BACKEND=sim (KIT-ADR-015 am.1: sim rounds never train the real arm)"""
    import backend
    return pathlib.Path(root) if root else local_only_root() / "vision" / ("adaptive" + backend.state_dir_suffix())


def seated_dir() -> pathlib.Path:
    """the seated references (plug in the holder, gripper open): refs_seated (captured on the real arm) or, under VISION_BACKEND=sim,
    refs_seated_sim (SimCell renders; KIT-ADR-015 am.1: a render is never compared with a photo of the real cell)"""
    import backend
    return HERE / ("refs_seated_sim" if backend.is_sim() else "refs_seated")


def models_dir() -> pathlib.Path:
    return local_only_root() / "models"


def program_dir(program=PROGRAM) -> pathlib.Path:
    p = pathlib.Path(program)
    return p if p.is_absolute() else TASK / p


def taught_poses(program=PROGRAM) -> dict:
    """{name: {"joints": [6 rad], "tcp_pose": [7]}} of the program's key poses (kind pose)"""
    kp = json.loads((program_dir(program) / "key_poses.json").read_text())
    return {i["name"]: {"joints": list(i["joints"][:6]), "tcp_pose": list(i["tcp_pose"][:7])}
            for i in kp["items"] if i.get("kind") == "pose" and i.get("name")}


# ---------------------------------------------------------------- pose algebra (no scipy: runs in any venv)
def rot_from_quat(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_from_rot(R):
    """3x3 -> [x, y, z, w] (Shepperd)"""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    n = math.sqrt(sum(v * v for v in q))
    return [float(v / n) for v in q]


def T_from_pose(p):
    T = np.eye(4)
    T[:3, :3] = rot_from_quat(p[3:7])
    T[:3, 3] = [float(v) for v in p[:3]]
    return T


def pose_from_T(T):
    return [float(v) for v in T[:3, 3]] + quat_from_rot(T[:3, :3])


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rotvec(R):
    """axis * angle (rad) of a rotation matrix"""
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - a < 1e-6:  # 180 deg: use the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0))
        return ax * a
    return v / (2.0 * math.sin(a)) * a


def tool_delta_T(dx_mm=0.0, dy_mm=0.0, dz_mm=0.0, dyaw_deg=0.0):
    """the relative transform of a tool-frame delta: translation along the tool axes, rotation about tool z (geometry.displace)"""
    h = math.radians(dyaw_deg)
    D = np.eye(4)
    D[:3, :3] = [[math.cos(h), -math.sin(h), 0], [math.sin(h), math.cos(h), 0], [0, 0, 1]]
    D[:3, 3] = [dx_mm / 1000.0, dy_mm / 1000.0, dz_mm / 1000.0]
    return D


def delta_of_T(D):
    """relative transform -> dict(dx_mm, dy_mm, dz_mm, dyaw_deg, tilt_deg) (yaw about tool z, tilt = the rest)"""
    R = D[:3, :3]
    return {"dx_mm": float(D[0, 3] * 1000), "dy_mm": float(D[1, 3] * 1000), "dz_mm": float(D[2, 3] * 1000),
            "dyaw_deg": float(math.degrees(math.atan2(R[1, 0], R[0, 0]))),
            "tilt_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2])))))}


def delta_vec(d):
    return [float(d.get(k, 0.0)) for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")]


def delta_dict(v):
    return dict(zip(("dx_mm", "dy_mm", "dz_mm", "dyaw_deg"), (float(x) for x in v)))


def compose(total, step):
    """total tool delta from the taught pose followed by a step in the tool frame of the pose it reached -> new total"""
    return delta_of_T(tool_delta_T(**delta_dict(delta_vec(total))) @ tool_delta_T(**delta_dict(delta_vec(step))))


def correction_between(tcp_from, tcp_to):
    """tool-frame delta that moves tcp_from to tcp_to (geometry.correction convention, cell tcp poses)"""
    return delta_of_T(inv(T_from_pose(tcp_from)) @ T_from_pose(tcp_to))


def mm(p):
    return [round(v * 1000, 2) for v in p[:3]]
