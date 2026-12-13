"""World model of cell 04 (UFactory_850_3, Challenge C02): loader, frames, kinematics, camera projection.

All frames are 4x4 homogeneous transforms in metres. The root frame is `base`: the robot base frame in which
cell_api reports tcp_pose (z up). `T(a, b)` returns the pose of frame b expressed in frame a (maps b-coordinates
to a-coordinates). The data live in cell04_world.yaml (written by fit_world.py, edited by hand where noted).

    from world import World
    w = World.load()                     # cell04_world.yaml next to this file
    w.T("base", "port_a")                # 4x4
    w.project("cam1", p_base)            # pixel (u, v) of a point given in base
    w.retarget(T_port_tcp, "port_a")     # a TCP pose stored relative to port A -> base

Needs numpy, scipy, pyyaml (venv ~/venvs/sim). Moves nothing, talks to nothing.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
DEFAULT_YAML = HERE / "cell04_world.yaml"

# UF850 joint origins (xyz, rpy) in the parent, from the organisers' URDF (uf850.urdf.xacro), same as
# code/cell/tools/live_robot.py; every joint turns about its local z. Checked equal to the NVIDIA USD asset's
# joint frames by test_world.py.
UF850_CHAIN = [
    ((0, 0, 0.364), (0, 0, 0)),
    ((0, 0, 0), (1.5708, -1.5708, 0)),
    ((0.39, 0, 0), (-3.1416, 0, -1.5708)),
    ((0.15, 0.426, 0), (-1.5708, 0, 0)),
    ((0, 0, 0), (-1.5708, 0, 0)),
    ((0, -0.09, 0), (1.5708, 0, 0)),
]


# ---------------------------------------------------------------- transform helpers
def make_T(xyz=(0, 0, 0), quat_xyzw=(0, 0, 0, 1)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = xyz
    return T


def T_from_pose7(p) -> np.ndarray:
    """cell_api tcp_pose [x, y, z, qx, qy, qz, qw] -> 4x4."""
    return make_T(p[:3], p[3:7])


def pose7_from_T(T) -> list[float]:
    return [float(v) for v in (*T[:3, 3], *R.from_matrix(T[:3, :3]).as_quat())]


def inv(T) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rpy_matrix(r, p, y) -> np.ndarray:
    return R.from_euler("xyz", [r, p, y]).as_matrix()


def fk_flange(q, chain=UF850_CHAIN) -> np.ndarray:
    """Flange (link6) pose in base for joint angles q (rad), nominal URDF kinematics."""
    T = np.eye(4)
    for (xyz, rpy), qi in zip(chain, q):
        A = np.eye(4)
        A[:3, :3] = rpy_matrix(*rpy)
        A[:3, 3] = xyz
        Z = np.eye(4)
        Z[:3, :3] = R.from_euler("z", qi).as_matrix()
        T = T @ A @ Z
    return T


def fk_points(q, chain=UF850_CHAIN) -> np.ndarray:
    """Origins of base, J1..J6 frames (7 x 3) for drawing a stick model."""
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for (xyz, rpy), qi in zip(chain, q):
        A = np.eye(4)
        A[:3, :3] = rpy_matrix(*rpy)
        A[:3, 3] = xyz
        Z = np.eye(4)
        Z[:3, :3] = R.from_euler("z", qi).as_matrix()
        T = T @ A @ Z
        pts.append(T[:3, 3].copy())
    return np.array(pts)


# ---------------------------------------------------------------- world
class World:
    def __init__(self, data: dict):
        self.data = data
        self.frames: dict[str, dict] = data["frames"]
        self.cameras: dict[str, dict] = data.get("cameras", {})

    @classmethod
    def load(cls, path: str | Path = DEFAULT_YAML) -> "World":
        with open(path) as fh:
            return cls(yaml.safe_load(fh))

    # -- frames
    def _T_parent(self, name: str) -> tuple[str | None, np.ndarray]:
        f = self.frames[name]
        return f.get("parent"), make_T(f.get("xyz", [0, 0, 0]), f.get("quat_xyzw", [0, 0, 0, 1]))

    def T_root(self, name: str) -> np.ndarray:
        """Pose of `name` in the root frame (base)."""
        T = np.eye(4)
        while name is not None:
            parent, Tp = self._T_parent(name)
            T = Tp @ T
            name = parent
        return T

    def T(self, a: str, b: str) -> np.ndarray:
        """Pose of frame b in frame a."""
        return inv(self.T_root(a)) @ self.T_root(b)

    def point(self, name: str, frame: str = "base") -> np.ndarray:
        return self.T(frame, name)[:3, 3]

    # -- robot
    @property
    def tcp_offset(self) -> np.ndarray:
        """Flange -> TCP transform."""
        t = self.data["robot"]["tcp_offset"]
        return make_T(t["xyz"], t.get("quat_xyzw", [0, 0, 0, 1]))

    def fk_tcp(self, q) -> np.ndarray:
        return fk_flange(q) @ self.tcp_offset

    @property
    def home_joints(self) -> np.ndarray:
        return np.array(self.data["robot"]["home"]["joints_rad"])

    # -- cameras
    def K(self, cam: str) -> np.ndarray:
        c = self.cameras[cam]["intrinsics"]
        return np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])

    def project(self, cam: str, p_base, T_base_flange=None) -> np.ndarray:
        """Pixel (u, v) of points given in base (N x 3 or 3). For the wrist camera pass the flange pose."""
        p = np.atleast_2d(np.asarray(p_base, float))
        if self.cameras[cam].get("mount") == "flange":
            if T_base_flange is None:
                raise ValueError(f"{cam} rides the flange: pass T_base_flange")
            T_base_cam = T_base_flange @ self.T("flange_mount", cam)
        else:
            T_base_cam = self.T("base", cam)
        pc = (inv(T_base_cam) @ np.c_[p, np.ones(len(p))].T)[:3].T
        uv = (self.K(cam) @ (pc / pc[:, 2:3]).T).T[:, :2]
        return uv[0] if np.ndim(p_base) == 1 else uv

    # -- retargeting
    def retarget(self, T_frame_tcp, frame: str, T_base_frame_new=None) -> np.ndarray:
        """A TCP pose stored relative to `frame` -> base. With T_base_frame_new (a detected pose of that frame,
        for example port A found by a camera) the motion follows the detected frame instead of the model."""
        Tb = self.T("base", frame) if T_base_frame_new is None else T_base_frame_new
        return Tb @ np.asarray(T_frame_tcp)


def summary(w: World) -> str:
    lines = []
    for name, f in w.frames.items():
        p = w.point(name)
        lines.append(f"{name:22s} base xyz [m] = ({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f})  conf={f.get('confidence', '?')}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(World.load()))
