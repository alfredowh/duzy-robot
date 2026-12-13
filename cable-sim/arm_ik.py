"""UF850 forward and inverse kinematics from the joints in cable_cell.usda (so the rendered arm matches any hand pose).

link_i = link_{i-1} @ J_i @ Rz(q_i), with J_i = Trans(localPos0) Rot(localRot0) of joint i (body1 frames are identity).
"""
import numpy as np
from pxr import UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

LINKS = ["link1", "link2", "link3", "link4", "link5", "link6"]


def _quat(q):
    return R.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()


class Arm:
    def __init__(self, stage):
        self.J, self.limits = [], []
        for i in range(1, 7):
            j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/World/Cell/UF850/Arm/joints/joint{i}"))
            assert j.GetAxisAttr().Get() == "Z"
            for a in (j.GetLocalPos1Attr().Get(), ):
                assert np.allclose(a, 0)
            T = np.eye(4)
            T[:3, :3] = _quat(j.GetLocalRot0Attr().Get())
            T[:3, 3] = j.GetLocalPos0Attr().Get()
            self.J.append(T)
            self.limits.append(np.radians([j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()]))
        self.limits = np.array(self.limits)

    @staticmethod
    def _rz(a):
        c, s = np.cos(a), np.sin(a)
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        return T

    def fk(self, base, q):
        """world poses of link1..link6 (list of 4x4) for joint angles q (rad); base = world pose of Arm/world"""
        out, T = [], base
        for J, a in zip(self.J, q):
            T = T @ J @ self._rz(a)
            out.append(T)
        return out

    def angles(self, base, links):
        """joint angles of recorded link poses (dict or list in LINKS order)"""
        q, T = [], base
        for J, L in zip(self.J, links):
            M = np.linalg.inv(T @ J) @ L
            q.append(np.arctan2(M[1, 0], M[0, 0]))
            T = L
        return np.array(q)

    def ik(self, base, target6, q0):
        """joint angles that put link6 at target6 (4x4), started from q0; returns (q, position error m, angle error rad)"""
        lo, hi = self.limits[:, 0], self.limits[:, 1]

        def res(q):
            L = self.fk(base, q)[-1]
            e = R.from_matrix(target6[:3, :3].T @ L[:3, :3]).as_rotvec()
            return np.r_[(L[:3, 3] - target6[:3, 3]) * 10, e]   # 1 mm ~ 0.01, 1 deg ~ 0.017

        sol = least_squares(res, np.clip(q0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        r = res(sol.x)
        return sol.x, float(np.linalg.norm(r[:3]) / 10), float(np.linalg.norm(r[3:]))
