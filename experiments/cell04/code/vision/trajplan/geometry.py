"""Collision geometry of the station-now cell for the numeric gates of the trajectory search (KIT-ADR-008 am.20).

Obstacles (board frame, metres, axis-aligned boxes): the task board, the NIC group (card holder base, card clamp, NIC card), the SC
adapter (Port B), the SFP and SC holders and the parked plugs. Sizes are the world bounds of the prims in Michal's cable_cell.usda
(measured with usd-core 2026-12-13, see SIZES_SOURCE); positions of the holders and plugs come from cell04_world.yaml (the REAL holder
positions, +10 mm board x against the model), the NIC group and the SC adapter stay at the model position (the yaml port frames are
the model's). Robot side: the WSG 50 housing and the two jaws (the boxes of code/sim/brev/clearance.py) and the carried SFP plug, all
placed with T_fix @ fk_flange(q) (T_fix = T_base_board @ sim_base_in_board: the rigid nominal-FK -> controller fit that also places the
sim arm, so the gates and the Isaac renders agree).

The fibre cable: Michal's USD has it (30 rigid links on ball joints, capsules r 0.9 mm, about 21 mm each, ~0.63 m), but our Isaac
sim disables it (sim_server.py: a kinematic carry makes the chain explode). Here it is a proxy:
  parked  : the USD rest polyline, the SFP end moved with the SFP holder shift and the SC end with the SC holder shift (blended by
            link index), capsule radius CABLE_R + margin
  carried : the chord from the plug's boot end to the SC plug's boot in its holder (the shortest route the cable can take); the gripper
            bodies must not cut that chord beyond the first BOOT_SKIP metres (else the cable wraps around the gripper), and the chord
            length must stay below STRAIN_FRAC of the cable length (else it is strained)

Distances: surface sample points of the oriented robot boxes against the axis-aligned obstacle boxes (exact point-box distance), and
the reverse (obstacle surface points against the robot boxes); the minimum of both. Grid spacing GRID; the error is below GRID / 2.
numpy only.
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
if str(TASK / "code" / "sim" / "world") not in sys.path:
    sys.path.insert(0, str(TASK / "code" / "sim" / "world"))
from world import World, fk_flange, make_T  # noqa: E402

SIZES_SOURCE = ("world bounds of the prims of cable_cell.usda (team-repo-latest/cable-sim), usd-core BBoxCache, 2026-12-13; "
                "jaw boxes and housing from code/sim/brev/clearance.py")
GRID = 0.008
# board-frame (min, max) of the model prims (Michal's scene, board frame = /World)
MODEL_BOUNDS = {
    "board": ((-0.1063, -0.125, 0.0), (0.1063, 0.125, 0.012)),
    "nic_base": ((-0.0629, 0.0125, 0.004), (-0.0245, 0.1075, 0.022)),
    "nic_clamp": ((-0.0563, 0.014, 0.016), (-0.0233, 0.1245, 0.19)),
    "nic_card": ((-0.0502, 0.0033, 0.0315), (-0.0292, 0.1244, 0.1909)),
    "sc_adapter": ((0.0205, 0.0477, 0.0028), (0.067, 0.0622, 0.0302)),
    "holder_sfp": ((-0.0598, -0.078, 0.012), (-0.0287, -0.027, 0.0478)),
    "holder_sc": ((0.0502, -0.123, 0.012), (0.0813, -0.072, 0.0437)),
    "plug_sfp_parked": ((-0.0516, -0.1068, 0.0271), (-0.0369, -0.0479, 0.0858)),
    "plug_sc_parked": ((0.0607, -0.1417, 0.0207), (0.0708, -0.0887, 0.0737)),
}
MODEL_HOLDER_XY = {"holder_sfp": (-0.0443, -0.0525), "holder_sc": (0.06575, -0.0975)}   # centres of the model holders
MOVED_WITH = {"holder_sfp": "holder_sfp", "plug_sfp_parked": "holder_sfp", "holder_sc": "holder_sc", "plug_sc_parked": "holder_sc"}
GROUPS = {"board": ("board",), "nic": ("nic_base", "nic_clamp", "nic_card"), "sc_adapter": ("sc_adapter",),
          "holder_sfp": ("holder_sfp",), "holder_sc": ("holder_sc",), "plug_sfp_parked": ("plug_sfp_parked",),
          "plug_sc_parked": ("plug_sc_parked",)}

# robot boxes (clearance.py): H = flange rotated 180 deg about x, origin flange + 96.5 mm along the flange z
HOUSING_OFFSET = np.array([0.0, 0.0, 0.024 + 0.0725])
TOOL = np.diag([1.0, -1.0, -1.0])
CASE = (np.array([0, 0, 0.036]), np.array([0.145, 0.049, 0.072]) / 2)
JAW = {"Left": (np.array([-0.0115, 0.0, -0.034]), np.array([0.0115, 0.015, 0.047])),
       "Right": (np.array([0.0115, 0.0, -0.034]), np.array([0.0115, 0.015, 0.047]))}
# carried SFP plug: the parked plug box (board frame) taken rigidly with the TCP from the grasp joints (set_grasp), as
# code/sim/brev/clearance.py does; the boot end = the top centre of that box (the fibre leaves the plug there)
SC_BOOT_BOARD_MODEL = np.array([0.0658, -0.1415, 0.0737])     # top end of the parked SC plug (model)
CABLE_R = 0.0009
CABLE_LEN = 0.63          # 30 links x ~21 mm (USD); an estimate, the real fibre was not measured
STRAIN_FRAC = 0.9
BOOT_SKIP = 0.06          # the cable leaves the boot along the gripper: the first 60 mm are not a wrap
# USD rest pose of the cable links (board frame, model), every link centre (cable_station.usdc /World/Station/Cable/LinkNN)
CABLE_REST_MODEL = None   # filled lazily from cable_rest.json when present, else the 5-point summary below
CABLE_REST_SUMMARY = np.array([[-0.0443, -0.1151, 0.081], [-0.0448, -0.1317, 0.070], [-0.0335, -0.3546, 0.002],
                               [0.0592, -0.1596, 0.0513], [0.0652, -0.1448, 0.0634]])
CABLE_REST_INDEX = np.array([0, 1, 14, 28, 29])


# ---------------------------------------------------------------- primitives
def box_points(center, half, step=GRID):
    """surface sample points of a box (local frame), every face on a grid of about `step`"""
    c, h = np.asarray(center, float), np.asarray(half, float)
    n = [max(2, int(math.ceil(2 * hv / step)) + 1) for hv in h]
    axes = [np.linspace(-hv, hv, k) for hv, k in zip(h, n)]
    pts = []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        A, B = np.meshgrid(axes[o[0]], axes[o[1]], indexing="ij")
        for s in (-1, 1):
            P = np.zeros((A.size, 3))
            P[:, o[0]], P[:, o[1]], P[:, ax] = A.ravel(), B.ravel(), s * h[ax]
            pts.append(P)
    return np.vstack(pts) + c


def dist_points_box(P, T_box, center, half):
    """signed distance of points P (N x 3, world) to an oriented box (pose T_box, centre/half in its frame); negative inside"""
    L = (np.linalg.inv(T_box) @ np.c_[P, np.ones(len(P))].T)[:3].T - center
    q = np.abs(L) - half
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def dist_points_segment(P, a, b):
    P, a, b = np.atleast_2d(P), np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


class Box:
    def __init__(self, name, T, center, half):
        self.name, self.T, self.center, self.half = name, np.asarray(T, float), np.asarray(center, float), np.asarray(half, float)
        self._pts = None

    def points(self):
        if self._pts is None:
            L = box_points(self.center, self.half)
            self._pts = (self.T @ np.c_[L, np.ones(len(L))].T)[:3].T
        return self._pts

    def dist(self, P):
        return dist_points_box(P, self.T, self.center, self.half)


def box_box(a: Box, b: Box, far=0.08) -> float:
    """distance between two boxes; pairs whose bounding spheres are more than `far` apart return the sphere gap (a lower bound)"""
    ca = (a.T @ np.r_[a.center, 1])[:3]
    cb = (b.T @ np.r_[b.center, 1])[:3]
    gap = float(np.linalg.norm(ca - cb) - np.linalg.norm(a.half) - np.linalg.norm(b.half))
    if gap > far:
        return gap
    return float(min(a.dist(b.points()).min(), b.dist(a.points()).min()))


def capsule_box(a, b, r, box: Box, n=None) -> float:
    """distance from a capsule (segment a-b, radius r) to a box, by points along the axis"""
    L = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
    n = n or max(2, int(L / (GRID / 2)) + 1)
    P = np.linspace(a, b, n)
    return float(min(box.dist(P).min(), dist_points_segment(box.points(), a, b).min()) - r)


# ---------------------------------------------------------------- the scene
class Scene:
    """obstacles and robot bodies in the base frame (controller frame) of the station-now world"""

    def __init__(self, world: World | None = None, obstacles: dict | None = None, cable_rest=None):
        self.w = world or World.load()
        self.T_base_board = self.w.T("base", "board")
        sb = self.w.data["robot"]["sim_base_in_board"]
        self.T_fix = self.T_base_board @ make_T(sb["xyz"], sb["quat_xyzw"])
        self.obstacles = obstacles if obstacles is not None else self._obstacles()
        self.cable_rest = self._cable_rest() if cable_rest is None else np.asarray(cable_rest, float)
        sc_shift = self._shift("holder_sc")
        self.sc_boot = (self.T_base_board @ np.r_[SC_BOOT_BOARD_MODEL + sc_shift, 1])[:3]
        self.T_tcp_board = None

    def set_grasp(self, q_grasp):
        """the carried plug = the parked SFP plug box, rigid with the TCP of the grasp joints"""
        self.T_tcp_board = np.linalg.inv(self.tcp(q_grasp)) @ self.T_base_board
        return self

    def plug_box(self, q):
        ob = self.obstacles["plug_sfp_parked"][0]
        if self.T_tcp_board is None:
            raise ValueError("Scene.set_grasp(q_grasp) first: the carried plug is placed from the grasp")
        return Box("plug", self.tcp(q) @ self.T_tcp_board, ob.center, ob.half)

    def plug_boot(self, q):
        b = self.plug_box(q)
        return (b.T @ np.r_[b.center + np.array([0, 0, b.half[2]]), 1])[:3]

    def _shift(self, holder):
        real = self.w.T("board", holder)[:2, 3]
        return np.r_[np.asarray(real) - np.asarray(MODEL_HOLDER_XY[holder]), 0.0]

    def _obstacles(self) -> dict:
        out = {}
        for group, parts in GROUPS.items():
            boxes = []
            for p in parts:
                lo, hi = np.asarray(MODEL_BOUNDS[p][0]), np.asarray(MODEL_BOUNDS[p][1])
                c, h = (lo + hi) / 2, (hi - lo) / 2
                if p in MOVED_WITH:
                    c = c + self._shift(MOVED_WITH[p])
                boxes.append(Box(p, self.T_base_board, c, h))
            out[group] = boxes
        return out

    def _cable_rest(self):
        idx, P = CABLE_REST_INDEX, CABLE_REST_SUMMARY
        s_sfp, s_sc = self._shift("holder_sfp"), self._shift("holder_sc")
        f = (idx / 29.0)[:, None]
        Pb = P + (1 - f) * s_sfp + f * s_sc
        return (self.T_base_board @ np.c_[Pb, np.ones(len(Pb))].T)[:3].T

    # -- robot
    def flange(self, q):
        return self.T_fix @ fk_flange(q)

    def tcp(self, q):
        return self.flange(q) @ self.w.tcp_offset

    def robot_boxes(self, q, width=0.012, carrying=False) -> list:
        F = self.flange(q)
        H = np.eye(4)
        H[:3, :3] = F[:3, :3] @ TOOL
        H[:3, 3] = (F @ np.r_[HOUSING_OFFSET, 1])[:3]
        half = float(np.clip(width, 0, 0.11)) / 2
        out = [Box("housing", H, *CASE)]
        for lab, sign in (("Left", -1), ("Right", 1)):
            out.append(Box("jaw" + lab, H @ make_T((sign * half, 0, 0)), *JAW[lab]))
        if carrying:
            out.append(self.plug_box(q))
        return out

    def clearance(self, q, width=0.012, carrying=False, exclude=()) -> dict:
        """{group: (min distance m, robot part)} for every obstacle group not in exclude; the parked SFP plug is not an obstacle
        while it is carried"""
        rb = self.robot_boxes(q, width, carrying)
        out = {}
        for g, boxes in self.obstacles.items():
            if g in exclude or (carrying and g == "plug_sfp_parked"):
                continue
            best = (1e9, "")
            for ob in boxes:
                for r in rb:
                    d = box_box(r, ob)
                    if d < best[0]:
                        best = (d, r.name)
            out[g] = best
        return out

    def cable(self, q, width=0.012, carrying=False) -> dict:
        """cable proxy: parked = the rest polyline vs the gripper bodies; carried = the boot -> SC boot chord vs the gripper bodies
        beyond BOOT_SKIP, and the chord length vs the cable length"""
        rb = [b for b in self.robot_boxes(q, width, carrying) if b.name != "plug"]
        if not carrying:
            d = min(capsule_box(self.cable_rest[i], self.cable_rest[i + 1], CABLE_R, b)
                    for i in range(len(self.cable_rest) - 1) for b in rb)
            return {"mode": "parked", "clear_m": d, "chord_m": None, "strained": False, "wrapped": False}
        boot = self.plug_boot(q)
        chord = float(np.linalg.norm(self.sc_boot - boot))
        u = (self.sc_boot - boot) / max(chord, 1e-9)
        a = boot + u * min(BOOT_SKIP, chord)
        d = min(capsule_box(a, self.sc_boot, CABLE_R, b) for b in rb) if chord > BOOT_SKIP else 1.0
        return {"mode": "carried", "clear_m": d, "chord_m": chord, "strained": chord > STRAIN_FRAC * CABLE_LEN, "wrapped": d < 0}
