"""Candidate waypoints and the numeric hard gates of the trajectory search (KIT-ADR-008 am.20).

Keypoints (the --insert path of rounds.py, programs/pullplace-reference-world-1020): hover pre_connector1, approach1 (= grasp1),
pull_out, lift_up, the side vias of side_approach.json, lin_pre_insert, then the port poses lin_at_port2, insert, lin_insert_final,
lin_insert_deep.

Which keypoints are varied (decision of this implementation, reported in trajplan_report.md): only the FREE-SPACE waypoints (the side
vias, lin_pre_insert). The hover pre_connector1 and lift_up are cam1 look poses (holder stills, FULL / EMPTY references): taught only. The contact poses (approach1/grasp1, pull_out, the port poses) are the grasp datum and the
port axis: a lateral or yaw offset there misgrasps or misaligns by construction, and KIT-ADR-008 am.16 forbids a sideways or yaw change
at the end of a put-back. They get exactly one candidate, the nominal, which is gate-checked and judged like any other.

A candidate of a free keypoint = the taught TCP pose moved by (dx, dy, dz) mm in base and turned by dyaw deg about the tool axis;
joints by numeric IK on the sim-world FK (code/sim/world/replan_board.ik) through the keypoint's controller-vs-FK anchor
A = T_taught @ inv(FK(q_taught)), seeded with the taught joints and wrapped to the nearest turn (J6 short turn, the designed J4/J6
counter-turn of KIT-ADR-004 am.7 kept).

Hard gates (any failure = the candidate is never chosen):
  ik        residual <= 0.5 mm / 0.3 deg
  guard     guard.check_target(target, taught, "offset") (workspace box, 30 mm / 10 deg from the taught pose, finite)
  limits    the UF850 joint limits (simcell_gateway LIM)
  j5        |J5| >= min(J5_MIN_DEG, |J5 taught| - 0.5) at the point and along both segments (the w0 wrist-trade vias sit at |J5| 2-3 deg
            on purpose)
  clear     gripper / plug distance to board, NIC, SC adapter, holders, parked plugs >= CLEAR_MIN_M at the point and along both
            segments (prev chosen -> candidate -> next taught), or no worse than the taught value - 1 mm where the taught pose itself
            is closer (contact poses: the touched object is excluded)
  swept     replan_board.swept: TCP inside the guard box and not below min(end z) - 5 mm along both segments; joint step <= 90 deg
  cable     parked: cable proxy clear of the gripper; carried: the boot -> SC chord not cut by the gripper (wrap) and not strained
  wind      cumulative tool rotation from the grasp to lin_pre_insert (prefix chosen, candidate, rest taught) <= WIND_MAX_DEG
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
VISION = HERE.parent
for p in (str(VISION), str(TASK / "code" / "sim" / "world")):
    if p not in sys.path:
        sys.path.insert(0, p)
import guard  # noqa: E402
from replan_board import ik as _ik  # noqa: E402
from world import pose7_from_T, T_from_pose7, fk_flange, make_T  # noqa: E402

from geometry import Scene  # noqa: E402

PROGRAM = "programs/pullplace-reference-world-1020"
LIM = np.array([[-6.283, 6.283], [-2.304, 2.304], [-4.224, 0.061], [-6.283, 6.283], [-2.164, 2.164], [-6.283, 6.283]])
J5_MIN_DEG = 2.0
CLEAR_MIN_M = 0.010
CABLE_CLEAR_M = 0.003
WIND_MAX_DEG = 120.0
STEP_MAX_DEG = 90.0
IK_TOL = (0.5, 0.3)
SEG_SAMPLES = 12
WIDTH_OPEN, WIDTH_HELD = 0.0959, 0.012

# pre_connector1 (the hover) and lift_up (the S2 still) are vision LOOK poses: rounds.py grabs the cam1 holder stills and the
# FULL / EMPTY references there with the arm out of cam1's holder view, so they keep the taught pose like the contact poses
LOOK_POSES = ("pre_connector1", "lift_up")
FREE = ("side_w0a_wrist_trade", "side_w0b_wrist_trade", "side_w0c_wrist_trade", "side_w1_retreat",
        "side_w1a_reorient", "side_w1b_reorient", "side_w2_reorient", "side_v_above_pre_insert", "lin_pre_insert")
CONTACT_EXCLUDE = {"approach1": ("holder_sfp", "plug_sfp_parked"), "pull_out": ("holder_sfp",),
                   "lin_at_port2": ("nic",), "insert": ("nic",), "lin_insert_final": ("nic",), "lin_insert_deep": ("nic",)}
# coarse offsets (dx, dy, dz mm, dyaw deg) and the fine step factor
COARSE = [(0, 0, 0, 0), (15, 0, 0, 0), (-15, 0, 0, 0), (0, 15, 0, 0), (0, -15, 0, 0), (0, 0, 15, 0), (0, 0, 0, 8), (0, 0, 0, -8)]
FINE_FACTOR = 0.5


@dataclass
class Keypoint:
    name: str
    q: np.ndarray                 # taught joints
    T: np.ndarray                 # taught TCP (controller frame)
    A: np.ndarray                 # controller-vs-FK anchor
    width: float
    carrying: bool
    free: bool
    exclude: tuple = ()
    via: bool = False


@dataclass
class Candidate:
    kp: str
    cid: str
    offset: tuple
    q: np.ndarray | None
    T: np.ndarray
    gates: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    ok: bool = False
    score: float = -1e9

    def failed(self):
        return [k for k, v in self.gates.items() if v is False]

    def row(self):
        return {"kp": self.kp, "cid": self.cid, "offset": list(self.offset), "ok": self.ok, "score": round(self.score, 2),
                "failed": self.failed(), "metrics": self.metrics,
                "joints_deg": None if self.q is None else [round(math.degrees(v), 2) for v in self.q]}


# ---------------------------------------------------------------- program
def program_dir(program=PROGRAM):
    p = pathlib.Path(program)
    return p if p.is_absolute() else TASK / p


def load_keypoints(scene: Scene, program=PROGRAM) -> list:
    """the keypoints of the --insert path in path order"""
    d = program_dir(program)
    kp = json.loads((d / "key_poses.json").read_text())
    poses = {i["name"]: i for i in kp["items"] if i.get("kind") == "pose" and i.get("name")}
    side = json.loads((d / "side_approach.json").read_text())
    w = scene.w

    def pose_kp(name, carrying, width):
        it = poses[name]
        q = np.array(it["joints"][:6], float)
        T = T_from_pose7(it["tcp_pose"][:7])
        A = T @ np.linalg.inv(w.fk_tcp(q))
        return Keypoint(name, q, T, A, width, carrying, name in FREE, CONTACT_EXCLUDE.get(name, ()))

    out = [pose_kp("pre_connector1", False, WIDTH_OPEN), pose_kp("approach1", False, WIDTH_OPEN), pose_kp("pull_out", True, WIDTH_HELD),
           pose_kp("lift_up", True, WIDTH_HELD)]
    anchors = {"lift_up": out[-1].A, "lin_pre_insert": pose_kp("lin_pre_insert", True, WIDTH_HELD).A}
    for v in side["via"]:
        q = np.array(v["joints"], float)
        A = anchors["lift_up"] if "w0" in v["name"] else anchors["lin_pre_insert"]
        out.append(Keypoint(v["name"], q, A @ w.fk_tcp(q), A, WIDTH_HELD, True, v["name"] in FREE, (), via=True))
    for n in ("lin_pre_insert", "lin_at_port2", "insert", "lin_insert_final", "lin_insert_deep"):
        out.append(pose_kp(n, True, WIDTH_HELD))
    scene.set_grasp(out[1].q)
    return out


# ---------------------------------------------------------------- candidates
def offset_T(T, off):
    dx, dy, dz, dyaw = off
    Tn = T @ make_T((0, 0, 0), _quat_z(math.radians(dyaw)))
    Tn[:3, 3] = T[:3, 3] + np.array([dx, dy, dz]) / 1000.0
    return Tn


def _quat_z(a):
    return (0.0, 0.0, math.sin(a / 2), math.cos(a / 2))


def solve(scene: Scene, kp: Keypoint, off, seed=None):
    T = offset_T(kp.T, off)
    seed = kp.q if seed is None else np.asarray(seed, float)
    q, e_mm, e_deg = _ik(scene.w, np.linalg.inv(kp.A) @ T, seed, seed=seed)
    return T, q, e_mm, e_deg


def make_candidates(scene: Scene, kp: Keypoint, offsets=None, tag="c") -> list:
    offs = [(0, 0, 0, 0)] if not kp.free else (offsets or COARSE)
    out = []
    for i, off in enumerate(offs):
        T, q, e_mm, e_deg = solve(scene, kp, off)
        c = Candidate(kp.name, f"{kp.name}:{tag}{i}", tuple(off), q, T)
        c.metrics["ik_mm"], c.metrics["ik_deg"] = round(e_mm, 3), round(e_deg, 3)
        c.gates["ik"] = e_mm <= IK_TOL[0] and e_deg <= IK_TOL[1]
        out.append(c)
    return out


def fine_offsets(best_off, coarse=None):
    """around the best coarse offset: half steps towards and beyond it on every varied axis"""
    coarse = coarse or COARSE
    b = np.array(best_off, float)
    steps = np.array([15, 15, 15, 8], float) * FINE_FACTOR
    out = []
    for ax in range(4):
        for s in (-1, 1):
            o = b.copy()
            o[ax] += s * steps[ax]
            t = tuple(float(v) for v in o)
            if t not in [tuple(map(float, c)) for c in coarse] and t not in out:
                out.append(t)
    return out[:6]


# ---------------------------------------------------------------- gates
def j5_threshold(kp: Keypoint):
    return min(J5_MIN_DEG, abs(math.degrees(kp.q[4])) - 0.5)


def min_clear(scene: Scene, q, kp: Keypoint, exclude=None):
    cl = scene.clearance(q, kp.width, kp.carrying, exclude=kp.exclude if exclude is None else exclude)
    g = min(cl, key=lambda k: cl[k][0])
    return cl[g][0], g, cl[g][1]


def segment(scene: Scene, qa, qb, kp_a: Keypoint, kp_b: Keypoint, n=SEG_SAMPLES):
    """clearance, J5 and swept checks along a joint-linear segment (the end keypoint's width / carry / exclusions; the exclusions of
    both ends apply, since the segment starts or ends at a contact)"""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    excl = tuple(set(kp_a.exclude) | set(kp_b.exclude))
    best = (1e9, "", "")
    j5 = 1e9
    for t in np.linspace(0, 1, n)[1:-1]:
        q = qa + (qb - qa) * t
        d, g, part = min_clear(scene, q, kp_b, exclude=excl)
        if d < best[0]:
            best = (d, g, part)
        j5 = min(j5, abs(math.degrees(q[4])))
    zs = []
    box = guard.WORKSPACE_BOX
    za, zb = scene.tcp(qa)[2, 3], scene.tcp(qb)[2, 3]
    bad = 0
    for t in np.linspace(0, 1, n):
        p = scene.tcp(qa + (qb - qa) * t)[:3, 3]
        zs.append(p[2])
        if p[2] < min(za, zb) - 0.005 or not (box["x"][0] <= p[0] <= box["x"][1] and box["y"][0] <= p[1] <= box["y"][1]
                                                 and box["z"][0] <= p[2] <= box["z"][1]):
            bad += 1
    return {"clear_m": best[0], "clear_obj": best[1], "clear_part": best[2], "j5_min_deg": j5, "swept_bad": bad,
            "step_max_deg": float(np.max(np.abs(np.degrees(qb - qa))))}


def tool_wind_deg(scene: Scene, qs, n=SEG_SAMPLES):
    """cumulative rotation of the tool frame (geodesic, deg) along a chain of joint-linear segments; the 'tool sweep' of
    KIT-ADR-004 am.7 (the fibre turns with the plug)"""
    tot = 0.0
    prev = None
    for i in range(len(qs) - 1):
        qa, qb = np.asarray(qs[i]), np.asarray(qs[i + 1])
        for t in np.linspace(0, 1, n)[(0 if i == 0 else 1):]:
            R = (fk_flange(qa + (qb - qa) * t))[:3, :3]
            if prev is not None:
                c = (np.trace(prev.T @ R) - 1) / 2
                tot += math.degrees(math.acos(max(-1.0, min(1.0, c))))
            prev = R
    return tot


@dataclass
class Baseline:
    """the taught program's own values: a gate never rejects what the taught program already does"""
    point_clear: dict
    seg_clear: dict
    wind_deg: float
    seg_j5: dict = field(default_factory=dict)


def baseline(scene: Scene, kps: list) -> Baseline:
    pc, sc, sj = {}, {}, {}
    for i, kp in enumerate(kps):
        pc[kp.name] = min_clear(scene, kp.q, kp)[0]
        if i + 1 < len(kps):
            s = segment(scene, kp.q, kps[i + 1].q, kp, kps[i + 1])
            sc[(kp.name, kps[i + 1].name)] = s["clear_m"]
            sj[(kp.name, kps[i + 1].name)] = s["j5_min_deg"]
    return Baseline(pc, sc, wind(scene, kps, {}), sj)


def wind(scene: Scene, kps: list, chosen: dict) -> float:
    """tool wind from approach1 (the grasp) to lin_pre_insert with chosen joints where given, taught elsewhere"""
    names = [k.name for k in kps]
    a, b = names.index("approach1"), names.index("lin_pre_insert")
    return tool_wind_deg(scene, [chosen.get(k.name, k.q) for k in kps[a:b + 1]])


def check(scene: Scene, c: Candidate, kps: list, chosen: dict, base: Baseline) -> Candidate:
    """all hard gates of one candidate; chosen = {keypoint: joints} picked so far (earlier keypoints); later keypoints taught"""
    names = [k.name for k in kps]
    i = names.index(c.kp)
    kp = kps[i]
    q = c.q
    c.metrics["tcp_mm"] = [round(float(v) * 1000, 1) for v in c.T[:3, 3]]
    g = guard.check_target(pose7_from_T(c.T), pose7_from_T(kp.T), "offset")
    c.gates["guard"] = bool(g.ok)
    if not g.ok:
        c.metrics["guard"] = g.reasons
    c.gates["limits"] = bool(np.all(q >= LIM[:, 0]) and np.all(q <= LIM[:, 1]))
    j5t = j5_threshold(kp)
    c.metrics["j5_deg"] = round(math.degrees(q[4]), 2)
    c.gates["j5"] = abs(math.degrees(q[4])) >= j5t
    d, obj, part = min_clear(scene, q, kp)
    c.metrics["clear_mm"], c.metrics["clear_obj"] = round(d * 1000, 1), f"{obj}/{part}"
    need = min(CLEAR_MIN_M, base.point_clear[kp.name] - 0.001)
    c.gates["clear"] = d >= need
    cab = scene.cable(q, kp.width, kp.carrying)
    c.metrics["cable"] = {k: (round(v * 1000, 1) if isinstance(v, float) else v) for k, v in cab.items()}
    if cab["mode"] == "parked":
        c.gates["cable"] = cab["clear_m"] >= CABLE_CLEAR_M
    else:
        c.gates["cable"] = not cab["wrapped"] and not cab["strained"]
    seg_min, seg_ok, segs = 1e9, True, {}
    for a_i, b_i in ((i - 1, i), (i, i + 1)):
        if a_i < 0 or b_i >= len(kps):
            continue
        qa = q if a_i == i else chosen.get(kps[a_i].name, kps[a_i].q)
        qb = q if b_i == i else chosen.get(kps[b_i].name, kps[b_i].q)
        s = segment(scene, qa, qb, kps[a_i], kps[b_i])
        key = (kps[a_i].name, kps[b_i].name)
        need_s = min(CLEAR_MIN_M, base.seg_clear[key] - 0.001)
        j5s = min(j5_threshold(kps[a_i]), j5_threshold(kps[b_i]), base.seg_j5.get(key, 90.0) - 0.5)
        ok = s["clear_m"] >= need_s and s["j5_min_deg"] >= j5s and s["swept_bad"] == 0 and s["step_max_deg"] <= STEP_MAX_DEG
        segs[f"{key[0]}->{key[1]}"] = {"clear_mm": round(s["clear_m"] * 1000, 1), "obj": s["clear_obj"], "j5_min": round(s["j5_min_deg"], 2),
                                       "swept_bad": s["swept_bad"], "step_max": round(s["step_max_deg"], 1), "ok": ok}
        seg_ok &= ok
        seg_min = min(seg_min, s["clear_m"])
    c.metrics["segments"] = segs
    c.gates["swept"] = seg_ok
    names_w = names[names.index("approach1"):names.index("lin_pre_insert") + 1]
    if c.kp in names_w:
        wd = wind(scene, kps, {**chosen, c.kp: q})
        c.metrics["wind_deg"] = round(wd, 1)
        c.gates["wind"] = wd <= max(WIND_MAX_DEG, base.wind_deg) + 0.5   # the taught path is the cap when it is above 120 deg
    c.ok = all(v is True for v in c.gates.values())
    # numeric score: the smaller of point and segment clearance (capped at 50 mm), less a small cost for leaving the taught pose and
    # for wind; the taught pose wins ties
    dev = math.sqrt(sum(v * v for v in c.offset[:3])) + abs(c.offset[3]) * 1.5
    c.metrics["seg_clear_mm"] = round(seg_min * 1000, 1)
    c.score = min(50.0, d * 1000, seg_min * 1000) - 0.05 * dev - 0.02 * c.metrics.get("wind_deg", 0.0)
    return c
