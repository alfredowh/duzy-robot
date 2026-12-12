"""Pick plans for the cable insertion demo: each cable end from its holder to a hover in front of its port (sim only).

    uv run --with usd-core python pick_plan.py                 # pose table, plan both plugs from home() and the real
                                                               # arm's last known joints, check, write the JSON files
    uv run --with usd-core python pick_plan.py --rehearse      # ... and play every plan in SimCell (no twin mirror)
    uv run python pick_plan.py                                 # without usd-core: the scene frames from the cache
    uv run python pick_plan.py --start 0.002,-0.287,-0.196,-3.43,-0.422,1.763   # plan from these joints too

What it computes (README_pick.md): from the team's measured scene (local-only/sim/team-setup/cable-sim/cable_cell.usda,
only read) the plugs' grasp poses and the ports' pre-insert hovers in the robot base frame (the URDF 'base' link =
the USD prim /World/Cell/UF850/Arm), then per plug: start -> pre-grasp (joint space) -> along the holder axis to the
grasp (Cartesian, slow) -> close -> back out along the holder axis -> pre-insert hover (joint space). It stops at the
hover: the insertion is a separate closed loop.

Outputs: local-only/twin/pick/<connector>_from_<start>.json with "traj" in rehearse_replay's format ([t, joints]),
"gripper" events (gripper_move width/force at a time where the traj holds still), "segments" (the parts to play
one by one with play(), a gripper event between them), the poses and the checks. Nothing here talks to a real cell.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim_cell import ROOT, chain, home, limits, tool
from trajectory import Traj, at, joint_path, peak_joint_speed, straight_path, tcp_pose

SCENE = ROOT / "local-only/sim/team-setup/cable-sim/cable_cell.usda"
OUT = ROOT / "local-only/twin/pick"
CACHE = OUT / "scene_frames.json"
OBSTACLES = OUT / "scene_obstacles.npz"
ARM = "/World/Cell/UF850/Arm"
BP = "/World/Station/Baseplate"

# The real arm's joints as last reported (2026-12-12), a second start for the plans.
REAL_START = [0.002, -0.287, -0.196, -3.43, -0.422, 1.763]

# Motion limits (task): joint space <= 0.15 rad/s, Cartesian near objects <= 2 cm/s. joint_path / straight_path
# ease in and out (smoothstep) over 1.5 x span / speed, so the speed they are given is the PEAK (the mean is 2/3).
JOINT_PEAK_RAD_S = 0.135
CART_PEAK_M_S = 0.018
APPROACH_M = 0.070  # pre-grasp this far back along the holder axis (task: 60-80 mm)
LIFT_M = 0.070  # out of the holder along its axis after the grasp
HOVER_M = 0.040  # plug tip this far in front of the port mouth along the insertion axis (task: 30-50 mm)
ABOVE_M = 0.060  # the joint move ends this far above the hover; the last part to the hover is straight down the
#                  insertion axis (Cartesian, slow), so the carried plug comes to the port from straight above
PAD_M = 0.007  # ESTIMATE: the fingertip ends (the cell's TCP, tool.yaml) this far past the plug's grip line, as in
#                the scene's insert_plugs.py (its TCP 74 mm below the WSG face, the fingertips at 81 mm)
MIN_J5 = 0.30  # rad, away from the wrist singularity
J46_MAX = 4.0  # rad: J4 / J6 kept within +-229 deg (no wrapping; the real arm's J4 is at -3.43 now)
DWELL_OPEN_S = 2.0
DWELL_CLOSE_S = 3.0

# The gripper's hull in the flange frame (m; z along the tool), from the scene's WSG 50
# (the housing incl. the wrist camera bracket, the fingers), shifted so the fingertip ends are at the cell's
# measured TCP (0.172 m; the scene has them at 0.1775).
TCP_M = float(tool()[2, 3])
HOUSING = ((-0.073, 0.083), (-0.075, 0.025), (0.024, TCP_M - 0.081))
FINGER_T, FINGER_W = 0.023, 0.030  # finger thickness along the jaw axis (tool x), width along tool y
FINGER_Z = (TCP_M - 0.081, TCP_M)
TABLE_Z_WORLD = 0.0  # the white tabletop (the board's bottom face)
BOARD_TOP_WORLD = 0.012

# Height of the table in the base frame. The scene puts the base's mounting face 30 mm above the white tabletop
# (table top at base z -0.030). The team's camera calibration (PR #6, configs/calibration/cell04_cameras.yaml,
# 2026-12-12) has a ChArUco board lying flat on the same white table with its printed face at base z -0.04181
# (T_base_board, base = the controller's tcp_pose frame). A real measurement wins for z: by default the scene is
# moved down so its tabletop sits at CALIB_TABLE_Z_BASE; --z-source scene keeps the scene's 30 mm.
CALIB_BOARD_FACE_Z_BASE = -0.04181
CHARUCO_THICKNESS_M = 0.003  # ESTIMATE: the ChArUco board's thickness (printed card on a plate); measure it
CALIB_TABLE_Z_BASE = CALIB_BOARD_FACE_Z_BASE - CHARUCO_THICKNESS_M
Z_SOURCE = "calib"  # "calib" or "scene" (set by the CLI or set_z_source)


@dataclass(frozen=True)
class Connector:
    name: str
    body: str  # the parked plug's rigid body
    model: str  # its CAD frame (has Grip and Tip children)
    mouth: str  # the port's mouth frame, z out of the port
    holder: str
    port_label: str
    seated: tuple  # the plug's model axes in the mouth frame when seated (x, z), from insert_plugs.py
    tool_axes: tuple  # insert_plugs.py's grasp axes in the model frame (x = jaw axis, z = out of the holder)
    jaw_axis_local: int  # the model axis the jaws close along (= tool x)
    grip_axis_local: int  # the plug's long axis in the model frame
    force_n: float  # ESTIMATE: gripping force


CONNECTORS = {
    "sfp": Connector("sfp", f"{BP}/ParkedSFP", f"{BP}/ParkedSFP/Geometry", f"{BP}/PortA_NIC/SFPSocketMouth",
                     f"{BP}/SFPPark", "Port A (NIC card, rear left)",
                     ((0, 1, 0), (1, 0, 0)), ((-1, 0, 0), (0, 1, 0)), 0, 1, 20.0),
    "sc": Connector("sc", f"{BP}/ParkedSC", f"{BP}/ParkedSC/Geometry/SC_plug_connector",
                    f"{BP}/PortB_SC/SCSocketMouth", f"{BP}/SCPark", "Port B (blue SC adapter, rear right)",
                    ((0, 0, -1), (0, -1, 0)), ((0, 0, 1), (-1, 0, 0)), 2, 0, 10.0),
}


# ----- small geometry helpers


def trans(xyz) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = xyz
    return m


def rot_x(a: float) -> np.ndarray:
    m = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    m[1:3, 1:3] = [[c, -s], [s, c]]
    return m


def rot_z(a: float) -> np.ndarray:
    m = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def axis_frame(x, z) -> np.ndarray:
    x, z = np.asarray(x, float), np.asarray(z, float)
    m = np.eye(4)
    m[:3, :3] = np.array([x, np.cross(z, x), z]).T
    return m


def rpy_deg(m: np.ndarray) -> list[float]:
    """Fixed-axis roll, pitch, yaw (R = Rz(yaw) Ry(pitch) Rx(roll)), as UFactory's pendant, in degrees."""
    r = m[:3, :3]
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    roll = math.atan2(r[2, 1], r[2, 2])
    yaw = math.atan2(r[1, 0], r[0, 0])
    return [math.degrees(v) for v in (roll, pitch, yaw)]


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ----- the scene


def read_scene() -> dict:
    """Frames (4x4, world) and obstacle points from the USD scene; cached in local-only/twin/pick/ so the planner
    runs without usd-core."""
    try:
        from pxr import Usd, UsdGeom  # type: ignore[import-untyped]
    except ImportError:
        if not CACHE.exists():
            raise SystemExit("no pxr and no cache: run once with `uv run --with usd-core python pick_plan.py`")
        data = json.loads(CACHE.read_text())
        frames = {k: np.array(v) for k, v in data["frames"].items()}
        obst = dict(np.load(OBSTACLES)) if OBSTACLES.exists() else {}
        return {"frames": frames, "joints_deg": data["joints_deg"], "obstacles": obst, "source": f"cache {CACHE}"}

    stage = Usd.Stage.Open(str(SCENE))

    def world(path: str, keep_scale: bool = False) -> np.ndarray:
        m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
        return np.array(m if keep_scale else m.RemoveScaleShear()).T

    def points(root: str, skip: tuple = ()) -> np.ndarray:
        out = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if any(str(prim.GetPath()).startswith(s) for s in skip):
                continue
            if prim.IsA(UsdGeom.Mesh):
                p = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if p is None or len(p) == 0:
                    continue
                p = np.array(p)
            elif prim.IsA(UsdGeom.Cube):
                s = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
                p = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)])
            else:
                continue
            m = world(str(prim.GetPath()), keep_scale=True)
            out.append(p @ m[:3, :3].T + m[:3, 3])
        return np.vstack(out) if out else np.zeros((0, 3))

    frames = {"base": world(ARM), "link6": world(f"{ARM}/link6")}
    obst = {}
    for c in CONNECTORS.values():
        for key, path in (("model", c.model), ("grip", c.model + "/Grip"), ("tip", c.model + "/Tip"),
                          ("mouth", c.mouth)):
            frames[f"{c.name}.{key}"] = world(path)
        model_inv = np.linalg.inv(frames[f"{c.name}.model"])
        plug = points(c.model)
        obst[f"{c.name}.plug_local"] = plug @ model_inv[:3, :3].T + model_inv[:3, 3]
        obst[f"{c.name}.holder"] = points(c.holder)
    # Everything on the board but the cable: the ports, the holders, the parked plugs.
    obst["station"] = points(BP, skip=(f"{BP}/taskboard_3_rail_version",))
    joints_deg = [stage.GetPrimAtPath(f"{ARM}/joints/joint{i}").GetAttribute("state:angular:physics:position").Get()
                  for i in range(1, 7)]
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"scene": str(SCENE), "frames": {k: v.tolist() for k, v in frames.items()},
                                 "joints_deg": joints_deg}, indent=1))
    np.savez_compressed(OBSTACLES, **obst)
    return {"frames": frames, "joints_deg": joints_deg, "obstacles": obst, "source": str(SCENE)}


_SCENE: dict | None = None


def set_z_source(source: str) -> None:
    """'calib' (default): the base raised over the scene's table so the tabletop is at CALIB_TABLE_Z_BASE in the
    base frame; 'scene': the scene's own 30 mm."""
    global Z_SOURCE, _SCENE
    if source not in ("calib", "scene"):
        raise ValueError(source)
    Z_SOURCE, _SCENE = source, None


def scene() -> dict:
    global _SCENE
    if _SCENE is None:
        s = read_scene()
        base = s["frames"]["base"].copy()
        s["scene_base_z_world"] = float(base[2, 3])
        if Z_SOURCE == "calib":  # the base's height over the tabletop (world z 0) from the calibration
            base[2, 3] = TABLE_Z_WORLD - CALIB_TABLE_Z_BASE
        s["frames"]["base"] = base
        s["z_source"] = Z_SOURCE
        _SCENE = s
    return _SCENE


def base_check() -> tuple[float, float]:
    """The scene's authored arm pose: FK (URDF) vs the USD link6 relative to the Arm prim. (mm, deg)"""
    s = scene()
    f = s["frames"]
    base = f["base"].copy()
    base[2, 3] = s["scene_base_z_world"]  # the USD's own base (the link6 pose is authored relative to it)
    usd = np.linalg.inv(base) @ f["link6"]
    fk = chain().fk(np.radians(s["joints_deg"]))
    return float(np.linalg.norm(usd[:3, 3] - fk[:3, 3]) * 1000), angle_deg(usd, fk)


def to_base(m_world: np.ndarray) -> np.ndarray:
    return np.linalg.inv(scene()["frames"]["base"]) @ m_world


def plug_width(c: Connector) -> tuple[float, float]:
    """Across the jaws (m): at the grip line, and the most over the finger pads' span (from the CAD mesh)."""
    s = scene()
    loc = s["obstacles"][f"{c.name}.plug_local"]
    grip = (np.linalg.inv(s["frames"][f"{c.name}.model"]) @ s["frames"][f"{c.name}.grip"])[:3, 3]
    a, j = c.grip_axis_local, c.jaw_axis_local
    # the plug's long axis runs from the grip to the tip; the pads reach PAD_M past the grip towards the tip and
    # ~20 mm back from there (WSG-FMF pad; estimate)
    tip = (np.linalg.inv(s["frames"][f"{c.name}.model"]) @ s["frames"][f"{c.name}.tip"])[:3, 3]
    toward = np.sign(tip[a] - grip[a])
    lo, hi = sorted((grip[a] + toward * PAD_M, grip[a] - toward * (0.020 - PAD_M)))
    at_line = loc[np.abs(loc[:, a] - grip[a]) < 0.0015]
    span = loc[(loc[:, a] >= lo) & (loc[:, a] <= hi)]
    return float(np.ptp(at_line[:, j])), float(np.ptp(span[:, j]))


@dataclass
class Poses:
    grasp: np.ndarray  # tool (TCP) pose at the grasp, base frame
    pregrasp: np.ndarray
    hover: np.ndarray
    above_hover: np.ndarray  # ABOVE_M further out along the insertion axis
    insert_axis: np.ndarray  # unit vector, base frame: out of the port (the plug moves along -insert_axis)
    approach: np.ndarray  # unit vector, base frame: the tool's motion into the holder
    plug_in_tool: np.ndarray
    width_line: float
    width_pads: float


def poses(name: str, flip: bool = False) -> Poses:
    """The grasp, pre-grasp and pre-insert hover tool poses (base frame). flip: the grasp turned 180 deg about the
    tool axis (the jaws are symmetric)."""
    c = CONNECTORS[name]
    f = scene()["frames"]
    grip_ins = to_base(f[f"{c.name}.grip"]) @ axis_frame(*c.tool_axes)  # insert_plugs' grasp: z out of the holder
    grasp = grip_ins @ rot_x(math.pi) @ trans([0, 0, PAD_M])  # the UF850 tool: z into the holder, x = jaw axis
    if flip:
        grasp = grasp @ rot_z(math.pi)
    approach = grasp[:3, 2].copy()
    pregrasp = trans(-APPROACH_M * approach) @ grasp
    model_b = to_base(f[f"{c.name}.model"])
    plug_in_tool = np.linalg.inv(grasp) @ model_b
    tip_local = np.linalg.inv(f[f"{c.name}.model"]) @ f[f"{c.name}.tip"]
    mouth_b = to_base(f[f"{c.name}.mouth"])
    seated_model = mouth_b @ axis_frame(*c.seated) @ np.linalg.inv(tip_local)
    hover = trans(HOVER_M * mouth_b[:3, 2]) @ seated_model @ np.linalg.inv(plug_in_tool)
    insert_axis = mouth_b[:3, 2].copy()
    above = trans(ABOVE_M * insert_axis) @ hover
    w_line, w_pads = plug_width(c)
    return Poses(grasp, pregrasp, hover, above, insert_axis, approach, plug_in_tool, w_line, w_pads)


# ----- inverse kinematics: the branch


def ik_candidates(target: np.ndarray, ref) -> list[np.ndarray]:
    """Distinct IK solutions for target from seeds around ref and the wrist / elbow variants."""
    ch, t = chain(), tool()
    lo, hi = (np.array(v) for v in limits())
    ref = np.asarray(ref, float)
    seeds = [ref, np.array(home())]
    for j1 in (0.0, ref[0]):
        for j23 in ((-0.6, -1.2), (-0.3, -1.5), (0.2, -1.8), (0.0, -0.8), (ref[1], ref[2])):
            for j4 in (0.0, math.pi, -math.pi):
                for j5 in (0.8, -0.8, 1.4, -1.4):
                    for j6 in (0.0, ref[5]):
                        seeds.append(np.array([j1, *j23, j4, j5, j6]))
    sols: list[np.ndarray] = []
    for seed in seeds:
        try:
            q = ch.ik(target, seed, t)
        except Exception:  # noqa: BLE001
            continue
        if np.any(q < lo + 0.02) or np.any(q > hi - 0.02):
            continue
        if not any(np.max(np.abs(q - s)) < 1e-3 for s in sols):
            sols.append(q)
    return sols


def choose(target: np.ndarray, ref, j5_sign: float | None = None) -> np.ndarray:
    """The solution with |J5| > MIN_J5 and |J4|, |J6| < J46_MAX that is fastest to reach from ref in joint space
    (the largest joint change), ties broken towards J4, J6 near 0. j5_sign: only solutions with J5 of that sign."""
    ref = np.asarray(ref, float)
    ok = [q for q in ik_candidates(target, ref)
          if abs(q[4]) > MIN_J5 and abs(q[3]) < J46_MAX and abs(q[5]) < J46_MAX
          and (j5_sign is None or q[4] * j5_sign > 0)]
    if not ok:
        raise RuntimeError("no IK solution away from the wrist singularity and the J4/J6 ends")
    return min(ok, key=lambda q: (round(float(np.max(np.abs(q - ref))), 2), abs(q[3]) + abs(q[5])))


# ----- the plan


def concat(parts: list[Traj]) -> Traj:
    out: Traj = list(parts[0])
    for p in parts[1:]:
        t0 = out[-1][0]
        out += [(t0 + t, q) for t, q in p[1:]]
    return out


def hold(q, seconds: float) -> Traj:
    return [(0.0, list(q)), (seconds, list(q))]


def to_joints(q0, q1, speed=JOINT_PEAK_RAD_S) -> Traj:
    return joint_path(q0, [np.asarray(q1) - np.asarray(q0)], speed_rad_s=speed)


def plan(connector: str, q_start, flip: bool | None = None, keep_j5_sign: bool = True
         ) -> tuple[Traj, list[dict], list[dict]]:
    """connector 'sfp' or 'sc', q_start the arm's joints -> (traj [(t, joints)], gripper events
    [{t, cmd, width, force}], segments [{name, t0, t1}]). The traj holds still where a gripper event is.
    keep_j5_sign (default): J5 keeps the start's sign over the whole plan, so |J5| > MIN_J5 everywhere; this costs a
    ~pi roll of J4 and J6 in a joint-space move. False: J5 may pass 0 inside a joint-space move (no IK there, so no
    singularity jump; only the IK-solved poses and the Cartesian parts keep |J5| > MIN_J5), quicker.
    flip None: both jaw-symmetric grasps are planned and checked, the passing one that is quicker wins."""
    if flip is None:
        best = None
        for fl in (False, True):
            try:
                traj, events, segs = _plan(connector, q_start, fl, keep_j5_sign)
            except Exception:  # noqa: BLE001  # no IK, or a Cartesian part refused (KinematicsError)
                continue
            chk = check(connector, traj, events, segs, keep_j5_sign)
            key = (not chk["pass"], len(chk["mesh_hits"]), traj[-1][0])
            if best is None or key < best[0]:
                best = (key, (traj, events, segs))
        if best is None:
            raise RuntimeError(f"{connector}: no plan from {np.round(q_start, 3).tolist()}")
        return best[1]
    return _plan(connector, q_start, flip, keep_j5_sign)


def _plan(connector: str, q_start, flip: bool, keep_j5_sign: bool) -> tuple[Traj, list[dict], list[dict]]:
    sign = (1.0 if q_start[4] > 0 else -1.0) if keep_j5_sign else None
    p = poses(connector, flip)
    open_w = round(min(0.100, p.width_pads + 0.030), 3)  # 15 mm each side for the holder's position error
    close_w = round(max(0.0, p.width_pads - 0.002), 4)  # force-limited squeeze past the widest point
    q_pre = choose(p.pregrasp, q_start, sign)
    segs, events = [], []
    parts: list[Traj] = []

    def add(name: str, part: Traj) -> None:
        t0 = sum(pp[-1][0] for pp in parts)
        parts.append(part)
        segs.append({"name": name, "t0": round(t0, 4), "t1": round(t0 + part[-1][0], 4)})

    add("open gripper (hold)", hold(q_start, DWELL_OPEN_S))
    events.append({"t": 0.0, "cmd": "gripper_move", "width": open_w, "force": CONNECTORS[connector].force_n,
                   "note": "open before moving"})
    add("start -> pre-grasp (joint space)", to_joints(q_start, q_pre))
    add("approach along the holder axis (Cartesian)",
        straight_path(q_pre, [APPROACH_M * p.approach], speed_m_s=CART_PEAK_M_S, step_m=0.001))
    q_grasp = parts[-1][-1][1]
    events.append({"t": round(sum(pp[-1][0] for pp in parts), 4), "cmd": "gripper_move", "width": close_w,
                   "force": CONNECTORS[connector].force_n, "note": "close on the plug"})
    add("close gripper (hold)", hold(q_grasp, DWELL_CLOSE_S))
    add("out of the holder along its axis (Cartesian)",
        straight_path(q_grasp, [-LIFT_M * p.approach], speed_m_s=CART_PEAK_M_S, step_m=0.001))
    q_out = parts[-1][-1][1]
    q_above = choose(p.above_hover, q_out, sign)
    add(f"-> {ABOVE_M * 1000:.0f} mm above the pre-insert hover (joint space)", to_joints(q_out, q_above))
    add("down the insertion axis to the pre-insert hover (Cartesian)",
        straight_path(q_above, [-ABOVE_M * p.insert_axis], speed_m_s=CART_PEAK_M_S, step_m=0.001))
    segs[0]["grasp_flip"] = flip  # the grasp turned 180 deg about the tool axis (poses(connector, flip))
    return concat(parts), events, segs


# ----- checks


def hull_points(width: float) -> np.ndarray:
    """The gripper's hull corners (flange frame, homogeneous) with the jaws at width."""
    pts = [[x, y, z] for x in HOUSING[0] for y in HOUSING[1] for z in HOUSING[2]]
    for side in (-1, 1):
        for x in (side * width / 2, side * (width / 2 + FINGER_T)):
            for y in (-FINGER_W / 2, FINGER_W / 2):
                for z in FINGER_Z:
                    pts.append([x, y, z])
    return np.c_[np.array(pts), np.ones(len(pts))]


def inside_fingers(local: np.ndarray, width: float, margin: float = 0.0) -> np.ndarray:
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    in_y = np.abs(y) <= FINGER_W / 2 + margin
    in_z = (z >= FINGER_Z[0]) & (z <= FINGER_Z[1] + margin)
    in_x = (np.abs(x) >= width / 2 - margin) & (np.abs(x) <= width / 2 + FINGER_T + margin)
    return in_x & in_y & in_z


def inside_housing(local: np.ndarray, margin: float = 0.0) -> np.ndarray:
    ok = np.ones(len(local), bool)
    for k in range(3):
        ok &= (local[:, k] >= HOUSING[k][0] - margin) & (local[:, k] <= HOUSING[k][1] + margin)
    return ok


def check(connector: str, traj: Traj, events: list[dict], segs: list[dict], keep_j5_sign: bool = True) -> dict:
    """Joint limits, singularity (|J5|, joint steps), TCP height, gripper-hull clearance to the table / board, the
    station's mesh points inside the fingers or the housing (the grasped plug excepted), peak speeds."""
    ch, t = chain(), tool()
    lo, hi = (np.array(v) for v in limits())
    base_w = scene()["frames"]["base"]
    z_off = base_w[2, 3]  # base z in world; the base is level (checked: its z axis is world z)
    q = np.array([qq for _, qq in traj])
    times = np.array([tt for tt, _ in traj])
    res: dict = {}
    res["limits_ok"] = bool(np.all(q > lo + math.radians(1)) and np.all(q < hi - math.radians(1)))
    res["joint_range_rad"] = [[round(float(a), 3), round(float(b), 3)] for a, b in zip(q.min(0), q.max(0))]
    res["min_abs_J5_rad"] = round(float(np.min(np.abs(q[:, 4]))), 3)
    cart = np.array([any(s["t0"] - 1e-9 <= tt <= s["t1"] + 1e-9 and "Cartesian" in s["name"] for s in segs)
                     for tt in times])
    res["min_abs_J5_cartesian_rad"] = round(float(np.min(np.abs(q[cart, 4]))), 3)
    res["J5_sign_kept"] = bool(np.all(q[:, 4] > 0) or np.all(q[:, 4] < 0))
    res["max_step_rad"] = round(float(np.max(np.abs(np.diff(q, axis=0)))), 4)
    res["peak_joint_speed_rad_s"] = round(peak_joint_speed(traj), 4)
    width_at = lambda tt: [e["width"] for e in events if e["t"] <= tt + 1e-9][-1]  # noqa: E731
    obst = scene()["obstacles"]
    station = obst.get("station", np.zeros((0, 3)))
    plug = obst.get(f"{connector}.plug_local")
    c = CONNECTORS[connector]
    plug_world0 = scene()["frames"][f"{c.name}.model"]
    plug_pts_world = plug @ plug_world0[:3, :3].T + plug_world0[:3, 3] if plug is not None else np.zeros((0, 3))
    # the grasped plug (and anything within 1 mm of it) is not an obstacle
    if len(plug_pts_world) and len(station):
        from_plug = np.min(np.linalg.norm(station[:, None, :2] - plug_pts_world[None, ::20, :2], axis=2), axis=1)
        dz = np.min(np.abs(station[:, None, 2] - plug_pts_world[None, ::20, 2]), axis=1)
        station = station[(from_plug > 0.002) | (dz > 0.002)]
    t_grasp = next(e["t"] for e in events if e["note"] == "close on the plug")
    # the carried plug is checked from the end of the extraction (it slides out of its holder along the axis)
    t_out = next(s["t1"] for s in segs if s["name"].startswith("out of the holder"))
    seg_of = lambda tt: next((s["name"] for s in segs if s["t0"] - 1e-9 <= tt <= s["t1"] + 1e-9), "?")  # noqa: E731
    tcp_z, hull_z, hits, vmax_cart = [], [], [], 0.0
    prev = None
    plug_carried = None
    for k in range(0, len(traj)):
        tt, qq = traj[k]
        flange_w = base_w @ ch.fk(np.asarray(qq))  # the hull is given in the flange frame
        pose_b = ch.fk(np.asarray(qq)) @ t
        pose_w = base_w @ pose_b
        tcp_z.append(pose_w[2, 3])
        w = width_at(tt)
        hp = (flange_w @ hull_points(w).T).T[:, :3]
        hull_z.append(hp[:, 2].min())
        if prev is not None:
            v = np.linalg.norm(pose_b[:3, 3] - prev[1][:3, 3]) / max(tt - prev[0], 1e-9)
            if "Cartesian" in seg_of(tt):
                vmax_cart = max(vmax_cart, v)
        prev = (tt, pose_b)
        if k % 3 and k != len(traj) - 1:
            continue
        local = (np.linalg.inv(flange_w) @ np.c_[station, np.ones(len(station))].T).T[:, :3]
        n_f = int(inside_fingers(local, w).sum())
        n_h = int(inside_housing(local).sum())
        if n_f or n_h:
            hits.append({"t": round(tt, 2), "segment": seg_of(tt), "finger_pts": n_f, "housing_pts": n_h})
        if tt > t_out and plug is not None:  # the carried plug, rigid in the tool, vs the table / board
            if plug_carried is None:  # the plug fixed in the tool as it was at the grasp
                q_g = np.asarray(at(traj, t_grasp))
                plug_carried = np.linalg.inv(base_w @ ch.fk(q_g) @ t) @ plug_world0
            pw = pose_w @ plug_carried
            pz = (pw[:3, :3] @ plug[::10].T).T[:, 2] + pw[2, 3]
            res["min_carried_plug_z_m"] = round(min(res.get("min_carried_plug_z_m", 9.0), float(pz.min())), 4)
            # the station's points inside the carried plug's box (its CAD bounding box + 2 mm)
            loc = (np.linalg.inv(pw) @ np.c_[station, np.ones(len(station))].T).T[:, :3]
            box = np.all((loc >= plug.min(0) - 0.002) & (loc <= plug.max(0) + 0.002), axis=1)
            if box.any():
                hits.append({"t": round(tt, 2), "segment": seg_of(tt), "carried_plug_pts": int(box.sum())})
    tcp_z, hull_z = np.array(tcp_z), np.array(hull_z)
    away = times < t_grasp - 0.5  # before the grasp: the approach's last part is near the holder by design
    res["tcp_min_z_above_board_top_m"] = round(float(tcp_z.min() - BOARD_TOP_WORLD), 4)
    res["tcp_below_board_top"] = bool(np.any(tcp_z < BOARD_TOP_WORLD))
    res["hull_min_z_above_table_m"] = round(float(hull_z.min() - TABLE_Z_WORLD), 4)
    res["hull_min_z_above_board_top_m"] = round(float(hull_z.min() - BOARD_TOP_WORLD), 4)
    res["hull_min_z_above_board_top_away_from_grasp_m"] = round(float(hull_z[away].min() - BOARD_TOP_WORLD), 4)
    res["peak_tcp_speed_cartesian_m_s"] = round(float(vmax_cart), 4)
    res["mesh_hits"] = hits
    res["duration_s"] = round(times[-1], 2)
    res["base_z_world_m"] = round(float(z_off), 4)
    j5 = res["min_abs_J5_rad"] if keep_j5_sign else res["min_abs_J5_cartesian_rad"]
    res["pass"] = bool(res["limits_ok"] and j5 > MIN_J5 and res["max_step_rad"] < math.radians(3)
                       and res["peak_joint_speed_rad_s"] <= 0.15 and vmax_cart <= 0.02 and not res["tcp_below_board_top"]
                       and res["hull_min_z_above_board_top_m"] > 0.005 and not hits)
    return res


def rehearse(traj: Traj, events: list[dict], segs: list[dict], mirror: bool = False) -> dict:
    """Play the plan in SimCell (sim only) segment by segment, the gripper moved between them, as a real replay
    would: max joint error vs the plan, raw and with the arm's lag (SimCell: 0.05 s dead + 0.05 s tau)."""
    from sim_cell import SimCell
    from trajectory import play

    sim = SimCell(start=list(traj[0][1]), mirror=mirror)
    out = {"segments": []}
    try:
        for s in segs:
            part = [(tt - s["t0"], qq) for tt, qq in traj if s["t0"] - 1e-9 <= tt <= s["t1"] + 1e-9]
            for e in events:
                if e["cmd"] == "gripper_move" and abs(e["t"] - s["t0"]) < 1e-6:
                    sim.gripper_move(e["width"], e["force"])
            if part[-1][0] - part[0][0] < 1e-6 or all(np.allclose(part[0][1], qq) for _, qq in part):
                time.sleep(min(part[-1][0], 0.2))
                continue
            log, outcome = play(sim, part)
            raw = max(max(abs(a - b) for a, b in zip(qq, at(part, tt))) for tt, qq, *_ in log)
            lagged = max(max(abs(a - b) for a, b in zip(qq, at(part, tt - 0.1))) for tt, qq, *_ in log)
            final = max(abs(a - b) for a, b in zip(sim.state()["position"], part[-1][1]))
            out["segments"].append({"name": s["name"], "outcome": outcome, "err_max_rad": round(raw, 4),
                                    "err_max_at_0.1s_lag_rad": round(lagged, 4), "final_err_rad": round(final, 5)})
        out["gripper_final_width"] = round(float(sim.gripper_state().get("width", float("nan"))), 4)
    finally:
        sim.close()
    out["err_max_rad"] = max(s["err_max_rad"] for s in out["segments"])
    out["final_err_rad"] = max(s["final_err_rad"] for s in out["segments"])
    return out


# ----- the CLI


def pose_row(label: str, m: np.ndarray, source: str) -> str:
    x, y, z = m[:3, 3]
    r, p, yw = rpy_deg(m)
    return f"| {label} | {x:.4f} | {y:.4f} | {z:.4f} | {r:.1f} | {p:.1f} | {yw:.1f} | {source} |"


def pose_table() -> list[str]:
    rows = ["| pose (TCP, base frame) | x m | y m | z m | roll deg | pitch deg | yaw deg | from |",
            "|---|---|---|---|---|---|---|---|"]
    for name, c in CONNECTORS.items():
        p = poses(name)
        rows.append(pose_row(f"{name} pre-grasp ({APPROACH_M * 1000:.0f} mm back along the holder axis)",
                             p.pregrasp, "scene + plan"))
        rows.append(pose_row(f"{name} grasp (fingertips {PAD_M * 1000:.0f} mm past the grip line)", p.grasp,
                             "scene: holder xy measured, holder yaw ESTIMATE, 45 deg opening CAD"))
        rows.append(pose_row(f"{name} pre-insert hover, tip {HOVER_M * 1000:.0f} mm before {c.port_label}", p.hover,
                             "scene: port CAD / measured, grasp offset assumed rigid"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehearse", action="store_true", help="play every plan in SimCell (takes ~real time)")
    ap.add_argument("--mirror", action="store_true", help="with --rehearse: mirror SimCell to the Isaac twin (UDP)")
    ap.add_argument("--start", help="extra start joints, 6 comma-separated rad")
    ap.add_argument("--z-source", choices=["calib", "scene"], default="calib",
                    help="table height in the base frame: the camera calibration's ChArUco (default) or the scene's")
    ap.add_argument("--only", choices=list(CONNECTORS), help="one connector")
    ap.add_argument("--allow-j5-cross", action="store_true",
                    help="J5 may pass 0 inside the joint-space moves (no IK there): quicker, no ~pi J4/J6 roll")
    args = ap.parse_args()
    set_z_source(args.z_source)

    s = scene()
    mm, deg = base_check()
    base = s["frames"]["base"]
    print(f"scene: {s['source']}")
    print(f"base frame (USD {ARM} in world): xyz {np.round(base[:3, 3], 4).tolist()} m, rpy "
          f"{np.round(rpy_deg(base), 2).tolist()} deg (yaw an ESTIMATE in the scene)")
    print(f"base check, the scene's authored arm pose {np.round(s['joints_deg'], 2).tolist()} deg: URDF FK vs USD "
          f"link6 {mm:.4f} mm, {deg:.4f} deg")
    print(f"table top in base z: scene {TABLE_Z_WORLD - s['scene_base_z_world']:+.4f} m, calibration (ChArUco face "
          f"{CALIB_BOARD_FACE_Z_BASE:+.4f} m - {CHARUCO_THICKNESS_M * 1000:.0f} mm board, ESTIMATE) "
          f"{CALIB_TABLE_Z_BASE:+.4f} m: difference {(CALIB_TABLE_Z_BASE - (TABLE_Z_WORLD - s['scene_base_z_world'])) * 1000:+.1f} mm")
    print(f"z source: {Z_SOURCE}; used: table top {TABLE_Z_WORLD - base[2, 3]:+.4f} m, task-board top "
          f"{BOARD_TOP_WORLD - base[2, 3]:+.4f} m in the base frame\n")
    print("\n".join(pose_table()))
    for name, c in CONNECTORS.items():
        p = poses(name)
        print(f"{name}: jaw axis = tool x; plug width across the jaws {p.width_line * 1000:.1f} mm at the grip line, "
              f"{p.width_pads * 1000:.1f} mm max over the pads; approach (tool z, base) "
              f"{np.round(p.approach, 3).tolist()}")

    starts = {"home": home(), "real": REAL_START}
    if args.start:
        starts["custom"] = [float(v) for v in args.start.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in [args.only] if args.only else list(CONNECTORS):
        for sname, q0 in starts.items():
            keep = not args.allow_j5_cross
            traj, events, segs = plan(name, q0, keep_j5_sign=keep)
            chk = check(name, traj, events, segs, keep)
            q_end = traj[-1][1]
            rec = {"connector": name, "start": sname, "keep_j5_sign": not args.allow_j5_cross, "z_source": args.z_source,
                   "table_z_base_m": round(TABLE_Z_WORLD - base[2, 3], 5), "q_start": list(q0), "created": time.strftime("%Y-%m-%d %H:%M"),
                   "frame": "robot base (URDF base = USD /World/Cell/UF850/Arm); TCP 0.172 m (tool.yaml)",
                   "traj": [[round(tt, 4), [round(v, 6) for v in qq]] for tt, qq in traj],
                   "gripper": events, "segments": segs, "checks": chk,
                   "poses": {k: getattr(poses(name), k).tolist() for k in ("pregrasp", "grasp", "hover")},
                   "hover_tcp_from_fk": tcp_pose(q_end).tolist(),
                   "note": "SIM PLAN. Replay on the real arm only after a human confirmation, someone at the e-stop, "
                           "and after the grasp pose was checked at the cell by jogging (README_pick.md)."}
            if args.rehearse:
                rec["sim_rehearsal"] = rehearse(traj, events, segs, mirror=args.mirror)
            tag = ("_j5cross" if args.allow_j5_cross else "") + ("_scenez" if args.z_source == "scene" else "")
            path = OUT / f"{name}_from_{sname}{tag}.json"
            path.write_text(json.dumps(rec, indent=1))
            line = (f"{name} from {sname}: {'PASS' if chk['pass'] else 'FAIL'}; {chk['duration_s']} s, peak joint "
                    f"{chk['peak_joint_speed_rad_s']} rad/s, peak TCP (Cartesian) {chk['peak_tcp_speed_cartesian_m_s']} "
                    f"m/s, min |J5| {chk['min_abs_J5_rad']} rad (Cartesian parts {chk['min_abs_J5_cartesian_rad']}), max step {chk['max_step_rad']} rad, TCP min "
                    f"{chk['tcp_min_z_above_board_top_m']} m above board, gripper hull min "
                    f"{chk['hull_min_z_above_board_top_m']} m above board ({chk['hull_min_z_above_table_m']} m above "
                    f"table), carried plug min z {chk.get('min_carried_plug_z_m')} m, mesh hits {len(chk['mesh_hits'])}")
            if args.rehearse:
                r = rec["sim_rehearsal"]
                line += (f"; SimCell: max error {r['err_max_rad']} rad (vs plan at 0.1 s lag "
                         f"{max(x['err_max_at_0.1s_lag_rad'] for x in r['segments'])}), final {r['final_err_rad']} rad")
            print(line, "\n  ->", path)
            print("  q pre-grasp", [round(v, 3) for v in at(traj, segs[1]["t1"])],
                  "grasp", [round(v, 3) for v in at(traj, segs[2]["t1"])], "hover", [round(v, 3) for v in q_end])
            if chk["mesh_hits"]:
                print("  mesh hits:", chk["mesh_hits"][:6])
            summary.append(line)


if __name__ == "__main__":
    main()
