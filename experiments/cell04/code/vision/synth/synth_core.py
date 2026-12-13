"""Pure-Python core of the cell 04 synthetic-data generator (no omni, no pxr): config, camera math, frame planning, labels.

Everything here runs on a laptop with numpy, scipy, pyyaml (cv2 only in the tests). replicator_cell04.py imports it and adds the
Isaac Sim part; to_coco.py imports the category and keypoint tables. Conventions:
  - board frame = the scene /World of cable_cell.usda = frame `board` of cell04_world.yaml (metres in the world model);
  - cameras use OpenCV axes (z forward, y down); USD cameras look down -Z, so T_usd = T_cv @ USD_FROM_CV;
  - an offset / correction is (dx_mm, dy_mm, dz_mm, dyaw_deg) in the TOOL frame, sign convention of code/vision/c1/geometry.py:
      label = geo.correction(cur, taught) = the move that brings the arm BACK to the taught pose.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # TASK-realization/
for _p in (ROOT / "code" / "sim" / "world", ROOT / "code" / "vision" / "c1"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import geometry as geo  # noqa: E402  (code/vision/c1/geometry.py)
from world import World, T_from_pose7, inv, make_T, pose7_from_T  # noqa: E402  (code/sim/world/world.py)

DEFAULT_CONFIG = HERE / "scene_config.yaml"
USD_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # USD camera axes = OpenCV camera axes with y and z flipped
OFFSET_KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")


# ---------------------------------------------------------------- config and paths
def load_config(path=None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(open(path))
    if cfg.get("schema") != "cell04-synth/1":
        raise ValueError(f"{path}: schema {cfg.get('schema')!r}, expected cell04-synth/1")
    cfg["_path"] = str(path.resolve())
    cfg["_root"] = str(ROOT)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """cfg['paths'][key] relative to TASK-realization/."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def find_cable_sim(cfg: dict):
    """Michal's cable-sim checkout: $CABLE_SIM_DIR, then the candidates of the config. None when absent."""
    cands = [os.environ.get("CABLE_SIM_DIR")] + list(cfg["paths"].get("cable_sim_candidates", []))
    for c in cands:
        if not c:
            continue
        p = Path(c) if Path(c).is_absolute() else Path(cfg["_root"]) / c
        if (p / cfg["paths"]["scene_usd"]).is_file():
            return p
    return None


# ---------------------------------------------------------------- cameras
def scale_intrinsics(K, src_size, dst_size, tol=1e-3):
    """Pinhole K given at src_size -> K at dst_size with the half-pixel convention c' = (c + 0.5) s - 0.5 (what cv2.resize does).
    The aspect ratio must be equal (asserted), otherwise a pure scale is wrong."""
    sw, sh = src_size
    dw, dh = dst_size
    if abs(sw / sh - dw / dh) > tol:
        raise AssertionError(f"aspect ratio differs: {sw}x{sh} ({sw / sh:.4f}) -> {dw}x{dh} ({dw / dh:.4f})")
    s = dw / sw
    K = np.asarray(K, float)
    out = np.eye(3)
    out[0, 0], out[1, 1] = K[0, 0] * s, K[1, 1] * s
    out[0, 2], out[1, 2] = (K[0, 2] + 0.5) * s - 0.5, (K[1, 2] + 0.5) * s - 0.5
    return out


def camera_model(cfg: dict, calib: dict, cam: str) -> dict:
    """{K (3x3 at the render size), D (14,), size, src_size, model} of cam1 or cam2 from the calibration file."""
    c = calib[cfg["cameras"][cam]["calibration_key"]]
    rs = cfg["render"][cam]
    if list(c["size"]) != list(rs["source_size"]):
        raise AssertionError(f"{cam}: calibration size {c['size']} != config source_size {rs['source_size']}")
    D = np.zeros(14)
    d = np.asarray(c["D"], float)
    D[: len(d)] = d
    return {"K": scale_intrinsics(c["K"], rs["source_size"], rs["size"]), "D": D, "size": tuple(rs["size"]),
            "src_size": tuple(rs["source_size"]), "model": c.get("model", "pinhole"), "K_src": np.asarray(c["K"], float)}


def project(K, D, pts_cam):
    """OpenCV projectPoints for the rational model (k1 k2 p1 p2 k3 k4 k5 k6 s1..s4; tilt terms are 0 in our calibration).
    pts_cam (N,3) in the camera frame -> (uv (N,2), in_front (N,) bool)."""
    P = np.atleast_2d(np.asarray(pts_cam, float))
    z = P[:, 2]
    front = z > 1e-6
    zz = np.where(front, z, 1.0)
    x, y = P[:, 0] / zz, P[:, 1] / zz
    D = np.zeros(14) if D is None else np.pad(np.asarray(D, float), (0, max(0, 14 - len(D))))
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = D[:12]
    r2 = x * x + y * y
    r4, r6 = r2 * r2, r2 * r2 * r2
    rad = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (1 + k4 * r2 + k5 * r4 + k6 * r6)
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) + s1 * r2 + s2 * r4
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y + s3 * r2 + s4 * r4
    K = np.asarray(K, float)
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1), front


def project_world(K, D, T_world_cam, pts_world):
    """world points -> pixels for a camera whose OpenCV pose in the world frame is T_world_cam"""
    P = np.atleast_2d(np.asarray(pts_world, float))
    pc = (inv(T_world_cam) @ np.c_[P, np.ones(len(P))].T)[:3].T
    return project(K, D, pc)


def distortion_field(K, D, size, r_max=40.0, n=40001):
    """Radial part of the model: where does it fold, and does it cover the image?
    Returns dict(max_valid_r_d, valid_radius_px (pixels from the principal point up to the fold), fold_half_angle_deg, corner_half_angle_deg or None, covers_corners, edge_half_angle_deg or None).
    Monotone r_d(r_u) up to the image corner is needed for the model to be a usable lens (otherwise the renderer would mirror rays)."""
    D = np.pad(np.asarray(D, float), (0, max(0, 14 - len(D))))
    k1, k2, _, _, k3, k4, k5, k6 = D[:8]
    ru = np.linspace(0, r_max, n)
    r2 = ru * ru
    rd = ru * (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
    d = np.diff(rd)
    bad = np.nonzero(d <= 0)[0]
    last = bad[0] if len(bad) else n - 1
    fold_deg = math.degrees(math.atan(ru[last]))

    def angle_for(rd_target):
        if rd_target > rd[: last + 1].max():
            return None
        idx = int(np.searchsorted(rd[: last + 1], rd_target))
        return math.degrees(math.atan(ru[min(idx, last)]))

    W, H = size
    rc = math.hypot(W / 2 / K[0, 0], H / 2 / K[1, 1])
    re = W / 2 / K[0, 0]
    corner = angle_for(rc)
    return {"max_valid_r_d": float(rd[last]), "valid_radius_px": float(rd[last] * K[0, 0]), "fold_half_angle_deg": fold_deg, "corner_half_angle_deg": corner, "covers_corners": corner is not None,
            "edge_half_angle_deg": angle_for(re), "corner_r_d": rc}


# ---------------------------------------------------------------- calibration, key poses, rig
class Rig:
    """World model + calibration + key poses of the cell, loaded once."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.world = World.load(resolve(cfg, "world"))
        self.calib = yaml.safe_load(open(resolve(cfg, "calibration")))
        kp = json.load(open(resolve(cfg, "key_poses")))
        self.key = {e["name"]: e for e in kp["items"] if e.get("kind") == "pose"}
        self.cam = {c: camera_model(cfg, self.calib, c) for c in ("cam1", "cam2")}
        w = self.world
        self.T_base_board = w.T("base", "board")
        self.T_board_base = inv(self.T_base_board)
        self.tcp_offset = w.tcp_offset
        self.T_tcp_cam2 = inv(self.tcp_offset) @ w.T("flange_mount", "cam2")
        self.T_board_cam1 = w.T("board", "cam1")
        ov = cfg["cameras"]["cam1"].get("pose_override")
        if ov:  # cam1 was moved after the ChArUco solve: the calibrated pose is stale (README "cam1 scale"); a refit from a real frame replaces it
            T = np.eye(4)
            T[:3, :3] = np.array(ov["rot_board_cam"], float)
            T[:3, 3] = np.array(ov["xyz_board_cam_m"], float)
            self.T_board_cam1 = T
            self.cam1_pose_source = ov.get("source", "override")
        else:
            self.cam1_pose_source = "calibration"

    def taught(self, name):
        return [float(v) for v in self.key[name]["tcp_pose"]]


# ---------------------------------------------------------------- small helpers
def kelvin_to_rgb(k: float):
    """Colour temperature -> linear-ish RGB in 0..1 (Tanner Helland's fit, good to a few percent between 1000 and 15000 K)."""
    t = float(np.clip(k, 1000.0, 15000.0)) / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    return [float(np.clip(v, 0, 255)) / 255.0 for v in (r, g, b)]


def vignette_gain(h: int, w: int, r0: float, strength: float):
    """(h, w, 1) gain: 1 inside radius r0 (0 = centre, 1 = corner), falling smoothly to 1 - strength at the corner."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5) / math.hypot(0.5, 0.5)
    t = np.clip((r - r0) / max(1.0 - r0, 1e-6), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    return (1.0 - strength * t)[:, :, None]


def _plate_rgb(rng, lo_hi):
    """one grey level along the lo..hi line, not an independent draw per channel: at albedo 0.02..0.09 an independent draw is a strong
    tint (the first 20-frame set had a mauve board)"""
    t = float(rng.uniform())
    return [float(lo_hi[0][k] + t * (lo_hi[1][k] - lo_hi[0][k])) for k in range(3)]


def _u(rng, lo_hi):
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _uvec(rng, lo, hi):
    return [float(rng.uniform(a, b)) for a, b in zip(lo, hi)]


def apply_tilt(pose7, roll_deg, pitch_deg):
    """pose rotated about its own tool x then y axis (small tilt), position unchanged"""
    Rm = R.from_quat(pose7[3:7]) * R.from_euler("xy", [roll_deg, pitch_deg], degrees=True)
    return [float(v) for v in pose7[:3]] + [float(v) for v in Rm.as_quat()]


def board_shift_T(dx_mm, dy_mm, dyaw_deg, **_ignored):
    """shift of the board on the table, in the nominal board frame (rotation about the board origin)"""
    return make_T([dx_mm / 1000.0, dy_mm / 1000.0, 0.0], R.from_euler("z", dyaw_deg, degrees=True).as_quat())


# ---------------------------------------------------------------- distractors and cable (pure geometry)
def _aabb(cx, cy, sx, sy, yaw_deg):
    c, s = abs(math.cos(math.radians(yaw_deg))), abs(math.sin(math.radians(yaw_deg)))
    hx, hy = (sx * c + sy * s) / 2, (sx * s + sy * c) / 2
    return cx - hx, cx + hx, cy - hy, cy + hy


def board_keepout(cfg_board_shift: dict, dims=(212.5, 250.0), margin=30.0):
    """worst-case AABB (x0, x1, y0, y1) of the board footprint under the largest shift, in the board frame (mm)"""
    c, s = math.cos(math.radians(cfg_board_shift["yaw_deg"])), math.sin(math.radians(cfg_board_shift["yaw_deg"]))
    hx = dims[0] / 2 * c + dims[1] / 2 * s + cfg_board_shift["xy_mm"] + margin
    hy = dims[1] / 2 * c + dims[0] / 2 * s + cfg_board_shift["xy_mm"] + margin
    return -hx, hx, -hy, hy


def place_distractors(rng, rcfg: dict, tries=60):
    """Random boxes / cylinders on the table that never touch the (shifted) board. -> list of dicts (board frame, mm)."""
    d = rcfg["distractors"]
    keep = board_keepout(rcfg["board_shift"], margin=d["keep_out_margin_mm"])
    tr = d["table_rect_mm"]
    out = []
    for _ in range(int(rng.integers(d["count"][0], d["count"][1] + 1))):
        kind = d["kinds"][int(rng.integers(len(d["kinds"])))]
        for _t in range(tries):
            sx, sy, sz = (float(rng.uniform(a, b)) for a, b in kind["size_mm"])
            yaw = float(rng.uniform(-180, 180))
            cx, cy = float(rng.uniform(*d["region_mm"]["x"])), float(rng.uniform(*d["region_mm"]["y"]))
            x0, x1, y0, y1 = _aabb(cx, cy, sx, sy, yaw)
            if x0 < tr["x"][0] or x1 > tr["x"][1] or y0 < tr["y"][0] or y1 > tr["y"][1]:
                continue
            if not (x1 < keep[0] or x0 > keep[1] or y1 < keep[2] or y0 > keep[3]):
                continue
            if any(not (x1 < o["aabb"][0] or x0 > o["aabb"][1] or y1 < o["aabb"][2] or y0 > o["aabb"][3]) for o in out):
                continue
            out.append({"kind": kind["name"], "shape": kind.get("shape", "box"), "xy_mm": [cx, cy], "yaw_deg": yaw, "size_mm": [sx, sy, sz],
                        "color": _uvec(rng, kind["color_min"], kind["color_max"]), "aabb": [x0, x1, y0, y1]})
            break
    return out


def cable_points(rng, start_m, direction_xy, length_m, radius_m, n=18):
    """Polyline (n,3) of a patch cable lying on the table (board frame, m): leaves `start` along `direction_xy`, wanders sideways,
    and sags to the table (z = radius). Length is exact along the polyline before the sag; the sag only lowers z."""
    d = np.asarray(direction_xy, float)
    d = d / np.linalg.norm(d)
    perp = np.array([-d[1], d[0]])
    s = np.linspace(0, 1, n)
    A1, A2 = rng.uniform(0.05, 0.25) * length_m, rng.uniform(0.0, 0.1) * length_m
    ph1, ph2 = rng.uniform(0, 2 * math.pi, 2)
    lateral = A1 * np.sin(2 * math.pi * 0.8 * s + ph1) * s + A2 * np.sin(2 * math.pi * 1.7 * s + ph2) * s
    xy = np.asarray(start_m[:2], float)[None] + np.outer(s * length_m, d) + np.outer(lateral, perp)
    z0 = float(start_m[2])
    z = radius_m + max(0.0, z0 - radius_m) * np.exp(-6.0 * s)
    return np.c_[xy, z]


# ---------------------------------------------------------------- the plan: one spec per frame
def make_spec(cfg: dict, i: int, seed: int) -> dict:
    """All random choices of frame i (reproducible from (seed, i), independent of the number of frames)."""
    rng = np.random.default_rng([int(seed), int(i)])
    rz, cam2 = cfg["randomization"], cfg["cameras"]["cam2"]
    lp = cam2["look_poses"]
    w = np.array([p["weight"] for p in lp], float)
    look = lp[int(rng.choice(len(lp), p=w / w.sum()))]
    ps = look["plug_state"]
    plug_state = "holder" if rng.random() < ps["holder"] / (ps["holder"] + ps["gripper"]) else "gripper"
    of = cam2["offsets"]
    tilt = rng.random() >= of["yaw_only_fraction"]
    offset = {"dx_mm": _u(rng, [-of["xyz_mm"], of["xyz_mm"]]), "dy_mm": _u(rng, [-of["xyz_mm"], of["xyz_mm"]]),
              "dz_mm": _u(rng, [-of["xyz_mm"], of["xyz_mm"]]), "dyaw_deg": _u(rng, [-of["yaw_deg"], of["yaw_deg"]]),
              "roll_deg": _u(rng, [-of["tilt_deg"], of["tilt_deg"]]) if tilt else 0.0,
              "pitch_deg": _u(rng, [-of["tilt_deg"], of["tilt_deg"]]) if tilt else 0.0}
    bs = rz["board_shift"]
    shifted = rng.random() < bs["probability"]
    board_shift = {"dx_mm": _u(rng, [-bs["xy_mm"], bs["xy_mm"]]) if shifted else 0.0, "dy_mm": _u(rng, [-bs["xy_mm"], bs["xy_mm"]]) if shifted else 0.0,
                   "dyaw_deg": _u(rng, [-bs["yaw_deg"], bs["yaw_deg"]]) if shifted else 0.0}
    c1j, hej = cfg["cameras"]["cam1"]["jitter"], cam2["handeye_jitter"]

    def jit(j):
        return {"dxyz_mm": [float(v) for v in rng.uniform(-j["xyz_mm"], j["xyz_mm"], 3)],
                "rotvec_deg": [float(v) for v in rng.uniform(-j["rot_deg"], j["rot_deg"], 3)]}

    lt = rz["lighting"]
    tl = lt["top_light"]
    wb = lt["cam1_wb_gain"]
    tb = rz["table"]
    bp = rz["board_plate"]
    cb = rz["cable"]
    dst = place_distractors(rng, rz)
    tp = rz["tape"]
    tape = [{"xy_mm": [float(rng.uniform(-110, 110)), float(rng.uniform(-125, 125))], "yaw_deg": float(rng.uniform(-90, 90)),
             "w_mm": _u(rng, tp["width_mm"]), "l_mm": _u(rng, tp["length_mm"]), "opacity": _u(rng, tp["opacity"])}
            for _ in range(int(rng.integers(tp["count"][0], tp["count"][1] + 1)))]
    return {
        "i": int(i), "seed": int(seed), "look_pose": look["name"], "stage": look["stage"], "plug_state": plug_state,
        "offset": offset, "board_shift": board_shift,
        "cam1_jitter": jit(c1j), "handeye_jitter": jit(hej),
        "lighting": {
            "dome_intensity": _u(rng, lt["dome_intensity"]), "dome_rgb": kelvin_to_rgb(_u(rng, lt["dome_temp_k"])),
            "key_intensity": _u(rng, lt["key_intensity"]), "key_rgb": kelvin_to_rgb(_u(rng, lt["dome_temp_k"])),
            "key_dir_jitter_deg": [float(v) for v in rng.uniform(-lt["key_dir_jitter_deg"], lt["key_dir_jitter_deg"], 2)],
            "top_height_m": _u(rng, tl["height_m"]), "top_intensity": _u(rng, tl["intensity"]),
            "top_rgb": _uvec(rng, tl["tint_rgb_min"], tl["tint_rgb_max"]),
            "cam1_wb_gain": [_u(rng, wb["r"]), _u(rng, wb["g"]), _u(rng, wb["b"])],
        },
        "table": {"diffuse_rgb": _uvec(rng, tb["diffuse_rgb_min"], tb["diffuse_rgb_max"]), "roughness": _u(rng, tb["roughness"]),
                  "texture": (tb["textures"][int(rng.integers(len(tb["textures"])))] if tb.get("textures") else None)},
        "board_plate": {"diffuse_rgb": _plate_rgb(rng, bp["diffuse_rgb"]),
                        "roughness": _u(rng, bp["roughness"]), "specular": _u(rng, bp["specular"])},
        "plug_slide_mm": _u(rng, [-rz.get("plug_slide_mm", 0.0), rz.get("plug_slide_mm", 0.0)]),
        "tape": tape, "distractors": dst,
        "cable": {"color": _uvec(rng, cb["color_min"], cb["color_max"]), "radius_mm": _u(rng, cb["radius_mm"]), "length_mm": _u(rng, cb["length_mm"]),
                  "dir_deg": float(rng.uniform(-180, 180)), "seed": int(rng.integers(1 << 30))},
    }


def make_plan(cfg: dict, n: int, seed: int, start: int = 0) -> list:
    return [make_spec(cfg, i, seed) for i in range(start, start + n)]


# ---------------------------------------------------------------- the pull-out benchmark plan (plan pose-pullout-benchmark, P.T4)
def bench_design(cfg: dict, n: int) -> list:
    """Offsets of the benchmark: [grid 3^4 on the corners / centre of the box] + [n_zero frames at offset 0] + random draws up to n.
    Entries are dicts (dx_mm, dy_mm, dz_mm, dyaw_deg, kind) or None for a random draw. Deterministic for (cfg, n)."""
    b = cfg["bench_pullout"]
    lim = b["offset_limits"]
    levels = {"dx_mm": [-lim["xy_mm"], 0.0, lim["xy_mm"]], "dy_mm": [-lim["xy_mm"], 0.0, lim["xy_mm"]],
              "dz_mm": [-lim["z_mm"], 0.0, lim["z_mm"]], "dyaw_deg": [-lim["yaw_deg"], 0.0, lim["yaw_deg"]]}
    grid = [{"dx_mm": a, "dy_mm": c, "dz_mm": d, "dyaw_deg": e, "kind": "grid"}
            for a in levels["dx_mm"] for c in levels["dy_mm"] for d in levels["dz_mm"] for e in levels["dyaw_deg"]]
    zero = [{"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0, "kind": "zero"} for _ in range(int(b["n_zero"]))]
    design = grid + zero
    if n < len(design):
        design = design[:n]
    return design + [None] * (n - len(design))


def bench_spec(cfg: dict, i: int, seed: int, n: int) -> dict:
    """Spec of benchmark frame i of n: make_spec (lights, materials, distractors, ...) with the look pose fixed to approach1, the offset from
    bench_design (grid / zero / uniform random inside offset_limits, no tilt), the board where it stands (board_shift as configured), and the
    holder state FULL or EMPTY (exactly round(empty_fraction * n) EMPTY frames, chosen by a seeded permutation)."""
    b = cfg["bench_pullout"]
    spec = make_spec(cfg, i, seed)
    lp = next(p for p in cfg["cameras"]["cam2"]["look_poses"] if p["name"] == b["look_pose"])
    spec["look_pose"], spec["stage"] = lp["name"], lp["stage"]
    rng = np.random.default_rng([int(seed), int(i), 77])
    d = bench_design(cfg, n)[i]
    lim = b["offset_limits"]
    if d is None:
        d = {"dx_mm": _u(rng, [-lim["xy_mm"], lim["xy_mm"]]), "dy_mm": _u(rng, [-lim["xy_mm"], lim["xy_mm"]]),
             "dz_mm": _u(rng, [-lim["z_mm"], lim["z_mm"]]), "dyaw_deg": _u(rng, [-lim["yaw_deg"], lim["yaw_deg"]]), "kind": "random"}
    spec["offset"] = {"dx_mm": d["dx_mm"], "dy_mm": d["dy_mm"], "dz_mm": d["dz_mm"], "dyaw_deg": d["dyaw_deg"], "roll_deg": 0.0, "pitch_deg": 0.0}
    spec["bench_kind"] = d["kind"]
    bs = b.get("board_shift") or {}
    if bs.get("probability", 0.0) > 0 and rng.random() < bs["probability"]:
        spec["board_shift"] = {"dx_mm": _u(rng, [-bs["xy_mm"], bs["xy_mm"]]), "dy_mm": _u(rng, [-bs["xy_mm"], bs["xy_mm"]]),
                               "dyaw_deg": _u(rng, [-bs["yaw_deg"], bs["yaw_deg"]])}
    else:
        spec["board_shift"] = {"dx_mm": 0.0, "dy_mm": 0.0, "dyaw_deg": 0.0}
    n_empty = int(round(float(b["empty_fraction"]) * n))
    empty_ids = set(int(v) for v in np.random.default_rng([int(seed), 4242]).permutation(n)[:n_empty])
    if i in empty_ids:
        spec["plug_state"] = "empty"
        spec["empty_variant"] = "table" if rng.random() < float(b["empty_on_table_fraction"]) else "absent"
        side = 1.0 if rng.random() < 0.5 else -1.0
        spec["empty_plug_table"] = {"xy_mm": [side * float(rng.uniform(*b["empty_table_x_mm"])), float(rng.uniform(*b["empty_table_y_mm"]))],
                                    "yaw_deg": float(rng.uniform(-180, 180))}
    else:
        spec["plug_state"] = "holder"
    return spec


def make_bench_plan(cfg: dict, n: int, seed: int, start: int = 0) -> list:
    return [bench_spec(cfg, i, seed, n) for i in range(start, n)]


# ---------------------------------------------------------------- geometry of one frame
def _jit_T(j):
    return make_T(np.array(j["dxyz_mm"]) / 1000.0, R.from_rotvec(np.radians(j["rotvec_deg"])).as_quat())


def frame_geometry(rig: Rig, spec: dict) -> dict:
    """Poses of one frame in the NOMINAL board frame (= USD /World), the C1 label and the distances. Pure numpy.

    taught pose: key pose of the look pose, retargeted with the board shift (the pose relative to the board stays the same, as a
    detected board would retarget it). The sampled TCP is displace(taught', offset) followed by a small tilt. label = correction(cur, taught')."""
    s = spec
    held_key = rig.cfg["randomization"]["plug_in_gripper"]["held_width_key_pose"]
    T_bb, T_board_base = rig.T_base_board, rig.T_board_base
    S = board_shift_T(**s["board_shift"])
    taught_nom = rig.taught(s["look_pose"])
    T_taught_r = T_bb @ S @ inv(T_bb) @ T_from_pose7(taught_nom)
    taught_r = pose7_from_T(T_taught_r)
    o = s["offset"]
    cur = geo.displace(taught_r, [o["dx_mm"], o["dy_mm"], o["dz_mm"], o["dyaw_deg"]])
    cur = apply_tilt(cur, o["roll_deg"], o["pitch_deg"])
    label = geo.correction(cur, taught_r)
    label_abs = geo.correction(cur, taught_nom)
    T_base_tcp = T_from_pose7(cur)
    T_tcp_cam2 = rig.T_tcp_cam2 @ _jit_T(s["handeye_jitter"])
    T_board_tcp = T_board_base @ T_base_tcp
    T_board_cam2 = T_board_tcp @ T_tcp_cam2
    T_board_cam1 = _jit_T(s["cam1_jitter"]) @ rig.T_board_cam1
    T_board_flange = T_board_tcp @ inv(rig.tcp_offset)
    p = T_board_cam2[:3, 3]
    board_top = np.array([0.0, 0.0, 0.012])
    S_pos = S[:3, 3]
    return {
        "taught_nominal_tcp": taught_nom, "taught_retargeted_tcp": taught_r, "tcp_pose": cur,
        "offset_cmd": {k: o[k] for k in OFFSET_KEYS}, "tilt_cmd_deg": {"roll": o["roll_deg"], "pitch": o["pitch_deg"]},
        "label": {k: label[k] for k in OFFSET_KEYS}, "tilt_deg": label["tilt_deg"], "label_vs_nominal_taught": {k: label_abs[k] for k in OFFSET_KEYS},
        "T_board_cam2": T_board_cam2, "T_board_cam1": T_board_cam1, "T_board_tcp": T_board_tcp, "T_board_flange": T_board_flange,
        "dist_cam2_board_centre_m": float(np.linalg.norm(p - (S[:3, :3] @ board_top + S_pos))),
        "cam2_height_above_table_m": float(p[2]),
        "gripper_width_m": float(rig.key[held_key if s["plug_state"] == "gripper" else s["look_pose"]].get("gripper_width_m") or 0.0),
        # joints of the LOOK POSE (not of the sampled TCP): only used to pose the upper arm. Do not use as a training label.
        "joints_look_pose_nominal": [float(v) for v in rig.key[s["look_pose"]]["joints"]],
    }


def plug_in_tcp(T_board_plug_parked, T_board_tcp_grasp):
    """Fixed pose of the plug in the TCP frame while it is held: inv(T_board_tcp at the grasp) @ parked plug pose."""
    return inv(T_board_tcp_grasp) @ T_board_plug_parked


# ---------------------------------------------------------------- keypoints, boxes
def kp_names(cfg: dict) -> dict:
    """category -> ordered keypoint names"""
    out = {c: [] for c in cfg["categories"]}
    for o in cfg["objects"]:
        out[o["category"]] = list((o.get("keypoints") or {}).keys())
    return out


def box_corners_local(o: dict) -> np.ndarray:
    """8 corners (mm) of the analytic 3D box of an object, in its `frame`/keypoint frame."""
    if o["name"] == "board":
        w, d, h = o["dims_mm"]
        return np.array([[sx * w / 2, sy * d / 2, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)], float)
    w, h, depth = o["dims_mm"]  # ports: mouth width, mouth height, depth into the cage (z < 0)
    return np.array([[sx * w / 2, sy * h / 2, -depth * sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)], float)


def bbox_from_points(uv, size, margin=0.0):
    """tight xyxy of projected points clipped to the image; None when nothing is inside"""
    uv = np.asarray(uv, float)
    W, H = size
    x0, y0 = uv.min(0) - margin
    x1, y1 = uv.max(0) + margin
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(W - 1.0, x1), min(H - 1.0, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return [float(x0), float(y0), float(x1), float(y1)]


def to_jsonable(x):
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x
