"""Safety guard for every vision, calibration or model derived motion target (KIT-ADR-012). Single source of truth.

Incident 2026-12-12 21:37: a wrong ChArUco decode gave the target (795, 425, -102) mm in the base frame and the arm drove toward the
operator's laptop; the foot pedal stopped it. From now on no such target reaches the arm: every target passes check_target first
(workspace box, max jump from the nominal and the current pose, detection quality, finite numbers); on a reject NO motion is sent,
one line is logged and a JSON line is appended to the reject log.

Poses are [x, y, z, qx, qy, qz, qw] in the base frame, metres. Standard library only.

WORKSPACE_BOX derivation (base frame, metres)
  extents of every tcp_pose in programs/pullplace-reference and programs/pullplace-reference-run5b key_poses.json:
    x 390 .. 733 mm, y -182 .. 121 mm, z 4.7 .. 476 mm
  plus a 30 mm margin on every side -> x [0.360, 0.763], y [-0.212, 0.151], z top 0.506
  z floor = TABLE_Z + 10 mm, TABLE_Z = -0.0418 (T_base_board z of configs/calibration/cell04_cameras.yaml, -0.04181)
box_from_programs(paths, margin) recomputes it; test_guard.py asserts the constant still contains every taught pose of both programs,
so a newly taught program outside the box fails the test with the pose names. Then the box must be widened consciously, here.

Kinds and limits (translation, rotation):
  correction  30 mm, 10 deg, from the nominal pose AND from the current pose when given (vision-servo, C1, ACT corrections)
  look        0.25 m, 30 deg (a move to a look pose)
  offset      30 mm, 10 deg (commanded data-collection or auto-run offsets)
"""
from __future__ import annotations

import datetime
import json
import math
import pathlib
import subprocess
from dataclasses import dataclass, field

TABLE_Z = -0.0418
FLOOR_MARGIN = 0.010
# The fingertips of the closed WSG 050 sit 6.8 mm BELOW the cell's TCP point: at TCP z = 100.0 mm (x 416, y 124) BB measured
# 135 mm from the fingertips straight down to the table, while TCP - TABLE_Z = 141.8 mm (2026-12-12 22:15). The floor is for the fingertips.
FINGERTIP_BELOW_TCP = 0.0068
WORKSPACE_BOX = {"x": (0.360, 0.763), "y": (-0.212, 0.151), "z": (TABLE_Z + FLOOR_MARGIN + FINGERTIP_BELOW_TCP, 0.506)}
LIMITS = {"correction": (0.030, 10.0), "look": (0.25, 30.0), "offset": (0.030, 10.0)}
HERE = pathlib.Path(__file__).resolve().parent


@dataclass
class GuardResult:
    ok: bool
    reasons: list = field(default_factory=list)
    details: dict = field(default_factory=dict)


def _finite_pose(p):
    try:
        return len(p) >= 7 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in p[:7])
    except TypeError:
        return False


def rotation_deg(qa, qb):
    """angle between two orientations (quaternions xyzw); q and -q are the same orientation"""
    na = math.sqrt(sum(v * v for v in qa))
    nb = math.sqrt(sum(v * v for v in qb))
    if na < 1e-9 or nb < 1e-9:
        return float("inf")
    d = abs(sum(a * b for a, b in zip(qa, qb)) / (na * nb))
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def distance(a, b):
    """(translation m, rotation deg)"""
    return math.dist(a[:3], b[:3]), rotation_deg(a[3:7], b[3:7])


def in_box(pose, box=None):
    box = box or WORKSPACE_BOX
    return all(box[k][0] <= pose[i] <= box[k][1] for i, k in enumerate("xyz"))


def check_target(target_pose, nominal_pose, kind, quality=None, min_quality=None, current_pose=None, box=None):
    """GuardResult for a motion target; nominal_pose None skips the jump check from the nominal (box-only checks)"""
    if kind not in LIMITS:
        return GuardResult(False, [f"unknown kind {kind!r}"], {})
    reasons, details = [], {"kind": kind, "target": list(target_pose) if target_pose is not None else None}
    if not _finite_pose(target_pose):
        return GuardResult(False, ["target pose missing, short or not finite"], details)
    box = box or WORKSPACE_BOX
    if not in_box(target_pose, box):
        reasons.append("target (%.0f, %.0f, %.0f) mm outside the workspace box x %s y %s z %s mm" % (
            *(v * 1000 for v in target_pose[:3]), *[tuple(round(v * 1000) for v in box[k]) for k in "xyz"]))
    max_t, max_r = LIMITS[kind]
    refs = [("nominal", nominal_pose)]
    if current_pose is not None and kind == "correction":
        refs.append(("current", current_pose))
    for name, ref in refs:
        if ref is None:
            continue
        if not _finite_pose(ref):
            reasons.append(f"{name} pose not finite")
            continue
        t, r = distance(target_pose, ref)
        details[f"{name}_mm"], details[f"{name}_deg"] = round(t * 1000, 2), round(r, 2)
        if t > max_t:
            reasons.append(f"{t * 1000:.1f} mm from the {name} pose (limit {max_t * 1000:.0f} mm for {kind})")
        if r > max_r:
            reasons.append(f"{r:.1f} deg from the {name} pose (limit {max_r:.0f} deg for {kind})")
    if min_quality is not None:
        details["quality"], details["min_quality"] = quality, min_quality
        if not isinstance(quality, (int, float)) or not math.isfinite(quality) or quality < min_quality:
            reasons.append(f"quality {quality} below {min_quality}")
    return GuardResult(not reasons, reasons, details)


def box_from_programs(paths, margin=0.030, floor=None):
    """box recomputed from the tcp_pose of every item of <path>/key_poses.json; returns (box, poses) with poses = [(program, name, xyz)]"""
    poses = []
    for p in paths:
        kp = json.loads((pathlib.Path(p) / "key_poses.json").read_text())
        for i, it in enumerate(kp["items"]):
            if it.get("tcp_pose"):
                poses.append((pathlib.Path(p).name, it.get("name") or f"item{i}", list(it["tcp_pose"][:3])))
    lo = [min(x[2][k] for x in poses) - margin for k in range(3)]
    hi = [max(x[2][k] for x in poses) + margin for k in range(3)]
    box = {"x": (lo[0], hi[0]), "y": (lo[1], hi[1]), "z": (floor if floor is not None else lo[2], hi[2])}
    return box, poses


def poses_outside_box(program_dirs, box=None):
    """[(program, pose name, xyz)] of every taught tcp_pose outside the box (no margin)"""
    box = box or WORKSPACE_BOX
    _, poses = box_from_programs(program_dirs)
    return [x for x in poses if not in_box(x[2], box)]


def reject_log_path():
    """local-only/vision/guard-rejects.jsonl of the MAIN checkout (git common dir), so it does not vanish with a worktree"""
    try:
        common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        root = pathlib.Path(common).parent / "TASK-realization"
        if root.is_dir():
            return root / "local-only" / "vision" / "guard-rejects.jsonl"
    except (OSError, subprocess.CalledProcessError):
        pass
    return HERE.parents[1] / "local-only" / "vision" / "guard-rejects.jsonl"


def report_reject(res, kind, source="", log=print, report_path=None):
    """log one line and append one JSON line; never raises (a full disk must not turn a reject into a move)"""
    log(f"GUARD REJECT {kind}: " + "; ".join(res.reasons))
    try:
        path = pathlib.Path(report_path) if report_path else reject_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"t": datetime.datetime.now().isoformat(timespec="seconds"), "kind": kind, "source": source, "reasons": res.reasons, "details": res.details}
        with open(path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except OSError as e:
        log(f"GUARD: could not write the reject log: {e}")


def guarded_move_l(cell, target, speed, nominal, kind, quality=None, min_quality=None, log=print, report_path=None,
                   current_pose=None, source=""):
    """check_target, then cell.move_l(target, speed). On a reject NO motion is sent, the reject is logged and reported, and the
    GuardResult (ok False) is returned: the caller treats it as an abort and never retries the same target."""
    res = check_target(target, nominal, kind, quality, min_quality, current_pose)
    if not res.ok:
        report_reject(res, kind, source, log, report_path)
        return res
    cell.move_l(list(target), speed)
    return res


# ---------------------------------------------------------------- pick of a dropped plug (KIT-ADR-008 amendment 11)
# The ONLY place where the fingertip floor is lowered. check_target above is unchanged and keeps its floor (table + 10 mm at the fingertips).
#   lowered floor   fingertips >= max(TABLE_Z, surface_z) + 2 mm, where surface_z is the surface the plug lies on (table, or the board top 12 mm
#                   above it); the caller passes it. A floor of table + 2 mm alone would let the fingertips into the board top.
#   granted only    kind "pick", cam2_confirmed True (cam2 saw the plug under the gripper), target within PICK_RADIUS (horizontal) of the
#                   cam2-confirmed plug xy, commanded TCP speed given and <= PICK_MAX_SPEED_MM_S. Otherwise the normal floor applies.
#   always          finite pose, inside the workspace box in x / y / z-top, the plug xy inside the box, the tool axis within PICK_MAX_TILT_DEG of
#                   straight down; the jump from current_pose <= max_jump_m when current_pose is given.
#   yaw             free about the vertical: the gripper turns to the plug (up to +-90 deg). This is a decision of amendment 11's implementation
#                   (2026-12-13, vision-servo), logged in the details as yaw_free; check_target's 10 / 30 deg rotation limits do not apply here.
PICK_RADIUS = 0.030
PICK_FLOOR_ABOVE_SURFACE = 0.002
PICK_MAX_SPEED_MM_S = 5.0
PICK_MAX_TILT_DEG = 20.0
PICK_MAX_JUMP = 0.25


def tool_tilt_deg(pose):
    """angle between the tool z axis and straight down (base -z)"""
    x, y, z, w = (float(v) for v in pose[3:7])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    zz = 1 - 2 * (x * x + y * y)  # R[2, 2]: base z component of the tool z axis
    return math.degrees(math.acos(max(-1.0, min(1.0, -zz))))


def check_pick_target(target_pose, plug_xy, kind="pick", cam2_confirmed=False, surface_z=TABLE_Z, current_pose=None, speed_mm_s=None,
                      max_jump_m=PICK_MAX_JUMP, box=None):
    """GuardResult for one target of the recovery pick (above the plug, centring, descent, grasp, backup, lift). See the block comment."""
    details = {"kind": kind, "target": list(target_pose) if target_pose is not None else None, "plug_xy": list(plug_xy) if plug_xy else None,
               "cam2_confirmed": bool(cam2_confirmed), "surface_z": surface_z, "speed_mm_s": speed_mm_s, "yaw_free": True}
    if kind != "pick":
        return GuardResult(False, [f"check_pick_target is only for kind 'pick', not {kind!r}"], details)
    if not _finite_pose(target_pose):
        return GuardResult(False, ["target pose missing, short or not finite"], details)
    if plug_xy is None or len(plug_xy) < 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in plug_xy[:2]):
        return GuardResult(False, ["plug xy missing or not finite"], details)
    if not (isinstance(surface_z, (int, float)) and math.isfinite(surface_z)) or surface_z < TABLE_Z - 1e-9 or surface_z > TABLE_Z + 0.030:
        return GuardResult(False, [f"surface z {surface_z} not between the table and table + 30 mm"], details)
    box = box or WORKSPACE_BOX
    reasons = []
    x, y, z = (float(v) for v in target_pose[:3])
    for k, v in (("x", x), ("y", y)):
        if not box[k][0] <= v <= box[k][1]:
            reasons.append(f"target {k} {v * 1000:.0f} mm outside the workspace box {tuple(round(b * 1000) for b in box[k])} mm")
    if z > box["z"][1]:
        reasons.append(f"target z {z * 1000:.0f} mm above the box top {box['z'][1] * 1000:.0f} mm")
    for k, v in (("x", plug_xy[0]), ("y", plug_xy[1])):
        if not box[k][0] <= v <= box[k][1]:
            reasons.append(f"plug {k} {v * 1000:.0f} mm outside the workspace box: not chased")
    horiz = math.hypot(x - plug_xy[0], y - plug_xy[1])
    details["from_plug_mm"] = round(horiz * 1000, 2)
    lowered = max(TABLE_Z, surface_z) + PICK_FLOOR_ABOVE_SURFACE + FINGERTIP_BELOW_TCP
    normal = max(box["z"][0], surface_z + FLOOR_MARGIN + FINGERTIP_BELOW_TCP)
    why_not = []
    if not cam2_confirmed:
        why_not.append("cam2 has not confirmed the plug")
    if horiz > PICK_RADIUS:
        why_not.append(f"{horiz * 1000:.1f} mm from the plug (radius {PICK_RADIUS * 1000:.0f} mm)")
    if speed_mm_s is None or not math.isfinite(speed_mm_s) or speed_mm_s > PICK_MAX_SPEED_MM_S:
        why_not.append(f"speed {speed_mm_s} mm/s not <= {PICK_MAX_SPEED_MM_S}")
    floor = normal if why_not else lowered
    details["floor_tcp_z"], details["lowered_floor"] = round(floor, 5), not why_not
    if z < floor - 1e-9:
        reasons.append(f"TCP z {z * 1000:.1f} mm below the {'normal' if why_not else 'lowered'} floor {floor * 1000:.1f} mm"
                       + (f" (lowered floor refused: {'; '.join(why_not)})" if why_not else ""))
    tilt = tool_tilt_deg(target_pose)
    details["tilt_deg"] = round(tilt, 2)
    if tilt > PICK_MAX_TILT_DEG:
        reasons.append(f"tool axis {tilt:.1f} deg from straight down (limit {PICK_MAX_TILT_DEG:.0f} deg)")
    if current_pose is not None:
        if not _finite_pose(current_pose):
            reasons.append("current pose not finite")
        else:
            j = math.dist(target_pose[:3], current_pose[:3])
            details["jump_mm"] = round(j * 1000, 2)
            if j > max_jump_m:
                reasons.append(f"{j * 1000:.1f} mm from the current pose (limit {max_jump_m * 1000:.0f} mm)")
    return GuardResult(not reasons, reasons, details)
