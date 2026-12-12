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
