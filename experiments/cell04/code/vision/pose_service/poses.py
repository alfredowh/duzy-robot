"""Which taught look pose the arm is at: nearest key pose by joints (max abs per-joint difference, no angle wrapping: J6 5.39 and
-0.035 are different physical positions). Several taught poses share the same joints (approach1 == grasp1, start == home,
lin_retreat_up == lin_regrasp == lin_retreat_up2, ...): the first one in PREFERRED order wins and every pose within the same distance
(ALIAS_DEG = 0.1 deg; the taught duplicates differ by <= 0.003 deg) is listed as an alias, so cam2 at approach1/grasp1 always gets the name that has a seated reference."""
from __future__ import annotations

import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
KEY_POSES = TASK / "programs" / "pullplace-reference-j6short" / "key_poses.json"
TOL_DEG = 3.0
ALIAS_DEG = 0.1
PREFERRED = ("approach1", "pull_out", "pre_connector1", "lin_pre_insert", "lin_at_port2", "home")


def load_key_poses(path=KEY_POSES):
    """[(name, joints)] in preference order (PREFERRED first, then file order), duplicates by name dropped"""
    items = json.loads(pathlib.Path(path).read_text())["items"]
    seen, poses = set(), []
    for it in items:
        if it.get("kind") == "pose" and it["name"] not in seen:
            seen.add(it["name"])
            poses.append((it["name"], [float(v) for v in it["joints"]]))
    order = {n: i for i, n in enumerate(PREFERRED)}
    return sorted(poses, key=lambda p: (order.get(p[0], len(order)), [n for n, _ in poses].index(p[0])))


def match_pose(joints, poses, tol_deg=TOL_DEG, moving=False):
    """-> {"pose": name|None, "aliases": [...], "dist_deg": max abs joint difference to the nearest pose, "nearest": name}"""
    if joints is not None and any(v is None for v in joints):
        joints = None  # a partial state read (seen live: a None joint crashed the service)
    poses = [(n, pj) for n, pj in poses if pj is not None and all(v is not None for v in pj)]
    if joints is None or not poses:
        return {"pose": None, "aliases": [], "dist_deg": None, "nearest": None, "reason": "no joints"}
    dists = [(max(abs(a - b) for a, b in zip(joints, pj)), name) for name, pj in poses]
    best = min(d for d, _ in dists)
    names = [n for d, n in dists if d <= best + math.radians(ALIAS_DEG)]  # preference order is kept (stable)
    out = {"pose": names[0], "aliases": names[1:], "dist_deg": round(math.degrees(best), 3), "nearest": names[0]}
    if moving:
        out.update(pose=None, aliases=[], reason="moving")
    elif math.degrees(best) > tol_deg:
        out.update(pose=None, aliases=[], reason=f"nearest {names[0]} is {math.degrees(best):.1f} deg away (> {tol_deg})")
    return out
