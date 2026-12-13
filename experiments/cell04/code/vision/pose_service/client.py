"""Reader of the pose service (KIT-ADR-008 am.10), stdlib only. The adaptive loop and the VLA client call latest().

    from pose_service.client import latest          # with code/vision on sys.path
    e = latest(max_age_s=5, require_pose="approach1", cam="cam2")
    if e and e["chosen"] and e["chosen"]["ok"]:
        dx, dy = e["chosen"]["dx_mm"], e["chosen"]["dy_mm"]

Source: GET http://127.0.0.1:8095/latest (POSE_SERVICE_URL), else the file latest.json (POSE_LATEST, default the main checkout's
local-only/vision/pose/latest.json). Never raises for a missing service: returns None.
Age = now - capture_t of the frame (the frame's capture time, fetch time minus the stream's age_ms), not the write time.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time
import urllib.request

URL = os.environ.get("POSE_SERVICE_URL", "http://127.0.0.1:8095/latest")


def _default_path():
    if os.environ.get("POSE_LATEST"):
        return pathlib.Path(os.environ["POSE_LATEST"])
    here = pathlib.Path(__file__).resolve().parent
    try:
        common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True, timeout=5).stdout.strip()
        root = pathlib.Path(common).parent / "TASK-realization"
        if root.is_dir():
            return root / "local-only" / "vision" / "pose" / "latest.json"
    except (OSError, subprocess.SubprocessError):
        pass
    return here.parents[2] / "local-only" / "vision" / "pose" / "latest.json"


def read(url=URL, path=None, timeout=0.5):
    """the whole latest document (dict) or None"""
    if url:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except (OSError, ValueError):
            pass
    try:
        return json.loads(pathlib.Path(path or _default_path()).read_text())
    except (OSError, ValueError):
        return None


def _usable(rec, max_age_s, require_pose, now):
    if not rec or rec.get("capture_t") is None:
        return False
    if now - float(rec["capture_t"]) > max_age_s:
        return False
    if require_pose is not None and rec.get("pose") != require_pose and require_pose not in (rec.get("pose_aliases") or []):
        return False
    return True


def latest(max_age_s=5, require_pose=None, cam=None, url=URL, path=None, now=None):
    """Newest estimate, or None when it is older than max_age_s or the arm is not at require_pose.
    cam="cam1"/"cam2": that camera's record (dict) or None. cam=None: the document with only the usable cameras in "cams" (None if none)."""
    doc = read(url, path)
    if not doc or not isinstance(doc.get("cams"), dict):
        return None
    now = time.time() if now is None else now
    if cam is not None:
        rec = doc["cams"].get(cam)
        return rec if _usable(rec, max_age_s, require_pose, now) else None
    cams = {k: v for k, v in doc["cams"].items() if _usable(v, max_age_s, require_pose, now)}
    if not cams:
        return None
    return {**doc, "cams": cams}
