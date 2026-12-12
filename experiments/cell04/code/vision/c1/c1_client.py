"""Laptop client of the C1 Jetson server (KIT-ADR-010). stdlib only (plus geometry.py for correction_pose).

    r = infer("grasp", jpeg_bytes)      # dict {"dx_mm","dy_mm","dz_mm","dyaw_deg","conf","ms","model",...} or None
None on ANY problem (no route, refused, timeout 500 ms per socket operation, bad JSON, a non-finite answer): the caller falls back to the
goal-image servo. A "stub" answer has conf 0.0, so a confidence threshold alone also routes it to the fallback.
Host / port: env C1_HOST (default the cell's Jetson 192.168.252.29) and C1_PORT (5591).
"""
from __future__ import annotations

import base64
import http.client
import json
import math
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

TIMEOUT_S = 0.5
KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "conf")


def _addr(host, port):
    return host or os.environ.get("C1_HOST", "192.168.252.29"), int(port or os.environ.get("C1_PORT", 5591))


def infer(stage, jpeg, host=None, port=None, timeout_s=TIMEOUT_S, camera="cam2"):
    host, port = _addr(host, port)
    try:
        body = json.dumps({"stage": stage, "camera": camera, "jpeg_b64": base64.b64encode(bytes(jpeg)).decode()}).encode()
        conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        try:
            conn.request("POST", "/infer", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read())
        finally:
            conn.close()
        if resp.status != 200 or not all(isinstance(data.get(k), (int, float)) and math.isfinite(data[k]) for k in KEYS):
            return None
        return data
    except Exception:
        return None


def health(host=None, port=None, timeout_s=TIMEOUT_S):
    host, port = _addr(host, port)
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        try:
            conn.request("GET", "/health")
            return json.loads(conn.getresponse().read())
        finally:
            conn.close()
    except Exception:
        return None


def correction_pose(tcp_pose, answer, max_xy_mm=3.0, max_z_mm=3.0, max_yaw_deg=3.0):
    """the pose to move_l to for a server answer: the current tcp_pose displaced by the clamped correction (tool frame)"""
    import geometry as geo
    return geo.displace(tcp_pose, geo.clamp_correction(answer, max_xy_mm, max_z_mm, max_yaw_deg))


def guarded_correction_pose(tcp_pose, answer, nominal, min_conf, max_xy_mm=3.0, max_z_mm=3.0, max_yaw_deg=3.0):
    """correction_pose plus the KIT-ADR-012 check (kind correction, quality = the answer's conf). Returns (pose, GuardResult); the caller sends
    the pose only when result.ok (use guard.guarded_move_l for the move itself). Any apply path for a C1 answer must use this or guarded_move_l."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import guard
    pose = correction_pose(tcp_pose, answer, max_xy_mm, max_z_mm, max_yaw_deg)
    return pose, guard.check_target(pose, nominal, "correction", quality=answer.get("conf"), min_quality=min_conf, current_pose=tcp_pose)
