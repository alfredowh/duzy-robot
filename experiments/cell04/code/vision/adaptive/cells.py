"""Cell access for the adaptive round: the monitored move_j, the frame sources, and the fake cell for tests and the dry-run.

monitored_move_j(cell, q, speed): the pattern of code/vision/servo/retreat_home.py (that script is not callable for arbitrary joints): move_j
in a thread, state() polled at ~10 Hz; mode leaving "ready" or a joint leaving [min(start, target) - 3 deg, max + 3 deg] -> cell.stop() and a
failed result; an exception from move_j or a mode other than ready at the end -> stop() and failed. The final joint error against the target is
returned (KIT-ADR-008 am.5: "target reached, joint error").

FakeCell: joints are what was last commanded; tcp_pose = T(taught tcp) @ inv(FK(q_taught)) @ FK(q) of the nearest taught pose (the FK used
relatively, as correct.py does), so the guard sees cell-frame poses. Gripper: closing gives `close_width` and `close_detect`. It never talks to a robot.

Frames (live only from the Jetson stream http://127.0.0.1:8091/camN.jpg, never cell_api image()): OpCheckFrames calls op_check.py grab (fresh
frames); StreamFrames is the fallback through autorun/stream_fresh.fresh_jpeg; FileFrames serves fixed image files (dry-run, offline check).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import threading
import time

import numpy as np

from common import T_from_pose, inv, pose_from_T

ENVELOPE_DEG = 3.0
MAX_SPEED = 0.25
# KIT-ADR-008 am.12 (BB 2026-12-13): near contact (speed <= 0.05 rad/s: correction, seat, leave, Jacobian) a gentle acceleration;
# free-space moves (hover, approach) keep the controller default acceleration and may run at up to 0.25 rad/s.
NEAR_CONTACT_SPEED, NEAR_CONTACT_ACCEL = 0.05, 0.25


def connect_real():
    """the live cell of the selected backend (KIT-ADR-015 am.1): real cell 04 or the SimCell (VISION_BACKEND=cell|sim)"""
    import backend
    return backend.cell(timeout_s=10.0)



def _state(cell, tries=6, wait_s=0.5):
    """cell.state() that survives a short Wi-Fi drop (2026-12-13 03:2x: 'cell isn't reachable' mid-round, the arm itself fine).
    Only reads are retried; a motion command is never re-sent."""
    last = None
    for _ in range(tries):
        try:
            return cell.state()
        except Exception as e:  # noqa: BLE001 - cell_api.Unreachable and timeouts
            if "reach" not in str(e).lower() and "timeout" not in type(e).__name__.lower():
                raise
            last = e
            time.sleep(wait_s)
    raise last

def monitored_move_j(cell, q_target, speed, tol_deg=ENVELOPE_DEG, poll_s=0.1, sleep=time.sleep, watch=None, watch_s=0.5, trace=None):
    """-> dict(ok, reason, q_before, q_after, tcp_after, joint_err_deg, secs)
    watch: optional callable polled every watch_s while the arm moves (and once at the end); a non-empty answer (the reason) sends
    cell.stop() at once and fails the move (e.g. the grip lost while carrying the plug). trace: optional list; every polled state's
    position, target_position and current are appended (the seat push / release logging); in the sim also contact_part
    (current_contact_part_sim, A) and contact_force (contact_force_n_sim, N) when the SimCell reports them."""
    if not 0 < speed <= MAX_SPEED:
        return {"ok": False, "reason": f"speed {speed} outside (0, {MAX_SPEED}] rad/s"}
    s0 = _state(cell)
    if s0.get("mode") != "ready":
        return {"ok": False, "reason": f"not ready: mode {s0.get('mode')}", "q_before": s0.get("position", [])[:6]}
    q0 = [math.degrees(v) for v in s0["position"][:6]]
    t = [math.degrees(v) for v in q_target]
    lo = [min(a, b) - tol_deg for a, b in zip(q0, t)]
    hi = [max(a, b) + tol_deg for a, b in zip(q0, t)]
    box = {}

    def work():
        try:
            acc = NEAR_CONTACT_ACCEL if speed <= NEAR_CONTACT_SPEED else 0.0
            box["r"] = cell.move_j([float(v) for v in q_target], speed, acc)
        except Exception as e:  # noqa: BLE001
            box["error"] = e

    t0 = time.time()
    t_watch = [t0]

    def sample(st):
        if trace is not None:
            trace.append({"t": round(time.time() - t0, 3), "position": list(st.get("position") or [])[:6],
                          "target_position": list(st.get("target_position") or [])[:6] or None,
                          "current": list(st.get("current") or [])[:6] or None, "effort": list(st.get("effort") or [])[:6] or None,
                          "wrench": list(st.get("wrench") or [])[:6] or None,
                          **({"contact_part": list(st["current_contact_part_sim"])[:6]} if st.get("current_contact_part_sim") else {}),
                          **({"contact_force": list(st["contact_force_n_sim"])[:3]} if st.get("contact_force_n_sim") else {})})

    def watched(force=False):
        if watch is None or not (force or time.time() - t_watch[0] >= watch_s):
            return None
        t_watch[0] = time.time()
        try:
            return watch()
        except Exception as e:  # noqa: BLE001  (a watch that cannot answer is a reason to stop)
            return f"watch failed: {type(e).__name__}: {e}"

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while th.is_alive():
            st = _state(cell)
            sample(st)
            pos = [math.degrees(v) for v in st["position"][:6]]
            why = watched()
            if why:
                cell.stop()
                th.join(2.0)
                st = _state(cell)
                return {"ok": False, "reason": f"STOP: {why}", "stopped_by_watch": why, "q_before": s0["position"][:6],
                        "q_after": st["position"][:6], "tcp_after": list(st["tcp_pose"][:7])}
            if st.get("mode") != "ready" or any(p < a or p > b for p, a, b in zip(pos, lo, hi)):
                cell.stop()
                th.join(2.0)
                return {"ok": False, "reason": f"STOP: mode {st.get('mode')}, joints {[round(p, 1) for p in pos]} outside the envelope",
                        "q_before": s0["position"][:6], "q_after": st["position"][:6]}
            sleep(poll_s)
    except KeyboardInterrupt:
        cell.stop()
        raise
    th.join()
    st = _state(cell)
    sample(st)
    why = watched(force=True)
    if why:  # the move ended: the arm already stands, no STOP (it would disable the arm for nothing)
        return {"ok": False, "reason": f"after the move: {why}", "stopped_by_watch": why, "q_before": s0["position"][:6],
                "q_after": st["position"][:6], "tcp_after": list(st["tcp_pose"][:7])}
    res = {"q_before": list(s0["position"][:6]), "q_after": list(st["position"][:6]), "tcp_after": list(st["tcp_pose"][:7]),
           "secs": round(time.time() - t0, 2)}
    res["joint_err_deg"] = float(max(abs(math.degrees(a) - b) for a, b in zip(st["position"][:6], t)))
    if "error" in box or st.get("mode") != "ready":
        cell.stop()
        return {**res, "ok": False, "reason": f"move_j failed: {box.get('error')}; mode {st.get('mode')}"}
    return {**res, "ok": True, "reason": "reached"}


class FakeCell:
    """offline cell: no robot. events lists every command."""

    def __init__(self, taught, fk, start="pre_connector1", ref="approach1", close_width=0.012, close_detect=True, log=None):
        self.taught, self.fk = taught, fk
        self.q = np.array(taught[start]["joints"], float)
        self.refs = [(np.array(v["joints"], float), T_from_pose(v["tcp_pose"]) @ inv(fk(np.array(v["joints"], float))))
                     for v in taught.values()]
        self.width, self.detect = 0.1, False
        self.close_width, self.close_detect = close_width, close_detect
        self.events, self.mode, self.log = [], "ready", log
        self.fail_next_move = False

    def tcp(self, q=None):
        """the FK anchored at the nearest taught pose (the FK is good relatively, 1-11 mm off absolutely)"""
        q = np.asarray(self.q if q is None else q, float)
        corr = min(self.refs, key=lambda r: float(np.abs(r[0] - q).max()))[1]
        return pose_from_T(corr @ self.fk(q))

    def state(self):
        return {"mode": self.mode, "position": [float(v) for v in self.q], "tcp_pose": self.tcp(), "moving": False}

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        self.events.append(("move_j", [float(v) for v in joints], speed))
        if self.fail_next_move:
            self.fail_next_move = False
            self.mode = "error"  # the monitor sees it and sends stop()
            raise RuntimeError("fake move failure")
        self.q = np.array(joints, float)
        return "ok"

    def gripper_move(self, width, force):
        self.events.append(("gripper_move", width, force))
        if width >= 0.05 or width > self.close_width + 0.005:   # open, or open to a width (the 25 mm release at the port)
            self.width, self.detect = width, False
        else:
            self.width, self.detect = self.close_width, self.close_detect
        return {"ok": True}

    def gripper_state(self):
        return {"width": self.width, "grip_detected": self.detect, "busy": False}

    def stop(self):
        self.events.append(("stop",))
        self.mode = "disabled"
        return "stopped"

    def recover(self):
        self.events.append(("recover",))
        return "recovered"

    def enable(self, on=True):
        self.events.append(("enable", on))
        self.mode = "ready" if on else "disabled"
        return "enabled"


class StreamFrames:
    """fallback when op_check.py is missing: cam1 + cam2 from the Jetson stream through autorun/stream_fresh.fresh_jpeg (a frame captured
    after the stop: the stream frames are 2-8 s old), saved under <set>/cam1|cam2/<tag>.jpg, state to <set>/stills.jsonl."""

    def __init__(self, set_dir, cell):
        self.set, self.cell = pathlib.Path(set_dir), cell

    def grab(self, tag):
        import cv2
        sys_path = str(pathlib.Path(__file__).resolve().parents[1] / "autorun")
        import sys
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)
        import stream_fresh
        s = self.cell.state()
        if s.get("moving"):
            raise RuntimeError("the arm is moving: no grab")
        out = {"tag": tag, "t": time.strftime("%H:%M:%S"), "mode": s.get("mode"), "tcp_pose": s.get("tcp_pose"),
               "position": s.get("position"), "source": stream_fresh.STREAM,
               "backend": os.environ.get("VISION_BACKEND", "cell")}
        for cam in ("cam1", "cam2"):
            data, meta = stream_fresh.fresh_jpeg(cam)
            (self.set / cam).mkdir(parents=True, exist_ok=True)
            p = self.set / cam / f"{tag}.jpg"
            p.write_bytes(data)
            out[cam], out[f"{cam}_meta"] = str(p), meta
        with open(self.set / "stills.jsonl", "a") as fh:
            fh.write(json.dumps(out) + "\n")
        out["cam2_bgr"] = cv2.imread(out["cam2"])
        out["state"] = s
        return out


class OpCheckFrames:
    """fresh stills through op_check.py grab (the waiting for new frames lives there)"""

    def __init__(self, oc, cell):
        self.oc, self.cell = oc, cell

    def grab(self, tag, rnd=None):
        import cv2
        r = self.oc.grab(tag, rnd)
        s = self.cell.state()
        return {"tag": tag, "cam1": r["cam1"], "cam2": r["cam2"], "cam2_bgr": cv2.imread(r["cam2"]), "tcp_pose": s.get("tcp_pose"),
                "position": s.get("position"), "state": s, "record": r.get("record")}


class FileFrames:
    """fixed files (dry-run / offline): cam2 for the approach1 looks only (a list consumed in order, the last repeats; other poses get no
    cam2 frame, so no check judges an approach frame as a put-back view), cam1 optional. Copies into the set folder."""

    def __init__(self, set_dir, cell, cam2=None, cam1=None):
        self.set, self.cell = pathlib.Path(set_dir), cell
        self.cam2 = list(cam2) if isinstance(cam2, (list, tuple)) else ([cam2] if cam2 else [])
        self.cam1 = cam1
        self.i = 0

    def grab(self, tag):
        s = self.cell.state()
        out = {"tag": tag, "tcp_pose": s.get("tcp_pose"), "position": s.get("position"), "state": s, "cam1": None, "cam2": None,
               "cam2_bgr": None}
        if self.cam2 and "_1_approach1_i" in tag:
            import cv2
            src = self.cam2[min(self.i, len(self.cam2) - 1)]
            self.i += 1
            (self.set / "cam2").mkdir(parents=True, exist_ok=True)
            dst = self.set / "cam2" / f"{tag}.jpg"
            shutil.copyfile(src, dst)
            out["cam2"], out["cam2_bgr"], out["cam2_src"] = str(dst), cv2.imread(str(dst)), str(src)
        if self.cam1:
            (self.set / "cam1").mkdir(parents=True, exist_ok=True)
            dst = self.set / "cam1" / f"{tag}.jpg"
            shutil.copyfile(self.cam1, dst)
            out["cam1"] = str(dst)
        return out
