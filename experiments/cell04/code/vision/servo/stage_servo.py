"""Stage decision and look loop (KIT-ADR-010): look at the goal pose, compare cam2 with the goal frame, decide.

decide(offset, J_inv, thresholds) -> dict(decision, dx_mm, dy_mm, reason, resid_mm, ...), decision in
  correct  move the tool by (dx_mm, dy_mm) in the tool frame (clamped to max_step_mm per axis per step), look again
  insert   residual < insert_resid_mm, |rot| < insert_rot_deg, |scale - 1| < scale_tol: carry on with the program
  retry    confidence between abort_conf and ok_conf: take another image (a moving person, motion blur)
  abort    confidence < abort_conf, |rot| > abort_rot_deg, |scale - 1| > abort_scale, or residual > abort_resid_mm
  observe  no Jacobian for this pose: the offset is logged, nothing can be converted to mm
A residual under the insert limit with rot or scale out of the insert limits is "correct" with a zero move and reason "rot/scale"; it
never "inserts", and the loop gives up after max_iters.

look_and_decide / servo_loop never move the arm unless live=True; in dry-run (default) they read state and cam2 (read-only) and print the decision.
"""
from __future__ import annotations

import pathlib
import sys
import time
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import guard  # noqa: E402  (KIT-ADR-012: every correction move passes the guard)

try:  # package import (tests, auto_run) or script import
    from servo.jacobian import px_to_mm, tool_to_base
    from servo.offset import estimate_offset
except ImportError:  # pragma: no cover
    from jacobian import px_to_mm, tool_to_base
    from offset import estimate_offset


@dataclass
class Thresholds:
    max_step_mm: float = 3.0
    insert_resid_mm: float = 0.5
    insert_rot_deg: float = 2.0
    scale_tol: float = 0.03
    ok_conf: float = 0.7
    abort_conf: float = 0.4
    abort_rot_deg: float = 15.0
    abort_scale: float = 0.15
    abort_resid_mm: float = 15.0
    move_speed_m_s: float = 0.01
    settle_s: float = 0.3
    max_iters: int = 4
    max_retries: int = 2


def decide(offset, J_inv, th=None):
    th = th or Thresholds()
    conf, rot, sc = offset["conf"], offset["rot_deg"], offset["scale"]
    base = {"conf": conf, "rot_deg": rot, "scale": sc, "dx_px": offset["dx_px"], "dy_px": offset["dy_px"], "dx_mm": 0.0, "dy_mm": 0.0,
            "resid_mm": None}
    if conf < th.abort_conf:
        return {**base, "decision": "abort", "reason": f"confidence {conf:.2f} < {th.abort_conf}"}
    if abs(rot) > th.abort_rot_deg:
        return {**base, "decision": "abort", "reason": f"rotation {rot:.1f} deg out of range"}
    if abs(sc - 1.0) > th.abort_scale:
        return {**base, "decision": "abort", "reason": f"scale {sc:.3f} out of range"}
    if conf < th.ok_conf:
        return {**base, "decision": "retry", "reason": f"confidence {conf:.2f} < {th.ok_conf}"}
    if J_inv is None:
        return {**base, "decision": "observe", "reason": "no Jacobian for this pose"}
    mx, my = px_to_mm((offset["dx_px"], offset["dy_px"]), J_inv)
    resid = float(np.hypot(mx, my))
    base["resid_mm"] = resid
    if resid > th.abort_resid_mm:
        return {**base, "decision": "abort", "reason": f"residual {resid:.1f} mm > {th.abort_resid_mm}"}
    if resid < th.insert_resid_mm and abs(rot) < th.insert_rot_deg and abs(sc - 1.0) < th.scale_tol:
        return {**base, "decision": "insert", "reason": "within tolerance"}
    if resid < th.insert_resid_mm:
        return {**base, "decision": "correct", "reason": "rot/scale outside the insert limits; no lateral move can fix it"}
    k = min(1.0, th.max_step_mm / max(abs(mx), abs(my)))  # clamp per axis, keep the direction
    return {**base, "decision": "correct", "dx_mm": mx * k, "dy_mm": my * k,
            "reason": f"residual {resid:.1f} mm" + (", step clamped" if k < 1 else "")}


def capture_look(cell, settle_s=0.3, sleep=time.sleep, poll_s=0.1, timeout_s=30.0, now=time.monotonic):
    """wait for moving == False, settle, then state before + cam2 + state after (read only)"""
    t0 = now()
    while True:
        st = cell.state()
        if not st.get("moving"):
            break
        if now() - t0 > timeout_s:
            raise TimeoutError("the arm is still moving")
        sleep(poll_s)
    sleep(settle_s)
    before = cell.state()
    img = cell.image_array("cam2")
    after = cell.state()
    return {"state_before": before, "image": img, "state_after": after}


def look_and_decide(cell, goal_img, J_inv, th=None, offset_kw=None, sleep=time.sleep):
    th = th or Thresholds()
    cap = capture_look(cell, th.settle_s, sleep)
    off = estimate_offset(cap["image"], goal_img, **(offset_kw or {}))
    dec = decide(off, J_inv, th)
    return cap, off, dec


def servo_loop(cell, goal_img, J_inv, th=None, live=False, offset_kw=None, log=print, sleep=time.sleep, on_look=None,
               nominal=None, guard_report=None):
    """Look, decide, (live only) move, look again. Returns dict(final, history). dry-run: one look, the decision is printed, no move.
    nominal: the stage's taught tcp_pose (None: the pose of the first look). Every correction move goes through guard.guarded_move_l
    (KIT-ADR-012); a reject sends no move and ends the loop with final "abort"."""
    th = th or Thresholds()
    hist, retries = [], 0
    for it in range(th.max_iters if live else 1):
        cap, off, dec = look_and_decide(cell, goal_img, J_inv, th, offset_kw, sleep)
        hist.append({"iter": it, "offset": off, "decision": dec, "tcp_pose": cap["state_before"].get("tcp_pose")})
        if on_look:
            on_look(it, cap, off, dec)
        log(f"look {it}: offset dx {off['dx_px']:.1f} dy {off['dy_px']:.1f} px rot {off['rot_deg']:.2f} scale {off['scale']:.3f} conf {off['conf']:.2f} "
            f"-> {dec['decision']} ({dec['reason']})" + (f" move ({dec['dx_mm']:.2f}, {dec['dy_mm']:.2f}) mm" if dec["decision"] == "correct" else ""))
        d = dec["decision"]
        if d == "retry":
            retries += 1
            if retries > th.max_retries:
                return {"final": "abort", "history": hist, "reason": "retries exhausted"}
            continue
        if d in ("insert", "abort", "observe") or not live:
            return {"final": d, "history": hist, "reason": dec["reason"]}
        if d == "correct":
            if dec["dx_mm"] == 0.0 and dec["dy_mm"] == 0.0:
                return {"final": "give_up", "history": hist, "reason": dec["reason"]}
            tcp = cap["state_before"]["tcp_pose"]
            if nominal is None:
                nominal = list(tcp)
            res = guard.guarded_move_l(cell, tool_to_base(tcp, (dec["dx_mm"], dec["dy_mm"])), th.move_speed_m_s, nominal, "correction",
                                       quality=off["conf"], min_quality=th.ok_conf, log=log, report_path=guard_report,
                                       current_pose=tcp, source="stage_servo.servo_loop")
            if not res.ok:
                return {"final": "abort", "history": hist, "reason": "guard reject: " + "; ".join(res.reasons)}
    return {"final": "give_up", "history": hist, "reason": "max iterations"}
