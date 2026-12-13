"""Port A insert as a stage of the adaptive round (KIT-ADR-008 am.14 and its additions 1 and 2): look, estimate, correct, decide, learn.

Called by rounds.Round._run after the grasp and pull (op after_grasp_pull proceed) when cfg["insert"] is set (`rounds.py --insert`):

  1. CARRY   lift_up_corrected -> side vias (side_approach.json, KIT-ADR-004 am.6/am.7) -> lin_pre_insert, the same planned segments as
             --to-port (guard, swept path, cable-wind limit, workspace check before each, the grip watched); a cam1 still after each
             side_w0* wrist-trade segment (the fibre must not catch on the wrist housing).
  2. AIM     at the port look pose (default lin_pre_insert, --port-look-pose): fresh cam2 still vs the taught run-5 cam2 frame of that pose
             (goal_image estimator with jacobians/<look pose>.json; measured first with four guarded +-2 mm moves when missing, the
             Round.measure_jacobian pattern), residual = compose(answer, port prior start); per-axis alignment check (ALIGN thresholds:
             x, y 0.5 mm; yaw 2 deg; tilt 2 deg; z NOT observable by the goal image), guarded FK correction steps (correct.py) at most
             MAX_AIM_STEPS, the best look kept, stop on no improvement. op before_insert: proceed | correct (inside the loop) |
             back_out (retry) | abort.
  3. INSERT  the corrected path in small FK steps (each step joints from the FK with a two-anchor blend, guard.check_target against the
             uncorrected taught line): transfer lin_pre_insert -> lin_at_port2 -> insert (2 mm / 2 deg steps, <= 5 mm/s), then the careful
             insert axis insert -> lin_insert_final -> lin_insert_deep (1 mm / 1 deg steps, 3 mm/s). After every insert step: TCP vs target
             (shortfall along the axis), tracking (joint error), joint effort peak vs the free-space baseline of the transfer steps, grip,
             and a cam2 look (jump against the previous step). op insert_step: proceed | back_out | abort. During every step a hard watch
             stops the arm (cell.stop) on an effort spike > EFFORT_HARD x baseline or a grip loss.
             --insert-axis pull: the insert axis is the mirror of the measured pull direction approach1 -> pull_out (tool frame), from the
             corrected `insert` pose, depth = the taught insert -> deep length; the angle to the taught axis is logged (37 deg on run 5).
  4. VERIFY  depth reached along the axis vs planned, no jam, grip held, stills cam1 + cam2; cam2 vs the taught lin_insert_deep frame
             (advisory unless confident and far off); cam1: today's inserted reference when it exists (the cam1 of the teach run was taken
             before cam1 was moved: not comparable). op after_insert: proceed | back_out | abort.
  5. RELEASE open to 25 mm, FK steps up the axis to lin_retreat_up, stills, op after_release (gripper open and empty, cam2 vs the taught
             lin_retreat_up frame). Then leave: FK line to lin_retreat (as run 5), lin_pre_insert, reverse vias, hover.
  On back_out: the executed steps in reverse to the look pose, re-look, re-correct, retry (MAX_TRIES). After the last try, or on abort with
  the plug held: carry back (reverse vias, lift_up_corrected, hover) and the vision-aligned put-back of the round. The plug not held:
  open, back out empty, reverse vias, hover, report (it hangs on its fibre at the port: no pick-up, am.11 addition).
  LEARN: a port prior (prior_port.json next to prior.json, same Prior class) of the look-pose total of verified inserts; the next round
  starts the aim from it. Failures go to failures_port.jsonl.

LOAD WATCH (F1 of the full-motion fix plan, 2026-12-13): the joint load is the first of `current` (A, measured motor current) and `effort`
(Nm, the controller's model estimate) whose 6 values are all finite; NaN, inf, None or a short list is MISSING. The signal is fixed for the
whole insert at the gate before the transfer. No finite load signal there: op before_insert abort ("no load signal"), the plug is carried back
held; tracking error alone is never enough to insert. No finite baseline after the transfer steps: abort before the first insert step. No
finite reading before an insert step (LOAD_LOST_READS tries): abort. During the insert phase the watch counts non-finite reads across steps
(reset by a finite one) and stops the arm at LOAD_LOST_READS; it is polled every 0.5 s (cells.monitored_move_j watch_s), so a 1 mm step gets
about one mid-move read and a short spike may be caught only by the end-of-move check (the move fails, no cell.stop). The only way past the gate is --insert-no-load-watch, refused unless the
backend is the sim. Measured on the real cell (state(), the path this code polls): `current` and `effort` both finite in 73 of 73 samples of
the 2026-12-12 recordings (local-only/datasets/*/frames.jsonl) and in run 2026-12-13-adaptive-0254 still S1 (current [0.31, 2.895, -1.117,
0.04, -0.06, -0.03], effort [0.0, 39.907, -14.363, -0.151, -0.519, 0.0], wrench NaN); the sim gives effort NaN and no current.

FUSION (KIT-ADR-008 am.21 add.1, `--fusion`, off by default): at every port look the team's networks (Kosma's fused cam1 + cam2 net and
Michal's wrist net, fusion_estimator.py) give a 6-DoF tool-frame correction with a confidence, logged side by side with our port-local estimate.
The aim applies the NETWORK's correction (correct.solve_relative of its 4x4 D, guard.check_target of X @ D) only when the agreement gate passes:
it agrees with ours within fusion_estimator.GATE_MM (0.5 mm, x / y) and GATE_DEG (1 deg, yaw) and its confidence is at least FUSION_MIN_CONF;
otherwise our step is taken and the disagreement is logged. Readiness stays ours (ALIGN). After a network move the insert path is planned from
the pose actually reached, so its tilt is carried along the whole path (rigid L, not position + yaw). Before the first transfer step Cosmos
Reason looks at the pre-insert stills (the am.20 neutral judge): a veto (good False) = no insert (abort, plug carried back held); no answer =
no veto. Without --fusion none of this runs: no network, no Cosmos call, the same moves as before.

TILT (F8): the plug-tilt estimate is ADVISORY; the insert aborts only when it is observable (coherence >= TILT_MIN_COH on both frames) and
over ALIGN tilt on TILT_CONFIRM consecutive looks (the first exceedance is re-looked without motion). --insert-aim-only: carry, aim, op
before_insert aim_only, carry back held to the hover (no insert step; ladder rung L4).

Numbers marked ASSUMED were never measured on this arm (effort factors and floor, cam2 jump and verify limits, the tilt estimator).
"""
from __future__ import annotations

import math
import pathlib
import time

import numpy as np

import common as C
import correct
import guard
from prior import Prior, record_failure

PORT_LOOK = "lin_pre_insert"
TRANSFER = ["lin_at_port2", "insert"]
INSERT_AXIS = ["lin_insert_final", "lin_insert_deep"]
ENTRY, DEEP, UP, RETREAT = "insert", "lin_insert_deep", "lin_retreat_up", "lin_retreat"
GOAL_PROGRAM = "pullplace-reference"          # the run-5 teach frames (servo/goals.py); j6short shares its poses
ALIGN = {"x_mm": 0.5, "y_mm": 0.5, "yaw_deg": 2.0, "tilt_deg": 2.0}   # per axis; z: not observable by the goal image
MAX_AIM_STEPS, MAX_TRIES = 4, 3
TRANSFER_STEP_MM, TRANSFER_STEP_DEG, TRANSFER_MM_S = 2.0, 2.0, 5.0
INSERT_STEP_MM, INSERT_STEP_DEG, INSERT_MM_S = 1.0, 1.0, 3.0
LEAVE_STEP_MM, LEAVE_STEP_DEG, LEAVE_MM_S = 5.0, 3.0, 10.0
ROT_DEG_S = 2.0
MIN_JSPEED, MAX_JSPEED = 1e-4, 0.05   # the floor only keeps the speed > 0; it never lifts a step above its mm/s
JOINT_STEP_MAX_DEG = 4.0
FK_TOL_MM, FK_TOL_DEG = 0.2, 0.2
EFFORT_SOFT, EFFORT_HARD, EFFORT_FLOOR = 2.0, 3.0, 0.3   # ASSUMED: x the free-space per-step peak; floor in the signal's unit (A or Nm)
LOAD_KEYS = ("current", "effort")                       # F1: measured motor current first, then the controller's effort estimate
LOAD_UNIT = {"current": "A", "effort": "Nm"}
LOAD_LOST_READS = 3                                     # consecutive non-finite load reads during an insert step = stop
TILT_CONFIRM = 2                                        # F8: consecutive observable tilt exceedances before an abort
SHORT_MM = 0.5                                          # TCP short of the step target along the motion
DEPTH_TOL_MM = 1.0
CAM2_JUMP_PX, CAM2_MIN_CONF = 8.0, 0.5                  # ASSUMED
VERIFY_PX, VERIFY_CONF = 25.0, 0.5                      # ASSUMED
TILT_MIN_COH = 0.5                                      # ASSUMED: structure-tensor coherence below this = not observable
SEARCH_MM = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, -2), (2, -2), (-2, 2)]   # --insert-search offsets (dx, dy) per try
RELEASE = (0.025, 20.0)          # the sim and the OLD real fingers (closed on an SFP at 11.9-12.3 mm): open by ~13 mm
RELEASED_MIN_M = 0.02
# the NEW real fingers close on an SFP at 30.5 mm (run grasp-real-1242): 25 mm would close them further on the plug at the deep pose.
# Coordinator 2026-12-13: the same relative opening (+13 mm) -> 43.5 mm / 20 N, released at >= 38 mm. release_params() picks per backend.
CELL_RELEASE, CELL_RELEASED_MIN_M = (0.0435, 20.0), 0.038


def release_params():
    """(gripper_move (width m, force N), minimum released width m) of the backend's fingers"""
    try:
        import backend
        sim = backend.is_sim()
    except Exception:  # noqa: BLE001  (unknown backend: the cell, the conservative wide opening)
        sim = False
    return (RELEASE, RELEASED_MIN_M) if sim else (CELL_RELEASE, CELL_RELEASED_MIN_M)
SPEED_CORRECT, SPEED_JAC = 0.05, 0.03


class BackOut(Exception):
    """a sign of misalignment or a jam: back out to the look pose and retry"""


class Abort(Exception):
    """stop trying: carry the plug back (held) or leave empty (not held)"""


# ---------------------------------------------------------------- load signal (F1)
def finite6(v):
    """the first 6 values as floats when all are finite, else None (NaN, inf, None, a short list or a non-number = missing)"""
    if not isinstance(v, (list, tuple, np.ndarray)) or len(v) < 6:
        return None
    try:
        out = [float(x) for x in list(v)[:6]]
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(x) for x in out) else None


def load_of(s, kind=None):
    """(kind, 6 values) of a state or trace sample: the first of current, effort with 6 finite values; kind given: only that field (the
    signal the baseline was taken from). -> (None, None) when missing"""
    if not isinstance(s, dict):
        return None, None
    for k in ((kind,) if kind else LOAD_KEYS):
        v = finite6(s.get(k))
        if v is not None:
            return k, v
    return None, None


# ---------------------------------------------------------------- geometry
def _rodrigues(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def blend(A, B, s):
    """4x4 between A (s=0) and B (s=1): position linear, rotation along the geodesic"""
    out = np.eye(4)
    out[:3, 3] = (1 - s) * A[:3, 3] + s * B[:3, 3]
    out[:3, :3] = A[:3, :3] @ _rodrigues(s * C.rotvec(A[:3, :3].T @ B[:3, :3]))
    return out


def anchor(fk, T, name):
    """cell pose = anchor @ FK near the taught pose `name` (the FK is used relatively; 1-11 mm off absolutely)"""
    return C.T_from_pose(T[name]["tcp_pose"]) @ C.inv(fk(np.array(T[name]["joints"], float)))


def corrected(T, name, L, yaw_deg):
    """the taught pose moved by the base displacement L (position) and turned by yaw about its own tool z (correct.transfer_plan)"""
    Tp = C.T_from_pose(T[name]["tcp_pose"])
    out = Tp @ C.tool_delta_T(dyaw_deg=yaw_deg)
    out[:3, 3] = (L @ np.r_[Tp[:3, 3], 1.0])[:3]
    return out


def ang_deg(A, B):
    return math.degrees(float(np.linalg.norm(C.rotvec(A[:3, :3].T @ B[:3, :3]))))


def pull_axis_tool(T):
    """unit direction of approach1 -> pull_out in the tool frame of pull_out (the way the plug left the holder)"""
    R = C.rot_from_quat(T["pull_out"]["tcp_pose"][3:7])
    d = np.array(T["pull_out"]["tcp_pose"][:3]) - np.array(T["approach1"]["tcp_pose"][:3])
    v = R.T @ d
    return v / np.linalg.norm(v)


def taught_axis_tool(T):
    """unit direction of insert -> lin_insert_deep in the tool frame of lin_insert_deep"""
    R = C.rot_from_quat(T[DEEP]["tcp_pose"][3:7])
    d = np.array(T[DEEP]["tcp_pose"][:3]) - np.array(T[ENTRY]["tcp_pose"][:3])
    v = R.T @ d
    return v / np.linalg.norm(v)


def axes_report(T):
    a, b = taught_axis_tool(T), -pull_axis_tool(T)
    return {"taught_insert_axis_tool": [round(float(x), 3) for x in a], "pull_mirror_axis_tool": [round(float(x), 3) for x in b],
            "angle_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b))))), 1),
            "taught_depth_mm": round(float(np.linalg.norm(np.array(T[DEEP]["tcp_pose"][:3]) - np.array(T[ENTRY]["tcp_pose"][:3]))) * 1000, 1)}


def step_speed(dq_rad, dist_mm, ang, mm_s):
    """joint speed (rad/s) that keeps the TCP at <= mm_s and the rotation at <= ROT_DEG_S for this step"""
    dur = max(dist_mm / mm_s, ang / ROT_DEG_S, 1e-3)
    return float(min(MAX_JSPEED, max(MIN_JSPEED, float(np.abs(dq_rad).max()) / dur)))


def plan_line(fk, T, q_start, waypoints, step_mm, step_deg, mm_s, phase):
    """small FK steps through waypoints [(label, P_cell 4x4, nominal 4x4, anchor pose name)], the first one = where q_start stands.
    Every step: the joints by Newton on the FK from the previous step (target FK pose = inv(anchor blend) @ P), FK error <= 0.2 mm /
    0.2 deg, no joint jump > JOINT_STEP_MAX_DEG, guard.check_target against the uncorrected nominal. -> (steps, problems)"""
    steps, bad = [], []
    q = np.asarray(q_start, float)
    for (la, Pa, Na, aa), (lb, Pb, Nb, ab) in zip(waypoints, waypoints[1:]):
        Aa, Ab = anchor(fk, T, aa), anchor(fk, T, ab)
        dist = float(np.linalg.norm(Pb[:3, 3] - Pa[:3, 3])) * 1000
        ang = ang_deg(Pa, Pb)
        n = max(1, int(math.ceil(max(dist / step_mm, ang / step_deg) - 1e-9)))
        prev = Pa
        for i in range(1, n + 1):
            s = i / n
            P, N, A = blend(Pa, Pb, s), blend(Na, Nb, s), blend(Aa, Ab, s)
            F = C.inv(A) @ P
            q1, e_mm, e_deg, _ = correct.solve_relative(fk, q, C.inv(fk(q)) @ F)
            dq = np.asarray(q1) - q
            d_mm = float(np.linalg.norm(P[:3, 3] - prev[:3, 3])) * 1000
            d_deg = ang_deg(prev, P)
            g = guard.check_target(C.pose_from_T(P), C.pose_from_T(N), "correction", current_pose=C.pose_from_T(prev))
            why = []
            if e_mm > FK_TOL_MM or e_deg > FK_TOL_DEG:
                why.append(f"FK {e_mm:.3f} mm / {e_deg:.3f} deg off")
            if float(np.degrees(np.abs(dq)).max()) > JOINT_STEP_MAX_DEG:
                why.append(f"joint jump {float(np.degrees(np.abs(dq)).max()):.2f} deg")
            if not g.ok:
                why.append("guard: " + "; ".join(g.reasons))
            mv = P[:3, 3] - prev[:3, 3]
            st = {"phase": phase, "label": f"{phase} {la}->{lb} {i}/{n}", "to": lb, "i": i, "n": n, "q": [float(v) for v in q1],
                  "target_tcp": C.pose_from_T(P), "nominal_tcp": C.pose_from_T(N), "dist_mm": round(d_mm, 3), "rot_deg": round(d_deg, 3),
                  "axis": [float(v) for v in (mv / np.linalg.norm(mv) if np.linalg.norm(mv) > 1e-9 else np.zeros(3))],
                  "speed": step_speed(dq, d_mm, d_deg, mm_s), "fk_err_mm": round(e_mm, 4), "dq_max_deg": round(float(np.degrees(np.abs(dq)).max()), 3),
                  "ok": not why, "why": why}
            steps.append(st)
            if why:
                bad.append(st)
            q, prev = np.asarray(q1, float), P
    return steps, bad


# ---------------------------------------------------------------- vision helpers
def plug_tilt(cur_bgr, ref_bgr):
    """in-image rotation (deg) of the plug between the fingers vs the held-plug reference S1 (cam2, fingers closed at approach1): the
    dominant edge direction (structure tensor) of the plug crop. ASSUMED estimator (not validated on real frames). -> dict"""
    import cv2
    import align
    if cur_bgr is None or ref_bgr is None:
        return {"observable": False, "reason": "no cam2 frame or no S1 reference"}
    y0, y1, x0, x1 = align.PLUG_TEMPLATE

    def orient(im):
        g = cv2.cvtColor(align._resize(im), cv2.COLOR_BGR2GRAY).astype(np.float32)[y0:y1, x0:x1]
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
        coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy) / max(jxx + jyy, 1e-9)
        return 0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy)), coh
    a, ca = orient(ref_bgr)
    b, cb = orient(cur_bgr)
    d = (b - a + 90.0) % 180.0 - 90.0
    ok = min(ca, cb) >= TILT_MIN_COH
    return {"observable": ok, "tilt_deg": round(d, 2), "coherence": [round(ca, 3), round(cb, 3)],
            "reason": None if ok else f"edge coherence {min(ca, cb):.2f} < {TILT_MIN_COH} (ASSUMED)"}


def axis_check(res, tilt):
    """per-axis readiness: x, y, yaw from the goal image; tilt from the plug edge; z not observable. -> (ready, axes)"""
    axes = {"x_mm": {"value": round(res["dx_mm"], 3), "limit": ALIGN["x_mm"], "observable": True},
            "y_mm": {"value": round(res["dy_mm"], 3), "limit": ALIGN["y_mm"], "observable": True},
            "z_mm": {"value": None, "limit": None, "observable": False, "note": "goal image gives no depth; the depth is checked by the TCP"},
            "yaw_deg": {"value": round(res["dyaw_deg"], 3), "limit": ALIGN["yaw_deg"], "observable": True},
            "tilt_deg": {"value": tilt.get("tilt_deg") if tilt.get("observable") else None, "limit": ALIGN["tilt_deg"],
                         "observable": bool(tilt.get("observable")), "note": tilt.get("reason") or "cam2 plug edge vs S1 (ASSUMED estimator)"}}
    for a in axes.values():
        a["ok"] = None if not a["observable"] else abs(a["value"]) <= a["limit"]
    return all(a["ok"] is not False for a in axes.values()), axes


def misfit(axes, skip=()):
    """largest |value| / limit over the observable axes not in skip (<= 1 = ready)"""
    return max([abs(a["value"]) / a["limit"] for k, a in axes.items() if k not in skip and a["observable"] and a["value"] is not None]
               or [0.0])


def tilted(axes):
    """the tilt is observable (coherence >= TILT_MIN_COH on both frames) and over its limit"""
    return axes["tilt_deg"]["ok"] is False


def add_cli(ap):
    """the insert-stage flags (rounds.py wires them: insert_stage.add_cli(ap); cfg.update(insert_stage.cfg_from_args(a)))"""
    ap.add_argument("--insert-search", action="store_true", help="KIT-ADR-008 am.25 (BB: as fast as possible, repeat on failure): no camera aim; "
                    "insert at the taught pose + a search offset per try (0, +-2 mm x/y, diagonals), each try stopped by the jam watch and backed out")
    ap.add_argument("--insert-search-base", default=None, metavar="DX,DY", help="--insert-search: the search centre in mm (e.g. the repeated port-local estimate)")
    ap.add_argument("--insert-aim-only", action="store_true", help="--insert: carry, aim, log op before_insert, carry back held to the "
                    "hover; NO insert step (ladder rung L4)")
    ap.add_argument("--insert-no-load-watch", action="store_true", help="--insert, SIM ONLY: insert without a finite load signal "
                    "(refused on the cell; logged in the report header)")
    ap.add_argument("--no-port-local", action="store_true", help="--insert: aim with the whole-scene goal image only (no port ROI); for "
                    "comparison runs (the sim jam test), not for production")
    ap.add_argument("--ws-write-refs", action="store_true", help="SIM ONLY: a pose without its own sim cam1 workspace reference gets one "
                    "(workspace_clear.py --write-ref --pose) the moment the round stands there (refused on the cell)")
    ap.add_argument("--fusion", action="store_true", help="--insert: the team's networks (Kosma fusion + Michal wrist) next to our port-local "
                    "estimate; their correction is applied only when both agree (0.5 mm / 1 deg) and it is confident; Cosmos Reason can veto "
                    "the insert (KIT-ADR-008 am.21 add.1)")
    ap.add_argument("--fusion-kosma-weights", default=None, metavar="DIR", help="--fusion: folder with SFP_coarse.pt and SFP_fine.pt")
    ap.add_argument("--fusion-michal-weights", default=None, metavar="DIR", help="--fusion: folder with SFP_{relative192,relative256,jitter256}.pt")
    ap.add_argument("--fusion-michal-kind", default=None, choices=("relative192", "relative256", "jitter256"))
    ap.add_argument("--fusion-min-conf", type=float, default=None, help="--fusion: network confidence threshold (default 0.427)")
    ap.add_argument("--fusion-no-cosmos", action="store_true", help="--fusion: no Cosmos Reason pre-insert check")


def cfg_from_args(a):
    cfg = {"insert_aim_only": bool(getattr(a, "insert_aim_only", False)), "insert_no_load_watch": bool(getattr(a, "insert_no_load_watch", False)),
           "port_local": not bool(getattr(a, "no_port_local", False)), "ws_write_refs": bool(getattr(a, "ws_write_refs", False)),
           "insert_search": bool(getattr(a, "insert_search", False)),
           "insert_search_base": [float(v) for v in a.insert_search_base.split(",")] if getattr(a, "insert_search_base", None) else None}
    if getattr(a, "fusion", False):   # the fusion keys exist only with --fusion: the default cfg is unchanged
        cfg.update(fusion=True, fusion_kosma_weights=a.fusion_kosma_weights, fusion_michal_weights=a.fusion_michal_weights,
                   fusion_michal_kind=a.fusion_michal_kind, fusion_min_conf=a.fusion_min_conf, fusion_cosmos=not a.fusion_no_cosmos)
    return cfg


def fmt_axes(axes):
    return ", ".join(f"{k} {'n/a' if a['value'] is None else ('%+.2f' % a['value'])}" + ("" if a["ok"] is None else (" ok" if a["ok"] else " OFF"))
                     for k, a in axes.items())


# ---------------------------------------------------------------- the stage
# ---- JAM WATCH (coordinator decision 2026-12-13, owner priority: safety at contact). ALL NUMBERS PROVISIONAL: calibrated on the sim jam test and
# clean insert after sim-world's contact-poller fix, then on the real cell during the first --insert-aim-only and insert runs.
# Before the expected-seat window (the last SEAT_WINDOW_MM of the planned depth): stop when any joint's load changes by more than
# JAM_STEP_RISE_A against its value at the end of the previous insert step, or when any of J1-J5 rises by more than JAM_CUM_RISE_A, or the SUM of
# the J1-J5 rises by more than JAM_CUM_SUM_A, against the value at the start of the first insert step. Inside the window: stop when any joint
# exceeds the seated profile (the per-depth deltas of a clean insert, refs/<backend>/seat_profile_<backend>.json) by more than
# SEAT_PROFILE_MARGIN_A, or the J1-J5 excesses over the profile sum to more than SEAT_PROFILE_SUM_MARGIN_A, or when the TCP stalls more than
# SEAT_STALL_MM short of the step target. J1 is watched since 2026-12-13 (sim-world: a 48 N side contact with the cage along world x showed as
# J1 +1.75 A, J5 +1.0 A, J2 only +0.1 A; a J2-J5 watch misses it). The 3 x free-space ratio (EFFORT_HARD) stays as a second rule everywhere. Polled every rounds.INSERT_WATCH_S (0.1 s) during a step.
JAM_STEP_RISE_A = 0.25        # PROVISIONAL
JAM_CUM_RISE_A = 0.4          # PROVISIONAL
JAM_CUM_JOINTS = (0, 1, 2, 3, 4)  # J1..J5
JAM_CUM_SUM_A = 0.6           # PROVISIONAL: sum of the J1-J5 rises since the first insert step
SEAT_PROFILE_SUM_MARGIN_A = 0.5   # PROVISIONAL: sum of the J1-J5 excesses over the seated profile
# calibrated on the station-now sim jam test (run adaptive-sim-1010 J1, aim +2.0 / -1.5 mm off): the first cage contact (10 N, 1.92 mm left)
# showed J1 +0.125 A and J5 +0.217 A over the clean seated profile, J2 / J3 under it; the 0.3 A per-joint margin let the plug go on to 38 N at
# the bottom. A clean insert repeats its profile within 0.001 A in the sim; the real cell's noise is not known yet: re-calibrate there.
SEAT_LATERAL_JOINTS = (0, 4)      # J1, J5
SEAT_LATERAL_MARGIN_A = 0.10      # PROVISIONAL (sim)
SEAT_WINDOW_MM = 3.0          # PROVISIONAL
SEAT_PROFILE_MARGIN_A = 0.3   # PROVISIONAL
SEAT_STALL_MM = 0.3           # PROVISIONAL


# --ws-write-refs (sim): port poses that no workspace check stands at; their reference is written at the end of the transfer segment that
# reaches them (the checked poses are written by Round.clear itself)
WS_CAPTURE_AT_STEP_END = ("lin_at_port2", "insert")


def transfer_segment_end(label):
    """'transfer lin_pre_insert->lin_at_port2 7/7' -> 'lin_at_port2' (the last step of a segment), else None"""
    import re
    m = re.search(r"->(\S+) (\d+)/(\d+)$", label or "")
    return m.group(1) if m and m.group(2) == m.group(3) else None


CONTACT_FIRST_N = 1.0         # sim log only: a contact sample is the first with |contact_force_n_sim| >= this


def step_deltas(tgt, last_cmd, meas_before, meas_after):
    """the commanded step (target minus the previous commanded target; the first step of a chain: target minus the measured start) and the
    measured step (TCP after minus TCP before) -> {"cmd", "meas", "ref"}"""
    tgt, mb, ma = (np.asarray(v, float) for v in (tgt, meas_before, meas_after))
    if last_cmd is None:
        return {"cmd": tgt - mb, "meas": ma - mb, "ref": "measured start (first step of the chain)"}
    return {"cmd": tgt - np.asarray(last_cmd, float), "meas": ma - mb, "ref": "previous commanded target"}


def contact_log(trace, s_end, e_end, e_ins0=None):
    """per-step log of the load at the end of the step (load_end; load_rise against the first insert step = the seat-profile data) and, in the
    sim, the peaks of current_contact_part_sim (A, per joint) and |contact_force_n_sim| (N) over the step's trace and the end state"""
    out = {}
    if e_end is not None:
        out["load_end"] = [round(v, 3) for v in e_end]
        if e_ins0 is not None:
            out["load_rise"] = [round(a - b, 3) for a, b in zip(e_end, e_ins0)]
    end = {"contact_part": (s_end or {}).get("current_contact_part_sim"), "contact_force": (s_end or {}).get("contact_force_n_sim")}
    parts = [x["contact_part"] for x in list(trace or []) + [end] if x.get("contact_part")]
    forces = [x["contact_force"] for x in list(trace or []) + [end] if x.get("contact_force")]
    if parts:
        out["contact_part_peak"] = [round(max(abs(float(p[j])) for p in parts), 3) for j in range(min(len(p) for p in parts))]
        out["contact_part_end"] = [round(float(v), 3) for v in parts[-1]]
    if forces:
        out["contact_force_peak_n"] = round(max(float(np.linalg.norm(np.asarray(f, float))) for f in forces), 2)
        out["contact_force_end_n"] = [round(float(v), 2) for v in forces[-1]]
        tq = [x for x in list(trace or []) if x.get("contact_force") and x.get("position")]
        first = next((x for x in tq if float(np.linalg.norm(np.asarray(x["contact_force"], float))) >= CONTACT_FIRST_N), None)
        q_end = (s_end or {}).get("position")
        if first is not None and q_end:
            out["contact_first_t"] = first.get("t")
            try:   # TCP travel after the first contact sample (the jam-stop distance); FK of cell04_world.yaml
                import correct
                fk = correct.default_fk()
                T0, T1 = np.asarray(fk(first["position"][:6])), np.asarray(fk(list(q_end)[:6]))
                out["travel_after_contact_mm"] = round(float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])) * 1000.0, 3)
            except Exception as ex:  # noqa: BLE001  (logging only)
                out["travel_after_contact_mm"] = f"n/a: {type(ex).__name__}"
    return out


def seat_profile_file(name=None):
    import backend
    n = name or backend.name()
    return C.VISION / "autorun" / "refs" / n / f"seat_profile_{n}.json"


def load_seat_profile(path=None):
    """[(remaining_mm, [6 deltas])] sorted by remaining depth, or None (no profile: the window keeps the ratio rule and the stall check)"""
    import json
    p = pathlib.Path(path) if path else seat_profile_file()
    if not p.is_file():
        return None
    pts = json.loads(p.read_text()).get("points") or []
    return sorted(((float(q["remaining_mm"]), [float(v) for v in q["delta"]]) for q in pts), key=lambda t: t[0]) or None


def profile_at(profile, remaining_mm):
    """per-joint expected delta at a remaining depth (linear between the profile points, the nearest point outside)"""
    xs = [r for r, _ in profile]
    return [float(np.interp(remaining_mm, xs, [d[j] for _, d in profile])) for j in range(6)]


def jam_check(e, e_prev, e_ins0, remaining_mm, profile=None, baseline=None, e_step0=None):
    """the PROVISIONAL jam rules for one load reading -> reason or None.
    e: now; e_prev: at the end of the previous insert step; e_ins0: at the start of the first insert step; remaining_mm: planned depth left at the
    end of this step; baseline: the free-space per-step peaks (the EFFORT_HARD ratio rule, compared with e - e_step0, this step's start)"""
    if e is None:
        return None
    e0 = e_step0 if e_step0 is not None else e_prev
    if baseline is not None and e0 is not None:
        d = [abs(a - b) for a, b in zip(e, e0)]
        hit = [i for i, (v, b) in enumerate(zip(d, baseline)) if v > EFFORT_HARD * b]
        if hit:
            return f"effort spike on J{','.join(str(i + 1) for i in hit)}: {[round(v, 2) for v in d]} > {EFFORT_HARD} x baseline"
    in_window = remaining_mm is not None and remaining_mm <= SEAT_WINDOW_MM and profile is not None   # no profile: the step/cumulative rules to the bottom
    if not in_window:
        if e_prev is not None:
            d = [abs(a - b) for a, b in zip(e, e_prev)]
            hit = [i for i, v in enumerate(d) if v > JAM_STEP_RISE_A]
            if hit:
                return (f"jam: J{','.join(str(i + 1) for i in hit)} changed {[round(v, 2) for v in d]} against the previous step "
                        f"(> {JAM_STEP_RISE_A}, PROVISIONAL)")
        if e_ins0 is not None:
            d = [abs(a - b) for a, b in zip(e, e_ins0)]
            hit = [i for i in JAM_CUM_JOINTS if d[i] > JAM_CUM_RISE_A]
            if hit:
                return (f"jam: J{','.join(str(i + 1) for i in hit)} rose {[round(v, 2) for v in d]} since the first insert step "
                        f"(> {JAM_CUM_RISE_A}, PROVISIONAL)")
            tot = sum(d[i] for i in JAM_CUM_JOINTS)
            if tot > JAM_CUM_SUM_A:
                return (f"jam: J1-J5 rises sum to {tot:.2f} A since the first insert step {[round(v, 2) for v in d]} "
                        f"(> {JAM_CUM_SUM_A}, PROVISIONAL)")
        return None
    if profile is None or e_ins0 is None:
        return None
    exp = profile_at(profile, remaining_mm)
    d = [abs(a - b) for a, b in zip(e, e_ins0)]
    hit = [i for i in range(6) if d[i] > abs(exp[i]) + SEAT_PROFILE_MARGIN_A]
    if hit:
        return (f"jam in the seat window ({remaining_mm:.1f} mm left): J{','.join(str(i + 1) for i in hit)} {[round(v, 2) for v in d]} > seated "
                f"profile {[round(abs(v), 2) for v in exp]} + {SEAT_PROFILE_MARGIN_A} (PROVISIONAL)")
    lat = [i for i in SEAT_LATERAL_JOINTS if d[i] - abs(exp[i]) > SEAT_LATERAL_MARGIN_A]
    if lat:
        return (f"jam in the seat window ({remaining_mm:.1f} mm left): lateral J{','.join(str(i + 1) for i in lat)} "
                f"{[round(d[i] - abs(exp[i]), 2) for i in lat]} A over the seated profile (> {SEAT_LATERAL_MARGIN_A}, PROVISIONAL: a side contact "
                f"with the cage shows on J1 / J5, the seat itself on J2 / J3)")
    over = sum(max(0.0, d[i] - abs(exp[i])) for i in JAM_CUM_JOINTS)
    if over > SEAT_PROFILE_SUM_MARGIN_A:
        return (f"jam in the seat window ({remaining_mm:.1f} mm left): J1-J5 excesses over the seated profile sum to {over:.2f} A "
                f"{[round(v, 2) for v in d]} (> {SEAT_PROFILE_SUM_MARGIN_A}, PROVISIONAL)")
    return None


# ---- port-local registration at the look pose (coordinator 2026-12-13, B-real finding): the whole-scene goal image saw only ~45 % of x and
# ~26 % of y of a REAL port shift in the sim (the board and bracket, which did not move, dominate the scene), so x / y are measured on a port
# ROI only, with a Jacobian measured on the same ROI; the whole-scene estimate is kept as a logged second opinion.
# PROVISIONAL box in the port_a frame (x, y, z out of the socket) whose projection covers the NIC card that carries the port (everything a port
# shift moves): at lin_pre_insert it projects to (131, 90, 357, 293) of 960x720. Measured on the B-real frames (sim, NIC shifted +1.5 / -1.0 mm):
# the cage-mouth box (+-12 / +-10 / -5..15 mm, 75x80 px) was not repeatable (re-looks 0.7-5.7 mm apart, J fit rms 1.6 px); this card box
# repeats within 0.03 mm (J rms 0.06 px) and reads (+2.03, -1.45) mm against the nominal (+1.5, -1.0): ~35-45 % over, not explained yet
# (the 0.55 mm z part of the shift is a candidate); to be checked on the real cell.
PORT_BOX_M = ((0.0, 0.10), (-0.04, 0.04), (-0.01, 0.02))
PORT_ROI_PAD_PX = 15
PORT_ROI_MIN_PX = 400                 # a projected ROI smaller than this (area) or outside the frame is not used
PORT_SCENE_DISAGREE_MM = 1.0          # port-local vs whole scene: above this the look is UNSURE and re-looked (no motion)
PORT_REPEAT_MM = 0.3                  # the re-look's port-local estimate must repeat within this to decide on it
PORT_MIN_CONF = 0.5
PORT_J_DISAGREE = 0.5                 # |analytic - probe| / |probe| on the diagonal above this: calibration warning (not a block)


def port_roi_file(name=None):
    import backend
    n = name or backend.name()
    return C.VISION / "autorun" / "refs" / n / f"port_roi_{n}.json"


def project_port_roi(look_joints, size, world=None):
    """(x0, y0, x1, y1) in pixels of `size` (w, h): the PORT_BOX_M corners around port_a (code/sim/world, cell04_world.yaml) projected
    into cam2 at the given joints through the hand-eye and K / rational distortion of the calibration, padded by PORT_ROI_PAD_PX"""
    import cv2
    from world import World, fk_flange
    w = world or World.load()
    Tf = fk_flange(np.asarray(look_joints, float))
    Tp = w.T("base", "port_a")
    pts = np.array([(Tp @ np.array([x, y, z, 1.0]))[:3] for x in PORT_BOX_M[0] for y in PORT_BOX_M[1] for z in PORT_BOX_M[2]])
    Tbc = Tf @ w.T("flange_mount", "cam2")
    pc = (np.linalg.inv(Tbc) @ np.c_[pts, np.ones(len(pts))].T)[:3].T
    if (pc[:, 2] <= 0.01).any():
        raise ValueError("port box behind cam2")
    cam = w.cameras["cam2"]
    K, D = w.K("cam2"), np.array(cam["intrinsics"].get("dist") or [], float)
    uv, _ = cv2.projectPoints(pc.astype(np.float64), np.zeros(3), np.zeros(3), K, D)
    sx, sy = size[0] / float(cam["size"][0]), size[1] / float(cam["size"][1])
    uv = uv.reshape(-1, 2) * [sx, sy]
    x0, y0 = np.floor(uv.min(0)) - PORT_ROI_PAD_PX
    x1, y1 = np.ceil(uv.max(0)) + PORT_ROI_PAD_PX
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(size[0], x1)), int(min(size[1], y1))
    if (x1 - x0) * (y1 - y0) < PORT_ROI_MIN_PX:
        raise ValueError(f"projected port ROI too small or outside the frame: {(x0, y0, x1, y1)}")
    return x0, y0, x1, y1


def analytic_port_jacobian(look_joints, tcp_taught, size, fk=None, world=None, step_mm=1.0):
    """J (px per mm of tool x / y) of the port card points (a PORT_BOX_M grid at z = 0 of port_a) in cam2 at the look pose, from the world model,
    the hand-eye and K / D under +-step_mm tool moves (correct.py). Why: the +-2 mm probes move the whole ROI, the near card AND the far board /
    floor behind it, and ECC fits a blended, lower px/mm; a real port shift moves only the near card -> the probe J over-estimated the shift
    1.3-1.45 x (B-real 0451: probe J y 1.00 vs analytic 1.82 px/mm; with the analytic J (+1.39, -0.96) mm vs the true (+1.500, -1.001)).
    -> {"J", "Jinv", "cond", "source"}"""
    import cv2
    from world import World, fk_flange
    w = world or World.load()
    fk = fk or correct.default_fk()
    cam = w.cameras["cam2"]
    K, D = w.K("cam2"), np.array(cam["intrinsics"].get("dist") or [], float)
    sx, sy = size[0] / float(cam["size"][0]), size[1] / float(cam["size"][1])
    Tp = w.T("base", "port_a")
    pts = np.array([(Tp @ np.array([x, y, 0.0, 1.0]))[:3] for x in np.linspace(*PORT_BOX_M[0], 3) for y in np.linspace(*PORT_BOX_M[1], 3)])

    def uv(q):
        Tbc = fk_flange(np.asarray(q, float)) @ w.T("flange_mount", "cam2")
        pc = (np.linalg.inv(Tbc) @ np.c_[pts, np.ones(len(pts))].T)[:3].T
        u, _ = cv2.projectPoints(pc.astype(np.float64), np.zeros(3), np.zeros(3), K, D)
        return u.reshape(-1, 2) * [sx, sy]
    cols = []
    for dx, dy in ((step_mm, 0.0), (0.0, step_mm)):
        up = correct.joint_delta_for_tool_delta(look_joints, dx, dy, 0.0, 0.0, tcp_taught=tcp_taught, kind="offset", fk=fk)
        um = correct.joint_delta_for_tool_delta(look_joints, -dx, -dy, 0.0, 0.0, tcp_taught=tcp_taught, kind="offset", fk=fk)
        cols.append((uv(up["q_target"]) - uv(um["q_target"])).mean(0) / (2 * step_mm))
    J = np.array(cols).T
    return {"J": J.tolist(), "Jinv": np.linalg.inv(J).tolist(), "cond": float(np.linalg.cond(J)), "source": "analytic (world port_a card, hand-eye, K / D)"}


def port_roi(look, look_joints, size):
    """-> (roi or None, source): the projection from the world model, else the saved ROI of the backend
    (autorun/refs/<backend>/port_roi_<backend>.json: {"<pose>": [x0, y0, x1, y1], "size": [w, h]})"""
    why = []
    try:
        return project_port_roi(look_joints, size), "projected (world port_a, cam2 hand-eye, K / D)"
    except Exception as e:  # noqa: BLE001
        why.append(f"projection: {type(e).__name__}: {e}")
    f = port_roi_file()
    if f.is_file():
        import json
        d = json.loads(f.read_text())
        if look in d:
            r = d[look]
            ws, hs = d.get("size", size)
            sx, sy = size[0] / float(ws), size[1] / float(hs)
            return (int(r[0] * sx), int(r[1] * sy), int(r[2] * sx), int(r[3] * sy)), f"saved {f.name}"
        why.append(f"{f.name}: no entry for {look}")
    else:
        why.append(f"no {f}")
    return None, "; ".join(why)


class PortLocal:
    """x / y of the port in cam2 by ECC on the port ROI only (servo.offset.estimate_offset with a mask), mm through the Jacobian measured on
    the same ROI (jacobians/<look>_port.json); dyaw is left to the whole-scene estimator (a small ROI is a poor rotation sensor)"""

    def __init__(self, goal_bgr, roi, jac_fit=None, source=""):
        self.goal, self.roi, self.source = goal_bgr, tuple(int(v) for v in roi), source
        self.Jinv = np.asarray(jac_fit["Jinv"], float) if jac_fit and jac_fit.get("Jinv") else None

    @property
    def calibrated(self):
        return self.Jinv is not None

    def mask(self):
        m = np.zeros(self.goal.shape[:2], np.uint8)
        x0, y0, x1, y1 = self.roi
        m[y0:y1, x0:x1] = 255
        return m

    def shift_px(self, cur_bgr, ref_bgr=None):
        import cv2
        from servo import offset as off
        ref = self.goal if ref_bgr is None else ref_bgr
        cur = cv2.resize(cur_bgr, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA) if cur_bgr.shape[:2] != ref.shape[:2] else cur_bgr
        return off.estimate_offset(cur, ref, mask=self.mask())

    def estimate(self, cur_bgr):
        from servo import jacobian as jac
        o = self.shift_px(cur_bgr)
        if o.get("method") == "none" or o.get("conf", 0.0) < PORT_MIN_CONF:
            return {"error": f"port ROI: no confident estimate (method {o.get('method')}, conf {o.get('conf', 0.0):.2f})"}
        if self.Jinv is None:
            return {"error": "port ROI: no measured port Jacobian"}
        dx, dy = jac.px_to_mm((o["dx_px"], o["dy_px"]), self.Jinv)
        return {"dx_mm": dx, "dy_mm": dy, "dz_mm": 0.0, "conf": float(o["conf"]),
                "info": {"method": o["method"], "dx_px": o["dx_px"], "dy_px": o["dy_px"], "rot_deg": o.get("rot_deg"), "roi": list(self.roi)}}


class PortInsert:
    def __init__(self, rnd):
        self.r = rnd
        import sys
        self.M = sys.modules[type(rnd).__module__]   # rounds as loaded (script or module): its HardFail, grip_ok, speeds
        self.cfg = rnd.cfg
        self.T, self.fk, self.dry, self.log = rnd.T, rnd.fk, rnd.dry, rnd.log
        self.look = self.cfg.get("port_look") or PORT_LOOK
        self.axis_mode = self.cfg.get("insert_axis") or "taught"
        self.tries = int(self.cfg.get("insert_tries") or MAX_TRIES)
        if self.cfg.get("insert_search"):
            self.tries = len(SEARCH_MM)
        self.cam2_steps = not self.cfg.get("no_port_cam2_steps")
        self.rec = rnd.rec.setdefault("insert", {"look_pose": self.look, "axis_mode": self.axis_mode, "tries": [], "axes": axes_report(self.T)})
        root = C.adaptive_dir(self.cfg.get("state_dir")) if not self.dry else pathlib.Path(self.cfg.get("jacobian_root") or ".").parent
        self.prior_path = pathlib.Path(self.cfg.get("port_prior") or (root / "prior_port.json"))
        self.fail_path = self.prior_path.parent / "failures_port.jsonl"
        self.prior = Prior.load(self.prior_path)
        self.baseline = None
        self.est = None
        self.load_kind = None                                    # F1: fixed at the load gate before the transfer
        self._miss = [0]
        self._jam_ins0, self._jam_prev, self.seat_profile = None, None, None
        self.no_load_watch = bool(self.cfg.get("insert_no_load_watch"))
        self.aim_only = bool(self.cfg.get("insert_aim_only"))
        self.net, self._net_X = None, None                       # --fusion: the networks; the pose reached by the last network move
        if self.aim_only:
            self.tries = 1
        self.rec.update(aim_only=self.aim_only, no_load_watch=self.no_load_watch)

    # ---- records
    def op(self, name, decision, ev):
        return self.r.op(name, decision, ev)

    def state(self):
        return self.r.cell.state()

    def tcp_of(self):
        return list(self.state()["tcp_pose"][:7])

    # ---- 1. carry
    def carry_out(self, grasp_plan):
        r = self.r
        lift = r.plan_transfer(C.LIFT, grasp_plan)
        st = self.state()
        path = r.side_path()
        speeds = [self.M.PORT_SPEED["free"]] * (len(path) - 1) + [self.M.PORT_SPEED["approach"]]
        out = r.plan_segments(st["position"][:6], st["tcp_pose"], path, speeds)
        back_t = list(reversed(r.side_path(full=True)[:-1])) + [("lift_up_corrected", lift["q_target"], lift["target_tcp"]),
                                              (C.HOVER, self.T[C.HOVER]["joints"], self.T[C.HOVER]["tcp_pose"])]
        back_s = [self.M.PORT_SPEED["approach"]] + [self.M.PORT_SPEED["free"]] * (len(back_t) - 1)
        self.back_plan = r.plan_segments(path[-1][1], path[-1][2], back_t, back_s)
        self.empty_back = self.back_plan   # the same checked segments (lift_up_corrected kept: the w0a -> hover joint path is not checked)
        self.rec["carry"] = {"out": [s["to"] for s in out], "back": [s["to"] for s in self.back_plan]}
        r._grip_bad = 0
        self.at = C.LIFT  # the taught pose the arm stands at: workspace_clear.py --pose (F5 per-pose cam1 references)
        cf = r.cfg.get("carry_from")
        if cf:   # --resume insert --carry-from V: the arm stands at the via before V
            from servo import retreat_home
            names = [n for n, v in retreat_home.poses(C.program_dir(r.cfg.get("program", C.PROGRAM)) / "key_poses.json").items() if "tcp_pose" not in v]
            if cf in names and names.index(cf) > 0:
                self.at = names[names.index(cf) - 1]
        for s in out:
            r.clear(f"to-port -> {s['to']}", pose=self.at)
            r.move(f"to-port -> {s['to']}", s["q_target"], s["speed"], watch=r.grip_watch)
            self.at = s["to"]
            if s["to"].startswith("side_w0"):   # wrist-trade segment: the fibre must not catch on the housing (coordinator, a5d174c)
                f = r.grab(f"r{r.k}_P_carry_{s['to']}")
                self.rec.setdefault("carry_stills", []).append({"after": s["to"], "cam1": f.get("cam1"), "cam2": f.get("cam2")})

    def carry_back(self, held=True):
        r = self.r
        segs = self.back_plan if held else self.empty_back
        r._grip_bad = 0
        for s in segs:
            r.clear(f"back -> {s['to']}", pose=getattr(self, "at", None))
            r.move(f"back -> {s['to']}", s["q_target"], s["speed"], watch=r.grip_watch if held else None)
            self.at = s["to"]

    # ---- 2. aim
    def goal_path(self, pose):
        if self.cfg.get("port_goal") and pose == self.look:
            return pathlib.Path(self.cfg["port_goal"])
        from servo import goals
        prog = self.r.cfg.get("program")
        if prog:   # the program's own goal first (sim: goals/<program>/<pose>_cam2.jpg rendered in ITS scene; an old-scene goal biased the look)
            own = goals.frame_path(pathlib.Path(str(prog)).name, pose, "cam2") if goals.is_sim_backend() else None
            if own is not None:
                return own
        return goals.frame_path(GOAL_PROGRAM, pose, "cam2")

    def estimator(self):
        import estimators
        from servo import jacobian as jac
        g = self.goal_path(self.look)
        if g is None:
            raise Abort(f"no cam2 goal frame for {self.look} (sim: render it first): no aim, no insert")
        jf = jac.jacobian_path(self.look, self.cfg.get("jacobian_root"))
        opts = dict(self.cfg.get("port_est_opts") or {})
        if not jf.is_file():   # never fall back to the approach1 file (the adapter's default pose): NOMINAL -> measured first
            opts["jacobian"] = "fit"
        return estimators.load("goal_image", goal=str(g), jacobian_file=jf if jf.is_file() else None, options=opts)

    def look_once(self, tag, desired):
        import estimators
        r = self.r
        f = r.grab(tag)
        st = self.state()
        lk = {"tag": tag, "cam1": f.get("cam1"), "cam2": f.get("cam2"), "tcp_pose": st["tcp_pose"]}
        if f.get("cam2_bgr") is None:
            if not self.dry:
                lk["error"] = f.get("error", "no cam2 frame")
                return lk
            res, ans, tilt = {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0}, None, {"observable": False, "reason": "dry-run: no frame"}
            lk["note"] = "dry-run without a frame: residual 0"
        else:
            ans = self.est.estimate(f["cam2_bgr"])
            if not ans or ans.get("error"):
                lk["error"] = (ans or {}).get("error", "no estimate")
                return lk
            if getattr(self, "port", None) is not None:
                ans = self.port_decide(lk, ans, f, tag)
                if ans.get("error"):
                    lk["error"] = ans["error"]
                    return lk
            res = estimators.residual(ans, desired, self.est.ref)
            tilt = plug_tilt(f["cam2_bgr"], getattr(r, "s1_cam2", None))
            if self.net is not None:
                lk["fusion"] = self.fusion_look(lk, f, st, res)
        ready_all, axes = axis_check(res, tilt)
        axes["tilt_deg"]["advisory"] = True   # F8: the tilt never gates readiness or the best look; a confirmed tilt aborts (aim)
        ready = all(a["ok"] is not False for k, a in axes.items() if k != "tilt_deg")
        lk.update(estimate=ans, residual=res, tilt=tilt, axes=axes, ready=ready, ready_with_tilt=ready_all,
                  misfit=round(misfit(axes, skip=("tilt_deg",)), 3))
        return lk

    def port_decide(self, lk, scene, f, tag):
        """x / y from the port ROI, dyaw from the whole scene; |port - scene| > PORT_SCENE_DISAGREE_MM: UNSURE, one re-look without motion; the
        port-local estimate decides when it repeats within PORT_REPEAT_MM (the port moved relative to the scene), else no estimate"""
        pl = self.port.estimate(f["cam2_bgr"])
        lk["scene_estimate"] = {k: scene.get(k) for k in ("dx_mm", "dy_mm", "dyaw_deg", "conf")}
        lk["port_estimate"] = {k: pl.get(k) for k in ("dx_mm", "dy_mm", "conf", "info", "error")}
        if pl.get("error"):
            return pl
        d = math.hypot(pl["dx_mm"] - scene["dx_mm"], pl["dy_mm"] - scene["dy_mm"])
        lk["port_vs_scene_mm"] = round(d, 3)
        if d > PORT_SCENE_DISAGREE_MM:
            f2 = self.r.grab(tag + "_relook")
            pl2 = self.port.estimate(f2["cam2_bgr"]) if f2.get("cam2_bgr") is not None else {"error": "no cam2 frame"}
            lk["port_relook"] = {k: pl2.get(k) for k in ("dx_mm", "dy_mm", "conf", "error")}
            rep = None if pl2.get("error") else math.hypot(pl2["dx_mm"] - pl["dx_mm"], pl2["dy_mm"] - pl["dy_mm"])
            if rep is None or rep > PORT_REPEAT_MM:
                lk["port_decision"] = "UNSURE"
                self.log(f"  port look: UNSURE: port-local ({pl['dx_mm']:+.2f}, {pl['dy_mm']:+.2f}) vs scene ({scene['dx_mm']:+.2f}, "
                         f"{scene['dy_mm']:+.2f}) differ {d:.2f} mm and the re-look did not repeat ({rep})")
                return {"error": f"UNSURE: port-local vs scene {d:.2f} mm, re-look repeat {rep}"}
            lk["port_decision"] = f"port-local (repeated within {rep:.2f} mm): the port moved relative to the scene by ~{d:.2f} mm"
            pl = pl2
        else:
            lk["port_decision"] = "port-local (agrees with the scene)"
        self.log(f"  port look: port-local ({pl['dx_mm']:+.2f}, {pl['dy_mm']:+.2f}) mm, scene ({scene['dx_mm']:+.2f}, {scene['dy_mm']:+.2f}) mm "
                 f"-> {lk['port_decision']}")
        return {**scene, "dx_mm": pl["dx_mm"], "dy_mm": pl["dy_mm"], "info": {"port": pl.get("info"), "scene": scene.get("info")}}

    def aim(self, tr, total):
        """the look loop at the port look pose; returns (total at the best look, best look)"""
        r = self.r
        desired = self.prior.start_correction()
        best, prev, n, grabs, tilt_hits = None, None, 0, 0, 0
        while True:
            lk = self.look_once(f"r{r.k}_P{tr['try']}_look{n}" + (f"_tilt{tilt_hits}" if tilt_hits else ""), desired)
            lk["commanded_total"] = dict(total)
            tr["looks"].append(lk)
            if lk.get("error"):
                grabs += 1
                self.log(f"  port look {n}: no estimate ({lk['error']}), grab {grabs}/3")
                if grabs >= 3:
                    raise BackOut(f"no port estimate after 3 grabs")
                continue
            self.log(f"  port look {n}: {fmt_axes(lk['axes'])} (misfit {lk['misfit']:.2f}) at total {self.M.fmt(total)}")
            if best is None or lk["misfit"] < best[1]["misfit"]:
                best = (dict(total), lk)
            tilt_hits = tilt_hits + 1 if tilted(lk["axes"]) else 0
            lk["tilt_hits"] = tilt_hits
            if tilt_hits >= TILT_CONFIRM:   # F8: observable and over the limit on TILT_CONFIRM consecutive looks
                self.op("before_insert", "abort", {"reason": f"plug tilted in the fingers on {tilt_hits} consecutive looks", "axes": lk["axes"],
                                                   "tilt": lk.get("tilt")})
                raise Abort(f"plug tilt {lk['axes']['tilt_deg']['value']} deg > {ALIGN['tilt_deg']} deg on {tilt_hits} consecutive looks "
                            "(no rotation fix about that axis: put it back)")
            if tilt_hits:   # advisory until confirmed: one more look from the same pose, no motion
                self.log(f"  port look {n}: tilt {lk['axes']['tilt_deg']['value']} deg over {ALIGN['tilt_deg']} (advisory, ASSUMED "
                         "estimator): re-look without motion to confirm")
                tr.setdefault("tilt_advisory", []).append({"look": n, "tilt": lk.get("tilt")})
                continue
            if lk["ready"]:
                break
            if prev is not None and lk["misfit"] >= prev["misfit"] - 0.05:
                self.log(f"  port aim: no improvement ({prev['misfit']:.2f} -> {lk['misfit']:.2f}): keep the best")
                break
            if n >= MAX_AIM_STEPS:
                break
            fu = lk.get("fusion")
            p = self.net_plan(fu) if fu and fu["gate"]["decision"] == "apply" else None
            if p is not None:   # --fusion: the network agrees with ours and is confident: its 6-DoF move
                total = C.compose(total, p["used"])
                tr["corrections"].append({"i": n, "source": "network", "residual": lk["residual"], "step": p["used"], "clamped": p["clamped"],
                                          "tilt_deg": round(p["tilt_deg"], 3), "D": p["D"], "gate": fu["gate"], "total_after": total})
                self.op("before_insert", "correct", {"look": n, "axes": lk["axes"], "step": p["used"], "source": "network", "gate": fu["gate"]})
                r.move(f"port correction {n + 1} (network)", p["q_target"], SPEED_CORRECT, p)
                self._net_X = list(p["target_tcp"])
                prev, n = lk, n + 1
                continue
            new, step, hit = correct.step_toward(total, lk["residual"])
            p = r.plan_total(new, kind="correction", pose=self.look)
            tr["corrections"].append({"i": n, "residual": lk["residual"], "step": step, "clamped": hit, "total_after": p["used"]})
            self.op("before_insert", "correct", {"look": n, "axes": lk["axes"], "step": step})
            r.move(f"port correction {n + 1}", p["q_target"], SPEED_CORRECT, p)
            total, prev, n = p["used"], lk, n + 1
            self._net_X = None
        btot, blk = best
        if btot != total:
            p = r.plan_total(btot, kind="correction", pose=self.look)
            r.move("port: back to the best look", p["q_target"], SPEED_CORRECT, p)
            total = p["used"]
            self._net_X = None
        return total, blk

    # ---- --fusion (KIT-ADR-008 am.21 add.1)
    def fusion_net(self):
        """the NetworkEstimator under --fusion, else None. Missing weights are not an error: that network answers with its reason and the
        gate falls back to ours. The tip-in-tool is calibrated on the program's seated pose (lin_insert_deep)."""
        if not self.cfg.get("fusion"):
            return None
        import fusion_estimator as FE
        cfg = dict(self.cfg)
        if cfg.get("fusion_seated_tcp") is None and DEEP in self.T:
            cfg["fusion_seated_tcp"] = self.T[DEEP]["tcp_pose"]
        try:
            net = FE.load(cfg)
        except Exception as e:  # noqa: BLE001  (frames or vendored code missing: every look falls back to ours, logged)
            self.rec["fusion"] = {"error": f"{type(e).__name__}: {e}", "looks": []}
            self.log(f"  fusion: UNAVAILABLE ({type(e).__name__}: {e}): our estimate alone")
            return None
        self.rec["fusion"] = {"setup": net.describe(), "looks": [], "cosmos": []}
        self.log(f"  fusion: {net.describe()}")
        return net

    def fusion_look(self, lk, f, st, res):
        """the networks' answer at this look next to ours, and the gate"""
        import fusion_estimator as FE
        cam1 = f.get("cam1_bgr")
        if cam1 is None and f.get("cam1") and pathlib.Path(str(f["cam1"])).is_file():
            import cv2
            cam1 = cv2.imread(str(f["cam1"]))
        net = self.net.estimate(f["cam2_bgr"], cam1, st["tcp_pose"])
        g = FE.gate(net, res, self.net.min_conf)
        info = net.get("info") or {}
        keys = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")
        rec = {"look": lk["tag"], "tcp_pose": list(st["tcp_pose"]), "ours": {k: round(float(res.get(k, 0.0)), 3) for k in keys},
               "net": None if net.get("error") else {**{k: round(net[k], 3) for k in keys}, "conf": round(net["conf"], 3),
                                                       "tilt_deg": round(info.get("tilt_deg", 0.0), 3)},
               "net_error": net.get("error"), "answers": info.get("answers"), "combined": info.get("combined"), "cam2": info.get("cam2"),
               "D": info.get("D"), "gate": g}
        self.rec.setdefault("fusion", {"looks": []}).setdefault("looks", []).append(rec)
        o = rec["ours"]
        n = rec["net"]
        self.log(f"  fusion {lk['tag']}: ours ({o['dx_mm']:+.2f}, {o['dy_mm']:+.2f}) mm yaw {o['dyaw_deg']:+.2f} | network "
                 + (f"({n['dx_mm']:+.2f}, {n['dy_mm']:+.2f}, z {n['dz_mm']:+.2f}) mm yaw {n['dyaw_deg']:+.2f} tilt {n['tilt_deg']:.2f} conf "
                    f"{n['conf']:.2f}" if n else f"none ({net.get('error')})") + f" -> {g['decision'].upper()}: {g['reason']}")
        return rec

    def net_plan(self, fu):
        import fusion_estimator as FE
        st = self.state()
        p = FE.plan_relative(self.fk, st["position"][:6], st["tcp_pose"], fu["D"], self.T[self.look]["tcp_pose"])
        if not p["ok"]:   # the network's move fails the guard / FK checks: our step instead (logged)
            fu["gate"] = {**fu["gate"], "decision": "fallback", "reason": "network move rejected: " + "; ".join(p["reasons"])}
            self.log(f"  fusion: network move rejected ({'; '.join(p['reasons'])}): our step instead")
            return None
        return p

    def cosmos_check(self, best, tr):
        """--fusion: Cosmos Reason on the pre-insert stills; a veto = no insert (Abort, the plug is carried back held)"""
        if self.net is None or not self.cfg.get("fusion_cosmos", True):
            return None
        import fusion_estimator as FE
        log = pathlib.Path(self.cfg["state_dir"]) / "cosmos_pre_insert.jsonl" if self.cfg.get("state_dir") else None
        v = FE.cosmos_pre_insert(best.get("cam1"), best.get("cam2"), log_path=log)
        tr["cosmos_pre_insert"] = v
        self.rec.setdefault("fusion", {}).setdefault("cosmos", []).append({"try": tr["try"], **v})
        self.log(f"  cosmos pre-insert: {'VETO' if v['veto'] else 'no veto'} {v.get('verdict') or v.get('note')}")
        if v["veto"]:
            self.op("before_insert", "abort", {"reason": "Cosmos Reason vetoed the pre-insert view", "cosmos": v})
            raise Abort(f"Cosmos Reason veto at the pre-insert view: {(v.get('verdict') or {}).get('reasons')}")
        return v

    def ensure_jacobian(self, tr, total):
        r = self.r
        if self.est.calibrated or not self.cfg.get("measure_jacobian", True):
            return
        f = r.grab(f"r{r.k}_P_jacref")
        self.log(f"  no measured cam2 Jacobian at {self.look}: four guarded +-2 mm test moves (holding the plug)")
        size = (self.est.goal.shape[1], self.est.goal.shape[0])
        fit = r.measure_jacobian(total, f, pose=self.look, ref_size=size)
        tr["jacobian"] = {k: fit[k] for k in ("J", "cond", "rms_px")} if fit else "dry-run: not measured"
        if fit is not None:
            self.est = self.estimator()

    def port_estimator(self):
        """PortLocal at the look pose, or None (dry-run, a stubbed estimator without a goal frame, cfg port_local False, no ROI: logged)"""
        import estimators
        if self.dry or not self.cfg.get("port_local", True) or not isinstance(self.est, estimators.Estimator) or self.est.goal is None:
            return None
        from servo import jacobian as jac
        g = self.est.goal
        roi, src = port_roi(self.look, self.T[self.look]["joints"], (g.shape[1], g.shape[0]))
        self.rec["port_roi"] = {"roi": list(roi) if roi else None, "source": src}
        if roi is None:
            self.log(f"  port ROI: none ({src}): whole-scene estimate only")
            return None
        fit, jsrc = None, None
        try:
            fit = analytic_port_jacobian(self.T[self.look]["joints"], self.T[self.look]["tcp_pose"], (g.shape[1], g.shape[0]), fk=self.fk)
            jsrc = fit["source"]
        except Exception as e:  # noqa: BLE001  (no world model / projection: the probe-measured J on the ROI is the fallback)
            self.log(f"  analytic port Jacobian unavailable ({type(e).__name__}: {e}): probe-measured fallback")
        probe = jac.load_jacobian(f"{self.look}_port", self.cfg.get("jacobian_root"))
        self.rec["port_jacobian"] = {"used": fit["J"] if fit else (probe or {}).get("J"), "source": jsrc or ("probe-measured" if probe else None),
                                     "probe_measured": (probe or {}).get("J"), "note": "the probe J blends the near card with the far background"}
        if fit is not None and probe and probe.get("J"):
            a, b = np.diag(np.asarray(fit["J"], float)), np.diag(np.asarray(probe["J"], float))
            rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-6)
            self.rec["port_jacobian"]["diag_rel_diff"] = [round(float(v), 3) for v in rel]
            if (rel > PORT_J_DISAGREE).any():   # a calibration warning only (sim: parallax of the far background is expected)
                self.log(f"  CALIBRATION WARNING: analytic vs probe port J diagonal differ {np.round(rel, 2).tolist()} (> {PORT_J_DISAGREE}): "
                         "check the hand-eye / K / D, or the background parallax in the ROI")
                self.rec["port_jacobian"]["warning"] = True
        if fit is None:
            fit = probe
        self.log(f"  port ROI {list(roi)} ({src}); port Jacobian {jsrc or ('probe-measured' if probe else 'MISSING: measured next')}"
                 + (f" J {np.round(fit['J'], 2).tolist()}" if fit else "") + (f"; probe J {np.round(probe['J'], 2).tolist()}" if probe else ""))
        return PortLocal(g, roi, fit, src)

    def ensure_port_jacobian(self, tr, total):
        """four guarded +-2 mm tool x / y moves at the look pose (Round.measure_jacobian's pattern), the shifts measured on the port ROI only"""
        import cv2
        from servo import jacobian as jac
        from servo.first_plug import check_fit
        r, P = self.r, self.port
        if P is None or P.calibrated or not self.cfg.get("measure_jacobian", True):
            return
        size = (P.goal.shape[1], P.goal.shape[0])
        f0 = r.grab(f"r{r.k}_P_portjac_ref")
        if f0.get("cam2_bgr") is None:
            raise Abort("port Jacobian: no cam2 reference frame")
        ref = cv2.resize(f0["cam2_bgr"], size, interpolation=cv2.INTER_AREA)
        self.log(f"  no port Jacobian at {self.look}: four guarded +-{self.M.JAC_STEP_MM:g} mm moves, shifts on the port ROI {list(P.roi)}")
        moves, shifts = [], []
        for name, step in (("+x", (self.M.JAC_STEP_MM, 0)), ("-x", (-self.M.JAC_STEP_MM, 0)), ("+y", (0, self.M.JAC_STEP_MM)),
                           ("-y", (0, -self.M.JAC_STEP_MM))):
            tgt = C.compose(total, {"dx_mm": step[0], "dy_mm": step[1], "dz_mm": 0.0, "dyaw_deg": 0.0})
            p = r.plan_total(tgt, kind="offset", pose=self.look)
            r.move(f"port jacobian {self.look} {name}", p["q_target"], self.M.SPEED["jacobian"], p)
            f = r.grab(f"r{r.k}_P_portjac_{name.replace('+', 'p').replace('-', 'm')}")
            if f.get("cam2_bgr") is None:
                raise Abort(f"port jacobian {name}: no cam2 frame")
            o = P.shift_px(f["cam2_bgr"], ref)
            if o.get("conf", 0.0) < PORT_MIN_CONF:
                raise Abort(f"port jacobian {name}: confidence {o.get('conf', 0.0):.2f} < {PORT_MIN_CONF}")
            moves.append(list(step)); shifts.append([o["dx_px"], o["dy_px"]])
            back = r.plan_total(total, kind="offset", pose=self.look)
            r.move(f"port jacobian {self.look} back from {name}", back["q_target"], self.M.SPEED["jacobian"], back)
        fit = jac.fit_jacobian(moves, shifts)
        why = check_fit(fit)
        tr["port_jacobian"] = {"J": fit["J"], "cond": fit["cond"], "moves_mm": moves, "shifts_px": shifts, "rejected": why}
        if why:
            raise Abort(f"degenerate port Jacobian at {self.look} rejected: {why} (not saved)")
        path = jac.save_jacobian(f"{self.look}_port", fit, {"moves_mm": moves, "shifts_px": shifts, "roi": list(P.roi), "pixel_frame": list(size),
                                                         "how": "insert_stage.ensure_port_jacobian: shifts on the port ROI"},
                                 root=self.cfg.get("jacobian_root"))
        self.log(f"  port jacobian {self.look} saved {path}: J {np.round(fit['J'], 2).tolist()} cond {fit['cond']:.1f}")
        P.Jinv = np.asarray(fit["Jinv"], float)

    # ---- 3. insert path
    def plan_insert(self, total):
        r = self.r
        p_look = r.plan_total(total, kind="correction", from_here=False, pose=self.look)
        Tl = C.T_from_pose(self.T[self.look]["tcp_pose"])
        L = C.T_from_pose(p_look["target_tcp"]) @ C.inv(Tl)
        yaw = p_look["used"]["dyaw_deg"]
        q0 = self.state()["position"][:6]
        Xn = getattr(self, "_net_X", None)
        if Xn is not None:   # --fusion: the last move was the network's 6-DoF correction: carry the pose reached (tilt included) rigidly
            L = C.T_from_pose(Xn) @ C.inv(Tl)
            self.log(f"  insert plan from the network-corrected look pose (rigid L, tilt {C.delta_of_T(L)['tilt_deg']:.2f} deg kept)")

        def wp(name):
            if Xn is not None:
                return (name, L @ C.T_from_pose(self.T[name]["tcp_pose"]), C.T_from_pose(self.T[name]["tcp_pose"]), name)
            return (name, corrected(self.T, name, L, yaw), C.T_from_pose(self.T[name]["tcp_pose"]), name)
        start = (self.look, C.T_from_pose(Xn) if Xn is not None else C.T_from_pose(p_look["target_tcp"]), Tl, self.look)
        chain = [n for n in [PORT_LOOK, *TRANSFER] if n != self.look and list(self.T).index(n) > list(self.T).index(self.look)] \
            if self.look in (PORT_LOOK, *TRANSFER) else list(TRANSFER)
        t_steps, bad1 = plan_line(self.fk, self.T, q0, [start] + [wp(n) for n in chain], TRANSFER_STEP_MM, TRANSFER_STEP_DEG, TRANSFER_MM_S,
                                  "transfer")
        q_entry = t_steps[-1]["q"] if t_steps else q0
        e = wp(ENTRY)
        if self.axis_mode == "pull":
            ax = e[1][:3, :3] @ (-pull_axis_tool(self.T))
            depth = axes_report(self.T)["taught_depth_mm"] / 1000
            Pd = e[1].copy()
            Pd[:3, 3] += ax * depth
            Nd = e[2].copy()
            Nd[:3, 3] += e[2][:3, :3] @ (-pull_axis_tool(self.T)) * depth
            ins_wps = [e, ("deep (pull axis)", Pd, Nd, DEEP)]
        else:
            ins_wps = [e] + [wp(n) for n in INSERT_AXIS]
        i_steps, bad2 = plan_line(self.fk, self.T, q_entry, ins_wps, INSERT_STEP_MM, INSERT_STEP_DEG, INSERT_MM_S, "insert")
        u_steps, bad3 = plan_line(self.fk, self.T, i_steps[-1]["q"], [ins_wps[-1], wp(UP)], INSERT_STEP_MM, INSERT_STEP_DEG, INSERT_MM_S, "release-up")
        depth_mm = float(np.linalg.norm(ins_wps[-1][1][:3, 3] - e[1][:3, 3])) * 1000
        plan = {"L": L, "yaw": yaw, "look_target": list(Xn) if Xn is not None else p_look["target_tcp"], "from_network": Xn is not None, "transfer": t_steps, "insert": i_steps, "up": u_steps,
                "entry_tcp": C.pose_from_T(e[1]), "deep_tcp": C.pose_from_T(ins_wps[-1][1]), "depth_mm": depth_mm,
                "axis": [float(v) for v in (ins_wps[-1][1][:3, 3] - e[1][:3, 3]) / max(depth_mm / 1000, 1e-9)], "bad": bad1 + bad2 + bad3}
        self.log(f"  insert plan: transfer {len(t_steps)} steps, insert {len(i_steps)} steps ({self.axis_mode} axis, depth {depth_mm:.1f} mm), "
                 f"release-up {len(u_steps)} steps; problems {len(plan['bad'])}")
        return plan

    def effort_of(self, s):
        """the joint load of the gate's signal (current or effort), 6 finite values, else None"""
        return load_of(s, self.load_kind)[1] if self.load_kind else None

    def unit(self):
        return LOAD_UNIT.get(self.load_kind, "?")

    def load_gate(self):
        """F1: before any transfer step. A finite load signal fixes the signal of the insert; none: abort before contact."""
        s = self.state()
        kind, v = load_of(s)
        seen = {k: (repr(s.get(k)[:6]) if isinstance(s.get(k), (list, tuple)) else repr(s.get(k))) for k in LOAD_KEYS}
        self.rec["load_signal"] = {"kind": kind, "unit": LOAD_UNIT.get(kind), "at_gate": [round(x, 3) for x in v] if v else None,
                                   "fields": seen, "override": self.no_load_watch}
        if kind:
            self.load_kind = kind
            self.log(f"  load signal: {kind} ({LOAD_UNIT[kind]}) {[round(x, 3) for x in v]}")
            return
        if self.dry:
            self.rec["load_signal"]["note"] = "dry-run: no load signal (a live run aborts here)"
            self.log("  load signal: none (dry-run: a live run aborts here)")
            return
        if self.no_load_watch:
            try:
                import backend
                sim = backend.is_sim()
            except Exception:  # noqa: BLE001  (unknown backend = not the sim)
                sim = False
            if sim:
                self.rec["load_signal"]["note"] = "NO LOAD WATCH (--insert-no-load-watch, sim only)"
                self.log("  load signal: none; --insert-no-load-watch (sim): the insert runs WITHOUT a load watch")
                return
            self.op("before_insert", "abort", {"reason": "no load signal; --insert-no-load-watch is for the sim only", "fields": seen})
            raise Abort("no load signal, and --insert-no-load-watch is refused outside the sim (no insert step sent)")
        self.op("before_insert", "abort", {"reason": "no load signal", "fields": seen})
        raise Abort("no load signal: neither current nor effort has 6 finite values (tracking error alone is not enough to insert; "
                    "no insert step sent)")

    def ensure_seat_profile(self):
        """load the seated profile of the backend once (security review of dc73e47: the old hasattr check never loaded it). Missing: on the cell
        abort before the first insert step (no in-window jam rule = no insert); in the sim a warning. rec["seat_profile"]: the path or "missing"."""
        import backend
        f = seat_profile_file()
        if self.seat_profile is None and not self.dry:
            self.seat_profile = load_seat_profile(f)
        self.rec["seat_profile"] = str(f) if self.seat_profile else "missing"
        if self.seat_profile is None and not self.dry:
            if not backend.is_sim() and not self.cfg.get("insert_search"):
                self.op("before_insert", "abort", {"reason": f"no seated profile {f}: the in-window jam rule cannot run"})
                raise Abort(f"no seated profile {f} on the cell: no insert step (the jam watch needs it in the last {SEAT_WINDOW_MM:g} mm)")
            if not backend.is_sim():   # am.25 --insert-search: the per-step / cumulative rules watch the whole travel (first real inserts)
                self.log(f"  WARNING: no seated profile {f} (cell, --insert-search): the per-step and cumulative jam rules run to the bottom")
                return
            self.log(f"  WARNING: no seated profile {f} (sim): in the last {SEAT_WINDOW_MM:g} mm only the ratio rule and the stall check")

    def remaining_mm(self, st):
        """planned depth left at the end of an insert step (the plan's entry, axis and depth), or None"""
        pl = getattr(self, "ins_plan", None)
        if not pl or not st.get("target_tcp"):
            return None
        ax, e = np.asarray(pl["axis"], float), np.asarray(pl["entry_tcp"][:3], float)
        return float(pl["depth_mm"] - np.dot(np.asarray(st["target_tcp"][:3], float) - e, ax) * 1000.0)

    def hard_watch(self, e0, held=True, need_load=False, jam=None):
        """jam: dict(e_prev, e_ins0, remaining_mm) of an insert step -> the PROVISIONAL jam rules (jam_check) in addition to the ratio rule"""
        lim = None if self.baseline is None else [EFFORT_HARD * b for b in self.baseline]
        miss = self._miss   # counted across the steps of the insert phase (run_steps resets it)

        def w():
            if held:
                why = self.r.grip_watch()
                if why:
                    return why
            if lim is None:
                return None
            e = self.effort_of(self.state())
            if e is None or e0 is None:
                miss[0] += 1
                return (f"load signal lost: {self.load_kind} not finite on {miss[0]} reads during the step"
                        if need_load and miss[0] >= LOAD_LOST_READS else None)
            miss[0] = 0
            d = [abs(a - b) for a, b in zip(e, e0)]
            hit = [i for i, (v, m) in enumerate(zip(d, lim)) if v > m]
            if hit:
                return (f"effort spike on J{','.join(str(i + 1) for i in hit)} ({self.load_kind}): {[round(v, 2) for v in d]} {self.unit()} > "
                        f"{EFFORT_HARD} x baseline {[round(b, 2) for b in self.baseline]}")
            if jam is not None and self.load_kind == "current":   # the jam thresholds are in A (current); effort (Nm) keeps the ratio rules
                return jam_check(e, jam.get("e_prev"), jam.get("e_ins0"), jam.get("remaining_mm"), self.seat_profile, None, e0)
            return None
        return w

    def run_steps(self, steps, tr, phase, held=True):
        """execute planned steps; the insert phase checks after each step and raises BackOut / Abort. -> list of executed steps"""
        r, done = self.r, []
        r._grip_bad = 0
        prev_off = None
        if phase == "transfer":
            self.baseline = None   # a baseline of an earlier try never carries over
        if phase == "insert":
            self._jam_ins0, self._jam_prev = None, None   # the jam rules start fresh with every insert phase
            self._entry_meas = None                       # the measured TCP at the start of the first insert step (verify: relative depth)
        watched = phase == "insert" and self.baseline is not None
        self._miss[0] = 0
        for st in steps:
            s0 = self.state()
            e0 = self.effort_of(s0)
            if watched and e0 is None:   # F1: no step into the port without a load reading to compare against
                for _ in range(LOAD_LOST_READS - 1):
                    e0 = self.effort_of(self.state())
                    if e0 is not None:
                        break
                if e0 is None:
                    ev = {"step": st["label"], "reason": f"load signal lost: {self.load_kind} not finite before the step"}
                    tr["steps"].append(ev)
                    self.op("insert_step", "abort", ev)
                    raise Abort(f"{st['label']}: load signal lost ({self.load_kind} not finite before the step)")
            trace = []
            ev = {"step": st["label"], "speed": round(st["speed"], 4), "load": self.load_kind}
            jam = None
            if watched:
                if self._jam_ins0 is None:
                    self._jam_ins0 = e0
                rem = self.remaining_mm(st)
                jam = {"e_prev": self._jam_prev or e0, "e_ins0": self._jam_ins0, "remaining_mm": rem}
                ev["remaining_mm"] = None if rem is None else round(rem, 2)
            try:
                res = r.move(st["label"], st["q"], st["speed"], watch=self.hard_watch(e0, held, need_load=watched, jam=jam), trace=trace,
                             watch_s=getattr(self.M, "INSERT_WATCH_S", 0.1))
            except self.M.HardFail as e:
                s = self.state()
                ev.update(error=str(e), mode=s.get("mode"))
                ev.update(contact_log(trace, s, self.effort_of(s), self._jam_ins0))
                tr["steps"].append(ev)
                if s.get("mode") != "ready" or any(m in str(e) for m in ("STOP", "effort spike", "grip lost", "load signal lost", "jam")):
                    self.op("insert_step", "abort", {**ev, "anomaly": True})
                    raise
                self.op("insert_step", "back_out", ev)
                raise BackOut(f"{st['label']}: {e}")
            done.append(st)
            s = self.state()
            tcp = np.array(s["tcp_pose"][:3])
            tgt = np.array(st["target_tcp"][:3])
            short_abs = float(np.dot(tgt - tcp, np.array(st["axis"]))) * 1000
            if phase == "insert" and self._entry_meas is None:
                self._entry_meas = np.array(s0["tcp_pose"][:3])
            # RELATIVE (coordinator 2026-12-13, (b)): the commanded step (this target minus the previous commanded target) against the
            # measured step (TCP after minus TCP before); a constant controller / anchor bias cancels (station-now sim: the reported TCP was
            # 3.4 mm off the program's TCP at the port poses while the plug seated normally). The absolute values are logged only.
            rel = step_deltas(tgt, getattr(self, "_last_cmd", None), np.array(s0["tcp_pose"][:3]), tcp)
            short = float(np.dot(rel["cmd"] - rel["meas"], np.array(st["axis"]))) * 1000
            self._last_cmd = tgt
            peaks = None
            es = [e for e in (self.effort_of(x) for x in trace) if e is not None]
            if es and e0:
                peaks = [max(abs(e[i] - e0[i]) for e in es) for i in range(6)]
            ev["load_abs_peak"] = [round(max(abs(e[i]) for e in es), 3) for i in range(6)] if es else None   # F13 data
            ev.update(contact_log(trace, s, self.effort_of(s), self._jam_ins0 if watched else None))
            ev.update(tcp_err_mm=round(float(np.linalg.norm(rel["cmd"] - rel["meas"])) * 1000, 3), short_mm=round(short, 3),
                      tcp_err_abs_mm=round(float(np.linalg.norm(tgt - tcp)) * 1000, 3), short_abs_mm=round(short_abs, 3), step_ref=rel["ref"],
                      joint_err_deg=round(res.get("joint_err_deg") or 0.0, 4), effort_peak=[round(v, 3) for v in peaks] if peaks else None)
            if phase == "transfer":
                if peaks:
                    tr.setdefault("_free_peaks", []).append(peaks)
                tr["steps"].append(ev)
                end = transfer_segment_end(st["label"])
                if end in WS_CAPTURE_AT_STEP_END:
                    r.ws_write_ref(end)   # --ws-write-refs (sim only): no-op otherwise
                continue
            if watched and self.load_kind == "current":
                self._jam_prev = self.effort_of(s) or self._jam_prev
                rem = ev.get("remaining_mm")
                if rem is not None and rem <= SEAT_WINDOW_MM and short > SEAT_STALL_MM:   # PROVISIONAL: a stall in the seat window is a jam
                    ev["reason"] = f"TCP stalled {short:.2f} mm short in the seat window (> {SEAT_STALL_MM}, PROVISIONAL)"
                    tr["steps"].append(ev)
                    self.op("insert_step", "abort", {**ev, "anomaly": True})
                    raise Abort(f"{st['label']}: {ev['reason']}")
            why = []
            if short > SHORT_MM:
                why.append(f"TCP {short:.2f} mm short of the step target along the motion (> {SHORT_MM})")
            if peaks and self.baseline:
                hi = [i for i, (v, b) in enumerate(zip(peaks, self.baseline)) if v > EFFORT_SOFT * b]
                if hi:
                    why.append(f"effort rise J{','.join(str(i + 1) for i in hi)} > {EFFORT_SOFT} x baseline")
            if held and phase == "insert":
                g = r.cell.gripper_state()
                if not self.M.grip_ok(g):
                    self.op("insert_step", "abort", {**ev, "grip": g})
                    raise Abort(f"{st['label']}: plug not held (width {g.get('width')})")
            if self.cam2_steps and phase == "insert" and not self.dry:
                off = self.step_look(st, tr)
                ev["cam2"] = off
                if off and prev_off and off.get("conf", 0) >= CAM2_MIN_CONF and prev_off.get("conf", 0) >= CAM2_MIN_CONF:
                    jump = math.hypot(off["dx_px"] - prev_off["dx_px"], off["dy_px"] - prev_off["dy_px"])
                    ev["cam2_jump_px"] = round(jump, 2)
                    if jump > CAM2_JUMP_PX:
                        why.append(f"cam2 view jumped {jump:.1f} px in one step (> {CAM2_JUMP_PX}, ASSUMED)")
                prev_off = off or prev_off
            ev["decision"] = "back_out" if why else "proceed"
            ev["why"] = why
            tr["steps"].append(ev)
            self.op("insert_step", ev["decision"], ev)
            if why:
                raise BackOut(f"{st['label']}: " + "; ".join(why))
        if phase == "transfer" and tr.get("_free_peaks"):
            P = np.array(tr["_free_peaks"], float)
            with np.errstate(all="ignore"):
                m = np.nanmax(P, axis=0) if P.size and not np.all(np.isnan(P)) else None
            if m is not None and np.all(np.isfinite(m)):   # a NaN baseline is no baseline (the caller aborts)
                self.baseline = [max(EFFORT_FLOOR, float(v)) for v in m]
                tr["effort_baseline"] = [round(v, 3) for v in self.baseline]
                tr["load_signal"] = self.load_kind
                self.log(f"  free-space load baseline ({self.load_kind}, per-step peak, floor {EFFORT_FLOOR} {self.unit()}): "
                         f"{tr['effort_baseline']}")
        return done

    def step_look(self, st, tr):
        """cam2 at standstill after an insert step vs the taught frame of the step's end pose"""
        from servo import offset as off
        import cv2
        f = self.r.grab(f"r{self.r.k}_P{tr['try']}_{st['to']}_{st['i']}")
        g = self.goal_path(st["to"]) if st["to"] in self.T else self.goal_path(DEEP)
        if f.get("cam2_bgr") is None or g is None:
            return None
        o = off.estimate_offset(f["cam2_bgr"], cv2.imread(str(g)))
        return {"dx_px": round(float(o["dx_px"]), 2), "dy_px": round(float(o["dy_px"]), 2), "conf": round(float(o["conf"]), 3)}

    def back_out(self, done, tr, held=True):
        """the executed steps in reverse (known-good joints) back to the look pose"""
        r = self.r
        tr["backed_out_steps"] = len(done)
        for st in reversed(done[:-1]):
            r.move(f"back out <- {st['label']}", st["q"], st["speed"], watch=r.grip_watch if held else None)
        p = r.plan_total(tr["total"], kind="correction", from_here=False, pose=self.look)
        r.move("back out: to the look pose", p["q_target"], SPEED_CORRECT, p)

    # ---- 4. verify, 5. release
    def verify(self, plan, tr):
        r = self.r
        s = self.state()
        tcp = np.array(s["tcp_pose"][:3])
        entry = np.array(plan["entry_tcp"][:3])
        ax = np.array(plan["axis"])
        depth_abs = float(np.dot(tcp - entry, ax)) * 1000
        dev_abs = float(np.linalg.norm(tcp - np.array(plan["deep_tcp"][:3]))) * 1000
        # RELATIVE (coordinator 2026-12-13, (b)): depth = the TCP travel along the axis from the MEASURED entry; dev = that travel against the
        # commanded entry -> deep move; the absolute values (controller / anchor bias included) are logged only
        em = getattr(self, "_entry_meas", None)
        em = entry if em is None else np.asarray(em, float)
        travel = tcp - em
        depth = float(np.dot(travel, ax)) * 1000
        dev = float(np.linalg.norm(travel - (np.array(plan["deep_tcp"][:3]) - entry))) * 1000
        g = r.cell.gripper_state()
        f, e = r.still(7, f"P{tr['try']}_inserted")
        cam2 = self.compare(f, DEEP)
        jams = [x for x in tr["steps"] if x.get("why")]
        v = {"depth_mm": round(depth, 2), "planned_depth_mm": round(plan["depth_mm"], 2), "tcp_dev_mm": round(dev, 3),
             "depth_abs_mm": round(depth_abs, 2), "tcp_dev_abs_mm": round(dev_abs, 3), "depth_ref": "measured entry" if em is not entry else "plan entry",
             "grip_ok": self.M.grip_ok(g), "width_mm": round((g.get("width") or 0) * 1000, 2), "cam2_vs_taught_deep": cam2,
             "cam1": self.cam1_check(f, "inserted"), "jam_steps": len(jams),
             "effort_peak_max": self.peak_of(tr)}
        reasons = []
        if abs(depth - plan["depth_mm"]) > DEPTH_TOL_MM or dev > 2 * SHORT_MM:
            reasons.append(f"depth {depth:.2f} of {plan['depth_mm']:.2f} mm, TCP {dev:.2f} mm from the deep target")
        if not v["grip_ok"]:
            reasons.append("plug not held at the deep pose")
        if cam2 and cam2["conf"] >= VERIFY_CONF and math.hypot(cam2["dx_px"], cam2["dy_px"]) > VERIFY_PX:
            reasons.append(f"cam2 {math.hypot(cam2['dx_px'], cam2['dy_px']):.0f} px from the taught deep view (conf {cam2['conf']})")
        v["inserted"] = not reasons
        v["reasons"] = reasons
        tr["verify"] = v
        return v

    def compare(self, f, pose):
        import cv2
        from servo import offset as off
        g = self.goal_path(pose)
        if f.get("cam2_bgr") is None or g is None:
            return None
        o = off.estimate_offset(f["cam2_bgr"], cv2.imread(str(g)))
        return {"ref": str(g), "dx_px": round(float(o["dx_px"]), 1), "dy_px": round(float(o["dy_px"]), 1), "rot_deg": round(float(o["rot_deg"]), 2),
                "conf": round(float(o["conf"]), 3)}

    def cam1_check(self, f, what):
        ref = self.refs_dir() / f"{what}_cam1.jpg"
        if not f.get("cam1"):
            return {"compared": False, "reason": "no cam1 frame"}
        if not ref.is_file():
            return {"compared": False, "reason": f"no today's cam1 reference {ref.name} (the teach-run cam1 predates the cam1 move)",
                    "candidate": f.get("cam1")}
        import cv2
        a, b = cv2.imread(f["cam1"], 0), cv2.imread(str(ref), 0)
        if a is None or b is None or a.shape != b.shape:
            return {"compared": False, "reason": "frame size differs"}
        return {"compared": True, "mean_abs_diff": round(float(np.abs(a.astype(float) - b.astype(float)).mean()), 2), "ref": str(ref)}

    def save_cam1_ref(self, f, what):
        if self.dry or not f.get("cam1") or not pathlib.Path(f["cam1"]).is_file():
            return None
        d = self.refs_dir()
        p = d / f"{what}_cam1.jpg"
        if p.is_file():
            return None
        d.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pathlib.Path(f["cam1"]).read_bytes())
        return str(p)

    def refs_dir(self):
        """today's cam1 references at the port (the first verified insert / release writes them; never the teach-run cam1), one folder per
        backend (port_refs/<backend>/; until 2026-12-13 05:40 one shared folder, whose released_cam1.jpg was a sim frame of run 0315)"""
        if self.cfg.get("port_refs"):
            return pathlib.Path(self.cfg["port_refs"])
        import backend
        return C.local_only_root() / "vision" / "port_refs" / backend.name()

    @staticmethod
    def peak_of(tr):
        ps = [x["effort_peak"] for x in tr["steps"] if x.get("effort_peak") and str(x.get("step", "")).startswith("insert")]
        return [round(max(p[i] for p in ps), 3) for i in range(6)] if ps else None

    def release_and_leave(self, plan, tr):
        r = self.r
        rel_move, rel_min = release_params()
        g = r.gripper("release at the deep pose", rel_move)
        rel = {"width_mm": round((g.get("width") or 0) * 1000, 2), "grip_detected": g.get("grip_detected")}
        self.run_steps(plan["up"], tr, "release-up", held=False)
        f, e = r.still(8, f"P{tr['try']}_released")
        rel["cam2_vs_taught_retreat_up"] = self.compare(f, UP)
        rel["cam1"] = self.cam1_check(f, "released")
        ok = (g.get("width") or 0) >= rel_min and not g.get("grip_detected")
        tr["release"] = rel
        self.op("after_release", "proceed" if ok else "abort", rel)
        if not ok:
            raise self.M.HardFail(f"after_release: gripper not open / still detects a part ({rel}): the arm stands above the port")
        rel["cam1_ref_saved"] = self.save_cam1_ref(f, "released")
        # leave as run 5: straight to lin_retreat, then lin_pre_insert, the reverse vias, the hover
        q = self.state()["position"][:6]
        Pu = C.T_from_pose(plan["up"][-1]["target_tcp"])
        Pr = C.T_from_pose(self.T[RETREAT]["tcp_pose"])
        leave, bad = plan_line(self.fk, self.T, q, [(UP, Pu, C.T_from_pose(self.T[UP]["tcp_pose"]), UP), (RETREAT, Pr, Pr, RETREAT)],
                               LEAVE_STEP_MM, LEAVE_STEP_DEG, LEAVE_MM_S, "leave")
        if bad:
            raise self.M.HardFail(f"leave plan rejected at {bad[0]['label']}: {bad[0]['why']} (the arm stands above the port, gripper open)")
        r.clear("leave", pose=DEEP)  # plug released in the port, gripper open, arm at the deep pose
        for st in leave:
            r.move(st["label"], st["q"], st["speed"])
        segs = r.plan_segments(self.state()["position"][:6], self.state()["tcp_pose"],
                               [(PORT_LOOK, self.T[PORT_LOOK]["joints"], self.T[PORT_LOOK]["tcp_pose"])], [self.M.PORT_SPEED["free"]])
        self.at = RETREAT
        for s in segs + self.empty_back:
            r.clear(f"leave -> {s['to']}", pose=self.at)
            r.move(f"leave -> {s['to']}", s["q_target"], s["speed"])
            self.at = s["to"]

    # ---- the stage
    def run(self, grasp_plan, pull):
        r = self.r
        r.stage = "insert"
        self.log(f"  insert stage: look {self.look}, axis {self.axis_mode} ({self.rec['axes']}), tries {self.tries}; {self.prior.summary()} (port)")
        self.carry_out(grasp_plan)
        self.est = self.estimator()
        self.rec["estimator"] = {"goal": self.est.goal_path, "calibrated": self.est.calibrated, "notes": self.est.notes}
        self.net = self.fusion_net()
        total = r.plan_total(self.prior.start_correction(), kind="correction", from_here=False, pose=self.look)["used"]
        if any(abs(v) > 1e-9 for v in total.values()):
            p = r.plan_total(total, kind="correction", pose=self.look)
            r.move("port: to the look pose + port prior", p["q_target"], SPEED_CORRECT, p)
        last_why = None
        for k in range(1, self.tries + 1):
            tr = {"try": k, "looks": [], "corrections": [], "steps": [], "t": time.strftime("%H:%M:%S")}
            self.rec["tries"].append(tr)
            if k == 1 and not self.cfg.get("insert_search"):
                self.ensure_jacobian(tr, total)
                if getattr(self, "port", "unset") == "unset":
                    self.port = self.port_estimator()
                self.ensure_port_jacobian(tr, total)
            done = []
            try:
                try:
                    if self.cfg.get("insert_search"):   # am.25: no camera aim, the taught pose + this try's search offset
                        ox, oy = SEARCH_MM[k - 1]
                        sb = self.cfg.get("insert_search_base")
                        base = dict(self.rec.setdefault("search_base", {**total, **({"dx_mm": total.get("dx_mm", 0.0) + sb[0], "dy_mm": total.get("dy_mm", 0.0) + sb[1]} if sb else {})}))
                        total = {**base, "dx_mm": base.get("dx_mm", 0.0) + ox, "dy_mm": base.get("dy_mm", 0.0) + oy}
                        best = {"tag": f"search {ox:+d},{oy:+d} mm", "axes": {}, "misfit": 0.0, "ready": True}
                        self.log(f"  try {k}: SEARCH offset ({ox:+d}, {oy:+d}) mm -> total {total}")
                    else:
                        total, best = self.aim(tr, total)
                except (BackOut, Abort) as e:
                    if not self.aim_only:
                        raise
                    self.aim_only_failed(tr, e)   # L4: never the put-back from here; carry back held and stop
                tr["total"], tr["best_look"] = total, {kk: best.get(kk) for kk in ("tag", "axes", "misfit", "ready")}
                if self.aim_only:
                    self.finish_aim_only(tr, total, best, grasp_plan)
                    return
                if not best.get("ready"):
                    self.op("before_insert", "back_out", {"axes": best["axes"], "misfit": best["misfit"]})
                    raise BackOut(f"not aligned after the aim: {fmt_axes(best['axes'])}")
                self.cosmos_check(best, tr)   # --fusion only: a Cosmos veto = no insert
                self.load_gate()   # F1: aborts before any transfer step when there is no finite load signal
                self.op("before_insert", "proceed", {"axes": best["axes"], "total": total, "load": self.rec.get("load_signal")})
                plan = self.plan_insert(total)
                tr["plan"] = {"transfer_steps": len(plan["transfer"]), "insert_steps": len(plan["insert"]), "depth_mm": round(plan["depth_mm"], 2),
                              "problems": [b["label"] + ": " + "; ".join(b["why"]) for b in plan["bad"]]}
                if plan["bad"]:
                    self.op("before_insert", "abort", {"plan_problems": tr["plan"]["problems"][:5]})
                    raise Abort(f"insert plan rejected: {tr['plan']['problems'][0]} (no motion sent)")
                r.clear("insert", pose=self.look)
                self.at = self.look
                done += self.run_steps(plan["transfer"], tr, "transfer")
                if self.load_kind and self.baseline is None:   # F1: no finite free-space baseline = no watch = no insert
                    self.op("before_insert", "abort", {"reason": "no finite load baseline from the transfer steps", "load": self.load_kind})
                    raise Abort(f"no finite {self.load_kind} baseline from the transfer steps (no insert step sent)")
                self.ins_plan = plan
                self.ensure_seat_profile()   # fail closed on the cell: no seated profile, no insert step
                done += self.run_steps(plan["insert"], tr, "insert")
                v = self.verify(plan, tr)
                self.op("after_insert", "proceed" if v["inserted"] else "back_out", v)
                if not v["inserted"]:
                    raise BackOut("not inserted: " + "; ".join(v["reasons"]))
                tr["result"] = "inserted"
                self.rec["result"] = f"inserted on try {k}"
                self.release_and_leave(plan, tr)
                tr["result"] = "inserted and released"
                self.learn(total, tr, ok=True)
                self.finish(grasp_plan)
                return
            except BackOut as e:
                last_why = str(e)
                tr["result"] = f"back out: {e}"
                self.log(f"  try {k}: BACK OUT: {e}")
                self.learn(total, tr, ok=False)
                if done:
                    self.back_out(done, tr)
                continue
            except Abort as e:
                tr["result"] = f"abort: {e}"
                self.learn(total, tr, ok=False)
                self.abort(str(e), done, tr, grasp_plan, pull)
                return
        self.op("before_insert", "abort", {"reason": f"{self.tries} tries without a verified insert", "last": last_why})
        self.abort(f"{self.tries} tries without a verified insert (last: {last_why})", [], None, grasp_plan, pull)

    def finish_aim_only(self, tr, total, best, grasp_plan):
        """F8 --insert-aim-only (ladder L4): log the aim (op before_insert aim_only), carry the plug back held to the hover, no insert step,
        no put-back (as --to-port: put it back with --resume putback), no port prior update"""
        r = self.r
        kind, v = load_of(self.state())
        ev = {"axes": best.get("axes"), "misfit": best.get("misfit"), "ready": best.get("ready"), "total": total, "looks": len(tr["looks"]),
              "corrections": len(tr["corrections"]), "jacobian": tr.get("jacobian"), "residual": best.get("residual"),
              "load": {"kind": kind, "unit": LOAD_UNIT.get(kind), "values": [round(x, 3) for x in v] if v else None},
              "note": "--insert-aim-only: NO insert step; carried back held"}
        self.rec["load_signal"] = {**ev["load"], "at_gate": ev["load"]["values"], "note": "aim-only: logged, not gated"}
        self.op("before_insert", "aim_only", ev)
        tr["result"] = f"aim only: ready {best.get('ready')}, misfit {best.get('misfit')}"
        self.rec["result"] = tr["result"]
        tr["learn"] = "aim only: no port prior update"
        r.stage = "to_port"
        self.carry_back(held=True)
        g = r.cell.gripper_state()
        tr["end"] = {"at": C.HOVER, "plug_held": self.M.grip_ok(g), "width_mm": round((g.get("width") or 0) * 1000, 2)}
        if not self.M.grip_ok(g):
            raise self.M.HardFail(f"insert aim-only: the plug is not held back at the hover (width {g.get('width')})")
        self.log(f"  insert aim-only done: {tr['result']}; back at the hover holding the plug; put it back with --resume putback")
        self.finish(grasp_plan)

    def aim_only_failed(self, tr, e):
        """--insert-aim-only and the aim failed (no estimate, a confirmed tilt): carry back held to the hover, no put-back, no failure
        record, HardFail"""
        r = self.r
        tr["result"] = f"aim only: aim failed: {e}"
        self.rec["result"] = tr["result"]
        tr["learn"] = "aim only: nothing recorded"
        self.op("before_insert", "aim_only", {"error": str(e), "looks": len(tr["looks"]), "jacobian": tr.get("jacobian"),
                                              "note": "--insert-aim-only: the aim failed; carried back held, no put-back"})
        r.stage = "to_port"
        self.carry_back(held=True)
        g = r.cell.gripper_state()
        tr["end"] = {"at": C.HOVER, "plug_held": self.M.grip_ok(g), "width_mm": round((g.get("width") or 0) * 1000, 2)}
        raise self.M.HardFail(f"insert aim-only: the aim failed ({e}); carried back to the hover, plug held {tr['end']['plug_held']} "
                              "(put it back with --resume putback)")

    def abort(self, why, done, tr, grasp_plan, pull):
        r = self.r
        self.rec["result"] = f"abort: {why}"
        g = r.cell.gripper_state()
        held = self.M.grip_ok(g)
        if done and tr is not None:
            if not held:
                r.gripper("open (plug lost at the port)", self.M.GRIP_OPEN)
            self.back_out(done, tr, held=held)
        r.stage = "to_port"
        self.carry_back(held=held)
        if not held:
            raise self.M.HardFail(f"insert abort: {why}; the plug is NOT held (it hangs on its fibre at the port, no pick-up there): the arm is at the "
                             "hover, gripper open")
        self.log(f"  insert abort: {why}: plug carried back held: the vision-aligned put-back")
        r.putback_and_finish(grasp_plan, pull)
        self.rec["putback_after_abort"] = True
        raise self.M.HardFail(f"insert abort: {why} (the plug was put back into the holder)")

    def finish(self, grasp_plan):
        r = self.r
        import learnlog
        succ = grasp_plan["target_tcp"]
        r.rec["grasp_tcp"] = succ
        r.rec["total"] = C.correction_between(self.T[C.LOOK]["tcp_pose"], succ)
        r.rec["c1_samples"] = learnlog.look_labels(r.rec["looks"], succ)

    def learn(self, total, tr, ok):
        tr["learn"] = "port prior updated" if ok else "failure logged"
        if self.dry:
            tr["learn"] += " (dry-run: nothing written)"
            return
        if ok:
            self.prior.update_success(total, {"round": self.r.rec.get("round_id"), "try": tr["try"]})
            self.prior.save(self.prior_path)
        else:
            record_failure(self.fail_path, {"round": self.r.rec.get("round_id"), "try": tr["try"], "total": total, "result": tr.get("result")})


# ---------------------------------------------------------------- report lines (rounds.write_round_report)
def report_lines(rec, fmt):
    ins = rec.get("insert")
    if not ins:
        return []
    L = [f"- INSERT stage (KIT-ADR-008 am.14): look pose {ins['look_pose']}, axis {ins['axis_mode']}; taught insert axis vs pull mirror "
         f"{ins['axes']['angle_deg']} deg apart (tool frame {ins['axes']['taught_insert_axis_tool']} vs {ins['axes']['pull_mirror_axis_tool']}), "
         f"taught depth {ins['axes']['taught_depth_mm']} mm; result: {ins.get('result', 'not finished')}"]
    ls = ins.get("load_signal") or {}
    L.append(f"  - load signal: {ls.get('kind') or 'NONE'}" + (f" ({ls.get('unit')})" if ls.get("unit") else "") +
             (f", at the gate {ls.get('at_gate')}" if ls.get("at_gate") else "") + (f"; {ls['note']}" if ls.get("note") else "") +
             ("; --insert-no-load-watch GIVEN" if ins.get("no_load_watch") else "") + ("; --insert-aim-only (no insert step)" if ins.get("aim_only") else ""))
    fu = ins.get("fusion") or {}
    if fu:
        L.append(f"  - FUSION (am.21 add.1): {fu.get('setup') or fu.get('error')}")
        for x in fu.get("looks", []):
            o, n = x["ours"], x["net"]
            L.append(f"    - {x['look']}: ours ({o['dx_mm']:+.2f}, {o['dy_mm']:+.2f}) yaw {o['dyaw_deg']:+.2f} | network "
                     + (f"({n['dx_mm']:+.2f}, {n['dy_mm']:+.2f}, z {n['dz_mm']:+.2f}) yaw {n['dyaw_deg']:+.2f} tilt {n['tilt_deg']} conf {n['conf']}"
                        if n else f"none ({x['net_error']})") + f" -> {x['gate']['decision']}: {x['gate']['reason']}")
    for tr in ins.get("tries", []):
        L.append(f"  - try {tr['try']} ({tr.get('t')}): {tr.get('result', 'not finished')}")
        if tr.get("jacobian"):
            L.append(f"    - Jacobian at {ins['look_pose']}: {tr['jacobian']}")
        for i, lk in enumerate(tr.get("looks", [])):
            if lk.get("axes"):
                L.append(f"    - port look {i}: {fmt_axes(lk['axes'])}; misfit {lk['misfit']}; ready {lk['ready']} at total {fmt(lk['commanded_total'])}")
            else:
                L.append(f"    - port look {i}: no estimate ({lk.get('error')})")
        for c in tr.get("corrections", []):
            L.append(f"    - correction {c['i'] + 1}{' (NETWORK, tilt ' + str(c.get('tilt_deg')) + ' deg)' if c.get('source') == 'network' else ''}: "
                     f"step {fmt(c['step'])}{' (clamped)' if c['clamped'] else ''} -> total {fmt(c['total_after'])}")
        if tr.get("cosmos_pre_insert"):
            L.append(f"    - Cosmos pre-insert: {'VETO' if tr['cosmos_pre_insert']['veto'] else 'no veto'} "
                     f"{tr['cosmos_pre_insert'].get('verdict') or tr['cosmos_pre_insert'].get('note')}")
        if tr.get("plan"):
            L.append(f"    - plan: {tr['plan']['transfer_steps']} transfer + {tr['plan']['insert_steps']} insert steps, depth {tr['plan']['depth_mm']} mm"
                     + (f"; problems {tr['plan']['problems'][:2]}" if tr['plan']['problems'] else ""))
        if tr.get("effort_baseline"):
            L.append(f"    - load baseline (free space, {tr.get('load_signal') or ls.get('kind')}): {tr['effort_baseline']}")
        for st in tr.get("steps", []):
            if str(st.get("step", "")).startswith("insert") or st.get("why") or st.get("error"):
                L.append(f"    - {st['step']}: {st.get('decision', 'error' if st.get('error') else '')} short {st.get('short_mm')} mm, tcp err "
                         f"{st.get('tcp_err_mm')} mm, joint err {st.get('joint_err_deg')} deg, effort peak {st.get('effort_peak')}, cam2 "
                         f"{st.get('cam2')}{' ' + '; '.join(st['why']) if st.get('why') else ''}{' ' + st['error'] if st.get('error') else ''}")
        if tr.get("verify"):
            v = tr["verify"]
            L.append(f"    - verify: inserted {v['inserted']}; depth {v['depth_mm']} / {v['planned_depth_mm']} mm, TCP dev {v['tcp_dev_mm']} mm, grip "
                     f"{v['grip_ok']} ({v['width_mm']} mm), effort peak {v['effort_peak_max']}, cam2 vs taught deep {v['cam2_vs_taught_deep']}, "
                     f"cam1 {v['cam1']}{' ; ' + '; '.join(v['reasons']) if v['reasons'] else ''}")
        if tr.get("tilt_advisory"):
            L.append(f"    - tilt advisory (not confirmed on the next look): {tr['tilt_advisory']}")
        if tr.get("end"):
            L.append(f"    - end: {tr['end']}")
        if tr.get("release"):
            L.append(f"    - release: {tr['release']}")
        L.append(f"    - learn: {tr.get('learn')}")
    return L
