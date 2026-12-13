"""Joint targets for small tool-frame corrections around a taught pose (KIT-ADR-008 am.6 item 2).

A vertical move_l from grasp1 crossed J5 = 0 (wrist singularity) and the controller aborted it (2026-12-13 00:22), so a correction near
approach1 is a small move_j to joints computed from the differential FK, never a move_l.

    plan = joint_delta_for_tool_delta(q_taught, dx, dy, dz, dyaw, tcp_taught=..., tcp_current=...)
    plan["q_target"], plan["pred_err_mm"], plan["pred_err_deg"], plan["guard"] (guard.GuardResult), plan["ok"], plan["reasons"]

Method: the FK (code/sim/world/world.py, World.fk_tcp) is 1-11 mm off in ABSOLUTE terms, so it is used only RELATIVELY: the wanted motion is
the relative transform D* = tool_delta(dx, dy, dz, dyaw) (translation in the taught tool frame, rotation about tool z). The joints are found by
damped least squares on the 6x6 numeric tool-frame Jacobian (units mm and deg, so one mm weighs like one deg) followed by Newton refinement on
the FK itself; the result is accepted when the FK-predicted relative motion inv(FK(q_taught)) @ FK(q_target) matches D* within 0.2 mm and
0.2 deg. At approach1 J5 is about -2 deg: J4 and J6 are almost collinear (smallest singular value 0.023). Holding the orientation while
translating along tool x then costs J4 / J6 counter-rotation (measured: 1 mm tool x = J4 +0.67 deg, J6 -0.56 deg), so no joint may move more than
2 deg + |yaw| + 0.75 deg per mm of translation; a larger joint change (J4 / J6 spinning against each other, which the TCP-only guard would not
see) rejects the plan.

Clamps: the TOTAL delta from the taught pose is cut to 8 mm (translation, vector norm) and 6 deg (yaw); a STEP (step_toward) to 3 mm and 3 deg.
The guard (code/vision/guard.py, KIT-ADR-012) sees the REAL tcp poses, never an absolute FK pose: target = geometry.displace(taught tcp_pose,
delta) (cell frame), nominal = the taught tcp_pose, current = the tcp_pose now; kind "correction" (30 mm / 10 deg) or "offset" for the
Jacobian test moves.

transfer_plan() carries the same correction to another taught pose (pull_out, lift_up, the put-back), solved around that pose's own taught
joints: the POSITION follows the base-frame displacement L = T(target grasp) @ inv(T(taught grasp)) of the grasp (the taught path moved
rigidly with the plug), the ROTATION is the grasp correction's yaw about the pose's own tool z. An exact rigid rotation at lift_up (its
orientation differs from the grasp) needed J4 +15 deg / J6 -13 deg for a 2 deg yaw near the wrist singularity; the yaw about the own tool z is
J6 alone. At pull_out (orientation as the grasp within 1 deg) both are the same to < 0.1 mm.
"""
from __future__ import annotations

import math

import numpy as np

from common import (T_from_pose, compose, delta_dict, delta_of_T, delta_vec, inv, pose_from_T, rotvec, tool_delta_T)  # noqa: F401
import guard

MAX_STEP_MM, MAX_STEP_DEG = 3.0, 3.0
MAX_TOTAL_MM, MAX_TOTAL_DEG = 8.0, 6.0
PRED_TOL_MM, PRED_TOL_DEG = 0.2, 0.2
JOINT_SLACK_DEG = 2.0
JOINT_DEG_PER_MM = 0.75
DAMPING = 1.0  # in mm (or deg) per rad: directions with a singular value below about this are damped
NEWTON_ITERS = 6

_FK = None


def default_fk():
    """World.fk_tcp of cell04_world.yaml (needs scipy + yaml: ~/venvs/sim or ~/venvs/ml)"""
    global _FK
    if _FK is None:
        from world import World
        w = World.load()
        _FK = w.fk_tcp
    return _FK


def twist(D):
    """relative transform -> [mm, mm, mm, deg, deg, deg] (translation, rotation vector)"""
    return np.r_[D[:3, 3] * 1000.0, np.degrees(rotvec(D[:3, :3]))]


def tool_jacobian(fk, q, h=1e-6):
    """6x6: d twist(inv(FK(q)) @ FK(q + dq)) / d dq, in mm/rad and deg/rad, central differences"""
    q = np.asarray(q, float)
    T0i = inv(fk(q))
    J = np.zeros((6, 6))
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = h
        J[:, i] = (twist(T0i @ fk(q + dq)) - twist(T0i @ fk(q - dq))) / (2 * h)
    return J


def dls(J, e, lam=DAMPING):
    return J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(J.shape[0]), e)


def solve_relative(fk, q_ref, D_star, iters=NEWTON_ITERS, lam=DAMPING):
    """joints q with inv(FK(q_ref)) @ FK(q) ~ D_star. Returns (q, err_mm, err_deg, sigma_min)."""
    q_ref = np.asarray(q_ref, float)
    T_ref = fk(q_ref)
    q = q_ref.copy()
    J0 = tool_jacobian(fk, q_ref)
    sig = float(np.linalg.svd(J0, compute_uv=False)[-1])
    for _ in range(iters):
        D = inv(T_ref) @ fk(q)
        E = inv(D) @ D_star  # remaining motion, in the frame reached so far
        e = twist(E)
        if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-4:
            break
        q = q + dls(tool_jacobian(fk, q), e, lam)
    D = inv(T_ref) @ fk(q)
    E = inv(D) @ D_star
    return q, float(np.linalg.norm(E[:3, 3]) * 1000.0), float(math.degrees(np.linalg.norm(rotvec(E[:3, :3])))), sig


def clamp_total(d, max_mm=MAX_TOTAL_MM, max_deg=MAX_TOTAL_DEG):
    """(clamped delta dict, clamped?) translation scaled to max_mm (direction kept), yaw cut to max_deg"""
    v = delta_vec(d)
    t = np.array(v[:3])
    n = float(np.linalg.norm(t))
    hit = False
    if n > max_mm:
        t, hit = t * (max_mm / n), True
    y = v[3]
    if abs(y) > max_deg:
        y, hit = math.copysign(max_deg, y), True
    return delta_dict([*t, y]), hit


def clamp_step(d, max_mm=MAX_STEP_MM, max_deg=MAX_STEP_DEG):
    return clamp_total(d, max_mm, max_deg)


def step_toward(total, residual, max_mm=MAX_STEP_MM, max_deg=MAX_STEP_DEG):
    """the next total after one clamped step along the residual (both tool-frame deltas). Returns (new total, step, step clamped?)"""
    step, hit = clamp_step(residual, max_mm, max_deg)
    return compose(total, step), step, hit


def _guard(target, nominal, current, kind, quality=None, min_quality=None):
    return guard.check_target(target, nominal, kind, quality=quality, min_quality=min_quality, current_pose=current)


def joint_delta_for_tool_delta(q_taught, dx=0.0, dy=0.0, dz=0.0, dyaw=0.0, *, tcp_taught=None, tcp_current=None, kind="correction",
                               fk=None, quality=None, min_quality=None, clamp=True):
    """Joints for the TOTAL tool-frame delta (dx, dy, dz mm, dyaw deg) from the taught pose (q_taught, tcp_taught).
    -> dict(q_target, dq_deg, request, clamped, pred_err_mm, pred_err_deg, sigma_min, target_tcp, guard, ok, reasons)"""
    fk = fk or default_fk()
    req = {"dx_mm": dx, "dy_mm": dy, "dz_mm": dz, "dyaw_deg": dyaw}
    use, hit = clamp_total(req) if clamp else (dict(req), False)
    D_star = tool_delta_T(**use)
    q, e_mm, e_deg, sig = solve_relative(fk, q_taught, D_star)
    return _finish(q_taught, q, D_star, use, req, hit, e_mm, e_deg, sig, tcp_taught, tcp_current, kind, quality, min_quality,
                   yaw_deg=abs(use["dyaw_deg"]))


def transfer_plan(q_pose, tcp_pose_taught, L_base, yaw_deg, *, tcp_current=None, fk=None, kind="correction"):
    """carry the grasp correction to another taught pose: position moved by the base-frame displacement L_base (4x4, cell tcp poses of the
    grasp: T(target) @ inv(T(taught))), rotation = yaw_deg about this pose's own tool z. Same result dict."""
    fk = fk or default_fk()
    T_p = T_from_pose(tcp_pose_taught)
    p_new = (L_base @ np.r_[T_p[:3, 3], 1.0])[:3]
    d_tool = T_p[:3, :3].T @ (p_new - T_p[:3, 3]) * 1000.0
    use = {"dx_mm": float(d_tool[0]), "dy_mm": float(d_tool[1]), "dz_mm": float(d_tool[2]), "dyaw_deg": float(yaw_deg)}
    D_star = tool_delta_T(**use)
    q, e_mm, e_deg, sig = solve_relative(fk, q_pose, D_star)
    return _finish(q_pose, q, D_star, use, use, False, e_mm, e_deg, sig, tcp_pose_taught, tcp_current, kind, None, None,
                   yaw_deg=abs(yaw_deg))


def _finish(q_ref, q, D_star, use, req, hit, e_mm, e_deg, sig, tcp_taught, tcp_current, kind, quality, min_quality, yaw_deg):
    dq = np.degrees(np.asarray(q, float) - np.asarray(q_ref, float))
    reasons = []
    if not (e_mm <= PRED_TOL_MM and e_deg <= PRED_TOL_DEG):
        reasons.append(f"FK prediction off the request by {e_mm:.3f} mm / {e_deg:.3f} deg (limit {PRED_TOL_MM} mm / {PRED_TOL_DEG} deg)")
    lim = JOINT_SLACK_DEG + yaw_deg + JOINT_DEG_PER_MM * math.sqrt(use["dx_mm"] ** 2 + use["dy_mm"] ** 2 + use["dz_mm"] ** 2)
    if float(np.abs(dq).max()) > lim:
        reasons.append(f"joint J{int(np.abs(dq).argmax()) + 1} moves {float(np.abs(dq).max()):.2f} deg > {lim:.2f} deg (wrist singularity guard)")
    target_tcp, g = None, None
    if tcp_taught is not None:
        target_tcp = pose_from_T(T_from_pose(tcp_taught) @ D_star)
        g = _guard(target_tcp, list(tcp_taught), tcp_current, kind, quality, min_quality)
        if not g.ok:
            reasons += ["guard: " + r for r in g.reasons]
    else:
        reasons.append("no taught tcp pose: the guard cannot check the target")
    return {"q_target": [float(v) for v in q], "dq_deg": [float(v) for v in dq], "request": req, "used": use, "clamped": hit,
            "pred_err_mm": e_mm, "pred_err_deg": e_deg, "sigma_min": sig, "target_tcp": target_tcp, "guard": g,
            "ok": not reasons, "reasons": reasons}


def base_displacement(tcp_from, tcp_to):
    """4x4 L with T(tcp_to) = L @ T(tcp_from)"""
    return T_from_pose(tcp_to) @ inv(T_from_pose(tcp_from))


def describe(name, plan):
    """one line for the log / dry-run"""
    g = plan["guard"]
    u = plan["used"]
    t = plan["target_tcp"]
    return (f"{name}: delta ({u['dx_mm']:+.2f}, {u['dy_mm']:+.2f}, {u['dz_mm']:+.2f}) mm yaw {u['dyaw_deg']:+.2f} deg"
            f"{' CLAMPED' if plan['clamped'] else ''}; dq deg [{', '.join('%+.3f' % v for v in plan['dq_deg'])}]; "
            f"FK pred err {plan['pred_err_mm']:.3f} mm {plan['pred_err_deg']:.3f} deg; target tcp "
            f"({', '.join('%.1f' % (v * 1000) for v in t[:3]) if t else '-'}) mm; guard {'OK' if g and g.ok else 'REJECT'}"
            f"{(' ' + str(g.details.get('nominal_mm')) + ' mm from nominal') if g else ''}"
            f"{'' if plan['ok'] else ' -> NOT OK: ' + '; '.join(plan['reasons'])}")
