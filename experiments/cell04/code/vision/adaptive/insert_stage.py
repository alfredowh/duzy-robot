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
EFFORT_SOFT, EFFORT_HARD, EFFORT_FLOOR = 2.0, 3.0, 0.3   # ASSUMED: x the free-space per-step peak; floor in Nm
SHORT_MM = 0.5                                          # TCP short of the step target along the motion
DEPTH_TOL_MM = 1.0
CAM2_JUMP_PX, CAM2_MIN_CONF = 8.0, 0.5                  # ASSUMED
VERIFY_PX, VERIFY_CONF = 25.0, 0.5                      # ASSUMED
TILT_MIN_COH = 0.5                                      # ASSUMED: structure-tensor coherence below this = not observable
RELEASE = (0.025, 20.0)
RELEASED_MIN_M = 0.02
SPEED_CORRECT, SPEED_JAC = 0.05, 0.03


class BackOut(Exception):
    """a sign of misalignment or a jam: back out to the look pose and retry"""


class Abort(Exception):
    """stop trying: carry the plug back (held) or leave empty (not held)"""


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


def misfit(axes):
    """largest |value| / limit over the observable axes (<= 1 = ready)"""
    return max([abs(a["value"]) / a["limit"] for a in axes.values() if a["observable"] and a["value"] is not None] or [0.0])


def fmt_axes(axes):
    return ", ".join(f"{k} {'n/a' if a['value'] is None else ('%+.2f' % a['value'])}" + ("" if a["ok"] is None else (" ok" if a["ok"] else " OFF"))
                     for k, a in axes.items())


# ---------------------------------------------------------------- the stage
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
        self.cam2_steps = not self.cfg.get("no_port_cam2_steps")
        self.rec = rnd.rec.setdefault("insert", {"look_pose": self.look, "axis_mode": self.axis_mode, "tries": [], "axes": axes_report(self.T)})
        root = C.adaptive_dir(self.cfg.get("state_dir")) if not self.dry else pathlib.Path(self.cfg.get("jacobian_root") or ".").parent
        self.prior_path = pathlib.Path(self.cfg.get("port_prior") or (root / "prior_port.json"))
        self.fail_path = self.prior_path.parent / "failures_port.jsonl"
        self.prior = Prior.load(self.prior_path)
        self.baseline = None
        self.est = None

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
        back_t = list(reversed(path[:-1])) + [("lift_up_corrected", lift["q_target"], lift["target_tcp"]),
                                              (C.HOVER, self.T[C.HOVER]["joints"], self.T[C.HOVER]["tcp_pose"])]
        back_s = [self.M.PORT_SPEED["approach"]] + [self.M.PORT_SPEED["free"]] * (len(back_t) - 1)
        self.back_plan = r.plan_segments(path[-1][1], path[-1][2], back_t, back_s)
        self.empty_back = self.back_plan   # the same checked segments (lift_up_corrected kept: the w0a -> hover joint path is not checked)
        self.rec["carry"] = {"out": [s["to"] for s in out], "back": [s["to"] for s in self.back_plan]}
        r._grip_bad = 0
        for s in out:
            r.clear(f"to-port -> {s['to']}")
            r.move(f"to-port -> {s['to']}", s["q_target"], s["speed"], watch=r.grip_watch)
            if s["to"].startswith("side_w0"):   # wrist-trade segment: the fibre must not catch on the housing (coordinator, a5d174c)
                f = r.grab(f"r{r.k}_P_carry_{s['to']}")
                self.rec.setdefault("carry_stills", []).append({"after": s["to"], "cam1": f.get("cam1"), "cam2": f.get("cam2")})

    def carry_back(self, held=True):
        r = self.r
        segs = self.back_plan if held else self.empty_back
        r._grip_bad = 0
        for s in segs:
            r.clear(f"back -> {s['to']}")
            r.move(f"back -> {s['to']}", s["q_target"], s["speed"], watch=r.grip_watch if held else None)

    # ---- 2. aim
    def goal_path(self, pose):
        if self.cfg.get("port_goal") and pose == self.look:
            return pathlib.Path(self.cfg["port_goal"])
        from servo import goals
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
            res = estimators.residual(ans, desired, self.est.ref)
            tilt = plug_tilt(f["cam2_bgr"], getattr(r, "s1_cam2", None))
        ready, axes = axis_check(res, tilt)
        lk.update(estimate=ans, residual=res, tilt=tilt, axes=axes, ready=ready, misfit=round(misfit(axes), 3))
        return lk

    def aim(self, tr, total):
        """the look loop at the port look pose; returns (total at the best look, best look)"""
        r = self.r
        desired = self.prior.start_correction()
        best, prev, n, grabs = None, None, 0, 0
        while True:
            lk = self.look_once(f"r{r.k}_P{tr['try']}_look{n}", desired)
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
            if lk["ready"]:
                break
            if not lk["axes"]["tilt_deg"]["ok"] in (None, True):
                self.op("before_insert", "abort", {"reason": "plug tilted in the fingers", "axes": lk["axes"]})
                raise Abort(f"plug tilt {lk['axes']['tilt_deg']['value']} deg > {ALIGN['tilt_deg']} deg (no rotation fix about that axis: put it back)")
            if prev is not None and lk["misfit"] >= prev["misfit"] - 0.05:
                self.log(f"  port aim: no improvement ({prev['misfit']:.2f} -> {lk['misfit']:.2f}): keep the best")
                break
            if n >= MAX_AIM_STEPS:
                break
            new, step, hit = correct.step_toward(total, lk["residual"])
            p = r.plan_total(new, kind="correction", pose=self.look)
            tr["corrections"].append({"i": n, "residual": lk["residual"], "step": step, "clamped": hit, "total_after": p["used"]})
            self.op("before_insert", "correct", {"look": n, "axes": lk["axes"], "step": step})
            r.move(f"port correction {n + 1}", p["q_target"], SPEED_CORRECT, p)
            total, prev, n = p["used"], lk, n + 1
        btot, blk = best
        if btot != total:
            p = r.plan_total(btot, kind="correction", pose=self.look)
            r.move("port: back to the best look", p["q_target"], SPEED_CORRECT, p)
            total = p["used"]
        return total, blk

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

    # ---- 3. insert path
    def plan_insert(self, total):
        r = self.r
        p_look = r.plan_total(total, kind="correction", from_here=False, pose=self.look)
        Tl = C.T_from_pose(self.T[self.look]["tcp_pose"])
        L = C.T_from_pose(p_look["target_tcp"]) @ C.inv(Tl)
        yaw = p_look["used"]["dyaw_deg"]
        q0 = self.state()["position"][:6]

        def wp(name):
            return (name, corrected(self.T, name, L, yaw), C.T_from_pose(self.T[name]["tcp_pose"]), name)
        start = (self.look, C.T_from_pose(p_look["target_tcp"]), Tl, self.look)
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
        plan = {"L": L, "yaw": yaw, "look_target": p_look["target_tcp"], "transfer": t_steps, "insert": i_steps, "up": u_steps,
                "entry_tcp": C.pose_from_T(e[1]), "deep_tcp": C.pose_from_T(ins_wps[-1][1]), "depth_mm": depth_mm,
                "axis": [float(v) for v in (ins_wps[-1][1][:3, 3] - e[1][:3, 3]) / max(depth_mm / 1000, 1e-9)], "bad": bad1 + bad2 + bad3}
        self.log(f"  insert plan: transfer {len(t_steps)} steps, insert {len(i_steps)} steps ({self.axis_mode} axis, depth {depth_mm:.1f} mm), "
                 f"release-up {len(u_steps)} steps; problems {len(plan['bad'])}")
        return plan

    def effort_of(self, s):
        e = s.get("effort") or s.get("current")
        return [float(v) for v in e[:6]] if isinstance(e, (list, tuple)) and len(e) >= 6 else None

    def hard_watch(self, e0, held=True):
        lim = None if self.baseline is None else [EFFORT_HARD * b for b in self.baseline]

        def w():
            if held:
                why = self.r.grip_watch()
                if why:
                    return why
            if lim is None or e0 is None:
                return None
            e = self.effort_of(self.state())
            if e is None:
                return None
            d = [abs(a - b) for a, b in zip(e, e0)]
            hit = [i for i, (v, m) in enumerate(zip(d, lim)) if v > m]
            return (f"effort spike on J{','.join(str(i + 1) for i in hit)}: {[round(v, 2) for v in d]} Nm > {EFFORT_HARD} x baseline "
                    f"{[round(b, 2) for b in self.baseline]}") if hit else None
        return w

    def run_steps(self, steps, tr, phase, held=True):
        """execute planned steps; the insert phase checks after each step and raises BackOut / Abort. -> list of executed steps"""
        r, done = self.r, []
        r._grip_bad = 0
        prev_off = None
        for st in steps:
            s0 = self.state()
            e0 = self.effort_of(s0)
            trace = []
            ev = {"step": st["label"], "speed": round(st["speed"], 4)}
            try:
                res = r.move(st["label"], st["q"], st["speed"], watch=self.hard_watch(e0, held), trace=trace)
            except self.M.HardFail as e:
                s = self.state()
                ev.update(error=str(e), mode=s.get("mode"))
                tr["steps"].append(ev)
                if s.get("mode") != "ready" or "STOP" in str(e) or "effort spike" in str(e) or "grip lost" in str(e):
                    self.op("insert_step", "abort", {**ev, "anomaly": True})
                    raise
                self.op("insert_step", "back_out", ev)
                raise BackOut(f"{st['label']}: {e}")
            done.append(st)
            s = self.state()
            tcp = np.array(s["tcp_pose"][:3])
            tgt = np.array(st["target_tcp"][:3])
            short = float(np.dot(tgt - tcp, np.array(st["axis"]))) * 1000
            peaks = None
            es = [self.effort_of(x) for x in trace if self.effort_of(x)]
            if es and e0:
                peaks = [max(abs(e[i] - e0[i]) for e in es) for i in range(6)]
            ev.update(tcp_err_mm=round(float(np.linalg.norm(tgt - tcp)) * 1000, 3), short_mm=round(short, 3),
                      joint_err_deg=round(res.get("joint_err_deg") or 0.0, 4), effort_peak=[round(v, 3) for v in peaks] if peaks else None)
            if phase == "transfer":
                if peaks:
                    tr.setdefault("_free_peaks", []).append(peaks)
                tr["steps"].append(ev)
                continue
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
            P = np.array(tr["_free_peaks"])
            self.baseline = [max(EFFORT_FLOOR, float(v)) for v in P.max(axis=0)]
            tr["effort_baseline"] = [round(v, 3) for v in self.baseline]
            self.log(f"  free-space effort baseline (per-step peak, floor {EFFORT_FLOOR} Nm): {tr['effort_baseline']}")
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
        depth = float(np.dot(tcp - entry, np.array(plan["axis"]))) * 1000
        dev = float(np.linalg.norm(tcp - np.array(plan["deep_tcp"][:3]))) * 1000
        g = r.cell.gripper_state()
        f, e = r.still(7, f"P{tr['try']}_inserted")
        cam2 = self.compare(f, DEEP)
        jams = [x for x in tr["steps"] if x.get("why")]
        v = {"depth_mm": round(depth, 2), "planned_depth_mm": round(plan["depth_mm"], 2), "tcp_dev_mm": round(dev, 3),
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
        """today's cam1 references at the port (the first verified insert / release writes them; never the teach-run cam1)"""
        return pathlib.Path(self.cfg.get("port_refs") or (C.local_only_root() / "vision" / "port_refs"))

    @staticmethod
    def peak_of(tr):
        ps = [x["effort_peak"] for x in tr["steps"] if x.get("effort_peak") and str(x.get("step", "")).startswith("insert")]
        return [round(max(p[i] for p in ps), 3) for i in range(6)] if ps else None

    def release_and_leave(self, plan, tr):
        r = self.r
        g = r.gripper("release at the deep pose", RELEASE)
        rel = {"width_mm": round((g.get("width") or 0) * 1000, 2), "grip_detected": g.get("grip_detected")}
        self.run_steps(plan["up"], tr, "release-up", held=False)
        f, e = r.still(8, f"P{tr['try']}_released")
        rel["cam2_vs_taught_retreat_up"] = self.compare(f, UP)
        rel["cam1"] = self.cam1_check(f, "released")
        ok = (g.get("width") or 0) >= RELEASED_MIN_M and not g.get("grip_detected")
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
        r.clear("leave")
        for st in leave:
            r.move(st["label"], st["q"], st["speed"])
        segs = r.plan_segments(self.state()["position"][:6], self.state()["tcp_pose"],
                               [(PORT_LOOK, self.T[PORT_LOOK]["joints"], self.T[PORT_LOOK]["tcp_pose"])], [self.M.PORT_SPEED["free"]])
        for s in segs + self.empty_back:
            r.clear(f"leave -> {s['to']}")
            r.move(f"leave -> {s['to']}", s["q_target"], s["speed"])

    # ---- the stage
    def run(self, grasp_plan, pull):
        r = self.r
        r.stage = "insert"
        self.log(f"  insert stage: look {self.look}, axis {self.axis_mode} ({self.rec['axes']}), tries {self.tries}; {self.prior.summary()} (port)")
        self.carry_out(grasp_plan)
        self.est = self.estimator()
        self.rec["estimator"] = {"goal": self.est.goal_path, "calibrated": self.est.calibrated, "notes": self.est.notes}
        total = r.plan_total(self.prior.start_correction(), kind="correction", from_here=False, pose=self.look)["used"]
        if any(abs(v) > 1e-9 for v in total.values()):
            p = r.plan_total(total, kind="correction", pose=self.look)
            r.move("port: to the look pose + port prior", p["q_target"], SPEED_CORRECT, p)
        last_why = None
        for k in range(1, self.tries + 1):
            tr = {"try": k, "looks": [], "corrections": [], "steps": [], "t": time.strftime("%H:%M:%S")}
            self.rec["tries"].append(tr)
            if k == 1:
                self.ensure_jacobian(tr, total)
            done = []
            try:
                total, best = self.aim(tr, total)
                tr["total"], tr["best_look"] = total, {kk: best.get(kk) for kk in ("tag", "axes", "misfit", "ready")}
                if not best.get("ready"):
                    self.op("before_insert", "back_out", {"axes": best["axes"], "misfit": best["misfit"]})
                    raise BackOut(f"not aligned after the aim: {fmt_axes(best['axes'])}")
                self.op("before_insert", "proceed", {"axes": best["axes"], "total": total})
                plan = self.plan_insert(total)
                tr["plan"] = {"transfer_steps": len(plan["transfer"]), "insert_steps": len(plan["insert"]), "depth_mm": round(plan["depth_mm"], 2),
                              "problems": [b["label"] + ": " + "; ".join(b["why"]) for b in plan["bad"]]}
                if plan["bad"]:
                    self.op("before_insert", "abort", {"plan_problems": tr["plan"]["problems"][:5]})
                    raise Abort(f"insert plan rejected: {tr['plan']['problems'][0]} (no motion sent)")
                r.clear("insert")
                done += self.run_steps(plan["transfer"], tr, "transfer")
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
            L.append(f"    - correction {c['i'] + 1}: step {fmt(c['step'])}{' (clamped)' if c['clamped'] else ''} -> total {fmt(c['total_after'])}")
        if tr.get("plan"):
            L.append(f"    - plan: {tr['plan']['transfer_steps']} transfer + {tr['plan']['insert_steps']} insert steps, depth {tr['plan']['depth_mm']} mm"
                     + (f"; problems {tr['plan']['problems'][:2]}" if tr['plan']['problems'] else ""))
        if tr.get("effort_baseline"):
            L.append(f"    - effort baseline (free space, Nm): {tr['effort_baseline']}")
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
        if tr.get("release"):
            L.append(f"    - release: {tr['release']}")
        L.append(f"    - learn: {tr.get('learn')}")
    return L
