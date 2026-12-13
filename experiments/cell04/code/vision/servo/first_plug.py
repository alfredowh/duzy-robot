#!/usr/bin/env python3
"""ONE supervised live pass on cell 04: approach the first plug with a cam2 goal-image correction, grasp it, pull it out, stop holding it
(KIT-ADR-008 amendment 1, guarded by KIT-ADR-012). Never opens the gripper at the end, never goes on to insert.

    export CELL_TOKEN=<team token>
    ~/venvs/cell/bin/python code/vision/servo/first_plug.py                 # DRY RUN (default): plan + guard results, replay --dry-run, NO cell call
    ~/venvs/cell/bin/python code/vision/servo/first_plug.py --live [--recover] [--jacobian FILE] [--accept-residual-mm 2]

Someone at the E-stop. One typed "go" before the first motion. Steps (programs/pullplace-reference, run 5 stages, the plug is held at the end):
  0 preflight  mode ready (--recover: recover() + enable(True) once), TCP finite, cam1 + cam2 -> images/00_preflight_*
  1 safe lift  TCP z < 0.10 m: move_l straight up to z 0.15 m at 0.01 m/s. Only the TARGET is box-checked: a start below the z floor is allowed
               when x, y are inside the box, the move is vertical (same x, y, orientation) and at most 0.25 m. Otherwise: refuse, no motion
               (bring the arm into the work area by freedrive).
  2 approach   replay.py --to-pose approach1 --no-cell-record --yes + the proven settings
  3 look       cam2 vs the run 5 goal frame of approach1; conf < 0.4 -> abort
  4 jacobian   four +-2 mm test moves along tool x / y from the taught approach1 pose (or --jacobian FILE); degenerate fit -> abort
  5 correction at most 3 iterations, 3 mm per step, 10 mm cumulative; residual < 0.5 mm done; <= 2 mm only with --accept-residual-mm
  6 grasp      gripper_move(0.0, 40), width 10-14 mm + grip_detected; then pull_out and lift_up (taught + the SAME base-frame delta) at 0.01 m/s
Every move_l of this script goes through guard.guarded_move_l and is monitored at ~10 Hz in a thread: a joint outside [min, max] of (start joints,
taught target joints) by more than 3 deg, a TCP more than 20 mm from the straight segment, or mode leaving "ready" -> cell.stop() at once, abort.
(The safe lift has no taught target joints: its joint envelope is start +-35 deg, the TCP-line and mode checks stay.)
Ctrl-C / any exception -> stop(), lock dropped, record_stop(outcome="failure").
Motion lock: local-only/vision/motion.lock. Run folder: <runs>/<date>-NN-firstplug-run5/ (images/, log.jsonl, report.md) + one runs/RUNS.md line.
Exit codes: 0 done and holding the plug, 1 abort after motion, 3 not ready / refused before motion.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
TASK = HERE.parents[2]
TOOLS = TASK / "code" / "cell" / "tools"
sys.path.insert(0, str(VISION))
sys.path.insert(0, str(TOOLS))

import guard  # noqa: E402  (KIT-ADR-012)
from servo import goals, jacobian, stage_servo  # noqa: E402
from servo import offset as offmod  # noqa: E402

REPLAY = TOOLS / "replay.py"
REPLAY_ARGS = ["--speed", "0.15", "--lin-speed", "0.01", "--force-limit", "1000000", "--force-jump", "0"]
PROGRAM = "pullplace-reference"
PROGRAM_REL = "programs/pullplace-reference"
LOOK_POSE, PULL_POSE, LIFT_POSE = "approach1", "pull_out", "lift_up"
TASK_TEXT = "c02 first plug: cam2-corrected approach, grasp, pull-out (run 5 stages)"
LIFT_MIN_Z, LIFT_TARGET_Z, LIFT_MAX_M = 0.10, 0.15, 0.25
LIFT_SPEED = MOVE_SPEED = 0.01
JAC_SPEED = 0.005
# ENV_LIFT_DEG: a 181 mm straight lift at (416, 124) moved J2 by 38 deg (2026-12-12 22:07); the TCP-line check (TCP_DEV_M) guards straight moves
ENV_TOL_DEG, ENV_LIFT_DEG, TCP_DEV_M = 3.0, 60.0, 0.02
JAC_STEP_MM, JAC_MAX_COND, JAC_PX_RANGE = 2.0, 20.0, (0.5, 20.0)
CUM_CLAMP_MM, MAX_ITERS, ACCEPT_MAX_MM, MIN_STEP_MM = 10.0, 3, 2.0, 0.05
GRIP_MIN_M, GRIP_MAX_M = 0.010, 0.014
GRIP_CLOSE = (0.0, 40.0)
GRIP_OPEN = (0.1, 20.0)  # gripper_open() fails at full stroke
LOCK_NAME = "motion.lock"


class Refused(Exception):
    """refused before any motion"""


class Abort(Exception):
    """stop the pass (the arm is stopped when it was moving)"""


# ----- pure helpers (tested offline)
def lift_precheck(tcp):
    """True when a safe lift is needed (z < 0.10 m), False when not; raises Refused when the arm is outside the work area.
    Only the target of the lift is box-checked: a start below the z floor is fine when x, y are inside the box and the vertical lift is <= 0.25 m."""
    if not guard._finite_pose(tcp):
        raise Refused("the TCP pose is not finite (NaN): the arm state is not usable")
    x, y, z = tcp[:3]
    bx, by = guard.WORKSPACE_BOX["x"], guard.WORKSPACE_BOX["y"]
    xy_in = bx[0] <= x <= bx[1] and by[0] <= y <= by[1]
    help_ = "bring the arm into the work area by freedrive, then run again (no motion was made)"
    if z < LIFT_MIN_Z:
        if not xy_in:
            raise Refused(f"TCP ({x * 1000:.0f}, {y * 1000:.0f}, {z * 1000:.0f}) mm: x/y outside the workspace box, a lift is not allowed: {help_}")
        if LIFT_TARGET_Z - z > LIFT_MAX_M:
            raise Refused(f"TCP z {z * 1000:.0f} mm: the lift to {LIFT_TARGET_Z * 1000:.0f} mm would be {(LIFT_TARGET_Z - z) * 1000:.0f} mm "
                          f"(limit {LIFT_MAX_M * 1000:.0f} mm): {help_}")
        return True
    if not guard.in_box(tcp):
        raise Refused(f"TCP ({x * 1000:.0f}, {y * 1000:.0f}, {z * 1000:.0f}) mm is outside the workspace box: {help_}")
    return False


def grip_ok(g):
    """held plug: grip_detected (or holding) and a width of 10-14 mm"""
    if not g:
        return False
    w = g.get("width")
    det = g.get("grip_detected", g.get("holding"))
    return bool(det) and isinstance(w, (int, float)) and math.isfinite(w) and GRIP_MIN_M <= w <= GRIP_MAX_M


def check_fit(fit):
    """None when the Jacobian fit is usable, else the reason (condition number > 20, px/mm outside 0.5-20, no inverse)"""
    if not fit or fit.get("Jinv") is None:
        return "no inverse Jacobian"
    if not (fit["cond"] <= JAC_MAX_COND):
        return f"condition number {fit['cond']:.1f} > {JAC_MAX_COND:g}"
    for k in ("px_per_mm_x", "px_per_mm_y"):
        if not (JAC_PX_RANGE[0] <= fit[k] <= JAC_PX_RANGE[1]):
            return f"{k} {fit[k]:.2f} outside {JAC_PX_RANGE[0]}-{JAC_PX_RANGE[1]} px/mm"
    return None


def correction_target(tcp, taught_tcp, dx_mm, dy_mm, cum_mm=CUM_CLAMP_MM):
    """(target pose, step mm): the tool-frame step (dx, dy) from the current tcp, orientation kept, cut back so that the target stays within
    cum_mm of the taught pose (base frame, Euclidean)"""
    tgt = jacobian.tool_to_base(tcp, (dx_mm, dy_mm))
    d = np.array(tgt[:3]) - np.array(taught_tcp[:3])
    n = float(np.linalg.norm(d)) * 1000.0
    if n > cum_mm:
        d = d * (cum_mm / n)
        tgt = [float(v) for v in np.array(taught_tcp[:3]) + d] + list(tgt[3:])
    return tgt, math.dist(tgt[:3], tcp[:3]) * 1000.0


def accept_residual(resid_mm, accept_mm):
    """after the last iteration: True when the residual may be carried into the grasp (< 0.5 mm never reaches here)"""
    return accept_mm is not None and resid_mm <= min(accept_mm, ACCEPT_MAX_MM)


def segment_dist(p, a, b):
    p, a, b = (np.array(v[:3], float) for v in (p, a, b))
    ab = b - a
    n = float(ab @ ab)
    t = 0.0 if n < 1e-12 else min(1.0, max(0.0, float((p - a) @ ab) / n))
    return float(np.linalg.norm(p - (a + t * ab)))


def lock_path():
    return jacobian.local_only_root() / "vision" / LOCK_NAME


class _AsyncMover:
    """handed to guard.guarded_move_l in place of the cell: move_l starts the real move in a thread and returns at once, so that the
    caller can monitor it. A guard reject never calls it (no thread, no move)."""

    def __init__(self, cell):
        self.cell, self.thread, self.box, self.sent = cell, None, {}, None

    def move_l(self, pose, speed):
        self.sent = (list(pose), speed)

        def work():
            try:
                self.box["reply"] = self.cell.move_l(list(pose), speed)
            except BaseException as e:  # noqa: BLE001 - reported by the monitor
                self.box["error"] = e

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()


def run_replay(cmd, env, log_path, echo=print):
    """run replay.py, echo every line, keep it in log_path; returns rc. Ctrl-C reaches the child too (it sends stop())."""
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                lf.write(line)
                echo("    | " + line.rstrip("\n"))
            p.wait()
        except KeyboardInterrupt:
            p.wait()
            raise
        finally:
            p.stdout.close()
    return p.returncode


# ----- the pass
class FirstPlug:
    def __init__(self, args, cell=None, out=None, log=print, ask=input, runner=run_replay, goal_loader=None, sleep=time.sleep,
                 clock=time.monotonic, poll_s=0.1, settle_s=0.5, runs_md=None, lock_file=None, jac_root=None):
        self.a, self.cell, self.out, self.log0, self.ask, self.runner = args, cell, pathlib.Path(out) if out else None, log, ask, runner
        self.goal_loader = goal_loader or (lambda: goals.load_goal(PROGRAM, "grasp"))
        self.sleep, self.clock, self.poll_s, self.settle_s = sleep, clock, poll_s, settle_s
        self.runs_md, self.lock_file, self.jac_root = runs_md, lock_file, jac_root
        self.program_dir = goals.program_dir(PROGRAM)
        self.kp = goals.load_key_poses(PROGRAM)
        self.taught = {n: goals.pose_item(self.kp, n) for n in (LOOK_POSE, PULL_POSE, LIFT_POSE)}
        self.moved = False
        self.recording = False
        self.steps, self.images, self.offsets, self.widths = [], [], [], []
        self.J = self.delta_mm = self.fail = self.t0 = None
        self.goal = self.look_img = None
        self.guard_report = (self.out / "guard-rejects.jsonl") if self.out else None

    # --- logging
    def log(self, msg):
        self.log0(msg)
        self.event("log", msg=msg)

    def event(self, kind, **kw):
        if self.out is None or not self.out.is_dir():
            return
        rec = {"t": datetime.datetime.now().isoformat(timespec="milliseconds"), "kind": kind, **kw}
        with open(self.out / "log.jsonl", "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def do(self, name, fn):
        t = self.clock()
        try:
            r = fn()
        except BaseException as e:
            self.steps.append({"step": name, "t_s": round(self.clock() - t, 1), "result": "FAILED", "detail": f"{type(e).__name__}: {e}"})
            raise
        self.steps.append({"step": name, "t_s": round(self.clock() - t, 1), "result": "ok", "detail": r or ""})
        self.log(f"== {name}: ok" + (f" ({r})" if r else ""))
        return r

    # --- motion
    def stop_hard(self):
        try:
            self.log(f"STOP: {self.cell.stop()}")
        except Exception as e:  # noqa: BLE001
            self.log(f"STOP failed: {e}")

    def stop_if_moving(self):
        try:
            if not self.cell.state().get("moving"):
                return
        except Exception:  # noqa: BLE001
            pass
        self.stop_hard()

    def _anomaly(self, mover, reason):
        self.stop_hard()
        if mover.thread is not None:
            mover.thread.join(5)
        raise Abort(reason)

    def _check_state(self, s, lo, hi, start_tcp, target):
        if s.get("mode") != "ready":
            return f"mode left ready: {s.get('mode')}"
        pos = s.get("position") or []
        for i, p in enumerate(pos[:6]):
            d = math.degrees(p) if isinstance(p, (int, float)) else float("nan")
            if not math.isfinite(d):
                return f"joint {i + 1} position not finite"
            if d < lo[i] - ENV_TOL_DEG or d > hi[i] + ENV_TOL_DEG:
                return f"joint {i + 1} at {d:.1f} deg left the envelope [{lo[i]:.1f}, {hi[i]:.1f}] deg by more than {ENV_TOL_DEG:g} deg"
        tcp = s.get("tcp_pose")
        if tcp and guard._finite_pose(tcp):
            dev = segment_dist(tcp, start_tcp, target)
            if dev > TCP_DEV_M:
                return f"TCP {dev * 1000:.0f} mm from the straight segment (limit {TCP_DEV_M * 1000:.0f} mm)"
        return None

    def wait_still(self, timeout=30.0):
        t0 = self.clock()
        while True:
            s = self.cell.state()
            if s.get("mode") != "ready":
                self.stop_hard()
                raise Abort(f"mode left ready while waiting: {s.get('mode')}")
            if not s.get("moving"):
                break
            if self.clock() - t0 > timeout:
                self.stop_hard()
                raise Abort("the arm is still moving after %.0f s" % timeout)
            self.sleep(self.poll_s)
        self.sleep(self.settle_s)
        return self.cell.state()

    def move_l(self, label, target, speed, nominal, kind, target_joints=None, quality=None, min_quality=None, current_pose=None):
        """guarded, monitored straight move; returns the settled state. Raises Abort (stop sent when the arm was moving)."""
        s0 = self.cell.state()
        start_j, start_tcp = [math.degrees(v) for v in s0["position"][:6]], list(s0["tcp_pose"])
        if target_joints is not None:
            tj = [math.degrees(v) for v in target_joints[:6]]
            lo, hi = [min(a, b) for a, b in zip(start_j, tj)], [max(a, b) for a, b in zip(start_j, tj)]
        else:
            lo, hi = [v - ENV_LIFT_DEG for v in start_j], [v + ENV_LIFT_DEG for v in start_j]
        mover = _AsyncMover(self.cell)
        self.log(f"move_l {label}: -> ({', '.join('%.1f' % (v * 1000) for v in target[:3])}) mm at {speed} m/s, kind {kind}")
        res = guard.guarded_move_l(mover, target, speed, nominal, kind, quality=quality, min_quality=min_quality, log=self.log,
                                   report_path=self.guard_report, current_pose=current_pose, source=f"first_plug.{label}")
        if not res.ok:
            raise Abort(f"{label}: guard reject, nothing was sent: " + "; ".join(res.reasons))
        self.moved = True
        timeout = 3.0 * math.dist(start_tcp[:3], target[:3]) / speed + 10.0
        t0, fails = self.clock(), 0
        while mover.thread.is_alive():
            try:
                s = self.cell.state()
                fails = 0
            except Exception as e:  # noqa: BLE001
                fails += 1
                if fails >= 3:
                    self._anomaly(mover, f"{label}: state() failed {fails} times in a row: {e}")
                self.sleep(self.poll_s)
                continue
            reason = self._check_state(s, lo, hi, start_tcp, target)
            if reason is None and self.clock() - t0 > timeout:
                reason = f"move took more than {timeout:.0f} s"
            if reason:
                self._anomaly(mover, f"{label}: {reason}")
            self.sleep(self.poll_s)
        mover.thread.join()
        if "error" in mover.box:
            self.stop_hard()
            raise Abort(f"{label}: move_l failed: {mover.box['error']}")
        return self.wait_still()

    # --- images and offsets
    def save_img(self, name, img):
        import cv2
        d = self.out / "images"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / name), img)
        self.images.append(f"images/{name}")

    def grab(self, tag, cam1=True):
        if cam1:
            try:
                self.save_img(f"{tag}_cam1.jpg", self.cell.image_array("cam1"))
            except Exception as e:  # noqa: BLE001
                self.log(f"WARNING: cam1 grab failed ({e}); continuing")
        try:
            im = self.cell.image_array("cam2")
        except Exception as e:  # noqa: BLE001
            raise Abort(f"cam2 grab failed: {e}")
        try:
            offmod.check_frame_size(im.shape[1], im.shape[0])
        except offmod.FrameSizeError as e:
            raise Abort(str(e))
        self.save_img(f"{tag}_cam2.jpg", im)
        return im

    def measure(self, img, ref, label):
        if ref.shape[:2] != img.shape[:2]:
            raise Abort(f"cam2 frame {img.shape[1]}x{img.shape[0]} differs from the reference {ref.shape[1]}x{ref.shape[0]}")
        o = offmod.estimate_offset(img, ref)
        self.log(f"  offset {label}: dx {o['dx_px']:.1f} dy {o['dy_px']:.1f} px rot {o['rot_deg']:.2f} scale {o['scale']:.3f} conf {o['conf']:.2f} ({o['method']})")
        self.event("offset", label=label, offset=o)
        return o

    # --- steps
    def preflight_read(self):
        """read only: mode, finite TCP, the pose; raises Refused"""
        s = self.cell.state()
        self.need_recover = False
        if s.get("mode") != "ready":
            if not self.a.recover:
                raise Refused(f"the cell is not ready (mode {s.get('mode')}). Nothing was moved. Clear the stop at the cell, then run again with "
                              f"--recover (recover() then enable(True) once), or recover by hand.")
            self.need_recover = True
        tcp = s.get("tcp_pose")
        if not guard._finite_pose(tcp):
            raise Refused("the TCP pose is not finite (NaN). Nothing was moved.")
        self.log("pose: TCP (%s) mm, mode %s%s" % (", ".join("%.1f" % (v * 1000) for v in tcp[:3]), s.get("mode"),
                                                  ", will recover()" if self.need_recover else ""))
        if not self.need_recover:
            self.lift_needed = lift_precheck(tcp)
        return s

    def step_recover(self):
        if not self.need_recover:
            return "not needed"
        self.moved = True  # enable() releases the brakes
        self.log(f"recover(): {self.cell.recover()}")
        self.log(f"enable(True): {self.cell.enable(True)}")
        s = self.cell.state()
        if s.get("mode") != "ready":
            raise Refused(f"still not ready after recover() + enable(True): mode {s.get('mode')}")
        if not guard._finite_pose(s.get("tcp_pose")):
            raise Refused("the TCP pose is not finite after recover()")
        self.lift_needed = lift_precheck(s["tcp_pose"])
        return "mode ready"

    def step_lift(self):
        tcp = list(self.cell.state()["tcp_pose"])
        if not lift_precheck(tcp):
            return "not needed (z %.0f mm >= 100 mm)" % (tcp[2] * 1000)
        target = [tcp[0], tcp[1], LIFT_TARGET_Z] + tcp[3:7]
        s = self.move_l("safe lift", target, LIFT_SPEED, tcp, "look")
        return "z %.0f -> %.0f mm" % (tcp[2] * 1000, s["tcp_pose"][2] * 1000)

    def step_approach(self):
        cmd = [sys.executable, str(REPLAY), str(self.program_dir), "--run-dir", str(self.out / "replay-approach1"), "--runs-md",
               str(self.out / "replay-RUNS.md"), "--to-pose", LOOK_POSE, "--no-cell-record", *REPLAY_ARGS, "--yes"]
        self.moved = True
        rc = self.runner(cmd, dict(os.environ), self.out / "replay-approach1.log", self.log)
        if rc != 0:
            raise Abort(f"replay.py to {LOOK_POSE} exited with rc {rc} (it sent stop() on a fault)")
        return "replay rc 0"

    def step_look(self):
        s = self.wait_still()
        self.look_img = self.grab("01_before_correction")
        o = self.measure(self.look_img, self.goal, "before correction")
        dec = stage_servo.decide(o, None)
        self.offsets.append({"label": "before correction", "offset": o, "decision": dec})
        if dec["decision"] == "abort":
            raise Abort(f"look at {LOOK_POSE}: {dec['reason']}")
        return f"conf {o['conf']:.2f}, dx {o['dx_px']:.1f} dy {o['dy_px']:.1f} px"

    def step_jacobian(self):
        taught = self.taught[LOOK_POSE]["tcp_pose"]
        tj = self.taught[LOOK_POSE]["joints"]
        if self.a.jacobian:
            fit = json.loads(pathlib.Path(self.a.jacobian).read_text())
            if fit.get("pose") != LOOK_POSE:
                raise Abort(f"--jacobian {self.a.jacobian}: pose {fit.get('pose')!r}, need {LOOK_POSE!r}")
            why = check_fit(fit)
            if why:
                raise Abort(f"--jacobian file rejected: {why}")
            self.J = fit
            return f"loaded {self.a.jacobian}"
        moves, shifts = [], []
        for m in jacobian.plan_test_moves(taught, JAC_STEP_MM):
            self.move_l(f"jacobian {m['name']}", m["tcp_pose"], JAC_SPEED, taught, "offset", target_joints=tj)
            img = self.grab(f"jac_{m['name'].replace('+', 'p').replace('-', 'm')}", cam1=False)
            o = self.measure(img, self.look_img, f"jacobian {m['name']}")
            if o["conf"] < 0.5:
                raise Abort(f"jacobian move {m['name']}: confidence {o['conf']:.2f} < 0.5")
            moves.append(m["move_mm"])
            shifts.append([o["dx_px"], o["dy_px"]])
            self.move_l(f"jacobian back from {m['name']}", list(taught), JAC_SPEED, taught, "offset", target_joints=tj)
        fit = jacobian.fit_jacobian(moves, shifts)
        why = check_fit(fit)
        extra = {"moves_mm": moves, "shifts_px": shifts, "step_mm": JAC_STEP_MM}
        (self.out / "jacobian.json").write_text(json.dumps({"pose": LOOK_POSE, **fit, **extra}, indent=1) + "\n")
        if why:
            raise Abort(f"degenerate Jacobian rejected: {why} (not saved to jacobians/)")
        jacobian.save_jacobian(LOOK_POSE, fit, extra, root=self.jac_root)
        self.J = fit
        return "J %s px/mm, cond %.1f" % (np.round(fit["J"], 2).tolist(), fit["cond"])

    def step_correct(self):
        taught = self.taught[LOOK_POSE]["tcp_pose"]
        tj = self.taught[LOOK_POSE]["joints"]
        th = stage_servo.Thresholds()
        off = self.offsets[0]["offset"]
        for k in range(1, MAX_ITERS + 2):
            dec = stage_servo.decide(off, self.J["Jinv"], th)
            if k == 1:
                self.offsets[0]["decision"] = dec
            else:
                self.offsets.append({"label": "after correction %d" % (k - 1), "offset": off, "decision": dec})
            self.log(f"  iteration {k - 1}: {dec['decision']} ({dec['reason']})")
            if dec["decision"] == "insert":
                break
            if dec["decision"] != "correct":
                raise Abort(f"correction: {dec['decision']}: {dec['reason']}")
            if dec["dx_mm"] == 0.0 and dec["dy_mm"] == 0.0:
                raise Abort(f"correction: {dec['reason']}")
            if k > MAX_ITERS:
                if accept_residual(dec["resid_mm"], self.a.accept_residual_mm):
                    self.log(f"  residual {dec['resid_mm']:.2f} mm accepted (--accept-residual-mm {self.a.accept_residual_mm})")
                    break
                raise Abort(f"residual {dec['resid_mm']:.2f} mm after {MAX_ITERS} iterations "
                            + ("(above 2 mm)" if dec["resid_mm"] > ACCEPT_MAX_MM else "(give --accept-residual-mm 2 to go on)"))
            tcp = list(self.cell.state()["tcp_pose"])
            tgt, step = correction_target(tcp, taught, dec["dx_mm"], dec["dy_mm"])
            if step < MIN_STEP_MM:
                raise Abort("correction: the 10 mm cumulative clamp leaves no step")
            self.move_l(f"correction {k}", tgt, MOVE_SPEED, taught, "correction", target_joints=tj, quality=off["conf"],
                        min_quality=th.ok_conf, current_pose=tcp)
            img_off = self.grab(f"02_iter{k}", cam1=False)
            off = self.measure(img_off, self.goal, f"after correction {k}")
        s = self.cell.state()
        self.delta_mm = [(a - b) * 1000.0 for a, b in zip(s["tcp_pose"][:3], taught[:3])]
        return "delta (%.2f, %.2f, %.2f) mm, residual %s" % (*self.delta_mm, "%.2f mm" % dec["resid_mm"] if dec.get("resid_mm") is not None else "n/a")

    def _check_held(self, what):
        g = self.cell.gripper_state()
        self.widths.append({"when": what, "state": g})
        self.log(f"  gripper {what}: {g}")
        return grip_ok(g)

    def step_grasp(self):
        self.log(f"gripper_move{GRIP_CLOSE}: {self.cell.gripper_move(*GRIP_CLOSE)}")
        self.sleep(self.settle_s)
        held = self._check_held("after grasp")
        self.grab("03_after_grasp")
        if not held:
            self.log("NOT holding: opening and lifting 30 mm")
            self.cell.gripper_move(*GRIP_OPEN)
            tcp = list(self.cell.state()["tcp_pose"])
            self.move_l("lift after failed grasp", tcp[:2] + [tcp[2] + 0.030] + tcp[3:7], MOVE_SPEED, tcp, "look")
            raise Abort("the gripper does not hold the plug after the grasp (width 10-14 mm and grip_detected needed): opened, lifted 30 mm")
        return "holding, width %.1f mm" % (self.widths[-1]["state"]["width"] * 1000)

    def step_pull(self):
        d = np.array(self.delta_mm) / 1000.0
        for name in (PULL_POSE, LIFT_POSE):
            it = self.taught[name]
            tgt = [float(v) for v in np.array(it["tcp_pose"][:3]) + d] + list(it["tcp_pose"][3:7])
            self.move_l(name, tgt, MOVE_SPEED, it["tcp_pose"], "look", target_joints=it["joints"])
            if not self._check_held(f"after {name}"):
                raise Abort(f"the plug is not held after {name} (width 10-14 mm and grip_detected needed)")
        self.grab("04_after_pullout")
        return "holding at lift_up, width %.1f mm" % (self.widths[-1]["state"]["width"] * 1000)

    # --- the whole live pass
    def take_lock(self):
        p = pathlib.Path(self.lock_file or lock_path())
        if p.is_file():
            try:
                pid = json.loads(p.read_text()).get("pid")
                os.kill(int(pid), 0)
                raise Refused(f"motion lock held by pid {pid}: {p.read_text().strip()}")
            except (ProcessLookupError, ValueError, json.JSONDecodeError):
                pass  # stale
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"pid": os.getpid(), "program": "first_plug", "since": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
        self.lock_p = p

    def drop_lock(self):
        try:
            p = getattr(self, "lock_p", None)
            if p is not None and p.is_file() and json.loads(p.read_text()).get("pid") == os.getpid():
                p.unlink()
        except (OSError, ValueError):
            pass

    def live(self):
        bad = guard.poses_outside_box([self.program_dir])
        if bad:
            print(f"GUARD REJECT: taught pose(s) outside the workspace box, nothing was moved: {[(n, [round(v * 1000) for v in xyz]) for _, n, xyz in bad]}")
            return 3
        sm = goals.stage_map(PROGRAM)
        if sm["grasp"] != LOOK_POSE or sm["pull_out_end"] != LIFT_POSE:
            print(f"stages.json maps grasp={sm['grasp']!r} pull_out_end={sm['pull_out_end']!r}; this script is written for {LOOK_POSE} / {LIFT_POSE}")
            return 3
        try:
            self.goal, self.goal_info = self.goal_loader()
            self.preflight_read()
            if not getattr(self.a, "yes", False) and self.ask('Someone at the E-stop, plug 1 in its holder. The arm will MOVE. Type "go" to start: ').strip().lower() != "go":
                raise Refused("not confirmed")
        except Refused as e:
            print(f"REFUSED: {e}")
            return 3
        self.t0 = self.clock()
        self.started = datetime.datetime.now()
        self.out.mkdir(parents=True, exist_ok=True)
        self.guard_report = self.out / "guard-rejects.jsonl"
        try:
            self.take_lock()
        except Refused as e:
            print(f"REFUSED: {e}")
            return 3
        rc, outcome, episode = 1, "failure", None
        try:
            try:
                self.do("0 preflight (recover)", self.step_recover)
                self.do("0 preflight (images)", lambda: (self.grab("00_preflight"), "cam1 + cam2")[1])
                if getattr(self.a, "lift_only", False):
                    self.do("1 safe lift", self.step_lift)
                    outcome, rc = "success", 0
                    raise _LiftOnlyDone()
                try:
                    episode = self.cell.record_start(task=TASK_TEXT)
                    self.recording = True
                    self.log(f"recording: {episode}")
                except Exception as e:  # noqa: BLE001
                    self.log(f"WARNING: recorder not started, continuing: {e}")
                self.do("1 safe lift", self.step_lift)
                self.do("2 approach (replay approach1)", self.step_approach)
                self.do("3 look at approach1", self.step_look)
                self.do("4 jacobian", self.step_jacobian)
                self.do("5 correction loop", self.step_correct)
                self.do("6a grasp", self.step_grasp)
                self.do("6b pull_out + lift_up", self.step_pull)
                outcome, rc = "success", 0
            except _LiftOnlyDone:
                pass
            except (Abort, Refused) as e:
                self.fail = str(e)
                self.log(f"ABORT: {e}")
                self.stop_if_moving()
                rc = 1 if self.moved else 3
            except KeyboardInterrupt:
                self.fail = "Ctrl-C"
                self.log("Ctrl-C: stop")
                self.stop_hard()
                rc = 1
            except Exception as e:  # noqa: BLE001
                self.fail = f"{type(e).__name__}: {e}"
                self.log(f"EXCEPTION: {self.fail}")
                self.stop_hard()
                rc = 1
        finally:
            rec = None
            if self.recording:
                try:
                    rec = self.cell.record_stop(keep=True, outcome=outcome, score=1.0 if outcome == "success" else 0.0)
                    self.log(f"recording stopped: {rec}")
                except Exception as e:  # noqa: BLE001
                    self.log(f"WARNING: record_stop failed: {e}")
            self.drop_lock()
            self.rc, self.outcome, self.episode = rc, outcome, episode
            self.write_report()
        if outcome != "success":
            self.log("The pass stopped. The person must: check the arm and the plug, recover() if the mode is not ready, and open the gripper "
                     "with gripper_move(0.1, 20) if it holds something.")
        else:
            self.log("DONE: the arm stands at lift_up holding plug 1. The gripper was NOT opened.")
        return rc

    def write_report(self):
        try:
            L = [f"# first_plug.py: {self.out.name}", "", f"Task: {TASK_TEXT}", f"Started {self.started.isoformat(timespec='seconds')}, exit status {self.rc} "
                 f"({self.outcome}{'; ' + self.fail if self.fail else ''}). Episode: {self.episode}.", "",
                 "| step | time s | result | detail |", "|---|---|---|---|"]
            L += [f"| {s['step']} | {s['t_s']} | {s['result']} | {str(s['detail']).replace('|', '/')} |" for s in self.steps]
            L += ["", "## Offsets (cam2 current vs run 5 goal frame of approach1)", "", "| label | dx px | dy px | rot deg | scale | conf | decision | residual mm |", "|---|---|---|---|---|---|---|---|"]
            for r in self.offsets:
                o, d = r["offset"], r.get("decision") or {}
                rm = d.get("resid_mm")
                L.append(f"| {r['label']} | {o['dx_px']:.1f} | {o['dy_px']:.1f} | {o['rot_deg']:.2f} | {o['scale']:.3f} | {o['conf']:.2f} | {d.get('decision', '')} | "
                         f"{'%.2f' % rm if rm is not None else ''} |")
            L += ["", "## Jacobian", ""]
            L.append("J (px per mm, tool x / y), cond %.1f: %s" % (self.J["cond"], np.round(self.J["J"], 3).tolist()) if self.J else "none (not reached)")
            L += ["", "## Total correction (corrected tcp - taught approach1, base frame)", ""]
            L.append("dx %.2f, dy %.2f, dz %.2f mm" % tuple(self.delta_mm) if self.delta_mm else "none (not reached)")
            L += ["", "## Gripper", ""] + [f"- {w['when']}: {w['state']}" for w in self.widths]
            L += ["", "## Images", ""] + [f"- [{i}]({i})" for i in self.images]
            (self.out / "report.md").write_text("\n".join(L) + "\n")
            if self.runs_md is not None:
                import teach_record as tr
                tr.append_runs_line(self.runs_md, self.out.name, "first plug: cam2-corrected approach, grasp, pull-out (run 5 stages)",
                                    "ok, holding plug 1" if self.outcome == "success" else f"FAILED: {self.fail}", "first_plug.py", self.out, tool="first_plug.py")
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: could not write the report: {e}")

    # --- dry run: no cell call, no lock, no folder
    def dry(self):
        p = print
        p("DRY RUN (default): no cell call, no motion, no lock, no run folder. Use --live to move the arm.")
        bad = guard.poses_outside_box([self.program_dir])
        p(f"taught poses of {PROGRAM} outside the workspace box: {bad or 'none'}")
        ok = not bad
        p("step 0 preflight: needs mode ready (--recover: recover() + enable(True)), a finite TCP, cam1 + cam2 -> images/00_preflight_*")
        p(f"step 1 safe lift: if TCP z < {LIFT_MIN_Z * 1000:.0f} mm: move_l vertical to z {LIFT_TARGET_Z * 1000:.0f} mm at {LIFT_SPEED} m/s, kind look, "
          f"target box-checked; a start below the z floor ({guard.WORKSPACE_BOX['z'][0] * 1000:.1f} mm) is allowed when x/y are in the box and the lift <= {LIFT_MAX_M * 1000:.0f} mm")
        p("step 2 approach: replay.py --to-pose approach1 (dry run below)")
        cmd = [sys.executable, str(REPLAY), str(self.program_dir), "--to-pose", LOOK_POSE, "--no-cell-record", *REPLAY_ARGS, "--dry-run"]
        env = dict(os.environ)
        env.pop("CELL_TOKEN", None)
        lines = []
        rc = self.runner(cmd, env, pathlib.Path(os.devnull), lambda s: (lines.append(s), p(s)))
        p(f"replay --dry-run rc {rc}")
        ok = ok and rc == 0
        tp = self.taught[LOOK_POSE]["tcp_pose"]
        p("step 4 jacobian test moves (guard kind offset, nominal = taught approach1; --jacobian FILE skips them):")
        for m in jacobian.plan_test_moves(tp, JAC_STEP_MM):
            r = guard.check_target(m["tcp_pose"], tp, "offset")
            ok &= r.ok
            p(f"  {m['name']:>2} {m['move_mm']} -> ({', '.join('%.1f' % (v * 1000) for v in m['tcp_pose'][:3])}) mm at {JAC_SPEED} m/s: guard {'OK' if r.ok else 'REJECT ' + '; '.join(r.reasons)}")
        r = guard.check_target(tp, tp, "correction", quality=1.0, min_quality=0.7, current_pose=tp)
        ok &= r.ok
        p(f"step 5 correction (zero offset): no move planned; a correction target = taught pose would be guard {'OK' if r.ok else 'REJECT'}; "
          f"<= {MAX_ITERS} iterations, 3 mm per step, {CUM_CLAMP_MM:g} mm cumulative")
        p(f"step 6 grasp: gripper_move{GRIP_CLOSE}, width {GRIP_MIN_M * 1000:g}-{GRIP_MAX_M * 1000:g} mm + grip_detected")
        for name in (PULL_POSE, LIFT_POSE):
            it = self.taught[name]
            r = guard.check_target(it["tcp_pose"], it["tcp_pose"], "look")
            ok &= r.ok
            p(f"  move_l {name} + delta(0): ({', '.join('%.1f' % (v * 1000) for v in it['tcp_pose'][:3])}) mm at {MOVE_SPEED} m/s, kind look: "
              f"guard {'OK' if r.ok else 'REJECT ' + '; '.join(r.reasons)}")
        p("then STOP, holding the plug; the gripper is never opened, no insert.")
        p("DRY RUN " + ("OK" if ok else "FOUND A PROBLEM"))
        return 0 if ok else 3


class _LiftOnlyDone(Exception):
    """--lift-only: the safe lift is done, nothing else runs"""


def parse(argv=None):
    ap = argparse.ArgumentParser(description="One supervised live pass: cam2-corrected approach, grasp, pull-out of plug 1. Token: env CELL_TOKEN.")
    ap.add_argument("--live", action="store_true", help="move the arm (default: dry run, no cell call)")
    ap.add_argument("--recover", action="store_true", help="when the mode is not ready: recover() then enable(True) once")
    ap.add_argument("--yes", action="store_true", help='skip the typed "go" (KIT-ADR-013: autonomous motion, preconditions checked by the session)')
    ap.add_argument("--lift-only", action="store_true", help="preflight + safe lift only (straight up to z 150 mm), then stop")
    ap.add_argument("--jacobian", default=None, help="a saved jacobian JSON for approach1 (skips the four test moves)")
    ap.add_argument("--accept-residual-mm", type=float, default=None, help="carry a residual up to this (max 2) mm into the grasp after 3 iterations")
    ap.add_argument("--out", default=None, help="run folder (default: the next free <date>-NN-firstplug-run5)")
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    return ap.parse_args(argv)


def connect(a):
    from cell_api import Cell
    token = os.environ.get("CELL_TOKEN")
    if not token:
        raise SystemExit("set CELL_TOKEN first (export CELL_TOKEN=...)")
    return Cell(os.environ.get("CELL_HOST", a.host), token, port=a.port, timeout_s=10.0)


def main(argv=None):
    a = parse(argv)
    if a.accept_residual_mm is not None and not (0 < a.accept_residual_mm <= ACCEPT_MAX_MM):
        print(f"--accept-residual-mm must be in (0, {ACCEPT_MAX_MM:g}]")
        return 3
    if not a.live:
        return FirstPlug(a).dry()
    import board_ref  # KIT-ADR-012 am. (team, 2026-12-13): the program's board must be the world's, before any motion
    ok_board, board_info = board_ref.check_program_board(goals.program_dir(PROGRAM))
    if not ok_board:
        print(f"REFUSED before any motion: {board_info['reason']}")
        return 3
    import teach_record as tr
    cell = connect(a)
    out = pathlib.Path(a.out) if a.out else tr.next_run_dir(TASK / goals.RUNS_REL, "firstplug", "run5")
    fp = FirstPlug(a, cell=cell, out=out, runs_md=TASK / "runs" / "RUNS.md")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f"first_plug: LIVE, the arm will MOVE, someone at the E-stop\n  folder: {out}")
    return fp.live()


if __name__ == "__main__":
    sys.exit(main())
