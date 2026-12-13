#!/usr/bin/env python3
"""Adaptive pull-out rounds on cell 04 (KIT-ADR-008 am.5 + am.6): look, estimate, correct, act, learn.

    python rounds.py ROUNDS [--estimator goal_image|c1|c2] [--dry-run [--frames cam2.jpg ...] [--cam1 f.jpg]] [--retrain-every 10]

One round (program programs/pullplace-reference-j6short):
  hover pre_connector1 -> stills -> VLM holder question (EMPTY = hard stop) -> open
  -> move_j approach1 + prior correction (correct.py: joints from the differential FK, guard.check_target)
  -> [first live round without a measured cam2 Jacobian and estimator goal_image: four guarded +-2 mm move_j test moves, J saved]
  -> look: stills, estimator answer = residual; |residual| <= 0.5 mm and 0.5 deg -> grasp; else one clamped step (3 mm / 3 deg, total 8 mm /
     6 deg) by move_j and look again, at most 3 corrections; K1 VLM advisory and op_check after_approach on the last look
  -> close -> grip check (+ op_check after_grasp) -> move_j pull_out_corrected, lift_up_corrected (the same correction carried through the FK)
  -> grip check + VLM holder EMPTY (+ op_check after_pull)
  -> put back: move_j pull_out_corrected, grasp_corrected (slow) -> open -> slow joint leave to pull_out_corrected
  -> stills, VLM holder FULL (+ op_check after_putback) -> hover
  -> learnlog line (rounds.jsonl, C1 samples) + prior update (success) or failure log; every N successful rounds retrain.sh in the background.
Put-back diagnostics (root cause 2026-12-13, action 1): stills S1-S6 (fresh cam1 + cam2 + gripper width, currents, tracking; up to 3
grabs, a missing still is marked missing and never passes), the S1 cam2 frame as the held-plug reference (S2 / S3 plug shift in px and
mm), an advisory jam indication at the seat (currents / tracking vs the approach1 baseline; the TCP check decides), a fail-closed release
(no estimate after 3 grabs = abort, never proceed), an alignment that stops chasing noise (accept < 0.5 mm, stop when a step does not
reduce the error, seat at the best pose; best > 2 mm = hard fail holding), and after a put-back hard fail with the plug not held a slow
leave to above the holder and a path-checked hover (am.11 addition). --no-align seats at the grasp total; --diagnose = one round,
--no-align, all stills, no retrain, no prior update.
--to-port (KIT-ADR-008 am.13): the same grasp and pull to lift_up_corrected, then instead of the put-back: the side-approach vias
(side_approach.json, KIT-ADR-004 am.6) to lin_pre_insert above Port A (every waypoint through guard.check_target, every joint segment
through swept_ok, all planned before the first motion; workspace check before each segment; free segments 0.15 rad/s, the segment at the
port 0.05; the grip watched during every move, a loss stops the arm where it is), stop, fresh stills, op at_pre_insert, then the reverse
vias to lift_up_corrected and the hover with the plug still held. NO insert motion. The put-back is a separate step (--resume putback).
Replay from approach1 is not used after a correction: it would move to the taught joints first.

Decisions (KIT-ADR-008 am.5): HARD fail (stop the cycle): guard reject, plan not OK, a move that fails or stops, not ready, plug not held after
the pull-out, the holder not EMPTY after the pull-out (VLM FULL while the gripper holds), the holder not FULL after the put-back, holder EMPTY at
the start, a Jacobian measurement that fails. SOFT fail (the round is lost, the arm returns to the hover, the next round runs): no estimate after
3 grabs, residual not under 2 mm after 3 corrections, K1 or op_check abort at the approach, plug not held after closing. Two soft fails in a row
stop the cycle.

--dry-run: a FakeCell (no robot, no cell connection), every planned target printed with its guard result and FK prediction; looks use --frames
(cam2 files, one per look, the last one repeated) or no frame (no estimate: residual 0). Nothing is written to local-only (prior, rounds,
failures, Jacobian); the run folder is a temporary folder. Live: CELL_TOKEN / CELL_HOST in the environment, Cosmos tunnel on 127.0.0.1:8000.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import correct  # noqa: E402
import guard  # noqa: E402
import align  # noqa: E402
import learnlog  # noqa: E402
from cells import FakeCell, FileFrames, OpCheckFrames, StreamFrames, monitored_move_j  # noqa: E402
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim; folders and log lines carry it)
from checks import CosmosVLM, NoVLM, OpCheck, combine  # noqa: E402
from prior import Prior, record_failure  # noqa: E402

CONVERGE_MM, CONVERGE_DEG = 0.5, 0.5
ACCEPT_MM, ACCEPT_DEG = 2.0, 2.0
MAX_CORRECTIONS, MAX_GRABS = 3, 3
GRIP_MIN_M, GRIP_MAX_M = 0.010, 0.014
GRIP_OPEN, GRIP_CLOSE = (0.1, 20.0), (0.0, 40.0)
JOINT_ERR_MAX_DEG = 0.1
SPEED = {"hover": 0.25, "approach": 0.2, "correct": 0.05, "jacobian": 0.03, "pull": 0.1, "lift": 0.1, "putback": 0.1, "seat": 0.05,
         "leave": 0.05}
JAC_STEP_MM = 2.0
PRE_INSERT = "lin_pre_insert"
PORT_SPEED = {"free": 0.15, "approach": 0.05}   # KIT-ADR-008 am.13: carried free segments <= 0.15 rad/s, the segment at the port 0.05
SWEPT_MARGIN_M = 0.005
CABLE_WIND_MAX_DEG = 120.0   # KIT-ADR-004 am.7: a carried joint segment that turns any joint more than this winds the plug's fibre: reject
MAX_STILL_GRABS = 3
JAM_FORCE_N = 5.0    # ASSUMED (never measured on this arm): S3 vs S1 TCP force difference that flags a jam
S5_DELAY_S = 3.0     # S5: the seat with the gripper open, this long after S4
GRIP_BAD_READS = 2   # consecutive bad gripper answers before a carried move is stopped
MAX_ALIGN_STEPS, MAX_SEAT_TRIES, MAX_REGRASPS = 4, 2, 2
WORKSPACE_CLEAR = C.VISION / "autorun" / "workspace_clear.py"
RUNS = C.TASK / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"


class HardFail(Exception):
    pass


class SoftFail(Exception):
    pass


def tnorm(d):
    return math.sqrt(sum(float(d.get(k, 0.0)) ** 2 for k in ("dx_mm", "dy_mm", "dz_mm")))


def fmt(d):
    return "(%+.2f, %+.2f, %+.2f) mm yaw %+.2f deg" % tuple(float(d.get(k, 0.0)) for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg"))


def grip_ok(g):
    w = (g or {}).get("width")
    det = (g or {}).get("grip_detected", (g or {}).get("holding"))
    return bool(det) and isinstance(w, (int, float)) and math.isfinite(w) and GRIP_MIN_M <= w <= GRIP_MAX_M


class Round:
    def __init__(self, cell, frames, estimator, vlm, opcheck, prior, cfg, log=print, fk=None, taught=None, sleep=time.sleep):
        self.cell, self.frames, self.est, self.vlm, self.oc, self.prior = cell, frames, estimator, vlm, opcheck, prior
        self.cfg, self.log, self.sleep = cfg, log, sleep
        self.fk = fk or correct.default_fk()
        self.T = taught or C.taught_poses(cfg.get("program", C.PROGRAM))
        self.dry = bool(cfg.get("dry_run"))
        self.aligner = cfg.get("aligner")
        self.stage = None        # "putback" while the put-back stage runs (a hard fail there may leave the plug on the table)
        self.no_recover = False  # set before a hard fail whose plug is NOT on the table (it hangs on the open gripper)

    # ---------------------------------------------------------------- records
    def op(self, name, decision, evidence, source="builtin"):
        rec = {"op": name, "decision": decision, "source": source, "evidence": evidence}
        self.rec["ops"].append(rec)
        self.log(f"  op {name}: {decision.upper()} ({source}) {json.dumps(evidence, default=str)[:300]}")
        if self.cfg.get("ops_path"):
            with open(self.cfg["ops_path"], "a") as fh:  # adaptive_ops.jsonl (op_check keeps ops.jsonl)
                fh.write(json.dumps({"t": datetime.datetime.now().isoformat(timespec="seconds"), "round": self.k, "backend": backend.name(), **rec},
                                    default=str) + "\n")
        return decision

    @property
    def oc_on(self):
        return self.oc is not None and self.oc.available

    def checked(self, name, builtin, evidence, call=None, regrab=None):
        """the built-in decision combined with op_check's (the stricter wins). call(attempt) -> op_check answer; on "retry" at attempt 1
        regrab() is run (fresh frames) and the check is asked again with attempt 2 (op_check turns an unresolved retry into abort)."""
        d = builtin
        for attempt in (1, 2):
            ans = call(attempt) if (call is not None and self.oc_on) else None
            d = combine(builtin, ans)
            self.op(name, d, {**evidence, "attempt": attempt, "op_check": ans},
                    "builtin+op_check" if ans and ans.get("decision") else "builtin")
            if d == "retry" and attempt == 1 and regrab is not None:
                regrab()
                continue
            return d
        return d

    # ---------------------------------------------------------------- motion
    def move(self, label, q, speed, plan=None, watch=None, trace=None):
        if plan is not None:
            self.log("  plan " + correct.describe(label, plan))
            self.rec["plans"].append({"label": label, "used": plan["used"], "dq_deg": plan["dq_deg"], "pred_err_mm": plan["pred_err_mm"],
                                      "pred_err_deg": plan["pred_err_deg"], "target_tcp": plan["target_tcp"], "ok": plan["ok"],
                                      "reasons": plan["reasons"], "guard": plan["guard"]})
            if not plan["ok"]:
                if plan["guard"] is not None and not plan["guard"].ok and not self.dry:
                    guard.report_reject(plan["guard"], "correction", source=f"adaptive {label}", log=self.log)
                raise HardFail(f"{label}: plan not OK: {'; '.join(plan['reasons'])}")
        else:
            self.log(f"  move_j {label} (taught joints) at {speed} rad/s")
        r = monitored_move_j(self.cell, q, speed, sleep=self.sleep, watch=watch, trace=trace)
        self.rec["moves"].append({"label": label, "speed": speed, "q_target": [float(v) for v in q], **{k: r.get(k) for k in (
            "ok", "reason", "q_before", "q_after", "joint_err_deg", "secs", "stopped_by_watch")}})
        if not r["ok"]:
            raise HardFail(f"{label}: {r['reason']}")
        if r["joint_err_deg"] > JOINT_ERR_MAX_DEG:
            raise HardFail(f"{label}: joint error {r['joint_err_deg']:.2f} deg > {JOINT_ERR_MAX_DEG} deg after the move")
        return r

    def plan_total(self, total, kind="correction", from_here=True, pose=C.LOOK):
        """joints for the total delta from the taught `pose` (approach1 by default); from_here: the guard also checks the jump from the
        current pose (a correction step); False for a move into the pose from far away (only the distance from the taught pose is checked)"""
        a = self.T[pose]
        cur = self.cell.state()["tcp_pose"] if from_here else None
        return correct.joint_delta_for_tool_delta(a["joints"], total["dx_mm"], total["dy_mm"], total.get("dz_mm", 0.0), total["dyaw_deg"],
                                                  tcp_taught=a["tcp_pose"], tcp_current=cur, kind=kind, fk=self.fk)

    def plan_transfer(self, name, grasp_plan):
        L = correct.base_displacement(self.T[C.LOOK]["tcp_pose"], grasp_plan["target_tcp"])
        return correct.transfer_plan(self.T[name]["joints"], self.T[name]["tcp_pose"], L, grasp_plan["used"]["dyaw_deg"],
                                     tcp_current=None, fk=self.fk)

    def gripper(self, label, wf):
        r = self.cell.gripper_move(*wf)
        self.log(f"  gripper {label}: {r}")
        self.sleep(0.5 if not self.dry else 0)
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": label, "width": g.get("width"), "grip_detected": g.get("grip_detected")})
        return g

    def grab(self, tag):
        try:
            f = self.frames.grab(tag, self.k) if isinstance(self.frames, OpCheckFrames) else self.frames.grab(tag)
        except Exception as e:  # noqa: BLE001
            self.log(f"  stills {tag}: FAILED {type(e).__name__}: {e}")
            return {"tag": tag, "error": str(e), "cam1": None, "cam2": None, "cam2_bgr": None, "tcp_pose": self.cell.state()["tcp_pose"]}
        return f

    def numeric_holder(self, frame):
        """the numeric holder check (solution/runtime seg_check nearest reference): the decider (KIT-ADR-008 am.7)"""
        if not frame.get("cam1"):
            return {"state": None, "error": "no cam1 frame"}
        import cv2
        return align.holder_numeric(cv2.imread(frame["cam1"]))

    def holder(self, tag, expect, frame):
        if not frame.get("cam1"):
            return {"state": None, "error": "no cam1 frame"}
        r = self.vlm.holder(frame["cam1"])
        self.log(f"  VLM holder at {tag}: {r.get('state')} (expect {expect}) {r.get('votes', '')}")
        return r

    def clear(self, segment):
        """KIT-ADR-012 am.1: the work area must be free before every motion segment (autorun/workspace_clear.py, fresh cam1)"""
        if self.dry or not WORKSPACE_CLEAR.is_file():
            self.log(f"  workspace check before {segment}: {'skipped (dry-run)' if self.dry else 'workspace_clear.py missing'}")
            return
        for attempt in range(1, 4):
            r = subprocess.run([sys.executable, str(WORKSPACE_CLEAR)], capture_output=True, text=True, timeout=60)
            line = (r.stdout or r.stderr).strip().splitlines()[-1:] or [""]
            self.rec["workspace"].append({"segment": segment, "attempt": attempt, "rc": r.returncode, "line": line[0][:200]})
            if r.returncode == 0:
                return
            self.log(f"  workspace check before {segment}: rc {r.returncode} {line[0][:160]} (attempt {attempt}/3)")
            self.sleep(5.0)
        raise HardFail(f"workspace not clear before {segment}: {line[0][:160]}")

    # ---------------------------------------------------------------- Jacobian (no measured J at a look pose)
    def measure_jacobian(self, total, look, pose=C.LOOK, ref_size=None):
        """four guarded +-2 mm tool x / y test moves (move_j via correct.py, guard kind offset) around taught `pose` + total; scene
        shifts of cam2 (estimate_offset after vs before, frames resized to ref_size) -> J saved as jacobians/<pose>.json"""
        import cv2
        from servo import jacobian as jac
        from servo import offset as off
        from servo.first_plug import check_fit
        size = ref_size or (self.est.goal.shape[1], self.est.goal.shape[0])
        ref = cv2.resize(look["cam2_bgr"], size, interpolation=cv2.INTER_AREA) if look.get("cam2_bgr") is not None else None
        moves, shifts = [], []
        for name, step in (("+x", (JAC_STEP_MM, 0)), ("-x", (-JAC_STEP_MM, 0)), ("+y", (0, JAC_STEP_MM)), ("-y", (0, -JAC_STEP_MM))):
            tgt = C.compose(total, {"dx_mm": step[0], "dy_mm": step[1], "dz_mm": 0.0, "dyaw_deg": 0.0})
            p = self.plan_total(tgt, kind="offset", pose=pose)
            self.move(f"jacobian {pose} {name}", p["q_target"], SPEED["jacobian"], p)
            f = self.grab(f"r{self.k}_jac_{pose}_{name.replace('+', 'p').replace('-', 'm')}")
            if not self.dry:
                if ref is None or f.get("cam2_bgr") is None:
                    raise HardFail(f"jacobian {pose} {name}: no cam2 frame")
                o = off.estimate_offset(cv2.resize(f["cam2_bgr"], size, interpolation=cv2.INTER_AREA), ref)
                if o["conf"] < 0.5:
                    raise HardFail(f"jacobian {pose} move {name}: confidence {o['conf']:.2f} < 0.5")
                moves.append(list(step))
                shifts.append([o["dx_px"], o["dy_px"]])
            back = self.plan_total(total, kind="offset", pose=pose)
            self.move(f"jacobian {pose} back from {name}", back["q_target"], SPEED["jacobian"], back)
        if self.dry:
            self.log(f"  jacobian {pose}: dry-run, nothing measured or saved")
            return None
        fit = jac.fit_jacobian(moves, shifts)
        why = check_fit(fit)
        extra = {"moves_mm": moves, "shifts_px": shifts, "step_mm": JAC_STEP_MM, "pixel_frame": list(size),
                 "how": "adaptive/rounds.py: move_j via the differential FK (correct.py), frames resized to the reference frame size"}
        if why:
            raise HardFail(f"degenerate Jacobian at {pose} rejected: {why} (not saved)")
        p = jac.save_jacobian(pose, fit, extra, root=self.cfg.get("jacobian_root"))
        self.log(f"  jacobian {pose} saved {p}: J {np.round(fit['J'], 2).tolist()} cond {fit['cond']:.1f}")
        self.rec.setdefault("jacobians", {})[pose] = {"path": str(p), **fit}
        return fit

    # ---------------------------------------------------------------- look / correct
    def look_loop(self, total, desired):
        corrections = MAX_CORRECTIONS - getattr(self, "budget", MAX_CORRECTIONS)
        no_answer = 0
        i = 0
        while True:
            f = self.grab(f"r{self.k}_1_approach1_i{len(self.rec['looks'])}")
            st = self.cell.state()
            lk = {"i": len(self.rec["looks"]), "cam1": f.get("cam1"), "cam2": f.get("cam2"), "tcp_pose": st["tcp_pose"], "joints": st["position"][:6],
                  "commanded_total": total}
            if f.get("cam2_bgr") is None:
                ans = None if self.dry else {"error": f.get("error", "no cam2 frame")}
                if self.dry:
                    lk["estimate"] = None
                    lk["residual"] = {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0}
                    lk["note"] = "dry-run without a frame: no estimate, residual taken as 0"
                    self.rec["looks"].append(lk)
                    self.log(f"  look {i}: no frame (dry-run): residual 0")
                    return total, lk
            else:
                ans = self.est.estimate(f["cam2_bgr"])
            lk["estimate"] = ans
            if not ans or ans.get("error"):
                no_answer += 1
                self.rec["looks"].append(lk)
                self.log(f"  look {i}: no estimate ({(ans or {}).get('error', 'None')}), grab {no_answer}/{MAX_GRABS}")
                if no_answer >= MAX_GRABS:
                    self.op("after_approach", "retry", {"reason": f"no estimate after {MAX_GRABS} grabs"})
                    raise SoftFail(f"no estimate after {MAX_GRABS} grabs")
                i += 1
                continue
            res = {k: float(ans.get(k, 0.0)) for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}
            lk["residual"] = res
            self.rec["looks"].append(lk)
            n, y = tnorm(res), abs(res["dyaw_deg"])
            self.log(f"  look {i}: estimate {fmt(res)} conf {float(ans.get('conf', float('nan'))):.2f} |res| {n:.2f} mm "
                     f"({ans.get('info', {}).get('method', '') if isinstance(ans.get('info'), dict) else ''})")
            if n <= CONVERGE_MM and y <= CONVERGE_DEG:
                return total, lk
            if corrections >= MAX_CORRECTIONS:
                if n <= ACCEPT_MM and y <= ACCEPT_DEG:
                    self.log(f"  residual {n:.2f} mm after {corrections} corrections: within {ACCEPT_MM} mm, grasp")
                    lk["note"] = f"not converged under {CONVERGE_MM} mm, accepted under {ACCEPT_MM} mm"
                    return total, lk
                self.op("after_approach", "retry", {"reason": f"residual {n:.2f} mm / {y:.2f} deg after {corrections} corrections"})
                raise SoftFail(f"residual {n:.2f} mm after {corrections} corrections")
            new, step, hit = correct.step_toward(total, res)
            p = self.plan_total(new, kind="correction")
            self.rec["corrections"].append({"i": i, "residual": res, "step": step, "step_clamped": hit, "total_before": total,
                                            "total_after": p["used"], "total_clamped": p["clamped"]})
            self.move(f"correction {corrections + 1}", p["q_target"], SPEED["correct"], p)
            total = p["used"]
            corrections += 1
            self.budget = MAX_CORRECTIONS - corrections
            i += 1

    # ---------------------------------------------------------------- one round
    def run(self, k):
        self.k = k
        self.new_rec(k)
        self.log(f"=== ROUND {k} === {self.prior.summary()}")
        return self._guarded(k, self._run)

    def new_rec(self, k):
        self.no_recover = False
        self.s1_cam2, self.pb_at, self._pb_above = None, None, None
        self.rec = {"round_id": f"{pathlib.Path(str(self.cfg.get('set'))).name}/r{k}", "round": k, "set": str(self.cfg.get("set")),
                    "estimator": {"name": self.est.name, "ref": self.est.ref, "goal": self.est.goal_path, "calibrated": self.est.calibrated,
                                  "notes": self.est.notes},
                    "prior_before": self.prior.to_dict(), "looks": [], "corrections": [], "plans": [], "moves": [], "grip": [], "ops": [],
                    "vlm": {}, "workspace": [], "putback": {"align": [], "seat": [], "release": []}, "stills": [], "dry_run": self.dry,
                    "diagnose": bool(self.cfg.get("diagnose")), "no_align": bool(self.cfg.get("no_align"))}
        return self.rec

    def _guarded(self, k, body):
        try:
            body()
            self.rec["outcome"], self.rec["reason"] = "success", "all operations proceed"
        except SoftFail as e:
            self.rec["outcome"], self.rec["reason"] = "soft_fail", str(e)
            self.log(f"SOFT FAIL round {k}: {e}")
            self._recover_soft()
        except HardFail as e:
            # no STOP here: a check that aborts leaves the arm standing where it is (enabled, gripper as it is). STOP is sent only on a
            # motion anomaly, by monitored_move_j itself (envelope, mode, move_j error).
            self.rec["outcome"], self.rec["reason"] = "hard_fail", str(e)
            self.log(f"HARD FAIL round {k}: {e} (the arm stands where it is; resume: --resume putback when the plug is held)")
            if self.stage == "putback":
                self.retreat_after_putback()   # the plug not held: never wait stuck at the seat (am.11 addition)
                if not self.no_recover and self.cfg.get("recover_plug", True):
                    self.recover_after_putback()
        finally:
            self.stage = None
        return self.rec

    # ---------------------------------------------------------------- KIT-ADR-008 am.11: a failed put-back with the plug no longer held
    def recover_after_putback(self):
        """called on a hard fail of the put-back stage: gripper still holding -> the old path (hard fail, --resume putback); not holding ->
        recover_plug.Recovery (locate, pick, lift, hand-over or park). The round stays a failure unless the recovery put the plug back."""
        try:
            g = self.cell.gripper_state()
        except Exception as e:  # noqa: BLE001
            self.log(f"  recovery: gripper_state failed ({e}): no recovery")
            return None
        if grip_ok(g):
            self.log("  recovery: the plug is still held: no pick-up needed (resume with --resume putback)")
            return None
        r = self.run_recovery()
        self.rec["recovery"] = {kk: v for kk, v in r.items() if kk not in ("descent",)} | {"descent_steps": len(r.get("descent", []))}
        if r.get("outcome") == "put_back":
            self.rec["outcome"], self.rec["reason"] = "recovered", f"{self.rec['reason']}; recovered: {r.get('reason')}"
        else:
            self.rec["reason"] = f"{self.rec['reason']}; recovery {r.get('outcome')}: {r.get('reason')}"
        return r

    def run_recovery(self):
        import recover_plug
        cfg = {"program": self.cfg.get("program", C.PROGRAM), "dry_run": self.dry, "cam1_pose": self.cfg.get("cam1_pose"),
               "handover": self.handover_putback, "held_ref": getattr(self.aligner, "held", None)}
        cfg.update(self.cfg.get("recover_cfg") or {})
        rec = recover_plug.Recovery(self.cell, self.grab, cfg, log=self.log, fk=self.fk, taught=self.T, sleep=self.sleep,
                                    clear=self.clear, **(self.cfg.get("recover_kw") or {})).run()
        return rec

    def handover_putback(self):
        """the recovered plug, held along the tool axis, into the vision-aligned put-back (pull_out Jacobian, alignment, seat, release)"""
        gp = self.rec.get("_grasp_plan") or self.plan_total(self.prior.start_correction(), from_here=False)
        sub = {"outcome": None, "reason": None}
        saved = self.no_recover
        self.no_recover = True   # no second recovery from inside the hand-over
        try:
            pull = self.plan_transfer(C.PULL, gp)
            self.putback_and_finish(gp, pull)
            sub.update(outcome="success", reason="put back")
        except (HardFail, SoftFail) as e:
            sub.update(outcome="hard_fail", reason=str(e))
        finally:
            self.no_recover = saved
        return sub

    def _recover_soft(self):
        """soft fail: open, leave along the plug axis to pull_out (corrected when known), hover"""
        try:
            self.gripper("open (soft fail)", GRIP_OPEN)
            gp = self.rec.get("_grasp_plan")
            if gp is not None:
                pp = self.plan_transfer(C.PULL, gp)
                self.move("leave to pull_out_corrected (soft fail)", pp["q_target"], SPEED["leave"], pp)
            self.safe_hover("hover (soft fail)")
        except HardFail as e:
            self.rec["outcome"], self.rec["reason"] = "hard_fail", f"recovery after a soft fail: {e}"
            self.log(f"HARD FAIL during the soft-fail recovery: {e}")

    def _run(self):
        k = self.k
        self.clear("hover")
        self.move("hover pre_connector1", self.T[C.HOVER]["joints"], SPEED["hover"])
        fr = {"f": self.grab(f"r{k}_0_hover")}
        if self.oc_on:
            def regrab0():
                fr["f"] = self.grab(f"r{k}_0_hover_b")
            d = self.checked("before_round", "proceed", {}, lambda att: self.oc.check("before_round", k, att, cam1=fr["f"].get("cam1")),
                             regrab0)
        else:
            num = self.numeric_holder(fr["f"])
            h = self.holder("hover", "FULL", fr["f"])
            self.rec["vlm"]["hover"] = h
            d = self.checked("before_round", "abort" if num.get("state") == "EMPTY" else "proceed",
                             {"holder_numeric": num, "vlm_holder_second_opinion": h.get("state")})
        if d != "proceed":
            raise HardFail(f"before_round: {d} (the plug is not standing in the holder: put it back)")
        self.gripper("open", GRIP_OPEN)

        desired = self.prior.start_correction()
        p0 = self.plan_total(desired, from_here=False)
        self.rec["prior_start"] = p0["used"]
        self.clear("approach")
        tr = []
        self.move("approach1 + prior", p0["q_target"], SPEED["approach"], p0, trace=tr)
        self.rec["baseline"] = {"move": self.trace_summary(tr), "move_label": "approach1 + prior"}
        total = p0["used"]

        if self.est.name == "goal_image" and not self.est.calibrated and self.cfg.get("measure_jacobian", True):
            look0 = self.grab(f"r{k}_1_approach1_jacref")
            self.log("  no measured cam2 Jacobian at approach1: four guarded +-2 mm test moves (move_j via the FK)")
            p = self.measure_jacobian(total, look0, pose=C.LOOK)
            if p is not None and self.cfg.get("reload_estimator"):
                self.est = self.cfg["reload_estimator"]()
                self.rec["estimator"]["calibrated"] = self.est.calibrated

        self.budget = MAX_CORRECTIONS
        total, last = self.look_loop(total, desired)
        st = {"total": total, "last": last}
        if self.oc_on:
            def relook():
                st["total"], st["last"] = self.look_loop(st["total"], desired)
            d = self.checked("after_approach", "proceed", {"residual": last.get("residual"), "total": total},
                             lambda att: self.oc.check("after_approach", k, att, cam2=st["last"].get("cam2"), goal=self.est.goal_path)
                             if st["last"].get("cam2") else None, relook)
        else:
            k1 = self.vlm.approach(last["cam2"], self.est.goal_path) if last.get("cam2") else {"decision": None, "error": "no frame"}
            self.rec["vlm"]["approach_k1"] = k1
            builtin = "abort" if k1.get("decision") == "abort" and float(k1.get("confidence") or 0) >= 0.8 else "proceed"
            d = self.checked("after_approach", builtin, {"residual": last.get("residual"), "total": total, "vlm_k1": k1.get("decision")})
        total, last = st["total"], st["last"]
        if d != "proceed":
            raise SoftFail(f"after_approach: {d}")
        grasp_plan = self.plan_total(total, from_here=False)
        self.rec["_grasp_plan"] = grasp_plan

        g = self.gripper("close", GRIP_CLOSE)
        d = self.checked("after_grasp", "proceed" if grip_ok(g) else "retry",
                         {"width_mm": round((g.get("width") or 0) * 1000, 1), "grip_detected": g.get("grip_detected")})
        if d != "proceed":
            raise SoftFail(f"after_grasp: width {g.get('width')}, detected {g.get('grip_detected')}")
        f1, e1 = self.still(1, "approach1_closed")   # fingers closed, the plug still seated: the held-plug reference
        self.s1_cam2 = f1.get("cam2_bgr")
        self.rec["baseline"]["standstill"] = e1.get("sensors")

        pull = self.plan_transfer(C.PULL, grasp_plan)
        lift = self.plan_transfer(C.LIFT, grasp_plan)
        self.rec["pull_total"], self.rec["lift_total"] = pull["used"], lift["used"]
        self.clear("pull-out")
        self.move("pull_out_corrected", pull["q_target"], SPEED["pull"], pull)
        f2a, _ = self.still(2, "pull_out")
        self.rec.setdefault("held_plug", {})["S2_pull_out"] = self.held_shift(f2a, "S2 pull_out")
        self.move("lift_up_corrected", lift["q_target"], SPEED["lift"], lift)
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": "after pull", "width": g.get("width"), "grip_detected": g.get("grip_detected")})
        fr["f2"], _ = self.still(2, "lift_up")
        self.rec["held_plug"]["S2_lift_up"] = self.held_shift(fr["f2"], "S2 lift_up")
        ev = {"width_mm": round((g.get("width") or 0) * 1000, 1), "grip_detected": g.get("grip_detected")}
        if self.oc_on:
            def regrab2():
                fr["f2"] = self.grab(f"r{k}_2_lift_up_b")
            d = self.checked("after_grasp_pull", "proceed" if grip_ok(g) else "abort", ev,
                             lambda att: self.oc.check("after_grasp_pull", k, att, cam1=fr["f2"].get("cam1"), gripper=g), regrab2)
        else:
            h = self.holder("lift_up", "EMPTY", fr["f2"])
            self.rec["vlm"]["after_pull"] = h
            d = self.checked("after_grasp_pull", "abort" if (not grip_ok(g) or h.get("state") == "FULL") else "proceed",
                             {**ev, "vlm_holder": h.get("state")})
        if d != "proceed":
            raise HardFail(f"after_grasp_pull: {d}: holding {grip_ok(g)}")

        if self.cfg.get("insert"):   # KIT-ADR-008 am.14: the Port A insert as an adaptive stage (insert_stage.py)
            import insert_stage
            insert_stage.PortInsert(self).run(grasp_plan, pull)
            return
        if self.cfg.get("to_port"):
            self.to_port_and_back(grasp_plan)
            return
        self.putback_and_finish(grasp_plan, pull)

    def putback_and_finish(self, grasp_plan, pull):
        """the put-back stage (am.9), hover, after_put_back, and the round's totals"""
        k, fr = self.k, {}
        self.stage = "putback"
        self.clear("put-back")
        self.put_back(grasp_plan, pull)
        self.clear("return to hover")
        self.move("hover pre_connector1", self.T[C.HOVER]["joints"], SPEED["hover"])
        fr["f3"] = self.grab(f"r{k}_3_put_back")  # at the hover: the arm is out of cam1's view of the holder
        if self.oc_on:
            def regrab3():
                fr["f3"] = self.grab(f"r{k}_3_put_back_b")
            d = self.checked("after_put_back", "proceed", {},
                             lambda att: self.oc.check("after_put_back", k, att, cam1=fr["f3"].get("cam1")), regrab3)
        else:
            num = self.numeric_holder(fr["f3"])
            h = self.holder("put back", "FULL", fr["f3"])
            self.rec["vlm"]["after_putback"] = h
            d = self.checked("after_put_back", "abort" if num.get("state") == "EMPTY" else "proceed",
                             {"holder_numeric": num, "vlm_holder_second_opinion": h.get("state"),
                              "note": "the numeric holder check decides (am.7); Cosmos is a second opinion"})
        if d != "proceed":
            raise HardFail(f"after_put_back: {d} (the plug may not be back upright)")

        succ = grasp_plan["target_tcp"]
        self.rec["grasp_tcp"] = succ
        self.rec["total"] = C.correction_between(self.T[C.LOOK]["tcp_pose"], succ)
        self.rec["c1_samples"] = learnlog.look_labels(self.rec["looks"], succ)

    # ---------------------------------------------------------------- KIT-ADR-008 am.13: carry the held plug to Port A pre-insert and back
    def side_path(self):
        """[(name, joints, tcp_pose or None)] lift_up -> side-approach vias (KIT-ADR-004 am.6) -> lin_pre_insert; the vias through the
        reader of servo/retreat_home.py (side_approach.json next to key_poses.json); a via has no taught TCP (FK-anchored below)"""
        from servo import retreat_home
        kp = retreat_home.poses(C.program_dir(self.cfg.get("program", C.PROGRAM)) / "key_poses.json")
        vias = [(n, v["joints"][:6], None) for n, v in kp.items() if "tcp_pose" not in v]
        if not vias:
            raise HardFail("to-port: no side_approach.json vias in the program (KIT-ADR-004 am.6)")
        return vias + [(PRE_INSERT, self.T[PRE_INSERT]["joints"], self.T[PRE_INSERT]["tcp_pose"])]

    def plan_segments(self, q_start, tcp_start, targets, speeds):
        """every waypoint through guard.check_target (box, finite pose) and every joint segment through swept_ok (TCP inside the box in
        x / y and never below the lower of its two ends - 5 mm) and the cable-wind limit (no joint turns more than CABLE_WIND_MAX_DEG in one
        carried segment); all planned before any motion. -> [segment dict]"""
        import recover_plug as RP
        segs, q0, z0 = [], list(q_start), float(tcp_start[2])
        for (name, q1, tcp), sp in zip(targets, speeds):
            A = RP.anchor_of(self.fk, self.T, q1)
            tcp1 = list(tcp) if tcp is not None else C.pose_from_T(A @ self.fk(np.array(q1, float)))
            g = guard.check_target(tcp1, None, "look")
            A0 = RP.anchor_of(self.fk, self.T, q0)
            z1_a0 = float((A0 @ self.fk(np.array(q1, float)))[2, 3])   # the end under the segment's anchor (FK-anchored vias: anchors differ by mm)
            ok_sw, sw = RP.swept_ok(self.fk, A0, q0, q1, z_min=min(z0, tcp1[2], z1_a0) - SWEPT_MARGIN_M)
            dq = np.degrees(np.array(q1, float) - np.array(q0, float))
            seg = {"to": name, "q_target": [float(v) for v in q1], "target_tcp_mm": C.mm(tcp1[:3]), "tcp_source": "taught" if tcp else "FK",
                   "speed": sp, "guard_ok": g.ok, "guard_reasons": g.reasons, "swept_ok": ok_sw, "swept": sw,
                   "dq_max_deg": round(float(np.abs(dq).max()), 1), "dq_max_joint": int(np.abs(dq).argmax()) + 1}
            seg["cable_ok"] = seg["dq_max_deg"] <= CABLE_WIND_MAX_DEG
            segs.append(seg)
            self.log(f"  plan segment -> {name}: TCP {seg['target_tcp_mm']} mm ({seg['tcp_source']}), guard {'OK' if g.ok else 'REJECT'}, "
                     f"swept {'OK' if ok_sw else 'REJECT'} z_min {sw['z_min_mm']} mm, max joint turn {seg['dq_max_deg']} deg (J{seg['dq_max_joint']})"
                     f"{'' if seg['cable_ok'] else ' CABLE WIND REJECT'}, {sp} rad/s")
            q0, z0 = list(q1), float(tcp1[2])
        bad = [s for s in segs if not (s["guard_ok"] and s["swept_ok"] and s["cable_ok"])]
        if bad:
            b = bad[0]
            wind = "" if b["cable_ok"] else (f" cable wind: J{b['dq_max_joint']} turns {b['dq_max_deg']} deg "
                                             f"(> {CABLE_WIND_MAX_DEG:.0f}, KIT-ADR-004 am.7)")
            raise HardFail(f"to-port plan rejected at -> {b['to']}: guard {b['guard_reasons']} swept {b['swept']['bad']}{wind} (no motion sent)")
        return segs

    def grip_watch(self):
        """None while the plug is held; a reason after GRIP_BAD_READS consecutive bad answers (not held, or gripper_state raised): one
        flaky read must not stop the arm in free space with the plug held (resume_putback retries the same call 5 times)"""
        try:
            g = self.cell.gripper_state()
            bad = None if grip_ok(g) else f"width {g.get('width')}, detected {g.get('grip_detected')}"
        except Exception as e:  # noqa: BLE001
            bad = f"gripper_state failed: {type(e).__name__}: {e}"
        if bad is None:
            self._grip_bad = 0
            return None
        self._grip_bad = getattr(self, "_grip_bad", 0) + 1
        self.log(f"  grip watch: bad read {self._grip_bad}/{GRIP_BAD_READS} ({bad})")
        return f"grip lost while carrying the plug ({bad}; {self._grip_bad} bad reads in a row)" if self._grip_bad >= GRIP_BAD_READS else None

    def carry(self, segs, tag):
        """the planned segments with the workspace check before each and the grip watched during each (a loss stops the arm where it
        is: monitored_move_j sends cell.stop() mid-move; HardFail, no further motion)"""
        self._grip_bad = 0
        for s in segs:
            self.clear(f"{tag} -> {s['to']}")
            try:
                self.move(f"{tag} -> {s['to']}", s["q_target"], s["speed"], watch=self.grip_watch)
            except HardFail as e:
                if "grip lost" in str(e):
                    self.op("carry_grip", "abort", {"segment": s["to"], "reason": str(e)})
                raise

    def to_port_and_back(self, grasp_plan):
        """am.13: the plug held at lift_up_corrected -> side vias -> lin_pre_insert (stop, stills, op at_pre_insert) -> reverse vias ->
        lift_up_corrected -> hover, the plug still held. NO insert motion."""
        k, tp = self.k, self.rec.setdefault("to_port", {})
        self.stage = "to_port"
        lift = self.plan_transfer(C.LIFT, grasp_plan)
        st = self.cell.state()
        path = self.side_path()
        speeds = [PORT_SPEED["free"]] * (len(path) - 1) + [PORT_SPEED["approach"]]
        out = self.plan_segments(st["position"][:6], st["tcp_pose"], path, speeds)
        back_t = list(reversed(path[:-1])) + [("lift_up_corrected", lift["q_target"], lift["target_tcp"]),
                                              (C.HOVER, self.T[C.HOVER]["joints"], self.T[C.HOVER]["tcp_pose"])]
        back_s = [PORT_SPEED["approach"]] + [PORT_SPEED["free"]] * (len(back_t) - 1)
        q_pre, tcp_pre = path[-1][1], path[-1][2]
        back = self.plan_segments(q_pre, tcp_pre, back_t, back_s)
        tp["plan_out"], tp["plan_back"] = out, back
        self.carry(out, "to-port")

        s = self.cell.state()
        f, missing = None, ["cam1", "cam2"]
        for attempt in range(1, MAX_STILL_GRABS + 1):
            f = self.grab(f"r{k}_4_pre_insert" + ("" if attempt == 1 else f"_g{attempt}"))
            missing = [c for c in ("cam1", "cam2") if not f.get(c)]
            if not missing:
                break
            if self.dry:
                break
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": "at lin_pre_insert", "width": g.get("width"), "grip_detected": g.get("grip_detected")})
        ev = {"tcp_mm": C.mm(s["tcp_pose"][:3]), "tcp_pose": s["tcp_pose"], "taught_tcp_mm": C.mm(tcp_pre[:3]),
              "tcp_dev_mm": round(math.dist(s["tcp_pose"][:3], tcp_pre[:3]) * 1000, 2), "width_mm": round((g.get("width") or 0) * 1000, 2),
              "grip_detected": g.get("grip_detected"), "grip_ok": grip_ok(g), "cam1": f.get("cam1"), "cam2": f.get("cam2"),
              "stills_missing": missing, "grabs": attempt}
        tp["pre_insert"] = ev
        if not grip_ok(g):
            self.op("at_pre_insert", "abort", {**ev, "reason": "plug not held at lin_pre_insert: stop where it stands"})
            raise HardFail(f"at_pre_insert: plug not held (width {g.get('width')}): the arm stands at lin_pre_insert")
        if missing and not self.dry:
            self.op("at_pre_insert", "abort", {**ev, "reason": f"no fresh {missing} still after {attempt} grabs; the plug is held: carried back"})
            self.carry(back, "back")
            raise HardFail(f"at_pre_insert: no fresh {missing} still after {attempt} grabs (carried back to the hover, plug held)")
        self.op("at_pre_insert", "proceed", {**ev, "note": ("dry-run: no frames" if (missing and self.dry) else "stills taken") +
                                                       "; NO insert in this mode (KIT-ADR-008 am.13): carry back"})
        self.carry(back, "back")
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": "back at hover", "width": g.get("width"), "grip_detected": g.get("grip_detected")})
        tp["end"] = {"at": C.HOVER, "plug_held": grip_ok(g)}
        self.log(f"  to-port done: back at the hover holding the plug (width {g.get('width')}); put it back with --resume putback")
        succ = grasp_plan["target_tcp"]
        self.rec["grasp_tcp"] = succ
        self.rec["total"] = C.correction_between(self.T[C.LOOK]["tcp_pose"], succ)
        self.rec["c1_samples"] = learnlog.look_labels(self.rec["looks"], succ)

    # ---------------------------------------------------------------- resume: put the held plug back (after a hard fail at lift_up)
    def resume_putback(self, k, total, source):
        """recover + enable when not ready, refuse unless the plug is held, then the put-back stage of a full round at the given grasp
        total (tool delta from the taught approach1), hover, after_put_back, learnlog line (written by the caller)"""
        self.k = k
        self.new_rec(k)
        self.rec["resumed"] = {"stage": "putback", "total_from": source, "total": total}
        self.log(f"=== RESUME PUT-BACK (round {k}) === grasp total {fmt(total)} from {source}")

        def body():
            s = self.cell.state()
            if s.get("mode") != "ready":
                self.log(f"  mode {s.get('mode')}: recover() {self.cell.recover()}")
                self.sleep(1.0)
                self.log(f"  enable(True) {self.cell.enable(True)}")
                self.sleep(1.0)
                s = self.cell.state()
                if s.get("mode") != "ready":
                    raise HardFail(f"still not ready after recover() + enable(True): mode {s.get('mode')}")
            g = None
            for _ in range(5):
                try:
                    g = self.cell.gripper_state()
                    break
                except Exception as e:  # noqa: BLE001
                    self.log(f"  gripper_state retry: {e}")
                    self.sleep(1.0)
            self.rec["grip"].append({"label": "resume", "width": (g or {}).get("width"), "grip_detected": (g or {}).get("grip_detected")})
            if not grip_ok(g):
                self.op("resume_holding", "abort", {"gripper": g})
                raise HardFail(f"REFUSED: the plug is not held (width {(g or {}).get('width')}, detected {(g or {}).get('grip_detected')})")
            self.op("resume_holding", "proceed", {"width_mm": round(g["width"] * 1000, 1), "grip_detected": g.get("grip_detected")})
            grasp_plan = self.plan_total(total, from_here=False)
            if not grasp_plan["ok"]:
                raise HardFail("resume: grasp plan not OK: " + "; ".join(grasp_plan["reasons"]))
            self.rec["_grasp_plan"] = grasp_plan
            pull = self.plan_transfer(C.PULL, grasp_plan)
            self.rec["pull_total"] = pull["used"]
            self.putback_and_finish(grasp_plan, pull)
        return self._guarded(k, body)


    # ---------------------------------------------------------------- put-back, vision-aligned (KIT-ADR-008 am.9), diagnosed (S3-S6)
    def plug_offset_note(self):
        al = self.aligner
        if al is not None and getattr(al, "held", None) is not None:
            return f"plug offset in the gripper MEASURED against the held-plug reference {getattr(al, 'dir', '')}/{align.REF_CAM2}"
        return ("plug offset in the gripper NOT measured by the alignment (no held-plug reference cam2_pull_out_aligned.jpg): it registers "
                "the scene only; the S1 -> S3 held-plug shift below is the measurement of the plug in the fingers")

    def align_loop(self, total, note):
        """am.9 alignment that stops chasing noise: accept at |err| < ALIGN_MM; stop when a step did not reduce the error, or after
        MAX_ALIGN_STEPS; then the BEST measured pose (moved back to it when the last one is not the best) is used, not the last one;
        a best error above ACCEPT_MM is a hard fail (the plug still held above the holder)"""
        k, al, pb = self.k, self.aligner, self.rec["putback"]
        best, prev, stop = None, None, None
        for i in range(MAX_ALIGN_STEPS + 1):
            f = self.grab(f"r{k}_pb_align_i{i}")
            import cv2
            m = al.measure(f.get("cam2_bgr"), cv2.imread(f["cam1"]) if f.get("cam1") else None)
            m.update({"i": i, "cam2": f.get("cam2"), "cam1": f.get("cam1"), "total": total, "plug_offset": note})
            pb["align"].append({kk: v for kk, v in m.items() if kk != "cam2_bgr"})
            if not m.get("ok"):
                self.op("putback_align", "abort", {"i": i, "error": m.get("error"), "measure": m})
                raise HardFail(f"put-back alignment: {m.get('error')} (the plug is still in the gripper above the holder)")
            self.log(f"  align {i}: plug vs opening {m['err_mm']:.2f} mm {m['err_deg']:.2f} deg (scene {m['d_scene_px']} px, plug "
                     f"{m['d_plug_px']} px, ncc {m['plug_ncc']}); {note.split(':')[0]}")
            if best is None or m["err_mm"] < best["err_mm"]:
                best = {"i": i, "err_mm": m["err_mm"], "err_deg": m["err_deg"], "total": dict(total)}
            if m["err_mm"] < align.ALIGN_MM and m["err_deg"] <= align.ALIGN_DEG:
                self.op("putback_align", "proceed", {"i": i, "err_mm": m["err_mm"], "err_deg": m["err_deg"], "cam1": m.get("cam1"),
                                                     "plug_offset": note})
                return total
            if prev is not None and m["err_mm"] >= prev:
                stop = f"step {i} did not reduce the error ({prev:.2f} -> {m['err_mm']:.2f} mm): stop chasing noise"
                break
            if i == MAX_ALIGN_STEPS:
                stop = f"{i} steps without |err| < {align.ALIGN_MM} mm"
                break
            prev = m["err_mm"]
            new, step, hit = correct.step_toward(total, m["move"])
            p = self.plan_total(new, kind="correction", pose=C.PULL)
            self.move(f"put back: align step {i + 1}", p["q_target"], SPEED["correct"], p)
            total = p["used"]
        ev = {"stopped": stop, "best_i": best["i"], "best_err_mm": best["err_mm"], "best_err_deg": best["err_deg"], "plug_offset": note}
        if best["err_mm"] > ACCEPT_MM or best["err_deg"] > align.ALIGN_DEG:
            self.op("putback_align", "abort", {**ev, "reason": f"best error over {ACCEPT_MM} mm / {align.ALIGN_DEG} deg"})
            raise HardFail(f"put-back alignment: best {best['err_mm']:.2f} mm / {best['err_deg']:.2f} deg after {stop}")
        if best["total"] != total:
            p = self.plan_total(best["total"], kind="correction", pose=C.PULL)
            self.move(f"put back: back to the best align pose (look {best['i']})", p["q_target"], SPEED["correct"], p)
            total = p["used"]
        self.op("putback_align", "proceed", {**ev, "note": "the best measured pose, not the last"})
        return total

    def put_back(self, grasp_plan, pull):
        k, al, pb = self.k, self.aligner, self.rec["putback"]
        P = self.T[C.PULL]
        self.move("put back: stop above the holder (pull_out_corrected)", pull["q_target"], SPEED["putback"], pull)
        self.pb_at, self._pb_above = "above", pull
        note = self.plug_offset_note()
        pb["plug_offset"] = note
        if self.cfg.get("no_align"):
            self.op("putback_align", "proceed", {"SKIPPED": "--no-align: seat at the grasp total (the pose the plug came out of)",
                                                 "plug_offset": note})
            above = pull
            seat = self.plan_transfer("grasp1", grasp_plan)
            total = dict(pull["used"])
        else:
            total = dict(pull["used"])
            why = al.why_unavailable() if al is not None else "no aligner"
            if al is not None and al.available and not al.calibrated and not self.dry and self.cfg.get("measure_jacobian", True):
                look = self.grab(f"r{k}_pb_jacref")
                self.log("  no measured cam2 Jacobian at pull_out: four guarded +-2 mm test moves with the plug held, above the holder")
                fit = self.measure_jacobian(total, look, pose=C.PULL, ref_size=align.GOAL_SIZE)
                al.set_jacobian(fit)
                why = al.why_unavailable()
            if why is None and self.dry:  # the dry-run has no stream frames: nothing to measure, go on to the plans
                why = "alignment unavailable in dry-run"
            if why is None:
                total = self.align_loop(total, note)
            else:
                self.op("putback_align", "proceed", {"ALIGNMENT UNAVAILABLE": why, "plug_offset": note,
                                                     "fallback": "seat at the pose the plug came out of (grasp corrected), seat + release checks"})
            above = self.plan_total(total, kind="correction", from_here=False, pose=C.PULL)
            L = correct.base_displacement(P["tcp_pose"], above["target_tcp"])
            seat = correct.transfer_plan(self.T["grasp1"]["joints"], self.T["grasp1"]["tcp_pose"], L, above["used"]["dyaw_deg"], fk=self.fk)
        self._pb_above = above
        pb["above_total"], pb["seat_target_tcp"], pb["no_align"] = total, seat["target_tcp"], bool(self.cfg.get("no_align"))

        for attempt in range(1, MAX_SEAT_TRIES + 1):
            trace = []
            r = self.move(f"put back: push along the axis to the seat (try {attempt})", seat["q_target"], SPEED["seat"], seat, trace=trace)
            self.pb_at = "seat"
            fs, e3 = self.still(3, f"seat_closed_t{attempt}")
            sc = align.seat_check(r.get("tcp_after") or self.cell.state()["tcp_pose"], seat["target_tcp"], fs.get("cam2_bgr"),
                                  al.held if al is not None else None)
            jam = self.jam_check(trace, e3.get("sensors") or {})
            held = self.held_shift(fs, "S3")
            pb["seat"].append({"attempt": attempt, **sc, "cam2": fs.get("cam2"), "jam": jam, "held_plug_vs_S1": held})
            pb.setdefault("traces", {})[f"seat_t{attempt}"] = trace
            self.op("putback_jam", "jam" if jam.get("jam") else ("not measured" if jam.get("jam") is None else "no jam"),
                    {"attempt": attempt, **jam, "note": "advisory: the TCP check decides"})
            if sc["ok"]:
                self.op("putback_seat", "proceed", {"attempt": attempt, **sc, "held_plug_vs_S1": held})
                break
            self.op("putback_seat", "retry" if attempt < MAX_SEAT_TRIES else "abort", {"attempt": attempt, **sc})
            if attempt == MAX_SEAT_TRIES:
                raise HardFail(f"put-back seat check failed {attempt} times (gripper still closed on the plug): {sc}")
            self.move("put back: lift back above the holder (still holding)", above["q_target"], SPEED["seat"], above)
            self.pb_at = "above"

        for regrasp in range(MAX_REGRASPS + 1):
            self.gripper("open after the seat check", GRIP_OPEN)
            if regrasp == 0:
                self.still(4, "seat_open")
                self.sleep(S5_DELAY_S if not self.dry else 0)
                self.still(5, f"seat_open_{S5_DELAY_S:g}s")
            else:
                self.sleep(1.0 if not self.dry else 0)
            trace = []
            self.move("slow leave to above the holder", above["q_target"], SPEED["leave"] if regrasp == 0 else 0.03, above, trace=trace)
            self.pb_at = "above"
            pb.setdefault("traces", {})[f"leave_{regrasp}"] = trace
            box = {}

            def usable(f):
                box["r"] = self.release_estimate(f)
                return box["r"]["any"]
            fr, e6 = self.still(6, "after_leave" + (f"_rg{regrasp}" if regrasp else ""), usable=usable, retry_op="putback_release")
            est = box.get("r") or self.release_estimate(fr)
            hanging, num = est["cam2"], est["cam1"]
            pb["release"].append({"regrasp": regrasp, "cam2_plug": hanging, "holder_numeric": num, "cam1": fr.get("cam1"),
                                  "cam2": fr.get("cam2"), "grabs": e6.get("grabs")})
            if not est["any"]:
                if self.dry:
                    self.op("putback_release", "proceed", {"regrasp": regrasp, "DRY-RUN": "no frames: the release is not measured"})
                    return
                self.op("putback_release", "abort", {"regrasp": regrasp, "reason": f"no cam2 or cam1 estimate after {e6.get('grabs')} grabs: "
                                                                                    "fail-closed, never proceed blind"})
                raise HardFail(f"release check: no cam2 / cam1 estimate after {e6.get('grabs')} grabs (fail-closed)")
            if hanging is None and num.get("state") == "EMPTY":
                self.op("putback_release", "abort", {"regrasp": regrasp, "cam2_plug": None, "holder_numeric_cam1": "EMPTY",
                                                     "reason": "cam2 not measured and cam1 sees the holder EMPTY"})
                raise HardFail("release check: cam1 holder EMPTY, cam2 not measured")
            if not (hanging and hanging["hanging"]):
                self.op("putback_release", "proceed", {"regrasp": regrasp, "cam2_plug": hanging, "holder_numeric_cam1": num.get("state"),
                                                       "note": "the hover column test (op_check after_put_back) decides"})
                return
            if regrasp == MAX_REGRASPS:
                self.op("putback_release", "abort", {"regrasp": regrasp, "cam2_plug": hanging})
                self.no_recover = True   # the plug hangs on the open gripper, it is not on the table
                raise HardFail(f"the plug came out with the gripper {regrasp + 1} times")
            self.op("putback_release", "retry", {"regrasp": regrasp, "cam2_plug": hanging, "action": "re-grasp and push again"})
            self.move("re-grasp: down to the seat (open)", seat["q_target"], SPEED["seat"], seat)
            self.pb_at = "seat"
            g = self.gripper("re-grasp close", GRIP_CLOSE)
            if not grip_ok(g):
                raise HardFail(f"re-grasp: not holding (width {g.get('width')}), the plug state is unknown")
            r = self.move("re-grasp: push to the seat again", seat["q_target"], SPEED["seat"], seat)
            sc = align.seat_check(r.get("tcp_after") or self.cell.state()["tcp_pose"], seat["target_tcp"])
            pb["seat"].append({"attempt": f"regrasp {regrasp + 1}", **sc})
            if not sc["ok"]:
                raise HardFail(f"re-grasp seat check failed: {sc}")

    def release_estimate(self, f):
        """cam2 seated strip (hanging or seated) and cam1 numeric holder state; any = at least one of them answered"""
        import cv2
        c2 = None
        if f.get("cam2_bgr") is not None:
            st = align.seated_strip(f["cam2_bgr"])
            if st.get("seated") is not None:
                c2 = {**st, "hanging": st["seated"] is False}
        img = cv2.imread(f["cam1"]) if f.get("cam1") else None
        c1 = align.holder_numeric(img) if img is not None else {"state": None, "error": "no cam1 frame"}
        return {"cam2": c2, "cam1": c1, "any": c2 is not None or c1.get("state") is not None}

    # ---------------------------------------------------------------- diagnostic stills S1-S6 (root-cause analysis 2026-12-13, 1.4)
    def sensors(self):
        """gripper width + grip_detected, TCP, joint currents and tracking error (target_position - position) at standstill"""
        out = {}
        try:
            g = self.cell.gripper_state()
            out.update(width_mm=round((g.get("width") or 0) * 1000, 2), grip_detected=g.get("grip_detected"))
        except Exception as e:  # noqa: BLE001
            out["gripper"] = f"gripper_state failed: {type(e).__name__}: {e}"
        try:
            s = self.cell.state()
            out["tcp_mm"] = C.mm(list(s["tcp_pose"])[:3])
            cur, tp = s.get("current"), s.get("target_position")
            out["current"] = [round(float(v), 3) for v in cur[:6]] if cur else "not available"
            eff, wr = s.get("effort"), s.get("wrench")   # cell_api state(): effort (Nm) and the TCP wrench; no current / target_position
            out["effort"] = [round(float(v), 3) for v in eff[:6]] if eff else "not available"
            out["wrench"] = [round(float(v), 3) for v in wr[:6]] if wr else "not available"
            out["tracking_deg"] = (round(max(abs(math.degrees(a - b)) for a, b in zip(tp[:6], s["position"][:6])), 4) if tp
                                   else "not available")
        except Exception as e:  # noqa: BLE001
            out["state"] = f"state failed: {type(e).__name__}: {e}"
        return out

    def still(self, n, label, usable=None, retry_op=None):
        """a diagnostic still S<n>: fresh cam1 + cam2 (the frame sources wait for the stream frame counter to advance; a frame that
        is not fresh is an error, never an old frame) + sensors; up to MAX_STILL_GRABS grabs while a camera is missing (or usable(f)
        is False); a still that is still missing is marked missing, it never counts as a pass. -> (frame, entry)"""
        tag = f"r{self.k}_S{n}_{label}"
        f, missing, tags, g = {}, ["cam1", "cam2"], [], 0
        for g in range(1, MAX_STILL_GRABS + 1):
            t = tag if g == 1 else f"{tag}_g{g}"
            tags.append(t)
            f = self.grab(t)
            missing = [c for c in ("cam1", "cam2") if not f.get(c)]
            rec = f.get("record") if isinstance(f.get("record"), dict) else {}
            if rec.get("fresh") is False:
                missing.append("fresh")
            ok = (not missing) if usable is None else bool(usable(f))
            if ok or self.dry:
                break
            if g < MAX_STILL_GRABS:
                self.op(retry_op or f"still_S{n}", "retry", {"still": f"S{n}", "label": label, "grab": g, "missing": missing,
                                                             "action": "re-grab"})
        entry = {"still": f"S{n}", "label": label, "tags": tags, "grabs": g, "missing": missing, "ok": not missing,
                 "cam1": f.get("cam1"), "cam2": f.get("cam2"), "sensors": self.sensors()}
        if self.dry and missing:
            entry["note"] = "dry-run: no stream frames"
        self.rec.setdefault("stills", []).append(entry)
        self.op(f"still_S{n}", "logged" if not missing else "missing", entry)
        return f, entry

    @staticmethod
    def load_of(d):
        """joint load of a state / trace sample: motor current when the state has it, else the joint effort (cell_api: Nm)"""
        for k in ("current", "effort"):
            v = d.get(k)
            if isinstance(v, (list, tuple)) and v:
                return k, [float(x) for x in v[:6]]
        return None, None

    @staticmethod
    def trace_summary(trace):
        loads = [Round.load_of(s) for s in trace]
        kind = next((k for k, _ in loads if k), None)
        cur = [v for k, v in loads if k == kind and v]
        fz = [float(s["wrench"][2]) for s in trace if s.get("wrench")]
        trk = [max(abs(math.degrees(a - b)) for a, b in zip(s["target_position"], s["position"]))
               for s in trace if s.get("target_position") and s.get("position")]
        return {"samples": len(trace), "load": kind, "current_max": [round(max(abs(float(c[i])) for c in cur), 3) for i in range(6)] if cur else None,
                "wrench_fz_range": [round(min(fz), 2), round(max(fz), 2)] if fz else None,
                "tracking_max_deg": round(max(trk), 4) if trk else None, "tracking_end_deg": round(trk[-1], 4) if trk else None}

    def jam_check(self, push_trace, seat_sensors):
        """advisory jam indication at the seat (the TCP check still decides): tracking error at the end of the push, joint current
        rise during the push over the approach1 move, and the standstill currents at the seat (S3) over the same pose closed on the
        seated plug (S1, the baseline); thresholds of recover_plug.ContactMonitor. Missing state fields are 'not available'."""
        import recover_plug as RP
        base = self.rec.get("baseline") or {}
        push = self.trace_summary(push_trace)
        reasons, notes = [], []

        def rise(now, ref, what):
            hit = [i for i, (v, b) in enumerate(zip(now, ref)) if abs(float(v)) - abs(float(b)) > max(RP.CUR_ABS, RP.CUR_REL * abs(float(b)))]
            if hit:
                reasons.append(f"{what}: current rise on J{','.join(str(i + 1) for i in hit)} (now {[round(float(v), 2) for v in now]}, "
                               f"baseline {[round(float(v), 2) for v in ref]})")
        if push["tracking_end_deg"] is None:
            notes.append("tracking: not available (no target_position)")
        elif push["tracking_end_deg"] > RP.TRACK_DEG:
            reasons.append(f"tracking error {push['tracking_end_deg']:.3f} deg > {RP.TRACK_DEG} at the end of the push")
        bm = (base.get("move") or {}).get("current_max")
        if push["current_max"] and bm:
            rise(push["current_max"], bm, "push vs the approach1 move")
        else:
            notes.append("push current: not available")
        b1 = base.get("standstill") or {}
        k1, s1 = self.load_of(b1)
        k3, s3 = self.load_of(seat_sensors)
        if s1 and s3 and k1 == k3:
            rise(s3, s1, f"S3 standstill vs S1 (same pose, closed on the seated plug; {k3})")
        else:
            notes.append("standstill joint load: not available")
        w1, w3 = b1.get("wrench"), seat_sensors.get("wrench")
        if isinstance(w1, list) and isinstance(w3, list):
            df = math.dist(w3[:3], w1[:3])
            if df > JAM_FORCE_N:
                reasons.append(f"TCP force differs by {df:.1f} N from S1 (S1 {w1[:3]}, S3 {w3[:3]}; ASSUMED threshold {JAM_FORCE_N} N)")
        else:
            notes.append("wrench: not available")
        measured = len(notes) < 4
        return {"jam": bool(reasons) if measured else None, "reasons": reasons, "notes": notes, "push": push,
                "baseline": {"move": base.get("move"), "standstill_load": s1, "load": k1}, "seat_standstill_load": s3}

    def held_shift(self, f, tag):
        """the plug in the fingers vs the S1 reference (cam2 closed on the seated plug at the grasp pose): px and, with the measured
        approach1 Jacobian, mm"""
        ref = getattr(self, "s1_cam2", None)
        if ref is None:
            return {"measured": False, "reason": "no S1 reference (cam2 at approach1 with the fingers closed)"}
        if f.get("cam2_bgr") is None:
            return {"measured": False, "reason": f"no cam2 frame at {tag}"}
        if "jac_approach1" not in self.cfg:
            from servo import jacobian as J
            self.cfg["jac_approach1"] = J.load_jacobian(C.LOOK)
        r = {"measured": True, "ref": "S1", "at": tag, **align.held_plug_shift(f["cam2_bgr"], ref, self.cfg.get("jac_approach1"))}
        self.log(f"  held plug {tag} vs S1: ({r['dx_px']:+.2f}, {r['dy_px']:+.2f}) px"
                 + (f" = ({r['dx_mm']:+.2f}, {r['dy_mm']:+.2f}) mm" if "dx_mm" in r else "") + f" (response {r['response']})")
        return r

    # ---------------------------------------------------------------- KIT-ADR-008 am.11 addition: never wait stuck after a put-back fail
    def safe_hover(self, label):
        """to the hover from wherever the arm is, through recover_plug.safe_move_to (current pose guard, swept path, a vertical lift
        first when needed, else no motion)"""
        import recover_plug as RP
        try:
            return RP.safe_move_to(self.cell, self.fk, self.T, self.T[C.HOVER]["joints"], self.T[C.HOVER]["tcp_pose"],
                                   lambda lb, q, sp: self.move(lb, q, sp), label, SPEED["hover"], log=self.log, clear=self.clear)
        except RP.PathBlocked as e:
            raise HardFail(f"{label}: {e} (no motion)")

    def retreat_after_putback(self):
        """a put-back hard fail with the plug NOT held: open fully, leave slowly along the plug axis to above the holder (when the arm is
        at the seat), then the hover through the path check. The plug held: the old path (stand, --resume putback). Not ready after a
        STOP: stand (no automatic re-enable here)."""
        try:
            g = self.cell.gripper_state()
        except Exception as e:  # noqa: BLE001
            self.log(f"  retreat: gripper_state failed ({e}): the arm stands")
            return None
        if grip_ok(g):
            return None
        rt = self.rec.setdefault("retreat", {"from": getattr(self, "pb_at", None)})
        try:
            s = self.cell.state()
            if s.get("mode") != "ready":
                rt["result"] = f"not ready (mode {s.get('mode')}): the arm stands"
                self.log(f"  retreat: {rt['result']}")
                return rt
            if (g.get("width") or 0) < 0.05:
                self.gripper("open (retreat)", GRIP_OPEN)
            above = getattr(self, "_pb_above", None)
            if getattr(self, "pb_at", None) == "seat" and above is not None:
                self.move("retreat: slow leave along the plug axis to above the holder", above["q_target"], SPEED["leave"], above)
                self.pb_at = "above"
            rt["hover_path"] = self.safe_hover("retreat: hover")
            rt["result"] = "at the hover"
            self.log("  retreat: at the hover (gripper open)")
        except HardFail as e:
            rt["result"] = f"retreat failed: {e}"
            self.log(f"  retreat failed: {e} (the arm stands where it is)")
        return rt

# ---------------------------------------------------------------- the cycle
def finish_round(rec, prior, paths, dry, log=print, learn=True):
    """learnlog line + prior update or failure record; returns the line written (dry: what would be written). learn=False (--diagnose):
    the line is written (marked diagnose) but the prior is neither updated nor saved"""
    rec = {k: v for k, v in rec.items() if not k.startswith("_")}
    if rec["outcome"] == "success" and learn:
        prior.update_success(rec["total"], {"round_id": rec["round_id"]})
    if dry:
        log(f"  dry-run: would append to rounds.jsonl ({len(rec.get('c1_samples', []))} C1 samples) and "
            + (("update the prior -> " + prior.summary()) if (rec["outcome"] == "success" and learn) else
               "NOT update the prior (--diagnose)" if rec["outcome"] == "success" else "append to failures.jsonl"))
        return rec
    line = learnlog.append_round(paths["rounds"], rec)
    if rec["outcome"] == "success" and not learn:
        log("  --diagnose: the prior is not updated")
    elif rec["outcome"] == "success":
        prior.save(paths["prior"])
        log(f"  prior updated: {prior.summary()}")
    else:
        record_failure(paths["failures"], {"round_id": rec["round_id"], "outcome": rec["outcome"], "reason": rec["reason"],
                                           "looks": rec.get("looks"), "ops": rec.get("ops")})
    return line


def write_round_report(set_dir, rec):
    p = pathlib.Path(set_dir) / "report.md"
    lines = [f"## Round {rec['round']}: {rec['outcome'].upper()} ({rec['reason']})", "",
             f"- estimator {rec['estimator']['name']} (ref {rec['estimator']['ref']}, Jacobian {'measured' if rec['estimator']['calibrated'] else 'NOMINAL'})",
             f"- prior before: n {rec['prior_before']['n_success']}, start {fmt(rec.get('prior_start', {}))}"]
    for lk in rec.get("looks", []):
        lines.append(f"- look {lk['i']}: residual {fmt(lk['residual']) if lk.get('residual') else 'none'} at commanded total "
                     f"{fmt(lk['commanded_total'])}")
    for c in rec.get("corrections", []):
        lines.append(f"- correction: step {fmt(c['step'])}{' (clamped)' if c['step_clamped'] else ''} -> total {fmt(c['total_after'])}")
    for o in rec.get("ops", []):
        lines.append(f"- op {o['op']}: {o['decision']} ({o['source']})")
    if rec.get("total"):
        lines.append(f"- applied total correction: {fmt(rec['total'])}; C1 samples {len(rec.get('c1_samples', []))}")
    for st in rec.get("stills", []):
        lines.append(f"- still {st['still']} {st['label']}: {'missing ' + str(st['missing']) if st['missing'] else 'ok'} "
                     f"({st['grabs']} grab(s)); width {st['sensors'].get('width_mm')} mm, current {st['sensors'].get('current')}")
    for kk, hp in (rec.get("held_plug") or {}).items():
        lines.append(f"- held plug {kk} vs S1: " + (f"({hp['dx_px']:+.2f}, {hp['dy_px']:+.2f}) px" + (
            f" = ({hp['dx_mm']:+.2f}, {hp['dy_mm']:+.2f}) mm" if "dx_mm" in hp else "") if hp.get("measured") else hp.get("reason", "")))
    for sc in rec.get("putback", {}).get("seat", []):
        hp, jm = sc.get("held_plug_vs_S1") or {}, sc.get("jam") or {}
        lines.append(f"- seat {sc.get('attempt')}: TCP dev {sc.get('tcp_dev_mm')} mm; jam {jm.get('jam')} {jm.get('reasons', '')}; held plug "
                     + (f"({hp['dx_px']:+.2f}, {hp['dy_px']:+.2f}) px" + (f" = ({hp['dx_mm']:+.2f}, {hp['dy_mm']:+.2f}) mm" if "dx_mm" in hp else "")
                        if hp.get("measured") else str(hp.get("reason"))))
    if rec.get("putback", {}).get("plug_offset"):
        lines.append(f"- {rec['putback']['plug_offset']}")
    if rec.get("retreat"):
        lines.append(f"- RETREAT after the put-back fail (am.11 addition): from {rec['retreat'].get('from')}: {rec['retreat'].get('result')}")
    if rec.get("recovery"):
        rv = rec["recovery"]
        lines.append(f"- RECOVERY (KIT-ADR-008 am.11): {rv.get('outcome')}: {rv.get('reason')}; locate {rv.get('locate', {}).get('xy')}, "
                     f"tries {rv.get('tries')}, descent steps {rv.get('descent_steps')}")
    import insert_stage
    lines += insert_stage.report_lines(rec, fmt)
    lines.append(f"- moves: {len(rec.get('moves', []))}, max joint error "
                 f"{max([m.get('joint_err_deg') or 0 for m in rec.get('moves', [])] or [0]):.3f} deg")
    with open(p, "a") as fh:
        fh.write("\n".join(lines) + "\n\n")
    return p


def maybe_retrain(paths, every, log=print):
    rounds = learnlog.read_rounds(paths["rounds"])
    n = sum(1 for r in rounds if r.get("outcome") == "success")
    if every and n and n % every == 0:
        lg = open(paths["root"] / "retrain.log", "a")
        p = subprocess.Popen(["bash", str(HERE / "retrain.sh")], stdout=lg, stderr=subprocess.STDOUT, start_new_session=True,
                             cwd=str(C.TASK))
        log(f"  retrain.sh started in the background (pid {p.pid}, {n} successful rounds), log {paths['root'] / 'retrain.log'}")
        return p
    return None


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rounds", type=int, nargs="?", default=1)
    ap.add_argument("--resume", choices=("putback",), default=None,
                    help="putback: the plug is held (e.g. after a hard fail at lift_up): recover/enable, put it back as in a round, hover, log")
    ap.add_argument("--putback-only", action="store_true", help="same as --resume putback")
    ap.add_argument("--recover-plug", action="store_true", help="KIT-ADR-008 am.11: pick up a dropped plug (locate cam1, refine cam2, descend to "
                                                                "contact, grasp, lift) and hand it to the put-back or park it held at lift_up")
    ap.add_argument("--to-port", action="store_true", help="KIT-ADR-008 am.13: the adaptive grasp + pull, then carry the plug along the side "
                                                         "vias to lin_pre_insert (Port A), stop, stills, op at_pre_insert, carry back to "
                                                         "the hover holding it. NO insert. One round.")
    ap.add_argument("--insert", action="store_true", help="KIT-ADR-008 am.14: the adaptive grasp + pull, carry to Port A, aim (all axes, "
                                                        "Jacobian at the look pose), insert in 1 mm FK steps with checks, verify, release, "
                                                        "leave; back out and retry up to --insert-tries; else carry back and put back. One round.")
    ap.add_argument("--port-look-pose", default="lin_pre_insert", help="--insert: where cam2 aims (a taught pose with a run-5 frame)")
    ap.add_argument("--port-goal", default=None, help="--insert: cam2 goal frame at the look pose (default: the run-5 teach frame)")
    ap.add_argument("--insert-axis", choices=("taught", "pull"), default="taught",
                    help="--insert: taught insert -> deep axis, or the mirror of the measured pull direction (37 deg apart on run 5)")
    ap.add_argument("--insert-tries", type=int, default=3)
    ap.add_argument("--no-port-cam2-steps", action="store_true", help="--insert: no cam2 look after each insert step")
    ap.add_argument("--no-align", action="store_true", help="skip the put-back alignment: seat at the grasp total (the pose the plug came "
                                                           "out of); the separating experiment of the put-back root cause")
    ap.add_argument("--diagnose", action="store_true", help="the separating experiment (root cause 2026-12-13, 1.4): one round, --no-align, "
                                                            "all stills S1-S6, no retrain, no prior update")
    ap.add_argument("--no-recover", action="store_true", help="a failed put-back with the plug not held stays a hard stop (no pick-up)")
    ap.add_argument("--cam1-pose", choices=("calib", "board_quad", "override"), default=None, help="cam1 pose source for the locate")
    ap.add_argument("--dry-plug", default=None, help="dry-run --recover-plug: the true plug 'x,y,yaw' (mm, deg) for the rendered cam2 frames "
                                                     "(default: the cam1 locate + (-5, -6) mm, +8 deg)")
    ap.add_argument("--dry-contact-mm", type=float, default=None, help="dry-run --recover-plug: a stall this many mm above the grasp height")
    ap.add_argument("--total", default=None, help="resume: grasp total 'dx,dy,dz,dyaw' (mm, deg) from the taught approach1 "
                                                   "(default: the last line of rounds.jsonl, else the prior start)")
    ap.add_argument("--estimator", default="goal_image", help="goal_image (default) | c1 | c2")
    ap.add_argument("--estimator-ref", choices=("taught", "success"), default=None)
    ap.add_argument("--goal", default=None, help="goal cam2 frame (default: the program's taught approach1 frame)")
    ap.add_argument("--program", default=C.PROGRAM)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--frames", nargs="*", default=None, help="dry-run: cam2 files for the looks (in order; the last repeats)")
    ap.add_argument("--cam1", default=None, help="dry-run: a cam1 file for the holder questions")
    ap.add_argument("--no-vlm", action="store_true", help="no Cosmos calls (op_check gets --no-cosmos)")
    ap.add_argument("--no-op-check", action="store_true", help="dry-run: do not call op_check.py on the frame files")
    ap.add_argument("--no-jacobian-measure", action="store_true", help="do not measure the cam2 Jacobian when it is missing")
    ap.add_argument("--retrain-every", type=int, default=10)
    ap.add_argument("--state-dir", default=None, help="folder of prior.json / rounds.jsonl (default local-only/vision/adaptive)")
    ap.add_argument("--set", default=None, help="run folder (default runs/<date>-adaptive[-sim]-<HHMM>)")
    backend.add_cli(ap)
    return ap.parse_args(argv)


def resume_total(a, rounds_path, prior):
    """(total, source) for --resume putback"""
    if a.total:
        v = [float(x) for x in a.total.split(",")]
        return C.delta_dict((v + [0, 0, 0, 0])[:4]), "--total"
    rs = learnlog.read_rounds(rounds_path)
    if rs:
        r = rs[-1]
        if r.get("total"):
            return {kk: r["total"][kk] for kk in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}, f"rounds.jsonl {r.get('round_id')} total"
        if r.get("corrections"):
            return dict(r["corrections"][-1]["total_after"]), f"rounds.jsonl {r.get('round_id')} last correction"
        if r.get("prior_start"):
            return dict(r["prior_start"]), f"rounds.jsonl {r.get('round_id')} prior start"
    return prior.start_correction(), "prior start (no rounds.jsonl line)"


def dry_recovery_setup(a, taught, fk, set_dir):
    """dry-run --recover-plug: a SensorFakeCell standing above the holder with the gripper open (a put-back just failed), cam1 from --cam1
    (default: a real frame with a lying plug), cam2 rendered from the true plug (--dry-plug)"""
    import cv2
    import recover_plug as RP
    cam1 = a.cam1 or str(RUNS / "2026-12-13-cycle-pull-0022" / "cam1" / "r2_0_hover.jpg")
    m1 = RP.Cam1Model(a.cam1_pose)
    L = RP.locate_cam1(cv2.imread(cam1), m1)
    if a.dry_plug:
        x, y, yaw = (float(v) for v in a.dry_plug.split(","))
        true_xy, true_yaw = [x / 1000, y / 1000], yaw
    elif L["ok"]:
        true_xy, true_yaw = [L["xy"][0] - 0.005, L["xy"][1] - 0.006], L["yaw_deg"] + 8.0
    else:
        true_xy, true_yaw = [0.52, 0.045], 70.0
    zs = L["surface_z"] if L.get("ok") else RP.TABLE_Z
    contact = None if a.dry_contact_mm is None else zs + RP.GRASP_H + a.dry_contact_mm / 1000
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL, close_width=0.0132, contact_z=contact)
    cell.width, cell.detect = 0.1, False
    print(f"  dry-run recovery: cam1 {cam1}; true plug ({true_xy[0] * 1000:.1f}, {true_xy[1] * 1000:.1f}) mm yaw {true_yaw:.1f} deg"
          + (f"; stall {a.dry_contact_mm} mm above the grasp height" if contact else ""))
    return cell, RP.SynthFrames(cell, cam1, RP.Cam2Model(), true_xy, true_yaw, zs + RP.PLUG_H)


def main(argv=None):
    a = parse(argv)
    backend.apply_cli(a)  # before any state path or child process: VISION_BACKEND is inherited
    if a.putback_only:
        a.resume = "putback"
    if a.diagnose:
        if a.to_port or a.recover_plug:
            print("REFUSED: --diagnose does not combine with --to-port / --recover-plug")
            return 2
        a.no_align = True
        if a.rounds != 1 and not a.resume:
            print(f"  --diagnose: one round, not {a.rounds}")
            a.rounds = 1
    if a.insert:
        if a.to_port or a.resume or a.recover_plug or a.diagnose:
            print("REFUSED: --insert does not combine with --to-port / --resume / --recover-plug / --diagnose")
            return 2
        if a.rounds != 1:
            print(f"  --insert: one round, not {a.rounds}")
            a.rounds = 1
    if a.to_port:
        if a.resume or a.recover_plug:
            print("REFUSED: --to-port does not combine with --resume / --recover-plug")
            return 2
        if a.rounds != 1:
            print(f"  --to-port: one round (the plug stays held at the hover), not {a.rounds}")
            a.rounds = 1
    dry = a.dry_run
    root = pathlib.Path(tempfile.mkdtemp(prefix="adaptive-dry-")) if dry and not a.state_dir else C.adaptive_dir(a.state_dir)
    paths = {"root": root, "prior": root / "prior.json", "rounds": root / "rounds.jsonl", "failures": root / "failures.jsonl"}
    set_dir = pathlib.Path(a.set) if a.set else ((root / "set") if dry else RUNS / f"{datetime.date.today()}-{backend.label('adaptive')}-{time.strftime('%H%M')}")
    set_dir.mkdir(parents=True, exist_ok=True)
    import estimators
    try:
        mk = lambda: estimators.load(a.estimator, ref=a.estimator_ref, goal=a.goal, program=a.program)  # noqa: E731
        est = mk()
    except estimators.EstimatorUnavailable as e:
        print(f"REFUSED before any motion: {e}")
        return 3
    prior = Prior.load(C.adaptive_dir(a.state_dir) / "prior.json") if dry else Prior.load(paths["prior"])
    taught = C.taught_poses(a.program)
    fk = correct.default_fk()
    if dry:
        cell = FakeCell(taught, fk, start=C.HOVER)
        frames = FileFrames(set_dir, cell, cam2=a.frames, cam1=a.cam1)
        vlm = NoVLM() if a.no_vlm or not a.cam1 else CosmosVLM(log_path=set_dir / "supervisor.jsonl")
        oc = OpCheck(set_dir, no_cosmos=a.no_vlm) if (a.frames and not a.no_op_check) else None  # file checks only, no grab
        sleep = lambda s: None  # noqa: E731
    else:
        from cells import connect_real
        cell = connect_real()
        oc = OpCheck(set_dir, no_cosmos=a.no_vlm)
        frames = OpCheckFrames(oc, cell) if oc.available else StreamFrames(set_dir, cell)
        vlm = NoVLM() if a.no_vlm else CosmosVLM(log_path=set_dir / "supervisor.jsonl")
        sleep = time.sleep
    print(f"adaptive: {a.rounds} round(s), estimator {est.name} (ref {est.ref}, Jacobian {'measured' if est.calibrated else 'NOMINAL: will be measured'}),"
          f" goal {est.goal_path}, {'DRY-RUN (no robot)' if dry else 'LIVE ' + backend.describe()}, set {set_dir}, state {root}"
          + (" | DIAGNOSE: --no-align, stills S1-S6, no retrain, no prior update" if a.diagnose else
             " | --no-align" if a.no_align else ""))
    for n in est.notes:
        print("  note:", n)
    cfg = {"program": a.program, "dry_run": dry, "set": set_dir, "ops_path": set_dir / "adaptive_ops.jsonl", "measure_jacobian": not a.no_jacobian_measure,
           "reload_estimator": mk, "jacobian_root": (root / "jacobians") if dry else None,
           "aligner": align.PutBackAligner(a.state_dir), "recover_plug": not a.no_recover, "cam1_pose": a.cam1_pose,
           "to_port": a.to_port, "no_align": a.no_align, "diagnose": a.diagnose,
           "insert": a.insert, "port_look": a.port_look_pose, "port_goal": a.port_goal, "insert_axis": a.insert_axis,
           "insert_tries": a.insert_tries, "no_port_cam2_steps": a.no_port_cam2_steps, "state_dir": a.state_dir}
    print(f"  op_check: {'yes (' + str(oc.script) + ')' if oc is not None and oc.available else 'no: built-in checks'}; frames "
          f"{type(frames).__name__}")
    if a.recover_plug and dry:
        cell, frames = dry_recovery_setup(a, taught, fk, set_dir)
    rnd = Round(cell, frames, est, vlm, oc, prior, cfg, fk=fk, taught=taught, sleep=sleep)
    if a.recover_plug:
        rnd.k = 1
        rnd.new_rec(1)
        rnd.rec["resumed"] = {"stage": "recover_plug"}
        r = rnd.run_recovery()
        rnd.rec["recovery"] = {kk: v for kk, v in r.items() if kk != "descent"} | {"descent_steps": len(r.get("descent", []))}
        rnd.rec["outcome"] = "recovered" if r.get("outcome") == "put_back" else "hard_fail"
        rnd.rec["reason"] = f"recover-plug {r.get('outcome')}: {r.get('reason')}"
        (set_dir / "recovery.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
        write_round_report(set_dir, rnd.rec)
        if not dry:
            learnlog.append_round(paths["root"] / "recoveries.jsonl", {kk: v for kk, v in rnd.rec.items() if not kk.startswith("_")})  # not rounds.jsonl: --resume reads its last line
        print(f"RECOVER PLUG {str(r.get('outcome')).upper()}: {r.get('reason')} -> {set_dir}")
        return {"put_back": 0, "held_parked": 2}.get(r.get("outcome"), 1)
    if a.resume == "putback":
        total, src = resume_total(a, C.adaptive_dir(a.state_dir) / "rounds.jsonl", prior)
        if dry:  # the fake arm stands where the live one does: at lift_up_corrected, disabled, holding the plug
            g = correct.joint_delta_for_tool_delta(taught[C.LOOK]["joints"], total["dx_mm"], total["dy_mm"], total["dz_mm"], total["dyaw_deg"],
                                                   tcp_taught=taught[C.LOOK]["tcp_pose"], fk=fk)
            L = correct.base_displacement(taught[C.LOOK]["tcp_pose"], g["target_tcp"])
            cell.q = np.array(correct.transfer_plan(taught[C.LIFT]["joints"], taught[C.LIFT]["tcp_pose"], L, total["dyaw_deg"], fk=fk)["q_target"])
            cell.width, cell.detect, cell.mode = 0.0122, True, "disabled"
        rec = rnd.resume_putback(1, total, src)
        finish_round(rec, prior, paths, dry, learn=not a.diagnose)
        write_round_report(set_dir, rec)
        print(f"RESUME PUT-BACK {rec['outcome'].upper()}: {rec['reason']} -> {set_dir}")
        return 0 if rec["outcome"] == "success" else 1
    ok, soft_row = 0, 0
    for k in range(1, a.rounds + 1):
        rec = rnd.run(k)
        finish_round(rec, prior, paths, dry, learn=not a.diagnose)
        write_round_report(set_dir, rec)
        if rec["outcome"] == "success":
            ok, soft_row = ok + 1, 0
            print(f"ROUND {k} OK: total {fmt(rec['total'])}" + (" (to-port: plug held at the hover)" if a.to_port else ""))
            if not dry and not backend.is_sim() and not a.diagnose:  # sim and diagnose rounds never retrain the shared models
                maybe_retrain(paths, a.retrain_every)
        elif rec["outcome"] == "soft_fail":
            soft_row += 1
            if soft_row >= 2:
                print("STOP: two soft fails in a row")
                break
        else:
            print(f"STOP: hard fail: {rec['reason']}")
            break
    print(f"ADAPTIVE DONE ok={ok}/{a.rounds} -> {set_dir} ({prior.summary()})")
    return 0 if ok == a.rounds else 1


if __name__ == "__main__":
    sys.exit(main())
