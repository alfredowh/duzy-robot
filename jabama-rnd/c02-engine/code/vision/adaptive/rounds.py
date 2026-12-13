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

CONVERGE_MM, CONVERGE_DEG = 0.5, 1.0   # KIT-ADR-008 am.15: centre axis AND angle, both limits
ACCEPT_MM, ACCEPT_DEG = 2.0, 2.0
MAX_CORRECTIONS, MAX_GRABS = 3, 3
GRIP_MIN_M, GRIP_MAX_M = 0.010, 0.014   # the sim (and the OLD real fingers): 11.9-12.3 mm on an SFP
CELL_GRIP_WINDOW_M = (0.026, 0.034)     # the NEW real fingers close on an SFP at 30.5 mm (run grasp-real-1242); main() applies it on the cell
GRIP_OPEN, GRIP_CLOSE = (0.1, 20.0), (0.0, 40.0)  # 40 N: the owner asked for care when closing on the plug in the holder (2026-12-13); the seat slip is handled by the S1-vs-S3 check, not by force
JOINT_ERR_MAX_DEG = 0.1
SPEED = {"hover": 0.25, "approach": 0.12, "correct": 0.03, "jacobian": 0.03, "pull": 0.1, "lift": 0.1, "putback": 0.1, "seat": 0.05,
         "leave": 0.05}
JAC_STEP_MM = 2.0
JAC_YAW_DEG = 1.0
# KIT-ADR-008 am.15/am.16: the yaw is corrected ONLY through a measured, well-conditioned 3x3 response at the look pose (servo/jacobian.py
# yaw_response_ok); without it the loop stays translation-only and logs why. The assumed response (image deg = tool deg, 2x2 J for x/y)
# diverged on the arm: every yaw step about doubled the yaw (runs 0051, 0251, 0301 at the grasp; 0310, 0315 above the holder).
CORRECT_GRASP_YAW = True
SEAT_SLIP_UNMEASURED = "not_entered"   # S3 slip unmeasured although the frames have texture (the plug view changed vs S1): treated as not
                                       # entered (back out, push again, never release). "proceed" keeps the old behaviour. OPEN: owner decision
BACK_OUT_MM = 5.0
# KIT-ADR-008 am.18 (team, not BB): the seat push stops on CONTACT, not at a fixed TCP depth. Free part at SPEED["seat"] down to
# SEAT_FREE_MM above the seat target, then SEAT_STEP_MM steps at <= SEAT_STEP_MM_S along the pull axis; after each step SEAT_READS
# standstill reads (median) after SEAT_SETTLE_S. Contact = |I| of J2 / J3 over the free-space standstill value of the same push by more
# than SEAT_CUR_RISE_A (a current-only hit is confirmed by a second read set), OR every tracking read > SEAT_TRACK_DEG, OR the gripper
# width dropped by more than SEAT_SLIP_WIDTH_MM (the plug slid in the fingers). Never deeper than SEAT_BUDGET_MM below the target.
# Contact more than SEAT_EARLY_MM above the target = not entering: no release; back out SEAT_BACKOFF_MM, re-centre (translation only),
# retry once, else hard fail holding the plug at the hover.
SEAT_PUSH = "stepped"
SEAT_FREE_MM, SEAT_STEP_MM, SEAT_STEP_MM_S, SEAT_BUDGET_MM = 3.0, 0.5, 3.0, 1.0
SEAT_EARLY_MM, SEAT_BACKOFF_MM = 1.5, 3.0
SEAT_CUR_RISE_A = {"J2": 0.5, "J3": 0.35}   # ASSUMED from the logs (am.18): above the 0.40 A (J2) / 0.21 A (J3) single-read standstill
                                            # spread at one pose; the first live stepped run calibrates it (per-step reads are logged)
CONTACT_J15_RISE_A, CONTACT_J15_SUM_A = 0.4, 0.6   # PROVISIONAL, as the insert jam watch (free-space J1-J5 sum <= 0.06 A in sim I2)
# --approach-standoff (coordinator 2026-12-13, the first real run on a retargeted program): look at approach1 + MM along the tool axis, then
# descend in APPROACH_STEP_MM steps at <= APPROACH_STEP_MM_S with the seat push's contact check; the contact height measures the real z error
APPROACH_STEP_MM, APPROACH_STEP_MM_S = 1.0, 3.0
SEAT_TRACK_DEG = 0.05      # settled tracking at the end of the logged pushes: 0.002-0.01 deg
SEAT_SLIP_WIDTH_MM = 0.25  # gripper width S2 -> S3: 0.42-0.45 mm drop on the three 50 px slips (0303, 0310, 0325 r2), 0.00 on 0325 r1
SEAT_READS, SEAT_SETTLE_S, SEAT_READ_DT = 5, 0.3, 0.05
SIM_STEP_OVERHEAD_S = 4.0  # SimCell only: a 1 mm step took 1.8-2.3 s for a 0.34 s nominal (run adaptive-sim-1010 S1); the cell keeps the plain ceiling
SEAT_STEP_CEIL_S = 3.0     # a seat step that has not returned after max(this, 10x its nominal time) is stopped (step_move)
PRE_INSERT = "lin_pre_insert"
INSERT_WATCH_S = 0.1   # the watch poll during the insert stage: a load spike within a 1 mm step is caught while the arm moves
PORT_SPEED = {"free": 0.15, "approach": 0.05}   # KIT-ADR-008 am.13: carried free segments <= 0.15 rad/s, the segment at the port 0.05
SWEPT_MARGIN_M = 0.005
HOLDER_SCENE_DISAGREE_MM = 1.0   # holder-local vs whole scene at approach1 (coordinator 2026-12-13, as the port): above -> one re-look
HOLDER_REPEAT_MM = 0.3           # the re-look must repeat within this for the holder-local to decide
LINK_ERRORS = ("Unreachable", "Timeout", "ConnectionError", "ConnectionResetError", "BrokenPipeError")   # cell_api / socket link failures
CAM1_LOGGED_ONLY_NOTE = ("--no-op-check, live sim: the cam1 holder ROIs are for the old cam1 mount; the numeric holder verdict is logged, not "
                        "deciding; the gripper / grip / TCP checks decide")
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


def set_grip_window():
    """the SFP grip window of the backend's fingers, here and in the modules the round calls (first_plug, recover_plug); the sim keeps
    10-14 mm, the cell takes CELL_GRIP_WINDOW_M (plug_profile.install overrides it again for --plug)"""
    global GRIP_MIN_M, GRIP_MAX_M
    win = (0.010, 0.014) if backend.is_sim() else CELL_GRIP_WINDOW_M
    GRIP_MIN_M, GRIP_MAX_M = win
    for mod in ("recover_plug", "first_plug", "servo.first_plug"):
        m = sys.modules.get(mod)
        if m is not None and hasattr(m, "GRIP_MIN_M"):
            m.GRIP_MIN_M, m.GRIP_MAX_M = win
    try:
        import recover_plug as _rp
        _rp.GRIP_MIN_M, _rp.GRIP_MAX_M = win
    except Exception:  # noqa: BLE001
        pass
    return win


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
    def cam1_holder_logged_only(self):
        """--no-op-check on a LIVE SIM run (refused on the cell): the cam1 holder ROIs belong to the old cam1 mount (station-now sim, 2026-12-13):
        op_check is off and the numeric holder verdict is logged, not deciding; the gripper / grip / TCP checks still decide"""
        return bool(self.cfg.get("cam1_holder_logged_only"))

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
    def move(self, label, q, speed, plan=None, watch=None, trace=None, watch_s=None):
        """watch_s: poll interval of `watch` (default: INSERT_WATCH_S while the insert stage runs, else the cells default 0.5 s)"""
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
        if watch_s is None and watch is not None and self.stage == "insert":
            watch_s = INSERT_WATCH_S
        r = monitored_move_j(self.cell, q, speed, sleep=self.sleep, watch=watch, trace=trace, **({"watch_s": watch_s} if watch_s else {}))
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

    def numeric_holder(self, frame, regrab_tag=None):
        """the numeric holder check (solution/runtime seg_check nearest reference): the decider (KIT-ADR-008 am.7). F6: an UNSURE
        verdict re-grabs up to 2 more cam1 frames (regrab_tag) and takes the majority; still UNSURE reads as not FULL (state EMPTY)"""
        if not frame.get("cam1"):
            return {"state": None, "error": "no cam1 frame"}
        import cv2
        r = align.holder_numeric(cv2.imread(frame["cam1"]))
        if r.get("state3") != "UNSURE" or not regrab_tag or self.dry:
            return r
        res = [r]
        for i in (1, 2):
            f = self.grab(f"{regrab_tag}_hn{i}")
            if f.get("cam1"):
                res.append(align.holder_numeric(cv2.imread(f["cam1"])))
        v = align.holder_numeric_vote(res)
        self.log(f"  numeric holder UNSURE at {regrab_tag}: votes {v['votes']} -> {v['state3']}")
        return v

    def holder(self, tag, expect, frame):
        if not frame.get("cam1"):
            return {"state": None, "error": "no cam1 frame"}
        r = self.vlm.holder(frame["cam1"])
        self.log(f"  VLM holder at {tag}: {r.get('state')} (expect {expect}) {r.get('votes', '')}")
        return r

    def bootstrap_upright(self, ans):
        """--capture-refs ONLY (the new cam1 mount's first real run, person at the pedal): before_round's op_check cannot judge the plug
        before the EMPTY holder reference exists (it is captured at lift_up of this very run): an answer whose only non-ok check is
        holder_upright UNSURE "no EMPTY reference" proceeds, logged as a bootstrap. Any other answer is returned unchanged."""
        import json as _json
        if not self.cfg.get("capture_refs") or not ans or ans.get("decision") == "proceed":
            return ans
        checks = ((ans.get("evidence") or {}).get("checks") or ans.get("checks") or [])
        bad = [c for c in checks if c.get("ok") is not True]
        # the Cosmos holder check (K0, Reason1) crops the holder by the OLD cam1 mount's coordinates (real 12:46: "EMPTY" on a seated plug):
        # on the new mount's bootstrap round it is logged only; the person at the pedal is the check (KIT-ADR-008 am.22 exc.3 / am.23)
        bad = [c for c in bad if not any(t in str(c.get("name", "")).lower() for t in ("cosmos", "vlm"))]
        if bad and all(c.get("name") == "holder_upright" and "no EMPTY reference" in _json.dumps(c, default=str) for c in bad):
            note = ("BOOTSTRAP (--capture-refs): no EMPTY holder reference of the new cam1 mount yet (captured at lift_up of this run); "
                    "the plug's upright state is NOT checked by cam1 before this round - the person at the pedal is the check")
            self.log(f"  before_round: {note}")
            return {**ans, "decision": "proceed", "bootstrap": note, "decision_op_check": ans.get("decision")}
        return ans

    def capture_seg_ref(self, kind, frame):
        """--capture-refs (cell: the new cam1 mount's first run, person at the pedal; sim: for tests): the cam1 holder reference of the new
        mount, `full` at the hover before the approach, `empty` at lift_up after the pull (arm and plug clear of the holder region in the
        new view, checked on sim run H3); autorun/refs/cam1_<kind>_holder_<backend>.jpg (the upright check's EMPTY reference), an existing
        file archived to refs/oldmount/. rec["captured_refs"]."""
        if not self.cfg.get("capture_refs") or self.dry or not frame.get("cam1"):
            return None
        import shutil
        d = C.VISION / "autorun" / "refs"
        out = d / f"cam1_{kind}_holder_{backend.name()}.jpg"
        if out.is_file():
            (d / "oldmount").mkdir(exist_ok=True)
            shutil.copy2(out, d / "oldmount" / f"{out.stem}_{time.strftime('%Y%m%d-%H%M%S')}{out.suffix}")
        shutil.copy2(frame["cam1"], out)
        self.rec.setdefault("captured_refs", []).append({"kind": kind, "file": str(out), "from": str(frame["cam1"])})
        self.log(f"  --capture-refs: {kind} holder reference -> {out}")
        return out

    def ws_write_ref(self, pose):
        """--ws-write-refs (SIM ONLY): when `pose` has no own sim cam1 workspace reference, write one from a fresh frame now
        (workspace_clear.py --write-ref --pose); recorded in rec["ws_refs_written"]. No-op on the cell, in a dry run or without the flag."""
        cap = bool(self.cfg.get("capture_refs")) and not backend.is_sim()   # cell: --capture-refs (the new mount's first run)
        if self.dry or not pose or not (cap or (self.cfg.get("ws_write_refs") and backend.is_sim())) or (pose == "home" and not cap):
            return None
        if cap and pose in self.__dict__.setdefault("_captured_ws", set()):
            return None
        sys.path.insert(0, str(WORKSPACE_CLEAR.parent))
        import workspace_clear as wsc
        _, _, fallback = wsc.ref_for_pose(pose)
        if cap:
            self._captured_ws.add(pose)   # once per pose and run: the new mount's references (an old-mount file exists but is stale)
        elif not fallback:
            return None
        r = subprocess.run([sys.executable, str(WORKSPACE_CLEAR), "--write-ref", "--pose", pose] + (["--capture-refs"] if cap else []),
                           capture_output=True, text=True, timeout=60)
        line = ((r.stdout or r.stderr).strip().splitlines()[-1:] or [""])[0][:300]
        self.rec.setdefault("ws_refs_written", []).append({"pose": pose, "rc": r.returncode, "line": line})
        self.log(f"  workspace ref for {pose}: rc {r.returncode} {line[:160]}")
        return r.returncode

    def clear(self, segment, pose=None):
        """KIT-ADR-012 am.1: the work area must be free before every motion segment (autorun/workspace_clear.py, fresh cam1);
        pose = the taught pose the arm stands at now (F5: its cam1 reference; unknown -> home reference with a warning)"""
        if self.dry or not WORKSPACE_CLEAR.is_file():
            self.log(f"  workspace check before {segment}: {'skipped (dry-run)' if self.dry else 'workspace_clear.py missing'}")
            return
        self.ws_write_ref(pose)   # --ws-write-refs (sim only): the pose reference from the state the round checks in
        for attempt in range(1, 4):
            cmd = [sys.executable, str(WORKSPACE_CLEAR)] + (["--pose", pose] if pose else [])
            if getattr(self.oc, "set", None) is not None:
                cmd += ["--save-dir", str(self.oc.set / "cam1")]  # the judged frame is kept as evidence
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            line = (r.stdout or r.stderr).strip().splitlines()[-1:] or [""]
            self.rec["workspace"].append({"segment": segment, "pose": pose, "attempt": attempt, "rc": r.returncode, "line": line[0][:300]})
            if r.returncode == 0:
                return
            self.log(f"  workspace check before {segment}: rc {r.returncode} {line[0][:160]} (attempt {attempt}/3)")
            self.sleep(5.0)
        raise HardFail(f"workspace not clear before {segment}: {line[0][:160]}")

    # ---------------------------------------------------------------- Jacobian + yaw response (KIT-ADR-010, KIT-ADR-008 am.15)
    def image_shift(self, cur_bgr, ref_bgr, size):
        """cam2 now vs a reference at the same pose: dict(dx_px, dy_px, rot_deg, conf) in the `size` pixel frame (estimate_offset, the
        scene above the masked plug: the same measurement the goal_image estimator makes against its goal)"""
        import cv2
        from servo import offset as off
        rs = lambda im: cv2.resize(im, size, interpolation=cv2.INTER_AREA)  # noqa: E731
        o = off.estimate_offset(rs(cur_bgr), rs(ref_bgr))
        return {"dx_px": float(o["dx_px"]), "dy_px": float(o["dy_px"]), "rot_deg": float(o["rot_deg"]), "conf": float(o["conf"])}

    def response(self, pose):
        """the measured Jacobian file of `pose` (cached) -> (fit or None, yaw_ok, why)"""
        from servo import jacobian as jac
        cache = self.__dict__.setdefault("_resp", {})
        if pose not in cache:
            cache[pose] = jac.load_jacobian(pose, root=self.cfg.get("jacobian_root"))
        fit = cache[pose]
        ok, why = jac.yaw_response_ok(fit)
        if ok and not CORRECT_GRASP_YAW:
            ok, why = False, "CORRECT_GRASP_YAW is off"
        if ok and self.cfg.get("yaw_correct", "auto") == "off":
            ok, why = False, "--yaw-correct off (measure only)"
        return fit, ok, why

    def needs_probe(self, pose):
        """measure at `pose` now? no file, no 3x3 in it, or --measure-response (re-measure)"""
        if not self.cfg.get("measure_jacobian", True):
            return False
        if self.cfg.get("measure_response") and pose not in self.__dict__.get("_probed", set()):
            return True
        fit, _, _ = self.response(pose)
        return fit is None or not fit.get("J3")

    def measure_jacobian(self, total, look, pose=C.LOOK, ref_size=None, yaw=True):
        """guarded test moves around taught `pose` + total (move_j via correct.py, guard kind offset): +-2 mm tool x / y and (yaw) +-1 deg
        about the tool z; the cam2 change against the frame at the pose (dx px, dy px, rot deg) -> the 2x2 J (translation moves) and the 3x3
        response with its cross terms (all moves), saved as jacobians/<pose>.json"""
        from servo import jacobian as jac
        from servo.first_plug import check_fit
        size = ref_size or (self.est.goal.shape[1], self.est.goal.shape[0])
        ref = look.get("cam2_bgr")
        tests = [("+x", (JAC_STEP_MM, 0, 0)), ("-x", (-JAC_STEP_MM, 0, 0)), ("+y", (0, JAC_STEP_MM, 0)), ("-y", (0, -JAC_STEP_MM, 0))]
        if yaw:
            tests += [("+yaw", (0, 0, JAC_YAW_DEG)), ("-yaw", (0, 0, -JAC_YAW_DEG))]
        moves, shifts = [], []
        for name, step in tests:
            tgt = C.compose(total, {"dx_mm": step[0], "dy_mm": step[1], "dz_mm": 0.0, "dyaw_deg": step[2]})
            p = self.plan_total(tgt, kind="offset", pose=pose)
            self.move(f"jacobian {pose} {name}", p["q_target"], SPEED["jacobian"], p)
            f = self.grab(f"r{self.k}_jac_{pose}_{name.replace('+', 'p').replace('-', 'm')}")
            if not self.dry:
                if ref is None or f.get("cam2_bgr") is None:
                    raise HardFail(f"jacobian {pose} {name}: no cam2 frame")
                o = self.image_shift(f["cam2_bgr"], ref, size)
                if o["conf"] < 0.5:
                    raise HardFail(f"jacobian {pose} move {name}: confidence {o['conf']:.2f} < 0.5")
                moves.append(list(step))
                shifts.append([o["dx_px"], o["dy_px"], o["rot_deg"]])
            back = self.plan_total(total, kind="offset", pose=pose)
            self.move(f"jacobian {pose} back from {name}", back["q_target"], SPEED["jacobian"], back)
        self.__dict__.setdefault("_probed", set()).add(pose)
        if self.dry:
            self.log(f"  jacobian {pose}: dry-run, nothing measured or saved")
            return None
        tm = [m[:2] for m in moves[:4]]
        fit = jac.fit_jacobian(tm, [sh[:2] for sh in shifts[:4]])
        why = check_fit(fit)
        if why:
            raise HardFail(f"degenerate Jacobian at {pose} rejected: {why} (not saved)")
        extra = {"moves_mm": tm, "shifts_px": [sh[:2] for sh in shifts[:4]], "step_mm": JAC_STEP_MM, "pixel_frame": list(size),
                 "how": "adaptive/rounds.py: move_j via the differential FK (correct.py), frames resized to the reference frame size"}
        if yaw:
            f3 = jac.fit_response3(moves, shifts)
            extra.update(f3, moves3=moves, shifts3=shifts, yaw_step_deg=JAC_YAW_DEG,
                         how3="image [dx px, dy px, rot deg] = J3 @ [tool x mm, tool y mm, yaw deg]; correction = -J3inv @ image")
            J3 = np.asarray(f3["J3"]) if f3.get("J3") else None
            self.log(f"  yaw response {pose}: J3 {np.round(J3, 3).tolist() if J3 is not None else None} cond3 {f3.get('cond3', float('nan')):.1f}"
                     f" rms {f3.get('rms3_px', float('nan')):.2f} px {f3.get('rms3_deg', float('nan')):.3f} deg; image rot per tool deg "
                     f"{J3[2, 2] if J3 is not None else float('nan'):+.3f} (assumed +1.000 by the goal_image adapter); "
                     f"{'USED for the yaw' if f3['yaw_ok'] else 'NOT used: ' + str(f3['yaw_why'])}")
        p = jac.save_jacobian(pose, fit, extra, root=self.cfg.get("jacobian_root"))
        self.log(f"  jacobian {pose} saved {p}: J {np.round(fit['J'], 2).tolist()} cond {fit['cond']:.1f}")
        out = {**fit, **extra}
        self.rec.setdefault("jacobians", {})[pose] = {"path": str(p), **out}
        self.__dict__.setdefault("_resp", {})[pose] = {"pose": pose, **out}
        return out

    # ---------------------------------------------------------------- look / correct
    # ---------------------------------------------------------------- --approach-standoff (coordinator 2026-12-13)
    def standoff_plan(self, plan, mm):
        """joints `mm` up along the tool axis from the plan's target (the approach axis; +mm = away from the holder)"""
        R = C.T_from_pose(plan["target_tcp"])[:3, :3]
        dz = float(mm) * (1.0 if R[2, 2] >= 0 else -1.0)
        return correct.joint_delta_for_tool_delta(plan["q_target"], 0.0, 0.0, dz, 0.0, tcp_taught=plan["target_tcp"], kind="correction",
                                                  fk=self.fk, clamp=False)

    def after_descent_look(self, k, last):
        """--approach-standoff: a fresh cam2 frame at approach1 after the stepped descent for the after_approach check (M4 sim rehearsal 12:36:
        op_check compared the STANDOFF frame with the approach1 goal: scale 0.915, 23.9 px -> abort). With --capture-goal this frame (plug
        seated, jaws open, at approach1 after a contact-checked descent) is also saved as the new approach1 goal of this scene and used for
        the check (on the real cell the old approach1 goals are stale)."""
        import cv2
        f = self.grab(f"r{k}_1_approach1_after_descent")
        out = {**last, "cam2": f.get("cam2"), "cam1": f.get("cam1"), "standoff_cam2": last.get("cam2")}
        if self.cfg.get("capture_goal") and f.get("cam2_bgr") is not None:
            gp = pathlib.Path(self.cfg.get("state_dir") or ".") / "goal_approach1_cam2.jpg"
            cv2.imwrite(str(gp), f["cam2_bgr"])
            out["goal_override"] = str(gp)
            self.rec.setdefault("standoff", {})["goal_approach1"] = str(gp)
            self.log(f"  approach1 goal captured after the descent: {gp}")
        return out

    def approach_standoff(self, p0, desired):
        """the approach for a program whose z at the holder is not trusted (the first real run on a retargeted program): to approach1 + MM
        along the tool axis; look and correct x / y there with the holder-local ROI (projected and analytic J AT the standoff) against the
        standoff goal (--capture-goal: captured now as the reference, residual 0 by definition; or --standoff-goal FILE); then down to
        approach1 in APPROACH_STEP_MM steps at <= APPROACH_STEP_MM_S, stopping at the first contact (contact_why: J1-J5 / J2-J3 current
        rise, tracking, gripper width) or at approach1. Logs the contact height above the program's approach1 (the real z error).
        -> (total, last look)"""
        import cv2
        import feature_local as FL
        import insert_stage as IS
        mm = float(self.cfg["approach_standoff_mm"])
        k = self.k
        total = dict(p0["used"])
        ps = self.standoff_plan(p0, mm)
        rec = self.rec.setdefault("standoff", {"mm": mm, "looks": [], "steps": []})
        self.move(f"approach1 + prior + {mm:g} mm standoff", ps["q_target"], SPEED["approach"], ps)
        f = self.grab(f"r{k}_1_standoff_ref")
        if self.dry and f.get("cam2_bgr") is None:
            goal, rec["goal"] = None, {"note": "dry-run: no frame at the standoff, no look"}
        elif self.cfg.get("capture_goal"):
            if f.get("cam2_bgr") is None:
                raise HardFail("--capture-goal: no cam2 frame at the standoff")
            gp = pathlib.Path(self.cfg.get("state_dir") or ".") / f"goal_standoff_{mm:g}mm_cam2.jpg"
            cv2.imwrite(str(gp), f["cam2_bgr"])
            goal, rec["goal"] = f["cam2_bgr"], {"captured": str(gp), "note": "--capture-goal: the reference for later rounds; residual 0 here"}
            self.log(f"  standoff goal captured: {gp}")
        elif self.cfg.get("standoff_goal"):
            goal = cv2.imread(str(self.cfg["standoff_goal"]))
            if goal is None:
                raise HardFail(f"--standoff-goal {self.cfg['standoff_goal']}: not readable")
            rec["goal"] = {"file": str(self.cfg["standoff_goal"])}
        elif self.dry:
            goal = None
        else:
            raise HardFail("--approach-standoff needs --capture-goal or --standoff-goal FILE (no new-scene goal at the standoff)")
        last = {"i": 0, "cam2": f.get("cam2"), "cam1": f.get("cam1"), "residual": {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0}}
        if goal is not None:
            size = (goal.shape[1], goal.shape[0])
            corrections = 0
            while True:
                q = ps["q_target"]
                hl = IS.PortLocal(goal, FL.project_roi(q, size), FL.analytic_jacobian(q, ps["target_tcp"], size, fk=self.fk), "standoff holder ROI")
                fr = f if corrections == 0 else self.grab(f"r{k}_1_standoff_i{corrections}")
                e = hl.estimate(fr["cam2_bgr"]) if fr.get("cam2_bgr") is not None else {"error": "no cam2 frame"}
                lk = {"i": corrections, "cam2": fr.get("cam2"), "cam1": fr.get("cam1"), "roi": list(hl.roi), "estimate": {kk: e.get(kk) for kk in ("dx_mm", "dy_mm", "conf", "error")}}
                rec["looks"].append(lk)
                if e.get("error"):
                    raise HardFail(f"standoff look {corrections}: {e['error']}")
                res = {"dx_mm": float(e["dx_mm"]), "dy_mm": float(e["dy_mm"]), "dz_mm": 0.0, "dyaw_deg": 0.0}
                lk["residual"], last = res, {**lk, "residual": res}
                n = math.hypot(res["dx_mm"], res["dy_mm"])
                self.log(f"  standoff look {corrections}: holder-local ({res['dx_mm']:+.2f}, {res['dy_mm']:+.2f}) mm |res| {n:.2f} mm")
                lim = self.cfg.get("look_max_total_mm")
                if lim is not None and math.hypot(total["dx_mm"] + res["dx_mm"], total["dy_mm"] + res["dy_mm"]) > float(lim):
                    self.op("after_approach", "abort", {"reason": f"--look-max-total-mm {lim} at the standoff", "residual": res})
                    raise HardFail(f"standoff look {corrections}: the correction total exceeds --look-max-total-mm {lim}")
                if n <= CONVERGE_MM or corrections >= MAX_CORRECTIONS:
                    if n > ACCEPT_MM:
                        self.op("after_approach", "retry", {"reason": f"standoff residual {n:.2f} mm after {corrections} corrections"})
                        raise SoftFail(f"standoff residual {n:.2f} mm after {corrections} corrections")
                    break
                new, step, hit = correct.step_toward(total, res)
                p = self.plan_total(new, kind="correction", from_here=False)
                ps = self.standoff_plan(p, mm)
                self.move(f"standoff correction {corrections + 1}", ps["q_target"], SPEED["correct"], ps)
                total = p["used"]
                corrections += 1
        # the stepped descent to approach1 (+ the correction), stop on the first contact
        self._seat_axis = None
        p_low = self.plan_total(total, kind="correction", from_here=False)
        base = self.contact_read()
        t0 = np.array(self.cell.state()["tcp_pose"][:3], float)
        up = C.T_from_pose(ps["target_tcp"])[:3, 3] - C.T_from_pose(p_low["target_tcp"])[:3, 3]
        up = up / max(float(np.linalg.norm(up)), 1e-9)
        heights = [round(mm - APPROACH_STEP_MM * (i + 1), 3) for i in range(int(round(mm / APPROACH_STEP_MM)))]
        if heights and heights[-1] > 1e-6:
            heights.append(0.0)
        q_prev, hit = np.array(ps["q_target"], float), None
        for h in heights:
            pl = self.standoff_plan(p_low, h) if h > 1e-6 else p_low
            dq = float(np.abs(np.array(pl["q_target"], float) - q_prev).max())
            sp = min(SPEED["seat"], max(1e-3, dq * APPROACH_STEP_MM_S / APPROACH_STEP_MM))
            self.step_move(f"approach: step down to {h:+.1f} mm above approach1", pl["q_target"], sp, pl)
            q_prev = np.array(pl["q_target"], float)
            now = self.contact_read()
            why, cur_only = self.contact_why(base, now)
            if why and cur_only:
                now2 = self.contact_read()
                why, _ = self.contact_why(base, now2)
                now = now2
            travel = float((np.array(self.cell.state()["tcp_pose"][:3], float) - t0) @ up) * -1000.0
            rec["steps"].append({"cmd_height_mm": h, "travel_mm": round(travel, 3), "I15": now.get("I15"), "trk_max": now.get("trk_max"),
                                 "width_mm": now.get("width_mm"), "contact": why or None})
            if why:
                hit = {"cmd_height_mm": h, "height_mm_measured": round(mm - travel, 3), "reasons": why}
                break
        rec["contact"] = hit
        rec["result"] = (f"contact {hit['cmd_height_mm']:+.1f} mm above the program's approach1 (measured travel {mm - hit['height_mm_measured']:.2f} "
                         f"mm of {mm:g})" if hit else f"no contact down to approach1 ({mm:g} mm)")
        self.log(f"  approach standoff: {rec['result']}")
        self.op("approach_descent", "contact" if hit else "reached", {k2: rec.get(k2) for k2 in ("mm", "contact", "result")})
        if hit:   # first runs: a contact above approach1 is a measurement, not a grasp: back to the standoff and stop (a person decides)
            self.move("approach: back to the standoff after the contact", ps["q_target"], SPEED["seat"], ps)
            raise HardFail(f"approach contact {hit['cmd_height_mm']:+.1f} mm above approach1 ({'; '.join(hit['reasons'])}): back at the "
                           f"standoff, gripper open; the program's approach1 z is off by about that much")
        return total, last

    def holder_local(self):
        """the holder-local estimator at approach1 (coordinator 2026-12-13): ECC on the holder_sfp + plug box projected through the cam2
        hand-eye and K / D at the taught approach1, mm through the analytic J at the holder depth (feature_local.py); None when unavailable"""
        if "_holder_local" not in self.__dict__:
            hl, why = None, ""
            try:
                import feature_local as FL
                import insert_stage as IS
                g = self.est.goal
                size = (g.shape[1], g.shape[0])
                q, tcp = self.T[C.LOOK]["joints"], self.T[C.LOOK]["tcp_pose"]
                roi = FL.project_roi(q, size)
                fit = FL.analytic_jacobian(q, tcp, size, fk=self.fk)
                hl = IS.PortLocal(g, roi, fit, f"holder ROI {roi} (projected {FL.HOLDER_FRAME}); {fit['source']}")
                self.rec["holder_local"] = {"roi": list(roi), "J": fit["J"], "cond": round(fit["cond"], 3), "source": hl.source}
                self.log(f"  holder-local: ROI {roi}, analytic J {np.round(np.asarray(fit['J']), 2).tolist()} (cond {fit['cond']:.2f})")
            except Exception as e:  # noqa: BLE001  (no world model / projection: the whole scene alone, logged)
                why = f"{type(e).__name__}: {e}"
                self.rec["holder_local"] = {"error": why}
                self.log(f"  holder-local unavailable ({why}): whole-scene estimate only")
            self._holder_local = hl
        return self._holder_local

    def holder_local_xy(self, f, scene_res, lk, tag):
        """x / y from the holder ROI (yaw stays from the scene). |holder - scene| > HOLDER_SCENE_DISAGREE_MM: one re-look without motion; the
        holder-local decides only when it repeats within HOLDER_REPEAT_MM, else {"error": "UNSURE ..."}. -> residual dict or error"""
        hl = self.holder_local()
        if hl is None:
            return scene_res
        h = hl.estimate(f["cam2_bgr"])
        lk["scene_estimate"] = dict(scene_res)
        lk["holder_estimate"] = {k: h.get(k) for k in ("dx_mm", "dy_mm", "conf", "info", "error")}
        if h.get("error"):
            return {"error": f"holder-local: {h['error']}"}
        d = math.hypot(h["dx_mm"] - scene_res["dx_mm"], h["dy_mm"] - scene_res["dy_mm"])
        lk["holder_vs_scene_mm"] = round(d, 3)
        if d > HOLDER_SCENE_DISAGREE_MM:
            f2 = self.grab(tag + "_relook")
            h2 = hl.estimate(f2["cam2_bgr"]) if f2.get("cam2_bgr") is not None else {"error": "no cam2 frame"}
            lk["holder_relook"] = {k: h2.get(k) for k in ("dx_mm", "dy_mm", "conf", "error")}
            rep = None if h2.get("error") else math.hypot(h2["dx_mm"] - h["dx_mm"], h2["dy_mm"] - h["dy_mm"])
            if rep is None or rep > HOLDER_REPEAT_MM:
                lk["holder_decision"] = "UNSURE"
                return {"error": f"UNSURE: holder-local ({h['dx_mm']:+.2f}, {h['dy_mm']:+.2f}) vs scene ({scene_res['dx_mm']:+.2f}, "
                                 f"{scene_res['dy_mm']:+.2f}) mm differ {d:.2f} mm, re-look repeat {rep}"}
            lk["holder_decision"] = f"holder-local (repeated within {rep:.2f} mm; differs from the scene by {d:.2f} mm)"
            h = h2
        else:
            lk["holder_decision"] = "holder-local (agrees with the scene)"
        self.log(f"  holder look: holder-local ({h['dx_mm']:+.2f}, {h['dy_mm']:+.2f}) mm, scene ({scene_res['dx_mm']:+.2f}, "
                 f"{scene_res['dy_mm']:+.2f}) mm -> {lk['holder_decision']}")
        return {**scene_res, "dx_mm": float(h["dx_mm"]), "dy_mm": float(h["dy_mm"])}

    def look_loop(self, total, desired):
        """look, estimate, correct at approach1 until the centre (CONVERGE_MM) AND the angle (CONVERGE_DEG) are in (KIT-ADR-008 am.15).
        With a measured, well-conditioned 3x3 response (jacobians/approach1.json J3) the correction is -J3inv @ [dx px, dy px, rot deg]
        (x, y and yaw together, the rotation-induced image shift modelled); without it translation only (the estimator's mm, yaw step 0)
        and the reason is logged. The best look is kept: a step that does not improve the score max(mm / CONVERGE_MM, deg / CONVERGE_DEG)
        (translation only: mm / CONVERGE_MM) ends the loop at the best pose."""
        from servo import jacobian as jac
        corrections = MAX_CORRECTIONS - getattr(self, "budget", MAX_CORRECTIONS)
        no_answer = 0
        i = 0
        fit, yaw_on, why = self.response(C.LOOK) if self.est.name == "goal_image" else (None, False, f"estimator {self.est.name}: no 3x3")
        self.rec["yaw_correction"] = {"on": bool(yaw_on), "why": why, "pose": C.LOOK}
        if not yaw_on:
            self.log(f"  look loop: translation only, the yaw is measured and logged but not corrected ({why})")
        else:
            self.log(f"  look loop: x, y and yaw through the measured 3x3 response (J3 {np.round(np.asarray(fit['J3']), 3).tolist()})")

        def score(r):
            n_, y_ = tnorm(r), abs(r["dyaw_deg"])
            return max(n_ / CONVERGE_MM, y_ / CONVERGE_DEG) if yaw_on else n_ / CONVERGE_MM
        best = None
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
            info = ans.get("info") if isinstance(ans.get("info"), dict) else {}
            if yaw_on and all(k in info for k in ("dx_px", "dy_px", "rot_deg")):
                v = [float(info["dx_px"]), float(info["dy_px"]), float(info["rot_deg"])]
                dx, dy, dyaw = jac.correction3(v, fit["J3inv"])
                lk["estimate_assumed"] = dict(res)
                res = {"dx_mm": dx, "dy_mm": dy, "dz_mm": 0.0, "dyaw_deg": dyaw}
                lk["via"] = "J3"
            else:
                lk["via"] = "estimator (2x2, yaw assumed)"
            if self.est.name == "goal_image" and not self.dry and self.cfg.get("holder_local", True):
                hl = self.holder_local_xy(f, res, lk, f"r{self.k}_1_approach1_i{lk['i']}")
                if hl.get("error"):
                    no_answer += 1
                    self.rec["looks"].append(lk)
                    self.log(f"  look {i}: {hl['error']}, grab {no_answer}/{MAX_GRABS}")
                    if no_answer >= MAX_GRABS:
                        self.op("after_approach", "retry", {"reason": f"holder-local UNSURE after {MAX_GRABS} grabs"})
                        raise SoftFail(f"holder-local UNSURE after {MAX_GRABS} grabs")
                    i += 1
                    continue
                res = hl
            lim = self.cfg.get("look_max_total_mm")
            if lim is not None:
                after = {k: total.get(k, 0.0) + res[k] for k in ("dx_mm", "dy_mm")}
                if math.hypot(after["dx_mm"], after["dy_mm"]) > float(lim):
                    lk["residual"] = res
                    self.rec["looks"].append(lk)
                    self.op("after_approach", "abort", {"reason": f"--look-max-total-mm {lim}: the correction would bring the total to "
                                                                  f"({after['dx_mm']:+.2f}, {after['dy_mm']:+.2f}) mm", "residual": res})
                    raise HardFail(f"look {i}: the correction total ({after['dx_mm']:+.2f}, {after['dy_mm']:+.2f}) mm exceeds --look-max-total-mm "
                                   f"{lim} (stopped at the look, no correction move)")
            lk["residual"] = res
            lk["score"] = score(res)
            self.rec["looks"].append(lk)
            n, y = tnorm(res), abs(res["dyaw_deg"])
            self.log(f"  look {i}: estimate {fmt(res)} conf {float(ans.get('conf', float('nan'))):.2f} |res| {n:.2f} mm {y:.2f} deg "
                     f"via {lk['via']} ({info.get('method', '')})")
            if best is not None and lk["score"] >= best["lk"]["score"]:
                # the step did not improve: back to the best pose, stop there (never chase a diverging estimate)
                lk["note"] = f"step did not improve ({best['lk']['score']:.2f} -> {lk['score']:.2f}): back to look {best['lk']['i']}"
                self.log(f"  look {i}: {lk['note']}")
                p = self.plan_total(best["total"], kind="correction")
                self.move(f"back to the best look ({best['lk']['i']})", p["q_target"], SPEED["correct"], p)
                total, lk = p["used"], best["lk"]
                n, y = tnorm(lk["residual"]), abs(lk["residual"]["dyaw_deg"])
                if n <= ACCEPT_MM and y <= ACCEPT_DEG:
                    return total, lk
                self.op("after_approach", "retry", {"reason": f"best residual {n:.2f} mm / {y:.2f} deg; a step did not improve"})
                raise SoftFail(f"best residual {n:.2f} mm / {y:.2f} deg, a step did not improve")
            if best is None or lk["score"] < best["lk"]["score"]:
                best = {"lk": lk, "total": dict(total)}
            if n <= CONVERGE_MM and y <= CONVERGE_DEG:
                return total, lk
            if n <= CONVERGE_MM and not yaw_on:
                if y <= ACCEPT_DEG:
                    lk["note"] = f"centre within {CONVERGE_MM} mm; yaw {y:.2f} deg not correctable ({why}), within {ACCEPT_DEG} deg"
                    self.log(f"  {lk['note']}: grasp")
                    return total, lk
                self.op("after_approach", "retry", {"reason": f"yaw {y:.2f} deg > {ACCEPT_DEG} deg and not correctable ({why})"})
                raise SoftFail(f"yaw {y:.2f} deg not correctable ({why})")
            if corrections >= MAX_CORRECTIONS:
                if n <= ACCEPT_MM and y <= ACCEPT_DEG:
                    self.log(f"  residual {n:.2f} mm / {y:.2f} deg after {corrections} corrections: within {ACCEPT_MM} mm / {ACCEPT_DEG} deg, grasp")
                    lk["note"] = f"not converged under {CONVERGE_MM} mm / {CONVERGE_DEG} deg, accepted under {ACCEPT_MM} mm / {ACCEPT_DEG} deg"
                    return total, lk
                self.op("after_approach", "retry", {"reason": f"residual {n:.2f} mm / {y:.2f} deg after {corrections} corrections"})
                raise SoftFail(f"residual {n:.2f} mm after {corrections} corrections")
            res_step = res if yaw_on else dict(res, dyaw_deg=0.0)
            new, step, hit = correct.step_toward(total, res_step)
            p = self.plan_total(new, kind="correction")
            self.rec["corrections"].append({"i": i, "residual": res, "step": step, "step_clamped": hit, "total_before": total,
                                            "total_after": p["used"], "total_clamped": p["clamped"], "yaw_corrected": bool(yaw_on)})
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
        except Exception as e:   # noqa: BLE001  a lost link (cell_api Unreachable, ...) mid-round: a recorded hard fail, never a bare traceback
            if type(e).__name__ not in LINK_ERRORS:
                raise
            self.rec["outcome"], self.rec["reason"] = "hard_fail", f"link lost: {type(e).__name__}: {e}"
            self.rec["link_lost"] = {"stage": self.stage, "error": str(e)[:300]}
            self.log(f"HARD FAIL round {k}: link to the cell lost ({type(e).__name__}) in stage {self.stage}: no command can be sent; the cell's "
                     f"own watchdog / the pedal holds the arm. Re-connect, read the state, and recover by hand (sim: recover_from_port_side.py)")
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
        self.clear("hover", pose="home")
        self.move("hover pre_connector1", self.T[C.HOVER]["joints"], SPEED["hover"])
        fr = {"f": self.grab(f"r{k}_0_hover")}
        self.capture_seg_ref("full", fr["f"])   # --capture-refs: the arm at the hover is clear of the board, the plug in the holder
        if self.oc_on:
            def regrab0():
                fr["f"] = self.grab(f"r{k}_0_hover_b")
            d = self.checked("before_round", "proceed", {},
                             lambda att: self.bootstrap_upright(self.oc.check("before_round", k, att, cam1=fr["f"].get("cam1"))), regrab0)
        else:
            num = self.numeric_holder(fr["f"], regrab_tag=f"r{k}_0_hover")
            h = self.holder("hover", "FULL", fr["f"])
            self.rec["vlm"]["hover"] = h
            d = self.checked("before_round", "abort" if (num.get("state") == "EMPTY" and not self.cam1_holder_logged_only) else "proceed",
                             {"holder_numeric": num, "vlm_holder_second_opinion": h.get("state"),
                              **({"note": CAM1_LOGGED_ONLY_NOTE} if self.cam1_holder_logged_only else {})})
        if d != "proceed":
            raise HardFail(f"before_round: {d} (the plug is not standing in the holder: put it back)")
        self.gripper("open", GRIP_OPEN)

        desired = self.prior.start_correction()
        p0 = self.plan_total(desired, from_here=False)
        self.rec["prior_start"] = p0["used"]
        self.clear("approach", pose="hover")
        if self.cfg.get("approach_standoff_mm"):
            self.rec["baseline"] = {"move": None, "move_label": "standoff (no free-space approach baseline)"}
            total, last = self.approach_standoff(p0, desired)
            last = self.after_descent_look(k, last)   # the after_approach check sees the frame AT approach1, never the standoff frame
        else:
            tr = []
            self.move("approach1 + prior", p0["q_target"], SPEED["approach"], p0, trace=tr)
            self.rec["baseline"] = {"move": self.trace_summary(tr), "move_label": "approach1 + prior"}
            total = p0["used"]

            if self.est.name == "goal_image" and (not self.est.calibrated or self.needs_probe(C.LOOK)) and self.cfg.get("measure_jacobian", True):
                look0 = self.grab(f"r{k}_1_approach1_jacref")
                self.log("  no measured cam2 response (2x2 + yaw 3x3) at approach1: six guarded test moves, +-2 mm tool x / y and +-1 deg "
                         "about the tool z (move_j via the FK)")
                p = self.measure_jacobian(total, look0, pose=C.LOOK)
                if p is not None and self.cfg.get("reload_estimator"):
                    self.est = self.cfg["reload_estimator"]()
                    self.rec["estimator"]["calibrated"] = self.est.calibrated

            self.budget = MAX_CORRECTIONS
            total, last = self.look_loop(total, desired)
        st = {"total": total, "last": last}
        if self.oc_on:
            def relook():
                if self.cfg.get("approach_standoff_mm"):   # the standoff look decides; never the approach1 scene loop after a descent
                    return
                st["total"], st["last"] = self.look_loop(st["total"], desired)
            d = self.checked("after_approach", "proceed", {"residual": last.get("residual"), "total": total},
                             lambda att: self.oc.check("after_approach", k, att, cam2=st["last"].get("cam2"),
                                                       goal=st["last"].get("goal_override") or self.est.goal_path)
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
        self.clear("pull-out", pose="grasp1")
        self.move("pull_out_corrected", pull["q_target"], SPEED["pull"], pull)
        f2a, _ = self.still(2, "pull_out")
        self.rec.setdefault("held_plug", {})["S2_pull_out"] = self.held_shift(f2a, "S2 pull_out")
        self.move("lift_up_corrected", lift["q_target"], SPEED["lift"], lift)
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": "after pull", "width": g.get("width"), "grip_detected": g.get("grip_detected")})
        fr["f2"], _ = self.still(2, "lift_up")
        self.capture_seg_ref("empty", fr["f2"])   # --capture-refs: the plug is held above, the holder empty and clear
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
        self.clear("put-back", pose="lift_up")
        self.put_back(grasp_plan, pull)
        self.clear("return to hover", pose="pull_out")
        self.move("hover pre_connector1", self.T[C.HOVER]["joints"], SPEED["hover"])
        fr["f3"] = self.grab(f"r{k}_3_put_back")  # at the hover: the arm is out of cam1's view of the holder
        if self.oc_on:
            def regrab3():
                fr["f3"] = self.grab(f"r{k}_3_put_back_b")
            d = self.checked("after_put_back", "proceed", {},
                             lambda att: self.oc.check("after_put_back", k, att, cam1=fr["f3"].get("cam1")), regrab3)
        else:
            num = self.numeric_holder(fr["f3"], regrab_tag=f"r{k}_3_put_back")
            h = self.holder("put back", "FULL", fr["f3"])
            self.rec["vlm"]["after_putback"] = h
            d = self.checked("after_put_back", "abort" if (num.get("state") == "EMPTY" and not self.cam1_holder_logged_only) else "proceed",
                             {"holder_numeric": num, "vlm_holder_second_opinion": h.get("state"),
                              "note": CAM1_LOGGED_ONLY_NOTE if self.cam1_holder_logged_only else
                              "the numeric holder check decides (am.7); Cosmos is a second opinion"})
        if d != "proceed":
            raise HardFail(f"after_put_back: {d} (the plug may not be back upright)")

        succ = grasp_plan["target_tcp"]
        self.rec["grasp_tcp"] = succ
        self.rec["total"] = C.correction_between(self.T[C.LOOK]["tcp_pose"], succ)
        self.rec["c1_samples"] = learnlog.look_labels(self.rec["looks"], succ)

    # ---------------------------------------------------------------- KIT-ADR-008 am.13: carry the held plug to Port A pre-insert and back
    def side_path(self, full=False):
        """[(name, joints, tcp_pose or None)] lift_up -> side-approach vias (KIT-ADR-004 am.6) -> lin_pre_insert; the vias through the
        reader of servo/retreat_home.py (side_approach.json next to key_poses.json); a via has no taught TCP (FK-anchored below)"""
        from servo import retreat_home
        kp = retreat_home.poses(C.program_dir(self.cfg.get("program", C.PROGRAM)) / "key_poses.json")
        vias = [(n, v["joints"][:6], None) for n, v in kp.items() if "tcp_pose" not in v]
        if not vias:
            raise HardFail("to-port: no side_approach.json vias in the program (KIT-ADR-004 am.6)")
        cf = None if full else self.cfg.get("carry_from")
        if cf:
            names = [n for n, _, _ in vias]
            if cf not in names:
                raise HardFail(f"--carry-from {cf}: not a side via ({names})")
            vias = vias[names.index(cf):]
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
            z0 = min(z0, float((A0 @ self.fk(np.array(q0, float)))[2, 3]))   # the start under the same anchor (a reported start TCP vs FK: real 13:01, 5.7 mm)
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
        prev = None  # the arm's taught pose before the first segment is not known here: home reference (no warning)
        for s in segs:
            self.clear(f"{tag} -> {s['to']}", pose=prev)
            prev = s["to"]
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
    def resume_insert(self, k, total, source):
        """the plug is held on the side path (a hard fail mid-carry): recover/enable, refuse unless held, then the insert stage with the
        carry starting at cfg carry_from (the vias before it are skipped)"""
        import insert_stage
        self.k = k
        self.new_rec(k)
        self.rec["resumed"] = {"stage": "insert", "total_from": source, "total": total, "carry_from": self.cfg.get("carry_from")}
        self.log(f"=== RESUME INSERT (round {k}) === grasp total {fmt(total)} from {source}, carry from {self.cfg.get('carry_from')}")

        def body():
            s = self.cell.state()
            if s.get("mode") != "ready":
                self.log(f"  mode {s.get('mode')}: recover() {self.cell.recover()}")
                self.sleep(1.0)
                self.log(f"  enable(True) {self.cell.enable(True)}")
                self.sleep(1.0)
                if self.cell.state().get("mode") != "ready":
                    raise HardFail("still not ready after recover() + enable(True)")
            g = self.cell.gripper_state()
            if not grip_ok(g):
                self.op("resume_holding", "abort", {"gripper": g})
                raise HardFail(f"REFUSED: the plug is not held (width {(g or {}).get('width')})")
            self.op("resume_holding", "proceed", {"width_mm": round(g["width"] * 1000, 1), "grip_detected": g.get("grip_detected")})
            grasp_plan = self.plan_total(total, from_here=False)
            if not grasp_plan["ok"]:
                raise HardFail("resume: grasp plan not OK: " + "; ".join(grasp_plan["reasons"]))
            self.rec["_grasp_plan"] = grasp_plan
            pull = self.plan_transfer(C.PULL, grasp_plan)
            insert_stage.PortInsert(self).run(grasp_plan, pull)
        return self._guarded(k, body)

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
        a best error above ACCEPT_MM is a hard fail (the plug still held above the holder). KIT-ADR-008 am.15: with the measured 3x3 at
        pull_out (align.measure yaw_correction "J3") centre AND angle are corrected and judged on max(mm / ALIGN_MM, deg / ALIGN_DEG);
        without it translation only (the yaw is reported, accepted up to align.ACCEPT_DEG, never corrected)"""
        k, al, pb = self.k, self.aligner, self.rec["putback"]
        best, prev, stop = None, None, None

        def score(m_):
            if m_.get("yaw_correction") == "J3":
                return max(m_["err_mm"] / align.ALIGN_MM, m_["err_deg"] / align.ALIGN_DEG)
            return m_["err_mm"] / align.ALIGN_MM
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
            sc_ = score(m)
            if best is None or sc_ < best["score"]:
                best = {"i": i, "err_mm": m["err_mm"], "err_deg": m["err_deg"], "total": dict(total), "score": sc_}
            yaw_in = m["err_deg"] <= (align.ALIGN_DEG if m.get("yaw_correction") == "J3" else align.ACCEPT_DEG)
            if m["err_mm"] < align.ALIGN_MM and yaw_in:
                self.op("putback_align", "proceed", {"i": i, "err_mm": m["err_mm"], "err_deg": m["err_deg"], "cam1": m.get("cam1"),
                                                     "plug_offset": note})
                return total
            if prev is not None and sc_ >= prev:
                stop = f"step {i} did not reduce the error (score {prev:.2f} -> {sc_:.2f}; {m['err_mm']:.2f} mm {m['err_deg']:.2f} deg): stop chasing noise"
                break
            if i == MAX_ALIGN_STEPS:
                stop = f"{i} steps without |err| < {align.ALIGN_MM} mm"
                break
            prev = sc_
            new, step, hit = correct.step_toward(total, m["move"])
            p = self.plan_total(new, kind="correction", pose=C.PULL)
            self.move(f"put back: align step {i + 1}", p["q_target"], SPEED["correct"], p)
            total = p["used"]
        ev = {"stopped": stop, "best_i": best["i"], "best_err_mm": best["err_mm"], "best_err_deg": best["err_deg"], "plug_offset": note}
        if best["err_mm"] > ACCEPT_MM or best["err_deg"] > align.ACCEPT_DEG:
            self.op("putback_align", "abort", {**ev, "reason": f"best error over {ACCEPT_MM} mm / {align.ACCEPT_DEG} deg"})
            raise HardFail(f"put-back alignment: best {best['err_mm']:.2f} mm / {best['err_deg']:.2f} deg after {stop}")
        if best["total"] != total:
            p = self.plan_total(best["total"], kind="correction", pose=C.PULL)
            self.move(f"put back: back to the best align pose (look {best['i']})", p["q_target"], SPEED["correct"], p)
            total = p["used"]
        self.op("putback_align", "proceed", {**ev, "note": "the best measured pose, not the last"})
        return total

    def entered(self, held):
        """(True | False | None, why) from the S3 held-plug measurement: slip > SLIP_NOT_ENTERED_MM -> False; slip unmeasured although the
        frames have texture (the plug view changed vs S1 at the same pose) -> SEAT_SLIP_UNMEASURED; nothing to measure -> None"""
        try:
            held = held or {}
            ax = held.get("axial") or {}
            if held.get("entered") is True:
                return True, f"slip {ax.get('slip_mm')} mm <= {align.SLIP_NOT_ENTERED_MM} mm"
            if held.get("entered") is False:
                return False, f"slip {ax.get('slip_mm')} mm > {align.SLIP_NOT_ENTERED_MM} mm: the plug slid in the fingers, not entered"
            if ax.get("measurable"):
                pol = self.cfg.get("seat_slip_unmeasured", SEAT_SLIP_UNMEASURED)
                why = f"slip unmeasured ({ax.get('why')}); policy {pol}"
                return (False if pol == "not_entered" else None), why
            return None, f"slip not measurable ({held.get('reason') or ax.get('why') or 'no result'}): the TCP check decides"
        except Exception as e:  # noqa: BLE001
            return None, f"entered check failed ({type(e).__name__}): the TCP check decides"

    def back_out_plan(self, seat, above, mm=BACK_OUT_MM, from_here=True):
        """joints for `mm` back along the push axis (seat -> above direction) from the seat, orientation held (negative mm: deeper than
        the seat target). from_here=False: the guard checks only the distance from the seat target (a move in from far away)"""
        ts, ta = C.T_from_pose(seat["target_tcp"]), C.T_from_pose(above["target_tcp"])
        u = ta[:3, 3] - ts[:3, 3]
        n = float(np.linalg.norm(u))
        d = ts[:3, :3].T @ (u / n) * mm if n > 1e-6 else np.array([0.0, 0.0, -mm])
        return correct.joint_delta_for_tool_delta(seat["q_target"], float(d[0]), float(d[1]), float(d[2]), 0.0, tcp_taught=seat["target_tcp"],
                                                  tcp_current=self.cell.state()["tcp_pose"] if from_here else None, kind="correction",
                                                  fk=self.fk, clamp=False)

    # ---------------------------------------------------------------- KIT-ADR-008 am.18: stepped seat push, stop on contact
    def seat_axis(self, seat, above):
        """the push axis in the base frame: (seat target position, unit vector seat -> above); kept for seat_depth_mm"""
        ps, pa = np.array(seat["target_tcp"][:3], float), np.array(above["target_tcp"][:3], float)
        u = pa - ps
        n = float(np.linalg.norm(u))
        self._seat_axis = (ps, u / n if n > 1e-6 else np.array([0.0, 0.0, 1.0]))
        self._seat_offset = np.zeros(3)   # measured - commanded TCP at the start of the push (set after the move to the free height)
        return self._seat_axis

    def set_seat_offset(self, commanded_tcp):
        """RELATIVE seat depth (coordinator 2026-12-13, (b)): the measured minus the commanded TCP at the start of the push; seat_depth_mm and
        the seat-check deviation then use the travel from the measured start, so a constant controller / anchor bias cancels (station-now
        sim: the reported TCP sat 3.4 mm off the program's TCP; H3 seat tcp_dev 3.35 mm with the plug seated). -> offset mm"""
        meas = np.array(self.cell.state()["tcp_pose"][:3], float)
        self._seat_offset = meas - np.array(commanded_tcp[:3], float)
        return [round(float(v) * 1000, 3) for v in self._seat_offset]

    def seat_rel_tcp(self, tcp):
        """the TCP minus the push-start offset (the commanded frame)"""
        off = getattr(self, "_seat_offset", None)
        return list(tcp) if off is None or not tcp else [*(np.array(tcp[:3], float) - off).tolist(), *list(tcp[3:])]

    def seat_depth_mm(self, tcp):
        """mm of the TCP above the seat target along the push axis (negative: deeper than the target); None without an axis"""
        ax = getattr(self, "_seat_axis", None)
        if ax is None or not tcp:
            return None
        return float((np.array(self.seat_rel_tcp(tcp)[:3], float) - ax[0]) @ ax[1]) * 1000.0

    def contact_read(self, n=None):
        """standstill read after a step: settle, then n states; median |current| of J2 and J3, every tracking error (deg), the gripper
        width (mm), the TCP depth over the seat target. Missing fields are None (FakeCell, a cell without current)."""
        n = n or SEAT_READS
        self.sleep(0 if self.dry else SEAT_SETTLE_S)
        c2, c3, trk, s, call = [], [], [], {}, []
        for i in range(n):
            s = self.cell.state()
            c = s.get("current")
            if c and len(c) >= 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in c[1:3]):
                c2.append(abs(float(c[1])))
                c3.append(abs(float(c[2])))
            if c and len(c) >= 5 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in c[:5]):
                call.append([abs(float(v)) for v in c[:5]])
            tp, p = s.get("target_position"), s.get("position")
            if tp and p:
                trk.append(max(abs(math.degrees(a - b)) for a, b in zip(tp[:6], p[:6])))
            if i < n - 1:
                self.sleep(0 if self.dry else SEAT_READ_DT)
        try:
            w = self.cell.gripper_state().get("width")
            w = round(float(w) * 1000.0, 3) if isinstance(w, (int, float)) and math.isfinite(w) else None
        except Exception:  # noqa: BLE001  (a reading never stops the push by itself)
            w = None
        med = (lambda v: round(float(np.median(v)), 3) if v else None)
        return {"J2": med(c2), "J3": med(c3), "I15": [round(float(v), 3) for v in np.median(np.array(call), 0)] if call else None,
                "trk_min": round(min(trk), 4) if trk else None, "trk_max": round(max(trk), 4) if trk else None,
                "width_mm": w, "depth_mm": None if self.seat_depth_mm(s.get("tcp_pose")) is None else round(self.seat_depth_mm(s.get("tcp_pose")), 3),
                "q": [float(v) for v in (s.get("position") or [])[:6]]}

    def contact_why(self, base, now):
        """(reasons, current_only) of a contact seen in `now` against the free-space `base` read of the same push"""
        rise = self.cfg.get("seat_contact_a") or SEAT_CUR_RISE_A
        why, cur = [], []
        for j in ("J2", "J3"):
            if base.get(j) is not None and now.get(j) is not None and now[j] - base[j] > rise[j]:
                cur.append(f"{j} |I| {base[j]:.2f} -> {now[j]:.2f} A (rise {now[j] - base[j]:+.2f} > {rise[j]:g})")
        if base.get("I15") and now.get("I15"):   # J1-J5 (sim-world 2026-12-13: a side contact shows on J1 / J5, hardly on J2)
            d = [b - a for a, b in zip(base["I15"], now["I15"])]
            # J2 / J3 have their own rule above (SEAT_CUR_RISE_A, from the real logs); the sim-calibrated 0.4 A J1-J5 rule watches the side
            # joints only: real 12:50 a 13 mm free descent raised J2 by 0.43 A (gravity load change) and stopped 7 mm above approach1
            hit = [i for i, v in enumerate(d) if i not in (1, 2) and v > CONTACT_J15_RISE_A]
            if hit:
                cur.append(f"J{','.join(str(i + 1) for i in hit)} rise {[round(v, 2) for v in d]} A (> {CONTACT_J15_RISE_A}, PROVISIONAL)")
            elif sum(max(0.0, v) for i, v in enumerate(d) if i not in (1, 2)) > CONTACT_J15_SUM_A:
                cur.append(f"J1,J4,J5 rises sum to {sum(max(0.0, v) for i, v in enumerate(d) if i not in (1, 2)):.2f} A (> {CONTACT_J15_SUM_A}, PROVISIONAL)")
        if now.get("trk_min") is not None and now["trk_min"] > SEAT_TRACK_DEG:
            why.append(f"tracking stays {now['trk_min']:.3f}-{now['trk_max']:.3f} deg > {SEAT_TRACK_DEG} after the step")
        if base.get("width_mm") is not None and now.get("width_mm") is not None and base["width_mm"] - now["width_mm"] > SEAT_SLIP_WIDTH_MM:
            why.append(f"gripper width {base['width_mm']:.2f} -> {now['width_mm']:.2f} mm (drop > {SEAT_SLIP_WIDTH_MM} mm: the plug slides in the fingers)")
        return cur + why, bool(cur) and not why

    def step_move(self, label, q, speed, plan=None, trace=None):
        """a seat step: like move(), but a joint error after the move is NOT a hard fail (a stall at the contact is what is looked for:
        the contact read decides); a STOP or a failed move still is"""
        if plan is not None:
            self.log("  plan " + correct.describe(label, plan))
            self.rec["plans"].append({"label": label, "used": plan["used"], "dq_deg": plan["dq_deg"], "pred_err_mm": plan["pred_err_mm"],
                                      "pred_err_deg": plan["pred_err_deg"], "target_tcp": plan["target_tcp"], "ok": plan["ok"],
                                      "reasons": plan["reasons"], "guard": plan["guard"]})
            if not plan["ok"]:
                raise HardFail(f"{label}: plan not OK: {'; '.join(plan['reasons'])}")
        # cell_api move_j blocks (move timeout 600 s): a step that stalls on the seat must not press for that long. Ceiling: 10x the
        # nominal step time, at least SEAT_STEP_CEIL_S; past it the watch sends STOP (the plug stays held at the seat, a bounded case)
        cur = np.array(self.cell.state().get("position", q)[:6], float)
        ceil = max(SEAT_STEP_CEIL_S, 10.0 * float(np.abs(np.array(q, float)[:6] - cur).max()) / speed) + (SIM_STEP_OVERHEAD_S if backend.is_sim() else 0.0)
        t0 = time.time()

        def ceiling():
            return f"seat step not finished after {ceil:.1f} s (stalled at a contact?)" if time.time() - t0 > ceil else None
        r = monitored_move_j(self.cell, q, speed, sleep=self.sleep, trace=trace, watch=ceiling, watch_s=0.1)
        self.rec["moves"].append({"label": label, "speed": speed, "q_target": [float(v) for v in q], **{k: r.get(k) for k in (
            "ok", "reason", "q_before", "q_after", "joint_err_deg", "secs", "stopped_by_watch")}})
        if not r["ok"]:
            raise HardFail(f"{label}: {r['reason']}")
        return r

    def recentre(self, total, note):
        """am.18 re-centre before the one retry after an early contact: translation only, through the put-back aligner when it is usable
        (available, calibrated, live); otherwise the retry runs on the same axis and the reason is logged. -> (total, how)"""
        al = self.aligner
        why = ("dry-run" if self.dry else "no aligner" if al is None else (al.why_unavailable() or
               (None if al.calibrated else "no measured cam2 response at pull_out")))
        if why:
            return total, f"re-centre unavailable ({why}): retry on the same axis"
        yaw = getattr(al, "yaw_enabled", True)
        al.yaw_enabled = False
        try:
            self.move("put back: lift back above the holder to re-centre (still holding)", self._pb_above["q_target"], SPEED["seat"],
                      self._pb_above)
            self.pb_at = "above"
            total = self.align_loop(total, note)
        finally:
            al.yaw_enabled = yaw
        return total, "re-centred through the put-back aligner, translation only"

    def seat_push_stepped(self, seat, above, attempt, total, note):
        """am.18: free part to SEAT_FREE_MM above the seat target, then SEAT_STEP_MM steps until contact (contact_why) or the budget
        (SEAT_BUDGET_MM below the target; the target itself when no contact signal is measurable). Contact > SEAT_EARLY_MM above the
        target: back out SEAT_BACKOFF_MM, re-centre, retry once; again -> back to above, hover, hard fail holding the plug.
        -> dict(r, seat, above, total, trace, contact)"""
        P = self.T[C.PULL]
        trace, tries, free_mm = [], [], SEAT_FREE_MM
        for retry in (0, 1):
            self.seat_axis(seat, above)
            tag = f"try {attempt}" + (", retry after an early contact" if retry else "")
            pre = self.back_out_plan(seat, above, mm=free_mm, from_here=False)
            self.move(f"put back: push along the axis to {free_mm:g} mm above the seat ({tag})", pre["q_target"], SPEED["seat"], pre,
                      trace=trace)
            self.pb_at = "seat"
            seat_offset_mm = self.set_seat_offset(pre["target_tcp"])
            base = self.contact_read()
            sensing = base["J2"] is not None or base["trk_min"] is not None
            floor = -SEAT_BUDGET_MM if sensing else 0.0
            n_steps = int(round((free_mm - floor) / SEAT_STEP_MM))
            depths = [round(free_mm - SEAT_STEP_MM * (i + 1), 3) for i in range(n_steps)]
            if depths and depths[-1] > floor + 1e-6:
                depths.append(floor)
            q_prev, hit, steps = np.array(pre["q_target"], float), None, []
            for d in depths:
                p = self.back_out_plan(seat, above, mm=d)
                dq = float(np.abs(np.array(p["q_target"], float) - q_prev).max())
                sp = min(SPEED["seat"], max(1e-3, dq * SEAT_STEP_MM_S / SEAT_STEP_MM))
                self.step_move(f"put back: seat step to {d:+.1f} mm ({tag})", p["q_target"], sp, p, trace=trace)
                q_prev = np.array(p["q_target"], float)
                now = self.contact_read()
                why, cur_only = self.contact_why(base, now)
                if why and cur_only:   # a current-only hit is read again (the standstill current is noisy): contact only if it holds
                    now2 = self.contact_read()
                    why2, _ = self.contact_why(base, now2)
                    now = {**now2, "first_read": {k: now.get(k) for k in ("J2", "J3", "trk_min", "width_mm")}}
                    why = why2
                steps.append({"cmd_mm": d, "speed": round(sp, 5), **{k: now.get(k) for k in ("depth_mm", "J2", "J3", "trk_min", "trk_max", "width_mm")},
                              "contact": why or None})
                if why:
                    hit = {"cmd_mm": d, "depth_mm": now["depth_mm"] if now["depth_mm"] is not None else d, "reasons": why, "read": now}
                    break
            if hit:   # the arm presses on the contact with its position error: command where it stands (no preload while S3 is taken)
                self.step_move("put back: relax at the contact (command the measured joints)", hit["read"]["q"], 0.01, None, trace=trace)
            st = self.cell.state()
            depth = self.seat_depth_mm(st.get("tcp_pose"))
            slip = (base["width_mm"] - (hit or {}).get("read", {}).get("width_mm", base["width_mm"])) if base.get("width_mm") is not None else None
            c = {"attempt": attempt, "retry": retry, "free_mm": free_mm, "base": {k: base.get(k) for k in ("J2", "J3", "trk_min", "width_mm", "depth_mm")},
                 "sensing": sensing, "seat_offset_mm": seat_offset_mm, "steps": steps, "contact": bool(hit), "contact_depth_mm": None if not hit else round(hit["depth_mm"], 3),
                 "contact_reasons": (hit or {}).get("reasons"), "stop_depth_mm": None if depth is None else round(depth, 3),
                 "width_drop_mm": None if slip is None else round(slip, 3), "thresholds": {"cur_rise_a": self.cfg.get("seat_contact_a") or SEAT_CUR_RISE_A,
                 "track_deg": SEAT_TRACK_DEG, "slip_width_mm": SEAT_SLIP_WIDTH_MM, "early_mm": SEAT_EARLY_MM, "budget_mm": SEAT_BUDGET_MM}}
            tries.append(c)
            if hit and hit["depth_mm"] > SEAT_EARLY_MM:
                c["decision"] = f"early contact {hit['depth_mm']:+.2f} mm above the seat target (> {SEAT_EARLY_MM}): not entering, no release"
                bo = self.back_out_plan(seat, above, mm=hit["depth_mm"] + SEAT_BACKOFF_MM)
                self.move(f"put back: back out {SEAT_BACKOFF_MM:g} mm from the early contact (still holding)", bo["q_target"], SPEED["seat"], bo)
                if retry == 0:
                    total, how = self.recentre(total, note)
                    c["recentre"] = how
                    if how.startswith("re-centred"):
                        above = self.plan_total(total, kind="correction", from_here=False, pose=C.PULL)
                        L = correct.base_displacement(P["tcp_pose"], above["target_tcp"])
                        seat = correct.transfer_plan(self.T["grasp1"]["joints"], self.T["grasp1"]["tcp_pose"], L, above["used"]["dyaw_deg"],
                                                     fk=self.fk)
                        self._pb_above = above
                    free_mm = max(SEAT_FREE_MM, round(hit["depth_mm"] + 1.0, 1))
                    self.op("putback_contact", "retry", c)
                    continue
                self.op("putback_contact", "abort", c)
                self.move("put back: lift back above the holder (not entering, still holding)", above["q_target"], SPEED["seat"], above)
                self.pb_at = "above"
                self.safe_hover("put back: hover holding the plug (not entering)")
                self.pb_at = "hover"
                raise HardFail(f"put-back: early contact twice ({tries[0]['contact_depth_mm']:+.2f}, {hit['depth_mm']:+.2f} mm above the "
                               "seat target): the plug does not enter; at the hover holding the plug (resume: --resume putback)")
            if hit:
                c["decision"] = f"contact at {hit['depth_mm']:+.2f} mm from the seat target (band -{SEAT_BUDGET_MM:g} .. +{SEAT_EARLY_MM:g}): seated"
                c["band_ok"] = True
            elif sensing:
                c["decision"] = f"no contact within the budget: stopped at {floor:+.1f} mm (the S3 checks decide)"
                c["band_ok"] = True
            else:
                c["decision"] = "contact not measurable (no current, no tracking): stopped at the seat target, the TCP check decides"
                c["band_ok"] = None
            self.log(f"  seat contact: {c['decision']}")
            self.op("putback_contact", "proceed", c)
            return {"r": {"tcp_after": list(st["tcp_pose"][:7])}, "seat": seat, "above": above, "total": total, "trace": trace, "contact": c,
                    "tries": tries}

    def put_back(self, grasp_plan, pull):
        k, al, pb = self.k, self.aligner, self.rec["putback"]
        P = self.T[C.PULL]
        self.move("put back: stop above the holder (pull_out_corrected)", pull["q_target"], SPEED["putback"], pull)
        self.pb_at, self._pb_above = "above", pull
        note = self.plug_offset_note()
        pb["plug_offset"] = note
        if self.cfg.get("no_align") and self.cfg.get("measure_response") and not self.dry and self.cfg.get("measure_jacobian", True):
            # --measure-response: the yaw response at pull_out is measured (plug held, above the holder), the put-back stays the straight
            # reverse of the pull (am.16): the arm returns to pull_out before the push
            look = self.grab(f"r{k}_pb_jacref")
            self.log("  --measure-response at pull_out: six guarded test moves with the plug held, above the holder (no alignment: am.16)")
            fit = self.measure_jacobian(dict(pull["used"]), look, pose=C.PULL, ref_size=align.GOAL_SIZE)
            if al is not None:
                al.set_jacobian(fit)
        if self.cfg.get("no_align"):
            self.op("putback_align", "proceed", {"SKIPPED": "--no-align: seat at the grasp total (the pose the plug came out of)",
                                                 "plug_offset": note})
            above = pull
            seat = self.plan_transfer("grasp1", grasp_plan)
            total = dict(pull["used"])
        else:
            total = dict(pull["used"])
            why = al.why_unavailable() if al is not None else "no aligner"
            j_al = getattr(al, "jac", None)
            probe = al is not None and (not al.calibrated or (self.cfg.get("measure_response") and C.PULL not in self.__dict__.get("_probed", set()))
                                        or (isinstance(j_al, dict) and not j_al.get("J3")))
            if al is not None:
                al.yaw_enabled = self.cfg.get("yaw_correct", "auto") != "off"
            if al is not None and al.available and probe and not self.dry \
                    and self.cfg.get("measure_jacobian", True):
                look = self.grab(f"r{k}_pb_jacref")
                self.log("  no measured cam2 response (2x2 + yaw 3x3) at pull_out: six guarded test moves with the plug held, above the holder")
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
            trace, contact = [], None
            if self.cfg.get("seat_push", SEAT_PUSH) == "single":   # the old single move to the seat target (--seat-push single)
                r = self.move(f"put back: push along the axis to the seat (try {attempt})", seat["q_target"], SPEED["seat"], seat, trace=trace)
            else:
                sp = self.seat_push_stepped(seat, above, attempt, total, note)
                r, seat, above, total, trace, contact = sp["r"], sp["seat"], sp["above"], sp["total"], sp["trace"], sp["contact"]
                pb.setdefault("contact", []).extend(sp["tries"])
                pb["seat_target_tcp"] = seat["target_tcp"]
            self.pb_at = "seat"
            fs, e3 = self.still(3, f"seat_closed_t{attempt}")
            tcp_after = r.get("tcp_after") or self.cell.state()["tcp_pose"]
            sc = align.seat_check(self.seat_rel_tcp(tcp_after), seat["target_tcp"], fs.get("cam2_bgr"), al.held if al is not None else None)
            sc["tcp_dev_abs_mm"] = round(math.dist(tcp_after[:3], seat["target_tcp"][:3]) * 1000.0, 3)   # logged only (b)
            sc["seat_offset_mm"] = [round(float(v) * 1000, 3) for v in getattr(self, "_seat_offset", np.zeros(3))]
            if contact is not None and contact.get("band_ok"):   # am.18: the contact band replaces the 0.5 mm TCP tolerance
                sc = {**sc, "tcp_ok": True, "tcp_band": contact["decision"], "contact_depth_mm": contact.get("contact_depth_mm"),
                      "stop_depth_mm": contact.get("stop_depth_mm")}
                sc["ok"] = sc.get("plug_ok", True)
            jam = self.jam_check(trace, e3.get("sensors") or {})
            held = self.held_shift(fs, "S3")
            entered, why_in = self.entered(held)
            gate = self.cfg.get("seat_slip_gate", "on") == "on"
            sc = {**sc, "entered": entered, "entered_why": why_in + ("" if gate else " (--seat-slip-gate advisory: logged only)"),
                  "ok": bool(sc.get("ok")) and (entered is not False or not gate)}
            if not gate:
                entered = None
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
            if entered is False:   # am.15: the plug slid in the fingers instead of entering: back out along the axis, never release
                bo = self.back_out_plan(seat, above)
                self.move(f"put back: back out {BACK_OUT_MM:g} mm along the axis (not entered, still holding)", bo["q_target"], SPEED["seat"], bo)
            self.move("put back: lift back above the holder (still holding)", above["q_target"], SPEED["seat"], above)
            self.pb_at = "above"
            if entered is False and not self.cfg.get("no_align") and al is not None and al.available and al.calibrated and not self.dry:
                total = self.align_loop(total, note)   # re-align angle and centre before the next push
                above = self.plan_total(total, kind="correction", from_here=False, pose=C.PULL)
                L = correct.base_displacement(P["tcp_pose"], above["target_tcp"])
                seat = correct.transfer_plan(self.T["grasp1"]["joints"], self.T["grasp1"]["tcp_pose"], L, above["used"]["dyaw_deg"], fk=self.fk)
                self._pb_above = above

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
        """the plug in the fingers vs the S1 reference (cam2 closed on the seated plug at the grasp pose): lateral mm and the axial slip
        (align.held_plug_shift). NEVER raises: a missing frame, a missing key or an error is {"measured": False, "reason": ...}
        (run adaptive15, 2026-12-13: a KeyError here left the arm holding the plug at pull_out)."""
        try:
            ref = getattr(self, "s1_cam2", None)
            if ref is None:
                return {"measured": False, "reason": "no S1 reference (cam2 at approach1 with the fingers closed)"}
            if not isinstance(f, dict) or f.get("cam2_bgr") is None:
                return {"measured": False, "reason": f"no cam2 frame at {tag}"}
            h = align.held_plug_shift(f["cam2_bgr"], ref)
            r = {"ref": "S1", "at": tag, **(h if isinstance(h, dict) else {})}
            lat, ax = r.get("lateral") or {}, r.get("axial") or {}
            r["measured"] = lat.get("status") == "measured" or ax.get("status") == "measured"
            if not r["measured"]:
                r.setdefault("reason", f"unmeasured: lateral {lat.get('why', lat.get('status'))}; axial {ax.get('why', ax.get('status'))}")
            self.log(f"  held plug {tag} vs S1: {held_text(r)}")
            return r
        except Exception as e:  # noqa: BLE001  (a measurement must never stop a round with the plug in the gripper)
            self.log(f"  held plug {tag} vs S1: unmeasured ({type(e).__name__}: {e})")
            return {"measured": False, "reason": f"unmeasured: {type(e).__name__}: {e}", "at": tag}

    # ---------------------------------------------------------------- KIT-ADR-008 am.11 addition: never wait stuck after a put-back fail
    def pose_now(self, tol_deg=2.0):
        """the taught pose the arm stands at (every joint within tol_deg), else None (the workspace check then uses the home reference:
        conservative). M4 sim rehearsal 12:37: the soft-fail recovery checked the arm at pull_out against the HOME reference (diff 25)."""
        try:
            q = np.degrees(np.array(self.cell.state()["position"][:6], float))
        except Exception:  # noqa: BLE001
            return None
        best = min(((float(np.abs(np.degrees(np.array(v["joints"][:6], float)) - q).max()), n) for n, v in self.T.items()), default=(1e9, None))
        return best[1] if best[0] <= tol_deg else None

    def safe_hover(self, label):
        """to the hover from wherever the arm is, through recover_plug.safe_move_to (current pose guard, swept path, a vertical lift
        first when needed, else no motion)"""
        import recover_plug as RP
        try:
            return RP.safe_move_to(self.cell, self.fk, self.T, self.T[C.HOVER]["joints"], self.T[C.HOVER]["tcp_pose"],
                                   lambda lb, q, sp: self.move(lb, q, sp), label, SPEED["hover"], log=self.log,
                                   clear=lambda lb, pose=None: self.clear(lb, pose=pose or self.pose_now()))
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
def held_text(hp):
    """one line for the held-plug measurement; tolerant of missing keys (never raises)"""
    try:
        hp = hp or {}
        if not hp.get("measured"):
            return f"unmeasured ({hp.get('reason', 'no result')})"
        lat, ax = hp.get("lateral") or {}, hp.get("axial") or {}
        lt = (f"lateral {lat['dx_mm']:+.2f} mm" if isinstance(lat.get("dx_mm"), (int, float)) and lat.get("status") == "measured"
              else f"lateral {lat.get('status', 'n/a')}")
        at = (f"slip {ax['slip_mm']:+.2f} mm (toward the flange +)" if isinstance(ax.get("slip_mm"), (int, float))
              else f"slip {ax.get('status', 'n/a')}" + (f" ({ax['why']})" if ax.get("why") else ""))
        return f"{lt}, {at}" + ("" if hp.get("entered") is None else f", entered {hp['entered']}")
    except Exception as e:  # noqa: BLE001
        return f"unprintable ({type(e).__name__})"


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
        lines.append(f"- held plug {kk} vs S1: {held_text(hp)}")
    for sc in rec.get("putback", {}).get("seat", []):
        hp, jm = sc.get("held_plug_vs_S1") or {}, sc.get("jam") or {}
        lines.append(f"- seat {sc.get('attempt')}: TCP dev {sc.get('tcp_dev_mm')} mm{'; ' + sc['tcp_band'] if sc.get('tcp_band') else ''}; jam {jm.get('jam')} {jm.get('reasons', '')}; held plug "
                     f"{held_text(hp)}; entered {sc.get('entered')}")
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
    ap.add_argument("--resume", choices=("putback", "insert"), default=None,
                    help="putback: the plug is held (e.g. after a hard fail at lift_up): recover/enable, put it back as in a round, hover, log")
    ap.add_argument("--putback-only", action="store_true", help="same as --resume putback")
    ap.add_argument("--carry-from", default=None, help="--resume insert: the side via to continue from (earlier vias are skipped; the arm stands at the via before it)")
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
    import insert_stage
    insert_stage.add_cli(ap)   # --insert-aim-only, --insert-no-load-watch (sim only)
    ap.add_argument("--no-align", action="store_true", help="skip the put-back alignment: seat at the grasp total (the pose the plug came "
                                                           "out of); the separating experiment of the put-back root cause")
    ap.add_argument("--align", action="store_true", help="re-enable the camera re-alignment above the holder before the seat push (off by default: KIT-ADR-008 am.16)")
    ap.add_argument("--diagnose", action="store_true", help="the separating experiment (root cause 2026-12-13, 1.4): one round, --no-align, "
                                                            "all stills S1-S6, no retrain, no prior update")
    ap.add_argument("--no-recover", action="store_true", help="(default now) a failed put-back with the plug not held: no pick-up, slow leave to the hover")
    ap.add_argument("--recover", action="store_true", help="KIT-ADR-008 am.11 addition 2: allow the automatic pick-up of a plug lying OUTSIDE the holder (off by default until its first watched live test)")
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
    ap.add_argument("--plug", choices=("sfp", "sc"), default=None, help="plug type (plug_profile.py): sfp = holder_sfp -> Port A (default), sc = "
                    "holder_sc -> Port B (an SC program of retarget/sc_program.py); default: the program's declaration, else sfp")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--frames", nargs="*", default=None, help="dry-run: cam2 files for the looks (in order; the last repeats)")
    ap.add_argument("--cam1", default=None, help="dry-run: a cam1 file for the holder questions")
    ap.add_argument("--no-vlm", action="store_true", help="no Cosmos calls (op_check gets --no-cosmos)")
    ap.add_argument("--approach-standoff", type=float, default=None, metavar="MM", help="look at approach1 + MM along the tool axis (holder-local "
                    "ROI), then descend in 1 mm steps at <= 3 mm/s with the contact check; a contact above approach1 stops the round (first run "
                    "on a retargeted program, coordinator 2026-12-13)")
    ap.add_argument("--capture-goal", action="store_true", help="--approach-standoff: capture the cam2 frame at the standoff as the goal "
                    "(state dir goal_standoff_<MM>mm_cam2.jpg), residual 0 this round")
    ap.add_argument("--standoff-goal", default=None, help="--approach-standoff: the cam2 goal frame at the standoff")
    ap.add_argument("--capture-refs", action="store_true", help="the NEW cam1 mount's first run (cell, explicit; person at the pedal): write "
                    "the cam1 FULL (hover) / EMPTY (lift_up) holder references and every pose's workspace reference while the round runs "
                    "(existing files archived to refs/oldmount/); the workspace checks of this run compare against the frame just taken")
    ap.add_argument("--look-max-total-mm", type=float, default=None, help="stop the run at the approach1 look (no correction move) when the "
                    "correction would bring the total above this (sim rehearsal of a program with a known truth)")
    ap.add_argument("--no-holder-local", action="store_true", help="the approach1 look by the whole-scene goal image only (comparison runs)")
    ap.add_argument("--no-op-check", action="store_true", help="dry-run: do not call op_check.py on the frame files; LIVE SIM ONLY (refused on the "
                    "cell): no op_check, the cam1 numeric holder verdict logged, not deciding (cam1 ROIs of an old mount)")
    ap.add_argument("--no-jacobian-measure", action="store_true", help="do not measure the cam2 Jacobian when it is missing")
    ap.add_argument("--measure-response", action="store_true", help="KIT-ADR-008 am.15: (re-)measure the cam2 response at approach1 and, "
                    "with the plug held, at pull_out: +-2 mm tool x / y and +-1 deg about the tool z (6 test moves + 6 moves back per pose), "
                    "saved with the 3x3 yaw response in jacobians/<pose>.json; the put-back stays as configured (am.16: no alignment)")
    ap.add_argument("--yaw-correct", choices=("auto", "off"), default="auto",
                    help="auto: the yaw is corrected when a measured, well-conditioned 3x3 exists at the pose; off: never (measure only)")
    ap.add_argument("--seat-slip-gate", choices=("on", "advisory"), default="on",
                    help="on: an S3 slip over 1.5 mm (or an unmeasured view change, see --seat-slip-unmeasured) is 'not entered': back "
                         "out, push again, never release; advisory: logged only, the TCP check decides")
    ap.add_argument("--seat-slip-unmeasured", choices=("not_entered", "proceed"), default=SEAT_SLIP_UNMEASURED,
                    help="S3 slip unmeasured although the plug strip has texture (the plug view changed vs S1): treat as not entered "
                         "(back out, push again, never release; default) or proceed on the TCP check alone")
    ap.add_argument("--seat-push", choices=("stepped", "single"), default=SEAT_PUSH,
                    help="stepped (KIT-ADR-008 am.18): free part to 3 mm above the seat, then 0.5 mm steps at <= 3 mm/s, stop on contact "
                         "(J2/J3 current rise, tracking, gripper width), budget seat + 1 mm; single: the old one move to the seat target")
    ap.add_argument("--seat-contact-a", type=float, nargs=2, metavar=("J2", "J3"), default=None,
                    help=f"contact current rise over the free-space value of the same push, A (default {SEAT_CUR_RISE_A['J2']} "
                         f"{SEAT_CUR_RISE_A['J3']}, ASSUMED)")
    ap.add_argument("--retrain-every", type=int, default=10)
    ap.add_argument("--state-dir", default=None, help="folder of prior.json / rounds.jsonl (default local-only/vision/adaptive)")
    ap.add_argument("--set", default=None, help="run folder (default runs/<date>-adaptive[-sim]-<HHMM>)")
    backend.add_cli(ap)
    a = ap.parse_args(argv)
    if not a.align:
        a.no_align = True  # KIT-ADR-008 am.16: the seat push is the straight reverse of the pull at the grasp total; no sideways re-alignment at the end
    return a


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
    """KIT-ADR-008 am.22: the sim-before-real gate (code/vision/simgate.py) around the run: a live cell run is refused unless the same plan
    passed in the SimCell; a live sim run writes the plan's record; a dry run only warns"""
    import simgate
    argv = sys.argv[1:] if argv is None else list(argv)
    a = parse(argv)
    backend.apply_cli(a)
    pdir = C.program_dir(a.program)
    if a.dry_run:
        simgate.warn_dry("rounds", a, pdir, argv=argv)
        return _main(argv)
    if not backend.is_sim():
        try:
            simgate.require("rounds", a, pdir, argv=argv)
        except simgate.SimGateRefused as e:
            print(e)
            return 3
        return _main(argv)
    start, ctx = simgate.begin("rounds", a, pdir), {}
    try:
        rc = _main(argv, ctx)
    except BaseException as e:  # a crash is a FAIL of this plan (an older PASS must not survive it)
        simgate.record("rounds", a, pdir, 99, start, argv=argv, run_dir=ctx.get("set_dir"), extra={"exception": f"{type(e).__name__}: {e}"})
        raise
    if ctx.get("set_dir") is not None:  # the run got past its own refusals: record PASS / FAIL
        sd = pathlib.Path(ctx["set_dir"])
        r = simgate.record("rounds", a, pdir, rc, start, argv=argv, run_dir=sd, ops_path=sd / "adaptive_ops.jsonl")
        print(f"simgate: sim {r['result']} recorded for plan {r['plan_hash'][:12]}" + (f" ({r['why']})" if r["why"] else ""))
    return rc


def _main(argv=None, ctx=None):
    a = parse(argv)
    backend.apply_cli(a)  # before any state path or child process: VISION_BACKEND is inherited
    set_grip_window()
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
        if a.to_port or (a.resume and a.resume != "insert") or a.recover_plug or a.diagnose:
            print("REFUSED: --insert does not combine with --to-port / --resume putback / --recover-plug / --diagnose")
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
    # KIT-ADR-012 am. (team, 2026-12-13): every mode (rounds, --insert, --to-port, --putback-only, --recover-plug) moves near the board
    # from the program's taught poses: refused before any motion, on the cell and on the sim, when the program's board is not the world's
    import board_ref
    ok_board, board_info = board_ref.check_program_board(C.program_dir(a.program))
    if not ok_board:
        if not a.dry_run:
            print(f"REFUSED before any motion: {board_info['reason']}")
            return 3
        print(f"WARNING (dry run; a live or sim run is refused): {board_info['reason']}")
    import plug_profile  # KIT-ADR-004 am.9 (M5): the SC plug into Port B through the SFP pose names and aliased world frames
    try:
        a.plug = plug_profile.resolve(a.plug, C.program_dir(a.program))
    except ValueError as e:
        print(f"REFUSED before any motion: {e}")
        return 2
    prof = plug_profile.install(a.plug, sys.modules[__name__])
    print(f"plug {a.plug}: holder {prof['holder']}, port {prof['port']}, grip window {[round(v * 1000, 1) for v in prof['grip_window_m']]} mm, "
          f"close {prof['close'][0] * 1000:.0f} mm {prof['close'][1]:.0f} N")
    dry = a.dry_run
    root = pathlib.Path(tempfile.mkdtemp(prefix="adaptive-dry-")) if dry and not a.state_dir else C.adaptive_dir(a.state_dir)
    paths = {"root": root, "prior": root / "prior.json", "rounds": root / "rounds.jsonl", "failures": root / "failures.jsonl"}
    set_dir = pathlib.Path(a.set) if a.set else ((root / "set") if dry else RUNS / f"{datetime.date.today()}-{backend.label('adaptive')}-{time.strftime('%H%M')}")
    set_dir.mkdir(parents=True, exist_ok=True)
    if ctx is not None:
        ctx["set_dir"] = set_dir  # simgate record (am.22)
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
        cell = FakeCell(taught, fk, start=C.HOVER, close_width=(GRIP_MIN_M + GRIP_MAX_M) / 2)  # the backend's / plug's grip window
        frames = FileFrames(set_dir, cell, cam2=a.frames, cam1=a.cam1)
        vlm = NoVLM() if a.no_vlm or not a.cam1 else CosmosVLM(log_path=set_dir / "supervisor.jsonl")
        oc = OpCheck(set_dir, no_cosmos=a.no_vlm) if (a.frames and not a.no_op_check) else None  # file checks only, no grab
        sleep = lambda s: None  # noqa: E731
    else:
        from cells import connect_real
        cell = connect_real()
        if a.no_op_check and not backend.is_sim():
            print("REFUSED: --no-op-check on a live run is sim only (the cell keeps op_check and the numeric holder check)")
            return 2
        oc = None if a.no_op_check else OpCheck(set_dir, no_cosmos=a.no_vlm)
        frames = OpCheckFrames(oc, cell) if (oc is not None and oc.available) else StreamFrames(set_dir, cell)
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
           "aligner": align.PutBackAligner(a.state_dir), "recover_plug": bool(a.recover) and not a.no_recover, "cam1_pose": a.cam1_pose,
           "to_port": a.to_port, "no_align": a.no_align, "diagnose": a.diagnose,
           "insert": a.insert, "port_look": a.port_look_pose, "port_goal": a.port_goal, "insert_axis": a.insert_axis,
           "insert_tries": a.insert_tries, "no_port_cam2_steps": a.no_port_cam2_steps, "state_dir": a.state_dir}
    import insert_stage
    cfg.update(insert_stage.cfg_from_args(a))
    cfg["cam1_holder_logged_only"] = bool(a.no_op_check and not dry and backend.is_sim())
    cfg.update(look_max_total_mm=a.look_max_total_mm, holder_local=not a.no_holder_local, approach_standoff_mm=a.approach_standoff,
               capture_goal=a.capture_goal, standoff_goal=a.standoff_goal, capture_refs=a.capture_refs, carry_from=a.carry_from)
    if cfg.get("ws_write_refs") and not backend.is_sim():
        print("REFUSED: --ws-write-refs is sim only (cell port references come from --insert-aim-only, workspace_clear.py --write-ref)")
        return 2
    cfg.update(measure_response=a.measure_response, seat_slip_unmeasured=a.seat_slip_unmeasured, yaw_correct=a.yaw_correct,
               seat_slip_gate=a.seat_slip_gate, seat_push=a.seat_push,
               seat_contact_a={"J2": a.seat_contact_a[0], "J3": a.seat_contact_a[1]} if a.seat_contact_a else None)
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
    if a.resume == "insert":   # KIT-ADR-008 am.22 exc.3 (real 12:55): the plug is held on the side path; continue to Port A and insert
        if not a.insert:
            print("REFUSED: --resume insert needs --insert"); return 2
        total, src = resume_total(a, C.adaptive_dir(a.state_dir) / "rounds.jsonl", prior)
        rec = rnd.resume_insert(1, total, src)
        finish_round(rec, prior, paths, dry, learn=False)
        write_round_report(set_dir, rec)
        print(f"RESUME INSERT {rec['outcome'].upper()}: {rec['reason']} -> {set_dir}")
        return 0 if rec["outcome"] == "success" else 1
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
