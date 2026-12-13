#!/usr/bin/env python3
"""C02 runtime: ONE state machine for the full end-A pass on cell 04, with a vision check at every stop (KIT-ADR-013 amendment 1).

    ~/venvs/cell/bin/python code/vision/solution/runtime/c02_run.py [--dry-run] [--runs N] [--correct off|goal|c1] [--yes] [--program DIR] [--until S3|S5]

--program DIR (default: programs/pullplace-reference, behaviour unchanged): the program folder for the goals, the key poses, the replay source, the board check,
retreat_home.py / move_l_to.py (both get --program) and the first_plug methods. A program whose board_ref.json says trajectory_for_replay false (a retargeted one,
e.g. programs/pullplace-reference-world-1020) is run with KEY POSES ONLY: replay.py is called only for move_j plans (S1: start -> approach1; every replay command is
checked with replay.py's own board_gate first and refused when it is not move_j-only), S3 is first_plug's step_grasp + step_pull (guarded move_l to pull_out, lift_up),
S4 / S5 are retreat_home.py / move_l_to.py. S6 (move_l into the lin_* poses by replay.py) is refused by replay.py for such a program, so the run is refused
before any motion unless --until S3 or --until S5 ends it earlier; the arm then stays where the last state left it (the plug held at lift_up / lin_pre_insert).

States (each logged with time and result to states.jsonl and report.md):
  S0 PRECHECK   at home: mode ready (recover once), cam1 + cam2 stills, cam1 segmentation: plug in the holder, board region free.
                No plug -> ABORT_PRECONDITION "plug not in holder" (never grasp air). Run >= 2 with an EMPTY holder -> STOP_RESET
                "reset the plug into the holder" (the plug sits in Port A; the reset is a person's job).
  S1 APPROACH   replay to approach1.
  S2 LOOK       cam2 still + goal-image offset against the run 5 frame; correct (goal Jacobian / c1 first) | proceed | retry | abort.
  S3 GRASP+PULL replay approach1 -> lift_up (plain) or, after a correction, first_plug's grasp + pull_out/lift_up with the SAME delta.
  S4 SIDE       retreat_home.py via the three side vias.
  S5 DESCEND    move_l_to.py lin_pre_insert, cam2 still + offset (logged).
  S6 INSERT     replay lin_pre_insert -> lin_retreat; stall detection from poll_samples.csv / summary.json.
  S7 VERIFY     cam2 still after the release against the run 5 seated frame; confidence recorded.
  S8 RETREAT    side path back, then home; cam1 + cam2 stills at home.
Everything that moves the arm is an existing, proven tool (replay.py, retreat_home.py, move_l_to.py, first_plug.FirstPlug methods,
guard.py). This file only sequences them and looks. image() is NEVER called while the arm moves (it made the arm stutter on 2026-12-12):
every grab goes through still(), which waits for moving == False and re-checks it. state() and gripper_state() are retried (Wi-Fi drops).
Ctrl-C and SIGTERM send stop() (the replay child gets SIGINT first). After any STOP the mode is disabled: S0 calls recover() once.
Supervisor (KIT-ADR-008 am.3, --supervisor cosmos, default off): at standstill, at the checkpoints K0 (S0), K1 (S2), K2 + K3 (S3), K4 (S7) the stills
already grabbed go to a Cosmos Reason server. It can only make a run STRICTER: abort or retry (after one fresh look) stops the run, an ok never
overrides a failed numeric check, None / unsure leaves the numeric checks alone. Every request and answer is in supervisor.jsonl, the verdicts in report.md.
Exit codes: 0 every run ok, 1 abort after motion, 2 finished with a stall flag, 3 refused / precondition, 4 reset needed.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parents[1]
TASK = VISION.parents[1]
TOOLS = TASK / "code" / "cell" / "tools"
for p in (str(HERE), str(VISION), str(TOOLS), str(VISION / "c1"), str(TASK / "code" / "cell" / "forgisx-cell-api")):
    if p not in sys.path:
        sys.path.insert(0, p)

import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim)
import guard  # noqa: E402  (KIT-ADR-012)
import seg_check  # noqa: E402
from servo import first_plug as fpm  # noqa: E402
from servo import goals, jacobian, stage_servo  # noqa: E402
from servo import offset as offmod  # noqa: E402
from supervisor import cosmos_check  # noqa: E402

REPLAY = TOOLS / "replay.py"
RETREAT_HOME = VISION / "servo" / "retreat_home.py"
MOVE_L_TO = VISION / "servo" / "move_l_to.py"
PROGRAM = fpm.PROGRAM
PROGRAM_REL = fpm.PROGRAM_REL
# KIT-ADR-004 am.7 (cable wind): the J4 / J6 counter-turn is spent next to lift_up (J5 ~ 0), the reorient in three steps; every segment <= 65 deg. The empty-gripper
# retreat ends lift-side at the hover pre_connector1 (w0a -> pre_connector1 70 deg, pre_connector1 -> start 96 deg, am.8) instead of w0a -> start (165 deg)
SIDE_OUT = ["side_w0a_wrist_trade", "side_w0b_wrist_trade", "side_w0c_wrist_trade", "side_w1_retreat", "side_w1a_reorient", "side_w1b_reorient", "side_w2_reorient",
            "side_v_above_pre_insert"]
SIDE_BACK = list(reversed(SIDE_OUT)) + ["pre_connector1", "start"]
PULL_ARGS = ["--force-limit", "1000000", "--force-jump", "0", "--yes", "--speed", "0.25", "--lin-speed", "0.02"]
INSERT_ARGS = ["--force-limit", "1000000", "--force-jump", "0", "--yes", "--speed", "0.15", "--lin-speed", "0.01"]
APPROACH_SPEED, SIDE_SPEED, DESCEND_SPEED = "0.25", "0.15", "0.01"
INSERT_STEPS = ("lin_at_port2", "insert", "lin_insert_final", "lin_insert_deep")
RUNS_REL = goals.RUNS_REL
ACCEPT_RESIDUAL_MM = 1.0       # carried into the grasp after the last correction iteration (first_plug allows at most 2.0)
STALL_FACTOR = 1.5


def insert_args(a):
    """INSERT_ARGS with --insert-lin-speed (m/s) when given: the straight moves of S6 (lin_pre_insert -> lin_at_port2 = Port A ...)"""
    v = getattr(a, "insert_lin_speed", None)
    if v is None:
        return list(INSERT_ARGS)
    out = list(INSERT_ARGS)
    out[out.index("--lin-speed") + 1] = f"{v:g}"
    return out

def resolve_program(arg):
    """--program value -> (program id for servo.goals, absolute program dir). None = the default program (its goals.PROGRAMS name). A dir that is a known
    program keeps its name; any other dir is passed to servo.goals as its absolute path (goals.program_dir accepts a path)."""
    if arg is None:
        return PROGRAM, goals.program_dir(PROGRAM)
    p = pathlib.Path(arg).expanduser()
    cands = [p] if p.is_absolute() else [pathlib.Path.cwd() / p, TASK / p, TASK / "programs" / p]
    d = next((c.resolve() for c in cands if (c / "key_poses.json").is_file()), None)
    if d is None:
        raise ValueError(f"--program {arg}: no key_poses.json in any of {[str(c) for c in cands]}")
    known = next((n for n in goals.PROGRAMS if goals.program_dir(n).resolve() == d), None)
    return (known or str(d)), d


def no_replay_program(program_dir):
    """True when board_ref.json says trajectory.json must not be replayed: key poses only"""
    import board_ref
    return not board_ref.trajectory_for_replay(program_dir)


def replay_refusal(program_dir, frm=None, to=None):
    """None when replay.py would accept the key-pose plan frm -> to of the program (its own board_gate: for a no-replay program only move_j to key
    poses), else the refusal text. Offline, no cell."""
    import replay as replay_mod
    items, samples = replay_mod.load_run(program_dir)
    try:
        steps, _ = replay_mod.build_key_plan(items, samples, 0.2, 0.02, None, frm, to)
    except replay_mod.PlanError as e:
        return f"plan {frm or '-'} -> {to or '-'}: {e}"
    return replay_mod.board_gate(program_dir, items, steps)


NO_REPLAY_S6 = ("S6 INSERT needs replay.py to move_l into the lin_* poses; replay.py refuses that for a program whose board_ref.json says "
                "trajectory_for_replay false (key poses only: move_j). Use --until S3 or --until S5 to stop earlier")

STALL_FALLBACK = {"force_n": 100.0, "final_err_deg": 0.1, "tcp_gap_mm": 5.0}
SEATED_MIN_CONF = 0.5
RECORD_WAIT_S = 60.0
OK, ABORT_PRECONDITION, STOP_RESET, ABORT, STALL = "OK", "ABORT_PRECONDITION", "STOP_RESET", "ABORT", "STALL_FLAGGED"


class PreconditionAbort(Exception):
    pass


class ResetNeeded(Exception):
    pass


STRICT = ("retry", "abort")   # supervisor decisions that are followed; ok / unsure / None never loosen a numeric check


# ---------------------------------------------------------------- small helpers
def retry_call(fn, tries=5, delay=0.5, sleep=time.sleep, log=print, what="call"):
    """a state() / gripper_state() can fail once on a Wi-Fi drop: try again"""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"  {what} failed ({type(e).__name__}: {e}), retry {i + 1}/{tries - 1}")
            sleep(delay)
    raise last


class RetryCell:
    """the cell as every part of the runtime sees it: state() and gripper_state() are retried, everything else passes through (stop() is never retried)"""

    def __init__(self, cell, sleep=time.sleep, log=print, tries=5):
        self._c, self._sleep, self._log, self._tries = cell, sleep, log, tries

    def state(self):
        return retry_call(self._c.state, self._tries, 0.5, self._sleep, self._log, "state()")

    def gripper_state(self):
        return retry_call(self._c.gripper_state, self._tries, 0.5, self._sleep, self._log, "gripper_state()")

    def __getattr__(self, name):
        return getattr(self._c, name)


def stall_limits(runs_dir):
    """stall thresholds from the summary.json of the successful earlier insert runs: peak force of the insert steps and the largest final joint error,
    times STALL_FACTOR. Falls back to STALL_FALLBACK when no such run exists. Returns (limits dict, number of runs used)."""
    forces, errs, n = [], [], 0
    for f in [*pathlib.Path(runs_dir).glob("*/summary.json"), *pathlib.Path(runs_dir).glob("*/*/summary.json")]:
        try:
            s = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if s.get("result") != "ok":
            continue
        steps = [st for st in s.get("steps", []) if st.get("step") in INSERT_STEPS]
        if not steps:
            continue
        n += 1
        forces += [st["max_force_n"] for st in steps if isinstance(st.get("max_force_n"), (int, float))]
        errs += [(st.get("final_error") or {}).get("max_joint_deg") for st in steps]
    errs = [e for e in errs if isinstance(e, (int, float))]
    lim = dict(STALL_FALLBACK)
    if forces:
        lim["force_n"] = round(max(forces) * STALL_FACTOR, 1)
    if errs:
        lim["final_err_deg"] = round(max(max(errs) * STALL_FACTOR, 0.05), 3)
    return lim, n


def analyse_insert(run_dir, limits, taught):
    """stall check of the S6 replay: per insert step the peak force_n of poll_samples.csv (the cell exports joint torque as the TCP wrench; there is
    no joint-current column), the final joint tracking error of summary.json, and the TCP gap at the end of the step to its taught pose.
    taught: {step name: [x, y, z] m}. Returns dict(stall, reasons, peaks)."""
    run_dir = pathlib.Path(run_dir)
    peaks, last_tcp = {}, {}
    p = run_dir / "poll_samples.csv"
    if p.is_file():
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh):
                st = row.get("step")
                try:
                    f = float(row["force_n"]) if row.get("force_n") else None
                    tcp = [float(row[k]) for k in ("tcp_x_mm", "tcp_y_mm", "tcp_z_mm")]
                except (ValueError, KeyError):
                    continue
                if f is not None:
                    peaks[st] = max(peaks.get(st, 0.0), f)
                last_tcp[st] = tcp
    errs = {}
    sp = run_dir / "summary.json"
    if sp.is_file():
        for st in json.loads(sp.read_text()).get("steps", []):
            fe = (st.get("final_error") or {}).get("max_joint_deg")
            if isinstance(fe, (int, float)):
                errs[st["step"]] = fe
    reasons = []
    for name in INSERT_STEPS:
        if peaks.get(name, 0.0) > limits["force_n"]:
            reasons.append(f"{name}: force peak {peaks[name]:.1f} N > {limits['force_n']:.1f} N")
        if errs.get(name, 0.0) > limits["final_err_deg"]:
            reasons.append(f"{name}: final tracking error {errs[name]:.3f} deg > {limits['final_err_deg']:.3f} deg")
        if name in last_tcp and name in taught:
            gap = sum((a - b * 1000.0) ** 2 for a, b in zip(last_tcp[name], taught[name])) ** 0.5
            if gap > limits["tcp_gap_mm"]:
                reasons.append(f"{name}: TCP {gap:.1f} mm from the taught pose at the end of the step > {limits['tcp_gap_mm']:.1f} mm")
    return {"stall": bool(reasons), "reasons": reasons, "peaks": {k: round(v, 1) for k, v in peaks.items() if k in INSERT_STEPS},
            "final_err_deg": {k: round(v, 4) for k, v in errs.items() if k in INSERT_STEPS}, "limits": limits}


def run_child(cmd, env, log_path, echo=print):
    """run a proven tool as a child; echo its lines; on Ctrl-C / SIGTERM the child gets SIGINT first (replay.py then sends stop())"""
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                lf.write(line)
                echo("    | " + line.rstrip("\n"))
            p.wait()
        except BaseException:
            p.send_signal(signal.SIGINT)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.terminate()
            raise
        finally:
            p.stdout.close()
    return p.returncode


def next_run_dir(runs, today=None):
    import teach_record as tr
    return pathlib.Path(str(tr.next_run_dir(runs, backend.label("c02run"), "x", today)).rsplit("-x", 1)[0])  # c02run-sim in sim


# ---------------------------------------------------------------- first_plug reuse
class Plug(fpm.FirstPlug):
    """first_plug.FirstPlug with the run folder layout of this runtime (cam1/ and cam2/), retried gripper_state() and a still-only grab"""

    def __init__(self, *a, program=PROGRAM, **kw):
        super().__init__(*a, **kw)
        if program != PROGRAM:  # first_plug's own default stays; this runtime points the instance at the chosen program
            self.program_dir = goals.program_dir(program)
            self.kp = goals.load_key_poses(program)
            self.taught = {n: goals.pose_item(self.kp, n) for n in (fpm.LOOK_POSE, fpm.PULL_POSE, fpm.LIFT_POSE)}

    def save_img(self, name, img):
        import cv2
        cam = "cam1" if name.endswith("_cam1.jpg") else "cam2"
        d = self.out / cam
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / name.replace("_cam1.jpg", ".jpg").replace("_cam2.jpg", ".jpg")), img)
        self.images.append(f"{cam}/{name}")

    def grab(self, tag, cam1=True):
        s = self.cell.state()
        if s.get("moving"):
            raise fpm.Abort(f"grab {tag}: the arm is moving, image() is never called while it moves")
        return super().grab(tag, cam1)


# ---------------------------------------------------------------- the run
class _OwnEpisode:
    """own episode recorder around S1..S3 (start -> lift_up); outcome success only when the pass reached the end with the plug held"""

    def __init__(self, outer, task):
        self.o, self.task, self.rec = outer, task, None

    def __enter__(self):
        if not getattr(self.o.a, "record_episode", False):
            return self
        try:
            sys.path.insert(0, str(TASK / "code" / "vision" / "record"))
            import record_episode
            self.rec = record_episode.EpisodeRecorder(task=self.task, log=self.o.log).start()
        except Exception as e:  # noqa: BLE001 - never block the run for the recorder
            self.o.log(f"WARNING: own episode recorder not started, continuing: {e}")
            self.rec = None
        return self

    def __exit__(self, et, ev, tb):
        if self.rec is not None:
            try:
                ok = et is None and self.o.fail is None
                self.rec.stop("success" if ok else "failure")
            except Exception as e:  # noqa: BLE001
                self.o.log(f"WARNING: own episode recorder stop failed: {e}")
        return False


OWN_TASK = "c02 pull the SFP plug out of its holder"


class C02Run:
    def __init__(self, args, cell=None, out=None, log=print, runner=run_child, sleep=time.sleep, clock=time.monotonic, ask=input, refs=None,
                 goal_loader=None, ref_loader=None, c1_infer=None, jac_root=None, lock_file=None, runs_md=None, previous_seated=False,
                 insert_runs_dir=None, poll_s=0.1, settle_s=0.5, supervisor=None):
        self.a, self.out, self.log0, self.runner, self.sleep, self.clock, self.ask = args, pathlib.Path(out) if out else None, log, runner, sleep, clock, ask
        self.cell = RetryCell(cell, sleep, self.log0) if cell is not None else None
        self.refs, self.c1_infer, self.jac_root = refs, c1_infer, jac_root
        self.program = getattr(args, "program_id", PROGRAM)
        self.program_dir = getattr(args, "program_dir", None) or goals.program_dir(PROGRAM)
        self.explicit_program = getattr(args, "program", None) is not None
        self.no_replay = no_replay_program(self.program_dir)
        self.goal_loader = goal_loader or (lambda: goals.load_goal(self.program, "grasp"))
        self.ref_loader = ref_loader or self._ref_from_goals
        self.lock_file, self.runs_md, self.previous_seated = lock_file, runs_md, previous_seated
        self.insert_runs_dir = pathlib.Path(insert_runs_dir) if insert_runs_dir else TASK / RUNS_REL
        self.poll_s, self.settle_s = poll_s, settle_s
        self.states, self.stills, self.fail, self.result = [], [], None, None
        self.stall = None
        self.fp = None
        self.moved = False
        self.run_no = getattr(args, "run_no", 1)
        self.seated = None
        self.widths, self.offsets = [], []
        self.sup, self.verdicts, self.cur_state, self.sup_abort = supervisor, [], "", None
        if self.sup is None and getattr(args, "supervisor", "off") == "cosmos":
            self.sup = lambda ck, imgs, ctx: cosmos_check.check(ck, imgs, ctx, endpoint=getattr(args, "supervisor_endpoint", None) or cosmos_check.DEFAULT_ENDPOINT,
                                                                  log_path=self.out / "supervisor.jsonl" if self.out else None)
        self.kp = goals.load_key_poses(self.program)
        self.taught = {i["name"]: i for i in self.kp["items"] if i["kind"] == "pose"}

    # --- logging
    def log(self, msg):
        self.log0(msg)

    def event(self, rec):
        if self.out is not None and self.out.is_dir():
            with open(self.out / "states.jsonl", "a") as fh:
                fh.write(json.dumps(backend.stamp(dict(rec)), default=str) + "\n")

    def state(self, name, fn):
        self.cur_state = name
        t0, w0 = self.clock(), datetime.datetime.now().isoformat(timespec="milliseconds")
        try:
            r = fn()
        except BaseException as e:
            rec = {"t": w0, "state": name, "dur_s": round(self.clock() - t0, 1), "result": "FAILED", "detail": f"{type(e).__name__}: {e}"}
            self.states.append(rec)
            self.event(rec)
            self.log(f"== {name}: FAILED {type(e).__name__}: {e}")
            raise
        d = r if isinstance(r, dict) else {"text": r}
        rec = {"t": w0, "state": name, "dur_s": round(self.clock() - t0, 1), "result": "ok", **d}
        self.states.append(rec)
        self.event(rec)
        self.log(f"== {name}: ok" + (f" ({d.get('text')})" if d.get("text") else ""))
        return d

    # --- cell helpers
    def _free_recorder(self):
        """check record_status first and wait while another recording is open"""
        t0 = self.clock()
        while True:
            try:
                st = self.cell.record_status() or {}
            except Exception as e:  # noqa: BLE001
                self.log(f"  record_status failed ({e}); not recording this group")
                return False
            rec = st.get("recorder") if isinstance(st, dict) else None
            busy = bool(rec.get("recording") if isinstance(rec, dict) else rec)
            if not busy:
                return True
            if self.clock() - t0 > RECORD_WAIT_S:
                raise fpm.Abort(f"another recording is open after {RECORD_WAIT_S:.0f} s: {rec}")
            self.log("  another recording is open, waiting")
            self.sleep(2.0)

    class _Episode:
        def __init__(self, outer, task):
            self.o, self.task, self.on = outer, task, False

        def __enter__(self):
            if self.o._free_recorder():
                try:
                    self.o.log(f"recording: {self.o.cell.record_start(task=self.task)}")
                    self.on = True
                except Exception as e:  # noqa: BLE001
                    self.o.log(f"WARNING: recorder not started, continuing: {e}")
            return self

        def __exit__(self, et, ev, tb):
            if self.on:
                try:
                    ok = et is None
                    self.o.log(f"recording stopped: {self.o.cell.record_stop(keep=True, outcome='success' if ok else 'failure', score=1.0 if ok else 0.0)}")
                except Exception as e:  # noqa: BLE001
                    self.o.log(f"WARNING: record_stop failed: {e}")
            return False

    def episode(self, task):
        return self._Episode(self, task)

    def own_episode(self, task):
        """--record-episode: our own recording (cameras from the Jetson stream, state read-only, code/vision/record), outcome from the grip check"""
        return _OwnEpisode(self, task)

    def stop_hard(self):
        try:
            self.log(f"STOP: {self.cell.stop()}")
        except Exception as e:  # noqa: BLE001
            self.log(f"STOP failed: {e}")

    # --- supervisor (Cosmos Reason): standstill only, the stills are already on disk; it can only make the run stricter
    def _jpeg(self, cam, tag):
        """name and bytes of a still saved by Plug.save_img (cam1/<tag>.jpg, cam2/<tag>.jpg); None when it was not saved"""
        p = self.out / cam / f"{tag}.jpg"
        return (f"{cam}/{tag}.jpg", p.read_bytes()) if p.is_file() else None

    def _ask(self, ck, items, ctx=None, regrab=None, goal=None):
        """items: [(cam, tag)] of saved stills. Returns the verdict record (decision ok|retry|abort|unsure|None). A retry gets ONE fresh look
        (regrab() -> new items), then the verdict stays retry. The supervisor never raises into the run and never moves the arm."""
        if self.sup is None:
            return None
        for attempt in (0, 1):
            imgs = dict(x for x in (self._jpeg(c, t) for c, t in items) if x)
            if goal is not None:
                import cv2
                ok, buf = cv2.imencode(".jpg", goal)
                if ok:
                    imgs["goal/approach1_goal.jpg"] = buf.tobytes()
            try:
                r = self.sup(ck, imgs, dict(ctx or {})) if imgs else None
            except Exception as e:  # noqa: BLE001
                self.log(f"  supervisor {ck} failed ({type(e).__name__}: {e}): numeric checks decide alone")
                r = None
            rec = {"checkpoint": ck, "state": self.cur_state, "attempt": attempt, "decision": (r or {}).get("decision"), "confidence": (r or {}).get("confidence"),
                   "reason": (r or {}).get("reason"), "ms": (r or {}).get("ms"), "images": list(imgs)}
            self.verdicts.append(rec)
            self.event({"supervisor": rec})
            self.log(f"  supervisor {ck}: {rec['decision'] or 'no answer'}" + (f" ({rec['confidence']}): {rec['reason']}" if r else ""))
            if r is None or r.get("decision") != "retry" or regrab is None or attempt:
                return rec
            items = regrab()
        return rec

    def _enforce(self, rec):
        """an abort, or a retry that stayed a retry after the fresh look, ends the run; everything else changes nothing"""
        if rec and rec.get("decision") in STRICT:
            why = f"supervisor {rec['checkpoint']} {rec['decision']}: {rec.get('reason')} (confidence {rec.get('confidence')})"
            if rec["checkpoint"] == "K0":
                raise PreconditionAbort(why)
            raise fpm.Abort(why)

    def _regrab(self, tag, cam1=True):
        def f():
            self.still(tag, cam1=cam1)
            return ([("cam1", tag)] if cam1 else []) + [("cam2", tag)]
        return f

    def still(self, tag, cam1=True):
        """cam1 + cam2 at standstill ONLY: wait for moving == False, settle, re-check, then grab; returns the cam2 image"""
        self.fp.wait_still()
        if self.cell.state().get("moving"):
            raise fpm.Abort(f"still {tag}: the arm is moving")
        img = self.fp.grab(tag, cam1=cam1)
        self.stills.append(tag)
        return img

    def child(self, name, cmd):
        self.moved = True
        env = backend.child_env()  # sim: the children get the SimCell host and token, never the real ones
        rc = self.runner(cmd, env, self.out / f"{name}.log", self.log)
        if rc != 0:
            raise fpm.Abort(f"{name} exited with rc {rc} (the tool sent stop() on a fault)")
        return rc

    def program_args(self):
        """--program for retreat_home.py / move_l_to.py: only when the run was given one (default call lines unchanged)"""
        return ["--program", str(self.program_dir)] if self.explicit_program else []

    def replay_cmd(self, run_dir, frm=None, to=None, record=False, speed_args=PULL_ARGS):
        if self.no_replay:  # key poses only: never build a replay command that replay.py would refuse (move_l into lin_*, dense trajectory)
            why = replay_refusal(self.program_dir, frm, to)
            if why:
                raise fpm.Refused(f"replay {frm or 'start'} -> {to or 'end'} is not a key-pose (move_j) plan for {self.program_dir.name}: {why}")
            if "--servo" in speed_args:
                raise fpm.Refused("--servo (dense trajectory) is not allowed for this program")
        cmd = [sys.executable, "-u", str(REPLAY), str(self.program_dir), *speed_args, "--run-dir", str(run_dir), "--runs-md", str(self.out / "replay-RUNS.md")]
        if frm:
            cmd += ["--from-pose", frm]
        if to:
            cmd += ["--to-pose", to]
        if not record:
            cmd += ["--no-cell-record"]
        if backend.is_sim():  # replay.py defaults to the real cell's address: in sim it is told the SimCell's
            if "--no-cell-record" not in cmd:  # the SimCell has no record_start / record_stop (sim-world, 2026-12-13)
                cmd += ["--no-cell-record"]
            cmd += backend.child_args()
        return cmd

    def _ref_from_goals(self, pose):
        import cv2
        p = goals.frame_path(self.program, pose, "cam2")
        return cv2.imread(str(p)) if p else None

    def measure_ref(self, img, pose, fallback=None, label=""):
        ref = self.ref_loader(pose)
        used = pose
        if ref is None and fallback:
            ref, used = self.ref_loader(fallback), fallback
        if ref is None:
            self.log(f"  no goal frame for {pose}; offset not measured")
            return {"ref": None}
        o = self.fp.measure(img, ref, f"{label or pose} vs {used}")
        d = stage_servo.decide(o, None)
        self.offsets.append({"label": label or pose, "ref_pose": used, "offset": o, "decision": d["decision"]})
        return {"ref": used, "dx_px": round(o["dx_px"], 1), "dy_px": round(o["dy_px"], 1), "rot_deg": round(o["rot_deg"], 2), "scale": round(o["scale"], 3),
                "conf": round(o["conf"], 2), "decision": d["decision"]}

    # --- states
    def s0_precheck(self):
        s = self.cell.state()
        if s.get("mode") != "ready":
            self.log(f"mode {s.get('mode')}: recover() then enable(True) once")
            self.moved = True
            self.log(f"recover(): {self.cell.recover()}")
            self.sleep(1.0)
            self.log(f"enable(True): {self.cell.enable(True)}")
            self.sleep(1.0)
            s = self.cell.state()
            if s.get("mode") != "ready":
                raise PreconditionAbort(f"the cell is not ready after recover(): mode {s.get('mode')}")
        if not guard._finite_pose(s.get("tcp_pose")):
            raise PreconditionAbort("the TCP pose is not finite")
        if guard.in_box(s["tcp_pose"]) is False:
            raise PreconditionAbort("the arm is outside the workspace box: bring it home first")
        self.fp.wait_still()
        cam1 = retry_call(lambda: self.cell.image_array("cam1"), 3, 0.5, self.sleep, self.log, "cam1 image")
        if self.cell.state().get("moving"):
            raise fpm.Abort("S0: the arm is moving")
        self.fp.save_img(f"s0_precheck_cam1.jpg", cam1)
        img2 = self.fp.grab("s0_precheck", cam1=False)
        self.stills.append("s0_precheck")
        chk = seg_check.check(cam1, self.refs)

        def regrab0():
            self.fp.wait_still()
            self.fp.save_img("s0_recheck_cam1.jpg", retry_call(lambda: self.cell.image_array("cam1"), 3, 0.5, self.sleep, self.log, "cam1 image"))
            return [("cam1", "s0_recheck")]
        k0 = self._ask("K0", [("cam1", "s0_precheck")], regrab=regrab0)
        d = {"text": f"holder d_empty {chk['holder']['d_empty']} (>{chk['holder']['threshold']} = plug), blob {chk['path']['blob_px']} px",
             "holder": chk["holder"], "path": chk["path"], "mode": s.get("mode")}
        if not chk["holder"]["plug_present"]:
            if self.run_no > 1 or self.previous_seated:
                raise ResetNeeded("reset the plug into the holder")
            raise PreconditionAbort("plug not in holder")
        if not chk["path"]["path_free"]:
            raise PreconditionAbort(f"path not free: foreign blob of {chk['path']['blob_px']} px in the board region (limit {chk['path']['threshold']})")
        self._enforce(k0)  # numeric checks passed; a supervisor abort / retry still stops the run
        return d

    def s1_approach(self):
        cmd = self.replay_cmd(self.out / "s1-approach", to="approach1", speed_args=PULL_ARGS)
        self.child("s1-approach", cmd)
        return {"text": "replay to approach1 rc 0"}

    def s2_look(self):
        fp = self.fp
        fp.goal, fp.goal_info = self.goal_loader()
        mode = self.a.correct
        taught = self.taught[fpm.LOOK_POSE]["tcp_pose"]
        tj = self.taught[fpm.LOOK_POSE]["joints"]
        th = stage_servo.Thresholds()
        # look, with retries on a middling confidence
        for attempt in range(th.max_retries + 1):
            img = self.still(f"s2_look{attempt}")
            o = fp.measure(img, fp.goal, f"S2 look {attempt}")
            dec = stage_servo.decide(o, None)
            if dec["decision"] != "retry":
                break
            self.log(f"  retry: {dec['reason']}")
            self.sleep(1.0)
        fp.look_img = img
        k1 = self._ask("K1", [("cam2", f"s2_look{attempt}")], {"measured offset dx, dy px (current vs goal)": f"({o['dx_px']:.1f}, {o['dy_px']:.1f})",
                                                               "measured rotation deg": round(o["rot_deg"], 2)}, goal=fp.goal)
        fp.offsets = [{"label": "before correction", "offset": o, "decision": dec}]
        self.offsets.append({"label": "S2 look", "ref_pose": fpm.LOOK_POSE, "offset": o, "decision": dec["decision"]})
        if dec["decision"] == "abort":
            raise fpm.Abort(f"look at {fpm.LOOK_POSE}: {dec['reason']}")
        if dec["decision"] == "retry":
            raise fpm.Abort(f"look at {fpm.LOOK_POSE}: {dec['reason']} after {th.max_retries} retries")
        self._enforce(k1)
        base = {"dx_px": round(o["dx_px"], 1), "dy_px": round(o["dy_px"], 1), "conf": round(o["conf"], 2), "rot_deg": round(o["rot_deg"], 2)}
        if mode == "off":
            return {"text": "correction off: proceed", "decision": "proceed", **base}
        if mode == "c1":
            r = self._c1_correct(img, taught, tj, th)
            if r is not None:
                return {**base, **r}
            self.log("  c1 gave no usable answer: falling back to the goal-image servo")
        J = jacobian.load_jacobian(fpm.LOOK_POSE, self.jac_root)
        why = fpm.check_fit(J) if J else "no saved Jacobian"
        if why:
            self.log(f"  Jacobian: {why}: measuring it (four +-2 mm test moves, as first_plug)")
            fp.step_jacobian()
        else:
            fp.J = J
            self.log(f"  Jacobian loaded (cond {J['cond']:.1f})")
        dec0 = stage_servo.decide(o, fp.J["Jinv"], th)
        if dec0["decision"] == "insert":
            fp.offsets[0]["decision"] = dec0
            return {"text": "within tolerance: proceed", "decision": "proceed", "resid_mm": round(dec0["resid_mm"], 2), **base}
        fp.a.accept_residual_mm = ACCEPT_RESIDUAL_MM
        text = fp.step_correct()
        return {"text": text, "decision": "corrected", "delta_mm": [round(v, 2) for v in fp.delta_mm], **base}

    def _c1_correct(self, img, taught, tj, th):
        import cv2
        infer = self.c1_infer
        if infer is None:
            import c1_client
            infer = c1_client.infer
        ok, jpeg = cv2.imencode(".jpg", img)
        ans = infer("grasp", jpeg.tobytes()) if ok else None
        if not ans:
            return None
        self.log(f"  c1 answer: {ans}")
        if ans.get("conf", 0.0) < th.ok_conf:
            self.log(f"  c1 confidence {ans.get('conf')} < {th.ok_conf}: not used")
            return None
        import c1_client
        tcp = list(self.cell.state()["tcp_pose"])
        pose, res = c1_client.guarded_correction_pose(tcp, ans, taught, th.ok_conf)
        if not res.ok:
            guard.report_reject(res, "correction", "c02_run.c1", self.log, self.out / "guard-rejects.jsonl")
            raise fpm.Abort("c1 correction: guard reject, nothing was sent: " + "; ".join(res.reasons))
        self.fp.move_l("c1 correction", pose, fpm.MOVE_SPEED, taught, "correction", target_joints=tj, quality=ans["conf"], min_quality=th.ok_conf, current_pose=tcp)
        s = self.cell.state()
        self.fp.delta_mm = [(a - b) * 1000.0 for a, b in zip(s["tcp_pose"][:3], taught[:3])]
        self.fp.offsets.append({"label": "after c1", "offset": self.fp.measure(self.still("s2_after_c1", cam1=False), self.fp.goal, "after c1"), "decision": {}})
        return {"text": "c1 correction applied", "decision": "corrected", "c1": {k: ans.get(k) for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "conf")},
                "delta_mm": [round(v, 2) for v in self.fp.delta_mm]}

    def _width_ctx(self):
        g = (self.widths[-1]["state"] if self.widths else None) or {}
        w = g.get("width")
        return {"gripper_width_mm": round(w * 1000, 1), "gripper_reports_grip": bool(g.get("grip_detected", g.get("holding")))} if isinstance(w, (int, float)) else {}

    def _held(self, what):
        for i in range(3):  # the plug needs a moment to settle in the fingers
            g = self.cell.gripper_state()
            self.widths.append({"when": what, "state": g})
            if fpm.grip_ok(g):
                return g
            self.sleep(0.5)
        return None

    def s3_grasp_pull(self):
        fp = self.fp
        if fp.delta_mm is None and self.no_replay:  # key poses only: replay.py would refuse the move_l into pull_out; first_plug's guarded moves do it (approach1 == grasp1)
            fp.delta_mm = [0.0, 0.0, 0.0]
        if fp.delta_mm is not None:  # set by step_correct / the c1 correction only when a correction move was made
            self.log(f"corrections carried: delta {[round(v, 2) for v in fp.delta_mm]} mm: grasp + pull_out + lift_up as first_plug")
            fp.step_grasp()
            self.still("s3_grasp", cam1=False)
            self._enforce(self._ask("K2", [("cam2", "s3_grasp")], self._width_ctx(), regrab=self._regrab("s3_grasp_r", cam1=False)))
            fp.step_pull()
            how = "corrected grasp + move_l pull_out, lift_up"
        else:
            self.child("s3-pull", self.replay_cmd(self.out / "s3-pull", frm="approach1", to="lift_up"))
            how = "plain replay approach1 -> lift_up"
        g = self._held("after pull-out")
        if g is None:
            raise fpm.Abort("the plug is not held after the pull-out (width 10-14 mm and grip_detected needed)")
        self.still("s3_lift_up")
        if fp.delta_mm is None:  # the plain replay has no stop between the grasp and the lift: K2 is asked at the lift_up standstill
            self._enforce(self._ask("K2", [("cam2", "s3_lift_up")], self._width_ctx(), regrab=self._regrab("s3_lift_up_r", cam1=False)))
        self._enforce(self._ask("K3", [("cam1", "s3_lift_up"), ("cam2", "s3_lift_up")], self._width_ctx(), regrab=self._regrab("s3_lift_up_r2")))
        return {"text": f"{how}; holding, width {g['width'] * 1000:.1f} mm", "grip_width_mm": round(g["width"] * 1000, 1)}

    def s4_side(self):
        self.child("s4-side", [sys.executable, "-u", str(RETREAT_HOME), "--speed", SIDE_SPEED, *self.program_args(), "--via", *SIDE_OUT])
        return {"text": "side vias reached"}

    def s5_descend(self):
        self.child("s5-descend", [sys.executable, "-u", str(MOVE_L_TO), "lin_pre_insert", "--speed", DESCEND_SPEED, *self.program_args()])
        img = self.still("s5_pre_insert")
        r = self.measure_ref(img, "lin_pre_insert", fallback="lin_at_port2", label="S5 pre-insert")
        return {"text": "at lin_pre_insert", **r}

    def s6_insert(self):
        if self.no_replay:
            raise fpm.Refused(NO_REPLAY_S6)
        self._free_recorder()  # the replay records its own episode
        run_dir = self.out / "s6-insert"
        self.child("s6-insert", self.replay_cmd(run_dir, frm="lin_pre_insert", to="lin_retreat", record=True, speed_args=insert_args(self.a)))
        lim, n = stall_limits(self.insert_runs_dir)
        taught = {n_: self.taught[n_]["tcp_pose"][:3] for n_ in INSERT_STEPS if n_ in self.taught}
        self.stall = analyse_insert(run_dir, lim, taught)
        self.stall["runs_used"] = n
        self.log(f"  stall check: {'STALL ' + '; '.join(self.stall['reasons']) if self.stall['stall'] else 'no stall'}; peaks {self.stall['peaks']}")
        return {"text": "insert replay rc 0; " + ("STALL FLAGGED" if self.stall["stall"] else "no stall"), "stall": self.stall["stall"],
                "peaks_n": self.stall["peaks"], "limits": lim}

    def s7_verify(self):
        img = self.still("s7_after_release")
        r = self.measure_ref(img, "lin_retreat", label="S7 seated (lin_retreat frame of run 5)")
        r2 = self.measure_ref(img, "lin_insert_deep", label="S7 vs insert_deep frame (other viewpoint, informative)")
        conf = r.get("conf") if r.get("ref") else None
        self.seated = bool(conf is not None and conf >= SEATED_MIN_CONF and r.get("decision") != "abort")
        k4 = self._ask("K4", [("cam2", "s7_after_release")], regrab=self._regrab("s7_after_release_r", cam1=False))
        if k4 and k4.get("decision") in STRICT:  # the retreat still runs (proven, safe); the result becomes ABORT afterwards
            self.seated = False
            self.sup_abort = f"supervisor K4 {k4['decision']}: {k4.get('reason')} (confidence {k4.get('confidence')})"
        return {"text": f"seated confidence {conf}: {'SEATED' if self.seated else 'UNCERTAIN'}", "seated": self.seated, "seated_conf": conf, "ref": r, "ref_insert_deep": r2}

    def s8_retreat(self):
        self.child("s8-retreat", [sys.executable, "-u", str(RETREAT_HOME), "--speed", SIDE_SPEED, *self.program_args(), "--via", *SIDE_BACK])
        self.still("s8_home")
        return {"text": "home"}

    # --- the run
    def take_lock(self):
        p = pathlib.Path(self.lock_file or fpm.lock_path())
        if p.is_file():
            try:
                pid = json.loads(p.read_text()).get("pid")
                os.kill(int(pid), 0)
                raise fpm.Refused(f"motion lock held by pid {pid}: {p.read_text().strip()}")
            except (ProcessLookupError, ValueError, json.JSONDecodeError):
                pass
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"pid": os.getpid(), "program": "c02_run", "since": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
        self.lock_p = p

    def drop_lock(self):
        try:
            p = getattr(self, "lock_p", None)
            if p is not None and p.is_file() and json.loads(p.read_text()).get("pid") == os.getpid():
                p.unlink()
        except (OSError, ValueError):
            pass

    def execute(self):
        """one pass; returns (result, exit code). The lock is held by the caller."""
        self.out.mkdir(parents=True, exist_ok=True)
        self.started = datetime.datetime.now()
        a = self.a
        self.fp = Plug(a, cell=self.cell, out=self.out, log=self.log0, ask=self.ask, runner=self.runner, goal_loader=self.goal_loader, sleep=self.sleep,
                       clock=self.clock, poll_s=self.poll_s, settle_s=self.settle_s, jac_root=self.jac_root, program=self.program)
        self.until = getattr(a, "until", None)
        if self.explicit_program or self.until:  # the default pass writes exactly the state records it always did
            self.event({"kind": "run_start", "program": self.program, "program_dir": str(self.program_dir), "key_poses_only": self.no_replay, "until": self.until})
        self.fp.t0 = self.clock()
        self.fp.guard_report = self.out / "guard-rejects.jsonl"
        self.fp._check_held = lambda what: self._held(what) is not None
        self.fp.widths = self.widths  # first_plug's step_grasp / step_pull read widths[-1]
        rc, result = 1, ABORT
        try:
            try:
                self.state("S0 PRECHECK", self.s0_precheck)
                with self.own_episode(OWN_TASK):
                    with self.episode("c02 run: pull plug 1 and approach (replay approach1, lift_up)"):
                        self.state("S1 APPROACH", self.s1_approach)
                        self.state("S2 LOOK", self.s2_look)
                        self.state("S3 GRASP+PULL", self.s3_grasp_pull)
                if self.until != "S3":
                    with self.episode("c02 run: side approach and descent to lin_pre_insert"):
                        self.state("S4 SIDE APPROACH", self.s4_side)
                        self.state("S5 DESCEND", self.s5_descend)
                    if self.until != "S5":
                        self.state("S6 INSERT", self.s6_insert)
                        with self.episode("c02 run: verify and retreat"):
                            self.state("S7 VERIFY", self.s7_verify)
                            self.state("S8 RETREAT", self.s8_retreat)
                if self.until:
                    self.log(f"--until {self.until}: the run ends here, the arm stays where {self.until} left it (the plug is still held)")
                stalled = bool(self.stall and self.stall["stall"])
                result, rc = (STALL, 2) if stalled else (OK, 0)
                if self.sup_abort:
                    self.fail, result, rc = self.sup_abort, ABORT, 1
                    self.log(f"ABORT: {self.sup_abort}")
            except PreconditionAbort as e:
                self.fail, result, rc = str(e), ABORT_PRECONDITION, 3
                self.log(f"ABORT_PRECONDITION: {e}")
            except ResetNeeded as e:
                self.fail, result, rc = str(e), STOP_RESET, 4
                self.log(f"STOP: {e}")
            except (fpm.Abort, fpm.Refused) as e:
                self.fail, result, rc = str(e), ABORT, (1 if self.moved else 3)
                self.log(f"ABORT: {e}")
                self._stop_if_moving()
            except KeyboardInterrupt:
                self.fail, result, rc = "Ctrl-C / SIGTERM", ABORT, 1
                self.log("Ctrl-C / SIGTERM: stop()")
                self.stop_hard()
            except Exception as e:  # noqa: BLE001
                self.fail, result, rc = f"{type(e).__name__}: {e}", ABORT, 1
                self.log(f"EXCEPTION: {self.fail}")
                self.stop_hard()
        finally:
            self.result = result
            self.write_report(rc)
        if result == ABORT:
            self.log("The pass stopped. The person: check the arm and the plug; the mode is disabled after a STOP (the next run's S0 calls recover()); "
                     "open the gripper with gripper_move(0.1, 20) if it holds something.")
        return result, rc

    def _stop_if_moving(self):
        try:
            if not self.cell.state().get("moving"):
                return
        except Exception:  # noqa: BLE001
            pass
        self.stop_hard()

    def _sup_cell(self, state):
        if self.sup is None:
            return "off"
        v = [f"{r['checkpoint']} {r['decision'] or 'none'}" + (f" {r['confidence']:.2f}" if isinstance(r.get("confidence"), (int, float)) else "")
             for r in self.verdicts if r["state"] == state]
        return "; ".join(v) or "-"

    def write_report(self, rc):
        try:
            L = [f"# c02_run.py: {self.out.name}", "",
                 f"Program `{self.program_dir}` ({'key poses only, no dense replay' if self.no_replay else 'replay'}"
                 + (f", --until {self.until}" if getattr(self, "until", None) else "") + ").", "",
                 f"Run {self.run_no}, started {self.started.isoformat(timespec='seconds')}, correct mode {self.a.correct}, result **{self.result}**, exit {rc}"
                 + (f": {self.fail}" if self.fail else "") + ".", "",
                 "| state | time s | result | supervisor | detail |", "|---|---|---|---|---|"]
            for s in self.states:
                det = s.get("text") or s.get("detail") or ""
                L.append(f"| {s['state']} | {s['dur_s']} | {s['result']} | {self._sup_cell(s['state'])} | {str(det).replace('|', '/')} |")
            L += ["", "## cam2 offsets (current vs run 5 goal frame)", "", "| label | ref pose | dx px | dy px | rot deg | scale | conf | decision |", "|---|---|---|---|---|---|---|---|"]
            for r in self.offsets:
                o = r["offset"]
                L.append(f"| {r['label']} | {r['ref_pose']} | {o['dx_px']:.1f} | {o['dy_px']:.1f} | {o['rot_deg']:.2f} | {o['scale']:.3f} | {o['conf']:.2f} | {r['decision']} |")
            if self.fp is not None and self.fp.offsets:
                L += ["", "Correction loop (first_plug):", ""]
                for r in self.fp.offsets:
                    o, d = r["offset"], r.get("decision") or {}
                    L.append(f"- {r['label']}: dx {o['dx_px']:.1f} dy {o['dy_px']:.1f} px, conf {o['conf']:.2f}, decision {d.get('decision', '')}"
                             + (f", residual {d['resid_mm']:.2f} mm" if d.get("resid_mm") is not None else ""))
            if self.sup is not None:
                L += ["", "## Supervisor (Cosmos Reason, KIT-ADR-008 am.3): can only make the run stricter; none / unsure = numeric checks alone", "",
                      "| checkpoint | state | try | decision | confidence | ms | reason | images |", "|---|---|---|---|---|---|---|---|"]
                for r in self.verdicts:
                    L.append(f"| {r['checkpoint']} | {r['state']} | {r['attempt']} | {r['decision'] or 'no answer'} | {r['confidence']} | {r['ms']} | "
                             f"{str(r['reason'] or '').replace('|', '/')} | {', '.join(r['images'])} |")
            L += ["", "## Gripper widths", ""] + [f"- {w['when']}: width {w['state'].get('width')} grip_detected {w['state'].get('grip_detected', w['state'].get('holding'))}" for w in self.widths]
            L += ["", "## Insert stall check (S6)", ""]
            if self.stall:
                L += [f"- stall: {self.stall['stall']} ({'; '.join(self.stall['reasons']) or 'none'})", f"- force peaks per insert step (N): {self.stall['peaks']}",
                      f"- final joint tracking error per step (deg): {self.stall['final_err_deg']}",
                      f"- limits (from {self.stall.get('runs_used', 0)} earlier successful runs, x{STALL_FACTOR}): {self.stall['limits']}",
                      "- joint current: the cell exports no joint-current column; force_n (TCP wrench from joint torque) is the current proxy"]
            else:
                L.append("not reached")
            L += ["", "## Stills", ""] + [f"- {t}" for t in self.stills]
            (self.out / "report.md").write_text("\n".join(L) + "\n")
            if self.runs_md is not None:
                import teach_record as tr
                tr.append_runs_line(self.runs_md, self.out.name, "c02 full end-A pass (state machine S0-S8)",
                                    self.result + (f": {self.fail}" if self.fail else ""), "c02_run.py", self.out, tool="c02_run.py")
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: could not write the report: {e}")


# ---------------------------------------------------------------- dry run (no cell call at all)
def dry_run(a, log=print, runner=run_child):
    p = log
    p("DRY RUN: no cell call, no motion, no lock, no run folder, no CELL_TOKEN needed.")
    ok = True
    prog = getattr(a, "program_id", PROGRAM)
    pdir = getattr(a, "program_dir", None) or goals.program_dir(PROGRAM)
    until = getattr(a, "until", None)
    no_replay = no_replay_program(pdir)
    import board_ref
    ok_board, binfo = board_ref.check_program_board(pdir)
    p(f"program: {pdir} ({'--program given' if getattr(a, 'program', None) else 'default'}); mode: "
      f"{'KEY POSES ONLY (board_ref.json trajectory_for_replay false)' if no_replay else 'replay'}; --until {until or '-'}")
    p(f"board check: {'OK' if ok_board else 'REFUSED'}: {binfo['reason']}")
    ok &= ok_board or not getattr(a, "program", None)  # the default program's dry run is unchanged (its board is the old one)
    bad = guard.poses_outside_box([pdir])
    p(f"taught poses of {pdir.name} outside the workspace box: {bad or 'none'}")
    ok &= not bad
    kp = goals.load_key_poses(prog)
    taught = {i["name"]: i for i in kp["items"] if i["kind"] == "pose"}
    side = json.loads((pdir / "side_approach.json").read_text())["via"]
    p("side vias (guard kind look, TCP from the numeric FK, nominal = itself):")
    for v in side:
        pose = list(v["tcp_fk_mm"])
        pose = [x / 1000 for x in pose]
        r = guard.in_box(pose + [0, 0, 0, 1])
        ok &= r
        p(f"  {v['name']:>24} FK ({', '.join('%.0f' % (x * 1000) for x in pose)}) mm in the workspace box: {'yes' if r else 'NO'}")
    r = guard.check_target(taught["lin_pre_insert"]["tcp_pose"], taught["lin_pre_insert"]["tcp_pose"], "look")
    ok &= r.ok
    p(f"  lin_pre_insert target guard: {'OK' if r.ok else 'REJECT ' + '; '.join(r.reasons)}")
    try:
        refs = seg_check.load_refs()
        import cv2
        rd = pathlib.Path(seg_check.REFS)
        p("cam1 segmentation self-test on the reference frames (offline):")
        for n in seg_check.FULL_REFS + seg_check.EMPTY_REFS:
            c = seg_check.check(cv2.imread(str(rd / n)), refs)
            want = n in seg_check.FULL_REFS
            good = c["holder"]["plug_present"] == want
            ok &= good
            p(f"  {n}: plug_present {c['holder']['plug_present']} (d_empty {c['holder']['d_empty']}), path_free {c['path']['path_free']}  {'ok' if good else 'WRONG'}")
    except Exception as e:  # noqa: BLE001
        ok = False
        p(f"cam1 segmentation self-test FAILED: {e}")
    J = jacobian.load_jacobian(fpm.LOOK_POSE)
    p(f"saved Jacobian approach1: {'present, cond %.1f' % J['cond'] if J else 'MISSING: S2 would measure it (four +-2 mm test moves) when --correct goal|c1'}")
    lim, n = stall_limits(TASK / RUNS_REL)
    p(f"stall limits for S6 (from {n} successful earlier runs, x{STALL_FACTOR}; fallback when none): {lim}")
    steps = [("S1 APPROACH", ["--to-pose", "approach1"], PULL_ARGS), ("S3 GRASP+PULL (plain)", ["--from-pose", "approach1", "--to-pose", "lift_up"], PULL_ARGS),
             ("S6 INSERT", ["--from-pose", "lin_pre_insert", "--to-pose", "lin_retreat"], insert_args(a))]
    env = dict(os.environ)
    env.pop("CELL_TOKEN", None)
    for name, sel, sp in steps:
        if no_replay and name != "S1 APPROACH":
            frm, to = (sel[sel.index("--from-pose") + 1] if "--from-pose" in sel else None), sel[sel.index("--to-pose") + 1]
            why = replay_refusal(pdir, frm, to)
            if name.startswith("S3"):
                p(f"{name}: replay.py {' '.join(sel)} would be refused ({why}); instead first_plug step_grasp + step_pull: guarded move_l to pull_out, lift_up (key poses of {pdir.name})")
            else:
                p(f"{name}: NOT AVAILABLE for this program: replay.py refuses it ({why}); {NO_REPLAY_S6}")
                ok &= until in ("S3", "S5")
            continue
        cmd = [sys.executable, "-u", str(REPLAY), str(pdir), *sel, *[x for x in sp if x != "--yes"], "--dry-run"]
        lines = []
        rc = runner(cmd, env, pathlib.Path(os.devnull), lambda s: lines.append(s))
        p(f"{name}: replay.py {' '.join(sel)} --dry-run rc {rc}")
        for s in lines[-6:]:
            p(s)
        ok &= rc == 0
    pa = f" --program {pdir}" if getattr(a, "program", None) else ""
    p(f"S4 SIDE: retreat_home.py --speed {SIDE_SPEED}{pa} --via {' '.join(SIDE_OUT)}" + ("" if until != "S3" else "   (not run: --until S3)"))
    p(f"S5 DESCEND: move_l_to.py lin_pre_insert --speed {DESCEND_SPEED}{pa}" + ("" if until != "S3" else "   (not run: --until S3)"))
    p(f"S8 RETREAT: retreat_home.py --speed {SIDE_SPEED}{pa} --via {' '.join(SIDE_BACK)}" + ("" if not until else f"   (not run: --until {until})"))
    p(f"correct mode {a.correct}; runs {a.runs}; supervisor {a.supervisor}" + (f" ({a.supervisor_endpoint or cosmos_check.DEFAULT_ENDPOINT}; not contacted in a dry run)" if a.supervisor != "off" else ""))
    p("DRY RUN " + ("OK" if ok else "FOUND A PROBLEM"))
    return 0 if ok else 3


# ---------------------------------------------------------------- CLI
def parse(argv=None):
    ap = argparse.ArgumentParser(description="C02 runtime: the full end-A pass as one state machine with vision checks. Token: env CELL_TOKEN.")
    ap.add_argument("--dry-run", action="store_true", help="plan and offline checks only, no cell call")
    ap.add_argument("--runs", type=int, default=1, help="passes in a row (the plug must be reset into the holder between passes by a person)")
    ap.add_argument("--correct", choices=("off", "goal", "c1"), default="goal", help="S2: off = log only, goal = goal-image servo, c1 = Jetson first, goal as fallback")
    ap.add_argument("--supervisor", choices=("off", "cosmos"), default="off",
                    help="Cosmos Reason checkpoint supervisor (KIT-ADR-008 am.3): can only make the run stricter; unreachable / slow / unsure = numeric checks alone")
    ap.add_argument("--supervisor-endpoint", default=None, help="OpenAI-compatible endpoint (default env COSMOS_ENDPOINT or http://127.0.0.1:8000/v1)")
    ap.add_argument("--record-episode", action="store_true",
                    help="record one own episode per pass (S1..S3, start -> lift_up) from the Jetson stream + read-only state into local-only/episodes_own (KIT-ADR-010 am.3)")
    ap.add_argument("--yes", action="store_true", help='skip the typed "go" (KIT-ADR-013: autonomous motion)')
    ap.add_argument("--insert-lin-speed", type=float, default=None,
                    help="S6: m/s of the straight insert moves (default 0.01 of INSERT_ARGS; C14: 0.005 = 5 mm/s to lin_at_port2)")
    ap.add_argument("--program", default=None, metavar="PATH",
                    help="program folder (key_poses.json, board_ref.json ...); default programs/pullplace-reference. One whose board_ref.json says trajectory_for_replay "
                         "false runs with key poses only (move_j replay, first_plug moves, retreat_home / move_l_to); S6 INSERT is refused for it (see --until)")
    ap.add_argument("--until", choices=("S3", "S5"), default=None,
                    help="end the pass after S3 (plug pulled out, held at lift_up) or S5 (held at lin_pre_insert); the arm stays there (needed for a key-poses-only program: S6 is refused)")
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    backend.add_cli(ap)
    a = ap.parse_args(argv)
    backend.apply_cli(a)
    try:
        a.program_id, a.program_dir = resolve_program(a.program)
    except ValueError as e:
        ap.error(str(e))
    a.live, a.recover, a.jacobian, a.accept_residual_mm, a.lift_only, a.out = True, False, None, ACCEPT_RESIDUAL_MM, False, None
    return a


def main(argv=None):
    """KIT-ADR-008 am.22: the sim-before-real gate (code/vision/simgate.py) around the run: a live cell run is refused unless the same plan
    passed in the SimCell; a live sim run writes the plan's record; a dry run only warns"""
    import simgate
    argv = sys.argv[1:] if argv is None else list(argv)
    a = parse(argv)
    if a.runs < 1:
        print("--runs must be >= 1")
        return 3
    if a.dry_run:
        simgate.warn_dry("c02_run", a, a.program_dir, argv=argv)
        return dry_run(a)
    if not backend.is_sim():
        try:
            simgate.require("c02_run", a, a.program_dir, argv=argv)
        except simgate.SimGateRefused as e:
            print(e)
            return 3
        return _main_live(a)
    start, ctx = simgate.begin("c02_run", a, a.program_dir), {}
    try:
        rc = _main_live(a, ctx)
    except BaseException as e:  # a crash is a FAIL of this plan (an older PASS must not survive it)
        simgate.record("c02_run", a, a.program_dir, 99, start, argv=argv, extra={"exception": f"{type(e).__name__}: {e}"})
        raise
    if ctx.get("started"):  # the run got past its own refusals: record PASS / FAIL
        r = simgate.record("c02_run", a, a.program_dir, rc, start, argv=argv, run_dir=ctx.get("out"))
        print(f"simgate: sim {r['result']} recorded for plan {r['plan_hash'][:12]}" + (f" ({r['why']})" if r["why"] else ""))
    return rc


def _main_live(a, ctx=None):
    ctx = {} if ctx is None else ctx
    import board_ref  # KIT-ADR-012 am. (team, 2026-12-13): the program's board must be the world's, before any motion (cell and sim)
    ok_board, board_info = board_ref.check_program_board(a.program_dir)
    if not ok_board:
        print(f"REFUSED before any motion: {board_info['reason']}")
        return 3
    if no_replay_program(a.program_dir) and a.until is None:
        print(f"REFUSED before any motion: {NO_REPLAY_S6}")
        return 3
    try:
        cell = backend.cell(timeout_s=10.0, port=a.port, host=a.host)
    except backend.BackendError as e:
        print(f"{e} (export CELL_TOKEN=..., or --backend sim)")
        return 3
    print(backend.describe())
    if not a.yes and input('Someone at the E-stop, plug 1 in its holder, board clear. The arm will MOVE. Type "go": ').strip().lower() != "go":
        print("not confirmed")
        return 3

    def _term(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, _term)
    lock = pathlib.Path(fpm.lock_path())
    worst, seated = 0, False
    probe = C02Run(a, cell=cell, lock_file=lock)
    try:
        probe.take_lock()
    except fpm.Refused as e:
        print(f"REFUSED: {e}")
        return 3
    try:
        ctx["started"] = True
        for k in range(1, a.runs + 1):
            a.run_no = k
            out = next_run_dir(TASK / RUNS_REL)
            ctx["out"] = out
            print(f"c02_run: run {k}/{a.runs}, LIVE ({backend.name()}), correct {a.correct}, program {a.program_dir}, until {a.until or '-'}\n  folder: {out}")
            run = C02Run(a, cell=cell, out=out, runs_md=TASK / "runs" / "RUNS.md", previous_seated=seated)
            result, rc = run.execute()
            seated = bool(run.seated)
            worst = max(worst, rc) if rc != 4 else (worst or 4)
            if result == STOP_RESET:
                print("reset the plug into the holder")
                break
            if result not in (OK, STALL):
                break
            if k < a.runs:
                print("the plug now sits in Port A: the next pass starts only when a person has reset it into the holder")
    finally:
        probe.drop_lock()
    return worst


if __name__ == "__main__":
    sys.exit(main())
