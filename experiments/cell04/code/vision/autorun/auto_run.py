#!/usr/bin/env python3
"""Automatic pull-out + insert runs on cell 04 (challenge C02), stage by stage through replay.py (KIT-ADR-008, KIT-ADR-010).

    ~/venvs/cell/bin/python code/vision/autorun/auto_run.py --program programs/pullplace-reference [--program programs/<end B>] \\
        [--runs N] [--dry-run] [--offsets none|small] [--seed S] [--pause-between]

--program is repeatable: ONE run covers every program in order (end A, then end B) inside ONE cell recording (record_start / record_stop,
replay.py gets --no-cell-record). Each program is split into four stages by its stage map (stages.json next to key_poses.json; missing:
the run 5 names approach1 / lift_up / lin_at_port2 / insert):
  grasp    start -> <grasp look pose>      then CHECK cam2 vs the goal frame (logged, nothing is corrected yet)
  pull_out <grasp look pose> -> <pull_out_end>   grasp + pull out, then the gripper check: width 10-14 mm and holding
  transit  <pull_out_end> -> <pre_insert look pose>   then CHECK cam2 again
  insert   <pre_insert look pose> -> the last pose   insert, release, retreat, home; then the gripper must NOT hold
Outcome per end and overall; the failing stage is named end:stage (e.g. A:pull_out). Any replay rc != 0 aborts the whole run (replay has sent
stop(); the person must recover() and reset the plug). --dry-run: replay --dry-run for every stage, NO cell call, no token passed, no run folder
(a temporary one), no motion lock.

--offsets small: random offsets on the straight (lin_*) poses that END a grasp or pre-insert stage, within +-3 mm x/y, +-2 mm z (base frame),
+-3 deg about the tool z axis. They are written as tcp_pose into a modified COPY of key_poses.json in the run folder; the joints of an offset
pose are NOT recomputed. A pose that is a move_j pose (approach1 in run 5 / 5b) is therefore left unchanged, and only lin_at_port2-type poses
move (the next stage starts with a move_j to the unchanged joints of that pose, so the offset exists only while cam2 looks).
Motion lock: local-only/vision/motion.lock (JSON pid, program, since) while a non-dry run moves; removed on exit and on Ctrl-C.
Run folder: _tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/<date>-NN-autorun-<programs>/ with runs.jsonl, run-NN/, README.md.
Token only from CELL_TOKEN. Someone at the E-stop for every real run.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
TASK = HERE.parents[2]
TOOLS = TASK / "code" / "cell" / "tools"
sys.path.insert(0, str(VISION))
sys.path.insert(0, str(TOOLS))

import guard  # noqa: E402  (KIT-ADR-012)
from servo import goals, jacobian, stage_servo  # noqa: E402
import teach_record as tr  # noqa: E402

RUNS_REL = goals.RUNS_REL
REPLAY = TOOLS / "replay.py"
REPLAY_ARGS = ["--speed", "0.15", "--lin-speed", "0.01", "--force-limit", "1000000", "--force-jump", "0"]
GRIP_MIN_M, GRIP_MAX_M = 0.010, 0.014
OFFSET_BOUNDS = {"xy_mm": 3.0, "z_mm": 2.0, "yaw_deg": 3.0}
STAGES = ("grasp", "pull_out", "transit", "insert")
LOCK_NAME = "motion.lock"


# ----- pure helpers (tested offline)
def stage_specs(program_dir):
    """the four stages of a program: list of dict(name, from_pose, to_pose, check) from stages.json / key_poses.json"""
    kp = json.loads((pathlib.Path(program_dir) / "key_poses.json").read_text())
    names = [i["name"] for i in kp["items"] if i["kind"] == "pose"]
    m = goals.stage_map(program_dir)
    for k, v in m.items():
        if v not in names:
            raise ValueError(f"{program_dir}: stage pose {k}={v!r} is not a pose of key_poses.json")
    return [{"name": "grasp", "from_pose": None, "to_pose": m["grasp"], "check": "grasp"},
            {"name": "pull_out", "from_pose": m["grasp"], "to_pose": m["pull_out_end"], "check": None},
            {"name": "transit", "from_pose": m["pull_out_end"], "to_pose": m["pre_insert"], "check": "pre_insert"},
            {"name": "insert", "from_pose": m["pre_insert"], "to_pose": None, "check": None}]


def grip_ok(g):
    """held plug: the gripper says holding and the width is 10-14 mm.
    gripper_state() reports `grip_detected`; a gripper_move() reply reports `holding` (2026-12-12 22:31: the check read only
    `holding` and called a held plug at 11.9 mm a failure)."""
    if not g:
        return False
    w = g.get("width")
    held = g.get("grip_detected", g.get("holding"))
    return bool(held) and w is not None and GRIP_MIN_M <= w <= GRIP_MAX_M


def evaluate_end(stage_results, held_after_pull, held_after_release):
    """-> (outcome, failing stage name or None). stage_results: list of dict(name, rc) in order, may stop early (abort)."""
    done = {s["name"]: s for s in stage_results}
    for name in STAGES:
        s = done.get(name)
        if s is None:
            return "failure", name  # not reached
        if s["rc"] != 0:
            return "failure", name
        if name == "pull_out" and not held_after_pull:
            return "failure", name
        if name == "insert" and held_after_release:
            return "failure", name
    return "success", None


def evaluate_run(ends):
    """ends: list of dict(end, outcome, failing) -> (outcome, 'A:pull_out' or None); the first failing end decides"""
    for e in ends:
        if e["outcome"] != "success":
            return "failure", f"{e['end']}:{e['failing']}"
    return ("success", None) if ends else ("failure", "no end ran")


def sample_offsets(rng, bounds=None):
    b = bounds or OFFSET_BOUNDS
    return {"dx_mm": rng.uniform(-b["xy_mm"], b["xy_mm"]), "dy_mm": rng.uniform(-b["xy_mm"], b["xy_mm"]),
            "dz_mm": rng.uniform(-b["z_mm"], b["z_mm"]), "yaw_deg": rng.uniform(-b["yaw_deg"], b["yaw_deg"])}


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def offset_pose(tcp, off):
    """tcp_pose with a base-frame translation (mm) and a rotation about the TOOL z axis (deg)"""
    h = math.radians(off["yaw_deg"]) / 2
    q = quat_mul(tcp[3:7], [0.0, 0.0, math.sin(h), math.cos(h)])
    n = math.sqrt(sum(v * v for v in q))
    return [tcp[0] + off["dx_mm"] / 1000, tcp[1] + off["dy_mm"] / 1000, tcp[2] + off["dz_mm"] / 1000] + [v / n for v in q]


def prog_key(pdir):
    """the name goals.py knows (run 5 / 5b have bad-frame rules) or the folder path"""
    p = pathlib.Path(pdir)
    return p.name if p.name in goals.PROGRAMS else str(p)


def is_lin(name):
    import replay
    return replay.is_lin(name)


def apply_offsets(key_poses, targets, off):
    """copy of key_poses with `off` applied to the tcp_pose of every target pose that is a straight (lin_*) pose; returns (copy, applied, skipped)"""
    kp = json.loads(json.dumps(key_poses))
    applied, skipped = [], []
    for it in kp["items"]:
        if it["kind"] == "pose" and it.get("name") in targets:
            if is_lin(it["name"]):
                it["tcp_pose"] = offset_pose(it["tcp_pose"], off)
                it["offset_applied"] = off
                applied.append(it["name"])
            else:
                skipped.append(it["name"])
    return kp, applied, skipped


# ----- run folder, lock
def runs_dir():
    return TASK / RUNS_REL


def lock_path():
    return jacobian.local_only_root() / "vision" / LOCK_NAME


def take_lock(program):
    p = lock_path()
    if p.is_file():
        try:
            pid = json.loads(p.read_text()).get("pid")
            os.kill(int(pid), 0)
            raise RuntimeError(f"motion lock held by pid {pid}: {p.read_text().strip()}")
        except (ProcessLookupError, ValueError, json.JSONDecodeError):
            pass  # stale
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"pid": os.getpid(), "program": program, "since": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
    return p


def drop_lock():
    try:
        p = lock_path()
        if p.is_file() and json.loads(p.read_text()).get("pid") == os.getpid():
            p.unlink()
    except (OSError, ValueError):
        pass


# ----- cell side (only when not dry-run)
class Monitor(threading.Thread):
    """2 Hz state reads while a stage runs: max |current| per joint and max |target - position| (deg)"""

    def __init__(self, cell, period=0.5):
        super().__init__(daemon=True)
        self.cell, self.period, self.stop_evt = cell, period, threading.Event()
        self.max_current, self.max_err_deg, self.n, self.errors = None, 0.0, 0, 0

    def run(self):
        while not self.stop_evt.is_set():
            try:
                s = self.cell.state()
                cur = [abs(c) for c in s.get("current") or []]
                if cur:
                    self.max_current = cur if self.max_current is None else [max(a, b) for a, b in zip(self.max_current, cur)]
                t, p = s.get("target_position"), s.get("position")
                if t and p:
                    self.max_err_deg = max(self.max_err_deg, max(abs(math.degrees(a - b)) for a, b in zip(t, p)))
                self.n += 1
            except Exception:
                self.errors += 1
            self.stop_evt.wait(self.period)

    def finish(self):
        self.stop_evt.set()
        self.join(2)
        return {"max_current_A": None if self.max_current is None else [round(c, 3) for c in self.max_current],
                "max_tracking_err_deg": round(self.max_err_deg, 3), "state_reads": self.n}


def connect(args):
    from cell_api import Cell
    token = os.environ.get("CELL_TOKEN")
    if not token:
        raise SystemExit("set CELL_TOKEN first (export CELL_TOKEN=...)")
    return Cell(os.environ.get("CELL_HOST", args.host), token, port=args.port, timeout_s=10.0)


def csv_rows(stage_dir):
    p = pathlib.Path(stage_dir) / "poll_samples.csv"
    return max(0, sum(1 for _ in open(p)) - 1) if p.is_file() else None


def run_replay(cmd, env, log_path, echo=print):
    """run replay.py, echo every line, keep it in log_path; returns (rc, lines). Ctrl-C reaches the child too (it sends stop())."""
    lines = []
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                lines.append(line.rstrip("\n"))
                lf.write(line)
                echo("    | " + line.rstrip("\n"))
            p.wait()
        except KeyboardInterrupt:
            p.wait()
            raise
    return p.returncode, lines


def look(cell, program, stage, pose, rdir, tag, log):
    """cam2 check at a look pose: logged only. Returns a dict for runs.jsonl."""
    try:
        goal, ginfo = goals.load_goal(prog_key(program), stage)
        J = jacobian.load_jacobian(pose)
        Jinv = J["Jinv"] if J else None
        cap, off, dec = stage_servo.look_and_decide(cell, goal, Jinv)
        import cv2
        img_path = pathlib.Path(rdir) / f"cam2-{tag}.jpg"
        cv2.imwrite(str(img_path), cap["image"])
        rec = {"pose": pose, "goal": ginfo["path"], "frame_from": ginfo["frame_from"], "image": img_path.name, "offset": off, "decision": dec,
               "tcp_pose": cap["state_before"].get("tcp_pose"), "jacobian": bool(J)}
        log(f"  CHECK {tag}: dx {off['dx_px']:.1f} dy {off['dy_px']:.1f} px rot {off['rot_deg']:.2f} scale {off['scale']:.3f} conf {off['conf']:.2f} "
            f"-> {dec['decision']} ({dec['reason']}) [log only, no correction]")
        return rec
    except Exception as e:
        log(f"  CHECK {tag}: failed ({type(e).__name__}: {e}); continuing, the check is only logged")
        return {"pose": pose, "error": f"{type(e).__name__}: {e}"}


# ----- one run
class GuardReject(Exception):
    """a program or an offset pose failed the KIT-ADR-012 check; nothing was sent to the arm"""


class Runner:
    def __init__(self, args, programs, out_dir, cell, rng, log=print, runner=run_replay, ask=input):
        self.a, self.programs, self.out, self.cell, self.rng, self.log, self.runner, self.ask = args, programs, pathlib.Path(out_dir), cell, rng, log, runner, ask

    def program_label(self, i):
        return "AB"[i] if len(self.programs) <= 2 else str(i + 1)

    def one_run(self, k):
        a, log = self.a, self.log
        rdir = self.out / f"run-{k:02d}"
        rdir.mkdir(parents=True, exist_ok=True)
        names = "+".join(pathlib.Path(p).name for p in self.programs)
        task = f"c02 pull plug from lower socket and insert into port A, {names}, run {k}"
        rec = {"run": k, "started": datetime.datetime.now().isoformat(timespec="seconds"), "programs": [str(p) for p in self.programs],
               "task": task, "offsets": {}, "ends": [], "episode": None}
        preps = []
        try:  # KIT-ADR-012: every offset pose is checked BEFORE the recording and the first replay; a reject starts nothing
            for i, prog in enumerate(self.programs):
                preps.append(self.prepare_end(i, prog, rdir, rec))
        except GuardReject as e:
            rec.update(outcome="guard_reject", failing="guard", reasons=str(e), duration_s=0.0, ended=datetime.datetime.now().isoformat(timespec="seconds"))
            (rdir / "run.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
            log(f"RUN {k}: GUARD_REJECT, not started, nothing moved: {e}")
            return rec
        episode = None
        if self.cell is not None:
            try:
                episode = self.cell.record_start(task)
                log(f"recording: {episode}")
            except Exception as e:
                log(f"WARNING: recorder not started, continuing: {e}")
        rec["episode"] = episode
        t_run = time.monotonic()
        abort = None
        try:
            for i, prog in enumerate(self.programs):
                end = self.run_end(k, i, prog, rdir, rec, preps[i])
                rec["ends"].append(end)
                if end["outcome"] != "success":
                    abort = f"{end['end']}:{end['failing']}"
                    break
        except KeyboardInterrupt:
            abort = "Ctrl-C"
            rec["interrupted"] = True
            rec["ends"].append({"end": "?", "outcome": "failure", "failing": "Ctrl-C", "stages": []})
        outcome, failing = evaluate_run(rec["ends"])
        if abort == "Ctrl-C":
            failing = "Ctrl-C"
        rec.update(outcome=outcome, failing=failing, duration_s=round(time.monotonic() - t_run, 1), ended=datetime.datetime.now().isoformat(timespec="seconds"))
        if self.cell is not None and episode is not None:
            try:
                rec["record_stop"] = self.cell.record_stop(keep=True, outcome=outcome, score=1.0 if outcome == "success" else 0.0)
                log(f"recording stopped: {rec['record_stop']}")
            except Exception as e:
                log(f"WARNING: record_stop failed: {e}")
        (rdir / "run.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        log(f"RUN {k}: {outcome.upper()}" + (f" at {failing}" if failing else "") + ("  (dry run: plans only, nothing moved)" if a.dry_run else ""))
        if outcome != "success":
            log("  The run was aborted (replay sent stop() on a fault). The person must: 1) check the arm and the plug, 2) recover() the cell "
                "(mode disabled after a STOP), 3) gripper_move(0.1, 20) if the gripper holds something, 4) reset the plug into the lower socket.")
        return rec

    def prepare_end(self, i, prog, rdir, rec):
        """stage specs, the (offset-modified) program copy and the guard check of every pose that will be sent; raises GuardReject"""
        a, log = self.a, self.log
        label = self.program_label(i)
        pdir = goals.program_dir(prog) if not pathlib.Path(prog).is_dir() else pathlib.Path(prog).resolve()
        specs = stage_specs(pdir)
        kp = json.loads((pdir / "key_poses.json").read_text())
        source = pdir
        outside = guard.poses_outside_box([pdir])
        if outside:
            raise GuardReject(f"end {label}: taught pose(s) outside the workspace box: {[(n, [round(v * 1000) for v in xyz]) for _, n, xyz in outside]}")
        if a.offsets == "small":
            off = sample_offsets(self.rng)
            targets = {specs[0]["to_pose"], specs[2]["to_pose"]}
            kp2, applied, skipped = apply_offsets(kp, targets, off)
            orig = {it["name"]: it for it in kp["items"] if it.get("name")}
            for it in kp2["items"]:
                if it.get("name") in applied:
                    res = guard.check_target(it["tcp_pose"], orig[it["name"]]["tcp_pose"], "offset")
                    if not res.ok:
                        guard.report_reject(res, "offset", f"auto_run.offset end {label} {it['name']}", log, getattr(self, "guard_report", None))
                        raise GuardReject(f"end {label} pose {it['name']}: " + "; ".join(res.reasons))
            sdir = rdir / f"program-{label}-offset"
            sdir.mkdir(exist_ok=True)
            (sdir / "key_poses.json").write_text(json.dumps(kp2, indent=1))
            for f in ("trajectory.json", "board_ref.json"):  # board_ref.json: the copy keeps the program's board (replay.py checks it)
                if (pdir / f).is_file() and not (sdir / f).exists():
                    shutil.copy(pdir / f, sdir / f)
            source = sdir
            rec["offsets"][label] = {"offset": off, "applied_to": applied, "left_unchanged_move_j": skipped}
            log(f"  offsets end {label}: dx {off['dx_mm']:+.1f} dy {off['dy_mm']:+.1f} dz {off['dz_mm']:+.1f} mm yaw {off['yaw_deg']:+.1f} deg -> applied to {applied}, "
                f"unchanged (move_j) {skipped}")
        return {"label": label, "pdir": pdir, "specs": specs, "source": source}

    def run_end(self, k, i, prog, rdir, rec, prep=None):
        a, log = self.a, self.log
        prep = prep or self.prepare_end(i, prog, rdir, rec)
        label, pdir, specs, source = prep["label"], prep["pdir"], prep["specs"], prep["source"]
        end = {"end": label, "program": str(prog), "stages": [], "checks": {}, "outcome": None, "failing": None}
        held_pull = held_rel = None
        env = dict(os.environ)
        if a.dry_run:
            env.pop("CELL_TOKEN", None)
        for si, sp in enumerate(specs):
            sdirn = rdir / f"end{label}-{si + 1}-{sp['name']}"
            cmd = [sys.executable, str(REPLAY), str(source), "--run-dir", str(sdirn), "--runs-md", str(self.runs_md), "--no-cell-record", *REPLAY_ARGS]
            if sp["from_pose"]:
                cmd += ["--from-pose", sp["from_pose"]]
            if sp["to_pose"]:
                cmd += ["--to-pose", sp["to_pose"]]
            cmd += ["--dry-run"] if a.dry_run else ["--yes"]
            log(f"  [{label}:{sp['name']}] {sp['from_pose'] or 'start'} -> {sp['to_pose'] or 'end'}" + ("  (dry run)" if a.dry_run else ""))
            mon = Monitor(self.cell) if (self.cell is not None and not a.dry_run) else None
            t0 = time.monotonic()
            if mon:
                mon.start()
            sdirn.parent.mkdir(parents=True, exist_ok=True)
            logf = (sdirn.with_suffix(".log"))
            rc, lines = self.runner(cmd, env, logf, (lambda s: None) if a.dry_run else log)
            dur = time.monotonic() - t0
            st = {"name": sp["name"], "from": sp["from_pose"], "to": sp["to_pose"], "rc": rc, "duration_s": round(dur, 1), "dir": str(sdirn),
                  "summary_json": str(sdirn / "summary.json") if (sdirn / "summary.json").is_file() else None, "csv_rows": csv_rows(sdirn)}
            if mon:
                st.update(mon.finish())
            if a.dry_run:
                m = [re.search(r"plan: (\d+) step", l) for l in lines]
                n = next((int(x.group(1)) for x in m if x), None)
                est = next((re.search(r"estimated total (\d+)", l).group(1) for l in lines if "estimated total" in l), None)
                st.update(plan_steps=n, est_s=est)
                log(f"      replay --dry-run rc {rc}: {n} steps, estimated {est} s")
            else:
                log(f"      rc {rc} in {dur:.1f} s; max current {st.get('max_current_A')} A; max tracking error {st.get('max_tracking_err_deg')} deg")
            end["stages"].append(st)
            if rc != 0:
                break
            if self.cell is not None and not a.dry_run:
                if sp["check"]:
                    pose = sp["to_pose"]
                    end["checks"][sp["check"]] = look(self.cell, str(pdir), sp["check"], pose, rdir, f"end{label}-{sp['check']}", log)
                if sp["name"] == "pull_out":
                    g = self.cell.gripper_state()
                    held_pull = grip_ok(g)
                    end["grip_after_pull_out"] = g
                    log(f"      gripper after pull-out: {g} -> {'HOLDING' if held_pull else 'NOT holding / width outside 10-14 mm'}")
                    if not held_pull:
                        break
                if sp["name"] == "insert":
                    g = self.cell.gripper_state()
                    held_rel = bool(g.get("holding"))
                    end["grip_after_release"] = g
                    log(f"      gripper after release: {g} -> {'STILL HOLDING' if held_rel else 'released'}")
            elif a.dry_run:
                if sp["check"]:
                    goal, gi = goals.load_goal(prog_key(pdir), sp["check"])
                    log(f"      dry run: would check cam2 at {sp['to_pose']} against {pathlib.Path(gi['path']).name}")
                if sp["name"] == "pull_out":
                    held_pull = True
                if sp["name"] == "insert":
                    held_rel = False
        outcome, failing = evaluate_end(end["stages"], bool(held_pull), bool(held_rel))
        end.update(outcome=outcome, failing=failing, dry_run=bool(a.dry_run))
        log(f"  END {label}: {end['outcome']}" + (f" at {failing}" if failing else ""))
        return end



def program_slug(programs):
    return tr.slug("+".join(pathlib.Path(p).name for p in programs))


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Automatic pull-out + insert runs, stage by stage (replay.py). Token: env CELL_TOKEN.")
    ap.add_argument("--program", action="append", required=True, help="program folder (key_poses.json); repeat for end B: runs in order inside ONE recording")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="replay --dry-run for every stage; no cell call at all")
    ap.add_argument("--offsets", choices=("none", "small"), default="none")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--yes", action="store_true", help='skip the single "go" confirmation before a live session')
    ap.add_argument("--pause-between", action="store_true", help="also prompt between runs in a dry run (a real run always prompts)")
    ap.add_argument("--out", default=None, help="run folder (default: the next free <date>-NN-autorun-<programs>)")
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    return ap.parse_args(argv)


def resolve_programs(items):
    out = []
    for p in items:
        pp = pathlib.Path(p)
        if not pp.is_absolute():
            pp = (pathlib.Path.cwd() / pp) if (pathlib.Path.cwd() / pp / "key_poses.json").is_file() else (TASK / pp)
        if not (pp / "key_poses.json").is_file():
            raise SystemExit(f"{p}: no key_poses.json")
        out.append(pp.resolve())
    return out


def main(argv=None, ask=input, runner=run_replay):
    a = parse(argv)
    if a.runs < 1:
        print("--runs must be >= 1")
        return 2
    programs = resolve_programs(a.program)
    if not a.dry_run:  # KIT-ADR-012: before a LIVE session every taught pose of every program must lie inside the workspace box
        outside = guard.poses_outside_box(programs)
        if outside:
            print(f"GUARD REJECT: taught pose(s) outside the workspace box, nothing was moved: {[(p, n, [round(v * 1000) for v in xyz]) for p, n, xyz in outside]}")
            return 4
        import board_ref  # KIT-ADR-012 am. (team, 2026-12-13): every program's board must be the world's, before any motion
        for p in programs:
            ok_board, board_info = board_ref.check_program_board(p)
            if not ok_board:
                print(f"REFUSED before any motion: {board_info['reason']}")
                return 4
    seed = a.seed if a.seed is not None else random.SystemRandom().randrange(1 << 30)
    rng = random.Random(seed)
    cell = None
    tmp = None
    if a.dry_run:
        tmp = tempfile.mkdtemp(prefix="autorun-dry-")
        out = pathlib.Path(a.out or tmp)
    else:
        cell = connect(a)
        st = cell.state()
        if st.get("mode") != "ready":
            print(f"the cell is not ready (mode {st.get('mode')}): recover() first. Nothing was moved.")
            return 3
        out = pathlib.Path(a.out) if a.out else tr.next_run_dir(runs_dir(), "autorun", program_slug(programs))
    out.mkdir(parents=True, exist_ok=True)
    runs_md = out / "dry-RUNS.md" if a.dry_run else TASK / "runs" / "RUNS.md"
    r = Runner(a, programs, out, cell, rng, print, runner, ask)
    r.runs_md = runs_md
    print(f"autorun: {len(programs)} program(s) {[p.name for p in programs]}, {a.runs} run(s), offsets {a.offsets}, seed {seed}, "
          f"{'DRY RUN (no cell call)' if a.dry_run else 'LIVE: the arm will MOVE, someone at the E-stop'}\n  folder: {out}")
    for sig in (signal.SIGTERM,):
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    results = []
    lock = None
    if not a.dry_run and not a.yes:
        # replay.py stages get --yes, so this is the one confirmation before the arm moves
        if ask('Someone at the E-stop, plug in the lower socket? Type "go" to start: ').strip().lower() != "go":
            print("not confirmed: nothing was moved")
            return 3
    try:
        if not a.dry_run:
            lock = take_lock("+".join(p.name for p in programs))
        for k in range(1, a.runs + 1):
            print(f"=== run {k}/{a.runs} ===")
            rec = r.one_run(k)
            rec["seed"] = seed
            results.append(rec)
            with open(out / "runs.jsonl", "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
            try:
                import analyse_run
            except ImportError:
                sys.path.insert(0, str(HERE))
                import analyse_run
            analyse_run.write_run_analysis(rec, out / f"run-{k:02d}" / "analysis.md")
            if rec["outcome"] != "success" and not a.dry_run:
                break
            if k < a.runs and (not a.dry_run or a.pause_between):
                ans = ask("Reset the plug into the lower socket, then press Enter to continue (q + Enter to quit): ").strip().lower()
                if ans == "q":
                    print("quit by the person")
                    break
    except KeyboardInterrupt:
        print("Ctrl-C: stopped")
    finally:
        if lock is not None:
            drop_lock()
    import analyse_run
    analyse_run.write_session(out / "runs.jsonl", out / "README.md", " ".join(sys.argv[1:] if argv is None else argv))
    if not a.dry_run:
        tr.append_runs_line(runs_md, out.name, f"autorun of {', '.join(p.name for p in programs)} ({len(results)} run(s))",
                            "ok" if results and all(x["outcome"] == "success" for x in results) else "FAILED", "autorun", out, tool="auto_run.py")
    ok = bool(results) and all(x["outcome"] == "success" for x in results)
    print(f"done: {sum(x['outcome'] == 'success' for x in results)}/{len(results)} runs successful; summary {out / 'README.md'}")
    if tmp:
        print(f"(dry run: temporary folder {tmp})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
