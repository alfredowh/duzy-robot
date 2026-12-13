#!/usr/bin/env python3
"""Teach a motion by hand (freedrive) and record it: trajectory, key poses, gripper events (KIT-ADR-004).

Cell 04: a person pulls a cable connector out of one port and inserts it into another; the arm is guided by hand while this
tool records everything, then replay.py repeats it from the script.

    export CELL_TOKEN=<team token>          # the token comes ONLY from this variable; it is never printed or written
    ~/venvs/cell/bin/python teach_record.py --name pullplace

Flow (cell_api 0.4.0, Cell(host, token, port=, timeout_s=10.0)):
 1. state(): refuses (exit 3) unless mode is "ready", and refuses a pose with every joint near 0 (freedrive error 37);
 2. prints "HOLD THE ARM: freedrive makes it compliant" and wants you to type "go";
 3. record_start(task) (the cell records its 125 Hz episode with ALL its cameras by itself: record_start takes only the task
    text, no camera list), then freedrive(True);
 4. a thread polls state() + gripper_state() as fast as the cell answers (18-31 Hz over Wi-Fi) into trajectory.csv;
 5. commands on stdin (one per line):
      Enter alone      key pose with an automatic name mark_01, mark_02, ... (the person guiding the arm can just press Enter)
      <name> + Enter   key pose with your name (above_A, grasp, pull_out, above_B, insert, release; letters, digits, _ and -); optional
      o                gripper_open        c   gripper_close
      g <mm> [N]       gripper_move to <mm> with <N> newton (default 20); NO offset added: the asked width and the measured one are both stored
      u                undo the last mark (a gripper event is only removed from the list; the gripper has moved)
      s                show the readout again        q   finish
 6. owner additions: a still pair (cam1 + cam2) at the start, at every key pose and gripper event and at the end, grabbed by a worker
    thread (image() takes 3-4 s per camera; polling and the input never wait; the mark keeps the pose of the key press);
    --frame-every SEC adds periodic pairs. One run = one pass: start the tool again for the next pass (a new run folder).
    The run folder is self-contained: code/ (copy of the scripts + VERSION.txt), frames/, README.md, manifest.json (written last).
 7. finish, Ctrl-C or any exception: freedrive(False) FIRST, then record_stop(keep=True), then the files:
    trajectory.json, trajectory.csv, key_poses.json, README.md and one RUNS.md line.

Run id 2026-12-12-NN-teach-<name> in the part-1 runs folder, NN = the next free number over all runs folders of the task.
Exit codes: 0 done, 1 error, 2 bad arguments or no token, 3 not ready or a bad start pose, 130 Ctrl-C.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import math
import os
import pathlib
import re
import socket
import sys
import threading
import time

from joint_jog_log import DEFAULT_RUNS_MD, REPO, RUNS_HEADER, clean, deg, effort_of, git_sha, write_json
import run_record
from run_record import iso_ms

CELL_NAME = "UFactory_850_3 (label 04)"
TOOL = "teach_record.py"
DEFAULT_RUNS_DIR = "TASK-realization/_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"
ZERO_POSE_DEG = 5.0  # every joint within this of 0: freedrive error 37, refused
POLL_MIN_S = 0.005  # sleep between polls so a fast fake or cell does not spin
DEFAULT_FORCE_N = 20.0
FORCE_RANGE_N = (5.0, 80.0)
GRIPPER_MAX_MM = 110.0
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
RESERVED = {"o", "c", "g", "u", "q", "s"}


# ----- pure helpers
def wrench_of(state):
    """The estimated TCP wrench (6 values, N and Nm) from state()['extras'] (or the top level); None where missing."""
    extras = state.get("extras") or {}
    out = []
    for i in range(6):
        v = extras.get(f"estimated_tcp_wrench_{i}", state.get(f"estimated_tcp_wrench_{i}"))
        out.append(v)
    return out


def force_norm(wrench):
    """sqrt(fx^2 + fy^2 + fz^2) in N, or None when the force is not known."""
    if not wrench or len(wrench) < 3 or any(v is None or not math.isfinite(v) for v in wrench[:3]):
        return None
    return math.sqrt(sum(v * v for v in wrench[:3]))


def make_sample(t_s, t_wall, state, gstate):
    gstate = gstate or {}
    return {
        "t_s": t_s,
        "t_wall": t_wall,
        "wall_iso": iso_ms(t_wall),
        "position": list(state["position"]),
        "velocity": list(state.get("velocity") or []),
        "tcp_pose": list(state.get("tcp_pose") or []),
        "effort": effort_of(state),
        "wrench": wrench_of(state),
        "gripper_width_m": gstate.get("width"),
        "grip_detected": gstate.get("grip_detected"),
        "mode": state.get("mode"),
        "age_s": state.get("age_s"),
    }


def csv_header(n):
    return (["t_s", "t_wall", "t_wall_iso"] + [f"pos{i + 1}_rad" for i in range(n)] + [f"vel{i + 1}_rad_s" for i in range(n)]
            + [f"effort{i + 1}" for i in range(n)] + ["tcp_x", "tcp_y", "tcp_z", "tcp_qx", "tcp_qy", "tcp_qz", "tcp_qw"]
            + [f"wrench{i}" for i in range(6)] + ["gripper_width_m", "grip_detected", "mode", "age_s"])


def _f(v, digits=6):
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{digits}f}"


def _pad(values, n):
    return (list(values) + [None] * n)[:n]


def csv_row(s, n):
    return ([_f(s["t_s"], 4), _f(s["t_wall"], 4), s["wall_iso"]] + [_f(v) for v in _pad(s["position"], n)] + [_f(v) for v in _pad(s["velocity"], n)]
            + [_f(v) for v in _pad(s["effort"], n)] + [_f(v) for v in _pad(s["tcp_pose"], 7)] + [_f(v, 4) for v in _pad(s["wrench"], 6)]
            + [_f(s["gripper_width_m"]), s["grip_detected"], s["mode"], _f(s["age_s"])])


def parse_command(line):
    """One input line -> ("pose", name) | ("open",) | ("close",) | ("move", width_m, force_n) | ("undo",) | ("quit",)
    | ("status",) | ("error", message)."""
    parts = line.strip().split()
    if not parts:
        return ("pose", None)  # Enter alone: an automatic name
    word = parts[0]
    if word == "q" and len(parts) == 1:
        return ("quit",)
    if word == "u" and len(parts) == 1:
        return ("undo",)
    if word == "s" and len(parts) == 1:
        return ("status",)
    if word == "o" and len(parts) == 1:
        return ("open",)
    if word == "c" and len(parts) == 1:
        return ("close",)
    if word == "g":
        try:
            mm = float(parts[1])
            force = float(parts[2]) if len(parts) > 2 else DEFAULT_FORCE_N
            if len(parts) > 3:
                raise ValueError
        except (ValueError, IndexError):
            return ("error", "usage: g <mm> [N]")
        if not 0 <= mm <= GRIPPER_MAX_MM or not FORCE_RANGE_N[0] <= force <= FORCE_RANGE_N[1]:
            return ("error", f"g: width 0..{GRIPPER_MAX_MM:g} mm, force {FORCE_RANGE_N[0]:g}..{FORCE_RANGE_N[1]:g} N")
        return ("move", mm / 1000.0, force)
    if len(parts) == 1 and word not in RESERVED and NAME_RE.match(word):
        return ("pose", word)
    return ("error", "a pose name is letters, digits, _ and - (not o c g u q s); commands: o c g u s q")


def slug(name):
    s = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return s or "run"


def next_run_dir(runs_dir, kind, name, today=None):
    """<runs_dir>/<date>-NN-<kind>-<name>, NN = max NN of the date over this runs folder and the sibling topics' runs folders + 1."""
    runs_dir = pathlib.Path(runs_dir)
    today = today or datetime.date.today().isoformat()
    pat = re.compile(rf"^{re.escape(today)}-(\d\d)-")
    folders = [runs_dir]
    if len(runs_dir.parents) >= 3:
        folders += list(runs_dir.parents[2].glob("*/part-*/runs"))
    nums = [int(m.group(1)) for f in folders if f.is_dir() for p in f.iterdir() if (m := pat.match(p.name))]
    return runs_dir / f"{today}-{max(nums, default=0) + 1:02d}-{kind}-{slug(name)}"


def append_runs_line(path, run_id, what, result, sha, run_dir, tool=TOOL):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text() if path.exists() else ""
    if not existing.strip():
        existing = RUNS_HEADER
    elif not existing.endswith("\n"):
        existing += "\n"
    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"| {when} | {socket.gethostname()} | {CELL_NAME} | {tool} @ {sha} | {run_id}: {what} | {result} | {pathlib.Path(run_dir).as_posix()} |\n"
    path.write_text(existing + line)


# ----- sampler thread
class Sampler(threading.Thread):
    def __init__(self, cell, csv_path, n, log=print):
        super().__init__(daemon=True)
        self.cell, self.n, self.log = cell, n, log
        self.samples, self.errors = [], 0
        self.t0, self.wall0 = time.monotonic(), time.time()
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._csv = open(csv_path, "w", newline="")
        self._w = csv.writer(self._csv)
        self._w.writerow(csv_header(n))

    def now(self):
        return time.monotonic() - self.t0

    def run(self):
        while not self._stop_evt.is_set():
            t = self.now()
            try:
                state = self.cell.state()
            except Exception:
                self.errors += 1
                time.sleep(0.05)
                continue
            try:
                g = self.cell.gripper_state()
            except Exception:
                g = None
            s = make_sample(t, self.wall0 + t, state, g)
            with self._lock:
                self.samples.append(s)
            self._w.writerow(csv_row(s, self.n))
            self._csv.flush()
            time.sleep(POLL_MIN_S)

    def latest(self):
        with self._lock:
            return self.samples[-1] if self.samples else None

    def count(self):
        with self._lock:
            return len(self.samples)

    def stop(self):
        self._stop_evt.set()
        if self.is_alive():
            self.join(5)
        self._csv.close()

    def rate_hz(self):
        with self._lock:
            s = list(self.samples)
        span = s[-1]["t_s"] - s[0]["t_s"] if len(s) > 1 else 0.0
        return (len(s) - 1) / span if span > 0 else None


# ----- the teach session
class Session:
    def __init__(self, cell, sampler, log=print, grabber=None):
        self.cell, self.sampler, self.log, self.grabber = cell, sampler, log, grabber
        self.items = []
        self.auto = 0

    def _frame(self, item, label):
        """Queue a camera pair for this item (never waits); the item keeps the number of the set."""
        if self.grabber:
            item["frame_seq"] = self.grabber.request(label)["seq"]

    def _here(self):
        s = self.sampler.latest()
        return s, self.sampler.count()

    def readout(self):
        s, _ = self._here()
        if not s:
            return "no sample yet"
        xyz = [v * 1000 for v in s["tcp_pose"][:3]] if len(s["tcp_pose"]) >= 3 else [math.nan] * 3
        w = s["gripper_width_m"]
        wtxt = "?" if w is None else f"{w * 1000:6.1f} mm"
        return f"[{s['t_s']:7.1f}s] TCP x={xyz[0]:8.1f} y={xyz[1]:8.1f} z={xyz[2]:8.1f} mm | gripper {wtxt} | marks {len(self.items)} | samples {self.sampler.count()}"

    def mark_pose(self, name=None):
        s, idx = self._here()
        if not s:
            self.log("no sample yet, mark not stored")
            return
        if name is None:
            self.auto += 1
            name = f"mark_{self.auto:02d}"
        item = {"kind": "pose", "name": name, "t_s": s["t_s"], "t_wall": s["t_wall"], "wall_iso": s["wall_iso"], "sample_index": idx - 1,
                "joints": s["position"], "tcp_pose": s["tcp_pose"], "gripper_width_m": s["gripper_width_m"]}
        self._frame(item, name)
        self.items.append(item)
        self.log(f"mark {len(self.items)}: pose {name}")

    def gripper(self, op, width_m=None, force_n=None):
        s0, idx = self._here()
        t_start = self.sampler.now()
        event = {"kind": "gripper", "op": op, "asked_width_m": width_m, "asked_force_n": force_n, "t_s": t_start,
                 "t_wall": self.sampler.wall0 + t_start, "wall_iso": iso_ms(self.sampler.wall0 + t_start),
                 "sample_index": idx - 1 if idx else None, "joints": s0["position"] if s0 else None,
                 "tcp_pose": s0["tcp_pose"] if s0 else None, "width_before_m": s0["gripper_width_m"] if s0 else None}
        self._frame(event, "grip_" + op)
        try:
            if op == "open":
                reply = self.cell.gripper_open()
            elif op == "close":
                reply = self.cell.gripper_close()
            else:
                reply = self.cell.gripper_move(width_m, force_n)
        except Exception as e:
            self.log(f"gripper {op} failed: {e}")
            return
        event["t_end_s"] = self.sampler.now()
        event["wall_iso_end"] = iso_ms(self.sampler.wall0 + event["t_end_s"])
        event["reply"] = reply
        try:
            g = self.cell.gripper_state()
            event["measured_width_m"] = g.get("width")
            event["grip_detected"] = g.get("grip_detected")
        except Exception as e:
            event["measured_width_m"], event["grip_detected"] = None, None
            self.log(f"gripper_state after {op} failed: {e}")
        self.items.append(event)
        w = event["measured_width_m"]
        self.log(f"mark {len(self.items)}: gripper {op}" + ("" if width_m is None else f" asked {width_m * 1000:.1f} mm {force_n:g} N")
                 + ("" if w is None else f", measured {w * 1000:.1f} mm") + f", grip_detected={event['grip_detected']}")

    def undo(self):
        if not self.items:
            self.log("nothing to undo")
            return
        it = self.items.pop()
        extra = " (the gripper did move; only the list entry is gone)" if it["kind"] == "gripper" else ""
        self.log(f"undone: {it['kind']} {it.get('name') or it.get('op')}{extra}")

    def handle(self, line):
        """True to continue, False on quit."""
        cmd = parse_command(line)
        if cmd[0] == "quit":
            return False
        if cmd[0] == "pose":
            self.mark_pose(cmd[1])
        elif cmd[0] == "open":
            self.gripper("open")
        elif cmd[0] == "close":
            self.gripper("close")
        elif cmd[0] == "move":
            self.gripper("move", cmd[1], cmd[2])
        elif cmd[0] == "undo":
            self.undo()
        elif cmd[0] == "error":
            self.log(cmd[1])
        self.log(self.readout())
        return True


def replay_commands(run_dir):
    py = "~/venvs/cell/bin/python"
    script = run_record.HERE / "replay.py"
    return [f"{py} {script} {run_dir} --dry-run", f"{py} {script} {run_dir}"]


def write_outputs(run_dir, run_id, meta, samples, items, frames):
    run_dir = pathlib.Path(run_dir)
    write_json(run_dir / "trajectory.json", {"meta": meta, "samples": samples})
    write_json(run_dir / "key_poses.json", {"run_id": run_id, "items": items, "frames": frames})


def write_readme(run_dir, run_id, meta, items, frames, args):
    poses = [i["name"] for i in items if i["kind"] == "pose"]
    grips = [i["op"] for i in items if i["kind"] == "gripper"]
    rate = meta.get("rate_hz")
    n_frames = sum(len(f["files"]) for f in frames)
    cmds = "\n".join(f"    {c}" for c in replay_commands(run_dir))
    text = f"""# {run_id}

Goal: teach the connector pull-out and re-insert motion in freedrive (KIT-ADR-004); one run = one taught pass; replayed later by `replay.py`.

- Command line: `{meta['cmdline']}`
- Operator: {meta['operator']}; PC {meta['pc']}
- Cell: {CELL_NAME}, host {args.host}:{args.port}
- Start / end: {meta['start_iso']} / {meta['end_iso']}
- Code: copy in `code/` (`code/VERSION.txt`: git sha {meta['code_sha']}, dirty {meta['code_dirty']}, cell_api {meta['cell_api']})
- Result: {meta['result']}
- Samples: {meta['n_samples']} at about {None if rate is None else round(rate, 1)} Hz (state() polling achieved; the 125 Hz data is in the episode)
- Key poses: {len(poses)} ({', '.join(poses) or '-'}); gripper events: {len(grips)} ({', '.join(grips) or '-'})
- Frames: {n_frames} images in {len(frames)} pairs (`frames/`, file names carry the time index in ms since the run start)
- Recorder episode: {meta['episode']} (both cameras, 125 Hz, uploaded by the cell; record_stop: {meta['record_stop']})

Time: every sample, mark, gripper event and frame has `t_s` (monotonic seconds since the run start) and a wall-clock ISO time with ms.
A frame is grabbed by a worker thread after the key press (3-4 s per camera): its `t_s` is the request time, `saved_t_s` the moment it was saved.

Files: `trajectory.json` (meta + samples), `trajectory.csv`, `key_poses.json` (ordered marks, gripper events, frame sets), `frames/`, `code/`, `manifest.json` (size and sha256 of every file, written last), this README.

Replay (someone at the E-stop; dry run first):

{cmds}
"""
    (pathlib.Path(run_dir) / "README.md").write_text(text)


def not_ready_help(mode):
    hint = {"emergency_stop": "release the emergency stop, then call recover() (by hand)",
            "disabled": "call enable() (by hand)"}.get(mode, "bring the arm to mode ready by hand")
    return f"mode is {mode!r}, not 'ready': {hint}. Nothing was started."


def _ticker(every_s, stop_evt, grabber, log):
    while not stop_evt.wait(every_s):
        if grabber.pending() <= 2:
            grabber.request("periodic")


def run(cell, args, run_dir, runs_md, ask=input, log=print):
    run_dir = pathlib.Path(run_dir)
    run_id = run_dir.name
    try:
        state = cell.state()
    except Exception as e:
        log(f"the cell didn't answer: {e}")
        return 1
    log("start joints (deg): " + ", ".join(f"{v:.2f}" for v in deg(state["position"])) + f"; mode {state.get('mode')}")
    if state.get("mode") != "ready":
        log(not_ready_help(state.get("mode")))
        return 3
    if max(abs(v) for v in deg(state["position"])) < ZERO_POSE_DEG:
        log("refused: every joint is near 0 (freedrive fails there with error 37). Move the arm away first (J5 at least 10 deg from 0).")
        return 3
    log("*** HOLD THE ARM: freedrive makes it compliant ***")
    log("Someone at the E-stop. The arm will sag or drift under its own weight if you let go.")
    if ask('type "go" to start recording and freedrive (anything else cancels): ').strip() != "go":
        log("cancelled, nothing started")
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    start_iso = iso_ms(time.time())
    task = f"teach {args.name}: pull the cable connector out of one port and insert it into another (freedrive demonstration)"
    try:
        episode = cell.record_start(task)
    except Exception as e:
        log(f"recorder not started, nothing started: {e}")
        return 1
    log(f"recording: {episode}")

    n = len(state["position"])
    sampler = session = grabber = None
    ticker_stop = threading.Event()
    rc, err, outcome = 0, None, "success"
    freedrive_off, record_result = False, None
    try:
        log(f"freedrive on: {cell.freedrive(True)}")
        sampler = Sampler(cell, run_dir / "trajectory.csv", n, log)
        sampler.start()
        grabber = run_record.FrameGrabber(cell, run_dir, sampler.t0, log=log)
        session = Session(cell, sampler, log, grabber)
        grabber.request("start")
        if getattr(args, "frame_every", 0) > 0:
            threading.Thread(target=_ticker, args=(args.frame_every, ticker_stop, grabber, log), daemon=True).start()
        log("commands: Enter = key pose (auto name) | <name> | o | c | g <mm> [N] | u undo | s status | q finish. Guide the arm.")
        while True:
            try:
                line = ask("teach> ")
            except EOFError:
                break
            if not session.handle(line):
                break
    except KeyboardInterrupt:
        err, rc, outcome = "Ctrl-C", 130, None
    except Exception as e:  # any exception: still switch freedrive off first
        err, rc, outcome = f"{type(e).__name__}: {e}", 1, "failure"
    finally:
        ticker_stop.set()
        if grabber:
            grabber.request("end")
        try:
            log(f"freedrive off: {cell.freedrive(False)}")
            freedrive_off = True
        except Exception as e:
            log(f"FREEDRIVE OFF FAILED: {e} -- hold the arm, use the E-stop or call freedrive(False) by hand")
            rc = rc or 1
        if sampler:
            sampler.stop()
        try:
            kwargs = {"keep": True}
            if outcome:
                kwargs["outcome"] = outcome
            record_result = cell.record_stop(**kwargs)
            log(f"recording stopped: {record_result}")
        except Exception as e:
            log(f"WARNING: record_stop failed: {e}")
        frames = []
        if grabber:
            log(f"waiting for the last camera images ({grabber.pending()} pair(s) queued) ...")
            left = grabber.close()
            if left:
                log(f"WARNING: {left} frame pair(s) not saved in time")
            frames = grabber.sets
        samples = sampler.samples if sampler else []
        items = session.items if session else []
        try:
            code = run_record.copy_code(run_dir)
            sha = code["git_sha"][:7]
            result = "ok" if not err else f"ABORTED: {err}"
            if not freedrive_off:
                result += " (FREEDRIVE OFF FAILED)"
            meta = {"cell": CELL_NAME, "host": args.host, "port": args.port, "start_iso": start_iso, "end_iso": iso_ms(time.time()),
                    "time": iso_ms(time.time()), "operator": run_record.operator(), "pc": socket.gethostname(),
                    "cmdline": getattr(args, "cmdline", " ".join(sys.argv)), "code_sha": code["git_sha"], "code_dirty": code["dirty"],
                    "cell_api": run_record.cell_api_version(), "run_id": run_id, "episode": episode, "record_stop": record_result,
                    "rate_hz": sampler.rate_hz() if sampler else None, "n_samples": len(samples),
                    "n_marks": sum(i["kind"] == "pose" for i in items), "n_gripper_events": sum(i["kind"] == "gripper" for i in items),
                    "n_frames": sum(len(f["files"]) for f in frames),
                    "state_errors": sampler.errors if sampler else 0, "result": result,
                    "units": "position rad, velocity rad/s, effort Nm (state()['effort']), tcp_pose m + quaternion, wrench N/Nm, gripper m; t_s monotonic s since the run start"}
            write_outputs(run_dir, run_id, meta, samples, items, frames)
            write_readme(run_dir, run_id, meta, items, frames, args)
            append_runs_line(runs_md, run_id, f"teach {args.name}: {meta['n_marks']} poses, {meta['n_gripper_events']} gripper events, "
                             f"{len(samples)} samples, {meta['n_frames']} frames", result, sha, run_dir)
            run_record.write_manifest(run_dir)
            log(f"saved: {run_dir}")
            log("replay (dry run first, then real; someone at the E-stop):")
            for c in replay_commands(run_dir):
                log("  " + c)
        except Exception as e:
            log(f"WARNING: writing the files failed: {e}")
            rc = rc or 1
    if err:
        log(f"ended early: {err}")
    return rc


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Teach a motion in freedrive and record it (one pass = one run). Token: env CELL_TOKEN.")
    ap.add_argument("--name", required=True, help="short name of the teach run, e.g. pullplace")
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--run-dir", default=None, help="default: the next free <date>-NN-teach-<name> in the part-1 runs folder")
    ap.add_argument("--runs-md", default=str(REPO / DEFAULT_RUNS_MD))
    ap.add_argument("--frame-every", type=float, default=0.0, help="SEC: also grab a camera pair every SEC seconds (0 = off)")
    args = ap.parse_args(argv)
    args.cmdline = " ".join([pathlib.Path(sys.argv[0]).name] + (list(argv) if argv is not None else sys.argv[1:]))
    return args


def main(argv=None):
    args = parse(argv)
    if not re.match(r"^[A-Za-z0-9_-]{1,40}$", args.name):
        print("refused: --name is letters, digits, _ and - (at most 40)")
        return 2
    if args.frame_every < 0:
        print("refused: --frame-every >= 0")
        return 2
    token = os.environ.get("CELL_TOKEN")
    if not token:
        print("set CELL_TOKEN first (export CELL_TOKEN=...)")
        return 2
    run_dir = args.run_dir or str(next_run_dir(REPO / DEFAULT_RUNS_DIR, "teach", args.name))
    from cell_api import Cell

    cell = Cell(args.host, token, port=args.port, timeout_s=10.0)
    return run(cell, args, run_dir, args.runs_md)


if __name__ == "__main__":
    sys.exit(main())
