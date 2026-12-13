#!/usr/bin/env python3
"""Move ONE joint of the cell a few degrees and back, logging everything live.

Order of BB (2026-12-12): "save the current joint positions first, then move ONE joint, and report live how it moves".

    export CELL_TOKEN=<team token>          # the token comes ONLY from this variable; it is never printed or written
    ~/venvs/cell/bin/python joint_jog_log.py --joint 6 --delta 5 --speed 0.1

What it does (cell_api 0.4.0, Cell(host, token, port=, timeout_s=10.0)):
 1. reads state(), saves the start snapshot (start_state.json);
 2. refuses to move (exit 3) when mode != "ready"; it never calls enable() or recover() itself;
 3. asks `type "go"` (unless --yes);
 4. starts the cell recorder (125 Hz data stays on the cell, see below), moves the joint out and back to the SAVED start
    in a worker thread and polls state() in the main thread as fast as the cell answers (about 8 Hz over Wi-Fi: there is no
    streaming API), one CSV row (poll_samples.csv) and one live line per sample;
 5. anomaly guard: any anomaly, a failed move or Ctrl-C calls cell.stop() at once and exits non-zero;
 6. stops the recorder, saves summary.json, README.md and appends one line to RUNS.md.

state() has no "current" key: the joint load is "effort" (Nm, docs guide.md); it is logged as `effort` and a "current" key
is used instead if a future cell sends one.

The recorder's episode: uploaded by the cell to the organisers' cloud storage within minutes; the id is printed and saved.
Fetch it with gcloud (docs guide.md "Getting your episodes", needs team_key.json) and read it with
examples/read_episode.py; that tool's output is at the cameras' rate, the raw /robot/state in bag/bag_0.mcap is the
robot's own rate.

Exit codes: 0 done, 1 anomaly / error (stop sent), 2 bad arguments or no token, 3 mode not ready (nothing moved),
130 Ctrl-C (stop sent).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time

TASK = "2026-12-12-01-first-joint-move"
CELL_NAME = "UFactory_850_3 (label 04)"
MAX_DELTA_DEG = 10.0
MAX_SPEED = 0.1  # rad/s
# --wide (owner order 2026-12-12, J6 camera turn): larger range and speed, stepped by the operator.
# The cell itself allows +-358 deg on J6 and 1.0 rad/s; the WSG 50 cables are the real limit.
WIDE_MAX_DELTA_DEG = 90.0
WIDE_MAX_SPEED = 1.0  # rad/s, the cell refuses above 1.0 (joint_velocity_max)
MAX_CYCLES = 20  # continuous J6 motion (owner order 2026-12-12); Ctrl-C stops earlier
DRIFT_LIMIT_DEG = 0.5  # any other joint
OVERSHOOT_LIMIT_DEG = 1.0  # moved joint beyond the commanded range
MAX_STATE_FAILURES = 3  # consecutive state() failures before stop
HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[4]
DEFAULT_RUN_DIR = "TASK-realization/_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/" + TASK
DEFAULT_RUNS_MD = "TASK-realization/runs/RUNS.md"
RUNS_HEADER = "| Time | PC | Cell | Code (commit/file) | Task | Result | Video / log |\n|---|---|---|---|---|---|---|\n"


# ----- pure helpers (no I/O)
def deg(values):
    return [math.degrees(v) for v in values]


def clean(value):
    """JSON-safe: NaN / inf become None, sequences are cleaned element by element."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return value


def effort_of(state):
    """The joint load list: "effort" (Nm); "current" if the cell sends that instead."""
    for key in ("effort", "current"):
        if state.get(key) is not None:
            return list(state[key])
    return []


def expected_time_s(delta_deg, speed):
    return abs(math.radians(delta_deg)) / speed


def move_timeout_s(delta_deg, speed):
    """A move taking longer than this is an anomaly: 3x the expected time + 3 s."""
    return 3 * expected_time_s(delta_deg, speed) + 3.0


def check_anomaly(pos_deg, start_deg, joint, delta_deg, mode, elapsed_s=0.0, timeout_s=math.inf):
    """The reason to stop the arm, or None. joint is 0-based; angles in degrees."""
    if mode != "ready":
        return f"mode left ready: {mode}"
    for j, (p, s) in enumerate(zip(pos_deg, start_deg)):
        if j != joint and abs(p - s) > DRIFT_LIMIT_DEG:
            return f"joint {j + 1} drifted {p - s:+.2f} deg from start (limit {DRIFT_LIMIT_DEG} deg)"
    moved = pos_deg[joint] - start_deg[joint]
    lo, hi = min(0.0, delta_deg) - OVERSHOOT_LIMIT_DEG, max(0.0, delta_deg) + OVERSHOOT_LIMIT_DEG
    if not lo <= moved <= hi:
        return f"joint {joint + 1} at {moved:+.2f} deg from start, outside [{lo:+.1f}, {hi:+.1f}]"
    if elapsed_s > timeout_s:
        return f"move took {elapsed_s:.1f} s, more than {timeout_s:.1f} s (3x expected + 3 s)"
    return None


def csv_header(n):
    return (["t_s", "phase"] + [f"pos{i + 1}_deg" for i in range(n)] + [f"vel{i + 1}_deg_s" for i in range(n)]
            + [f"effort{i + 1}" for i in range(n)] + ["mode", "moving", "age_s"])


def _fmt(v):
    return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.5f}"


def csv_row(t_s, phase, state):
    pos, vel, eff = deg(state["position"]), deg(state.get("velocity") or []), effort_of(state)
    n = len(pos)
    vel = (vel + [math.nan] * n)[:n]
    eff = (eff + [math.nan] * n)[:n]
    return ([f"{t_s:.4f}", phase] + [_fmt(v) for v in pos] + [_fmt(v) for v in vel] + [_fmt(v) for v in eff]
            + [state.get("mode"), state.get("moving"), _fmt(state.get("age_s"))])


def max_abs(values):
    vals = [abs(v) for v in values if v is not None and math.isfinite(v)]
    return max(vals) if vals else None


def summarize(samples, phases, start_deg, final_deg, joint, final_mode, episode=None, record_result=None, anomaly=None):
    """samples: list of (t_s, phase, state). phases: {"out": seconds, "back": seconds} (missing when not run)."""
    n = len(start_deg)
    per_joint = [max_abs([effort_of(s)[j] for _, _, s in samples if len(effort_of(s)) > j]) for j in range(n)]
    t_all = [t for t, _, _ in samples]
    span = (t_all[-1] - t_all[0]) if len(t_all) > 1 else 0.0
    return {
        "joint": joint + 1,
        "samples": len(samples),
        "poll_rate_hz": (len(samples) - 1) / span if span > 0 else None,
        "duration_out_s": phases.get("out"),
        "duration_back_s": phases.get("back"),
        "max_abs_effort_moved_joint": per_joint[joint],
        "max_abs_effort_per_joint": per_joint,
        "effort_unit": "Nm (state()['effort'])",
        "return_error_deg": [f - s for f, s in zip(final_deg, start_deg)],
        "final_mode": final_mode,
        "episode": episode,
        "record_stop": record_result,
        "anomaly": anomaly,
        "result": "ABORTED: " + anomaly if anomaly else "ok",
    }


# ----- run
class Anomaly(Exception):
    pass


class Runner:
    def __init__(self, cell, joint, delta_deg, speed, run_dir, log=print):
        self.cell, self.joint, self.delta, self.speed = cell, joint, delta_deg, speed
        self.run_dir, self.log = pathlib.Path(run_dir), log
        self.samples, self.phases = [], {}
        self.t0 = time.monotonic()
        self.start_deg = None
        self._csv = None
        self._writer = None

    def readout(self, t, phase, s):
        pos, vel, eff = deg(s["position"]), deg(s.get("velocity") or []), effort_of(s)
        j = self.joint
        v = vel[j] if len(vel) > j else math.nan
        e = eff[j] if len(eff) > j else math.nan
        self.log(f"[{t:7.2f}s {phase:4s}] J{j + 1} {pos[j]:9.3f} deg  v={v:7.3f} deg/s  effort={e:7.3f}  moving={s.get('moving')}")

    def sample(self, phase):
        s = self.cell.state()
        t = time.monotonic() - self.t0
        self.samples.append((t, phase, s))
        if self._writer:
            self._writer.writerow(csv_row(t, phase, s))
            self._csv.flush()
        self.readout(t, phase, s)
        return s

    def run_move(self, phase, target_rad, timeout_s):
        """One move in a worker thread, polled in this thread. Raises Anomaly or KeyboardInterrupt (stop already sent)."""
        box = {}

        def work():
            try:
                box["reply"] = self.cell.move_j(target_rad, speed=self.speed)
            except BaseException as e:  # reported in the main thread
                box["error"] = e

        th = threading.Thread(target=work, daemon=True)
        t_start = time.monotonic()
        th.start()
        failures = 0
        try:
            while th.is_alive():
                try:
                    s = self.sample(phase)
                    failures = 0
                except Exception as e:
                    failures += 1
                    self.log(f"state() failed ({failures}): {e}")
                    if failures >= MAX_STATE_FAILURES:
                        raise Anomaly(f"state() failed {failures} times in a row: {e}")
                    continue
                reason = check_anomaly(deg(s["position"]), self.start_deg, self.joint, self.delta, s.get("mode"),
                                       time.monotonic() - t_start, timeout_s)
                if reason:
                    raise Anomaly(reason)
        except (Anomaly, KeyboardInterrupt):
            self.stop_now()
            th.join(5)
            raise
        th.join()
        self.phases[phase] = time.monotonic() - t_start
        if "error" in box:
            self.stop_now()
            raise Anomaly(f"{phase} move failed: {box['error']}")
        self.log(f"{phase}: {box.get('reply')} in {self.phases[phase]:.2f} s")

    def stop_now(self):
        try:
            self.log(f"STOP: {self.cell.stop()}")
        except Exception as e:
            self.log(f"STOP failed: {e}")

    def execute(self, start):
        """The two moves from the saved start (rad). Raises Anomaly or KeyboardInterrupt after stop()."""
        self.start_deg = deg(start)
        out = list(start)
        out[self.joint] += math.radians(self.delta)
        timeout = move_timeout_s(self.delta, self.speed)
        cycles = getattr(self, "cycles", 1)
        for i in range(cycles):
            if cycles > 1:
                self.log(f"cycle {i + 1}/{cycles}")
            self.run_move("out", out, timeout)
            self.run_move("back", list(start), timeout)

    def open_csv(self, n):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._csv = open(self.run_dir / "poll_samples.csv", "w", newline="")
        self._writer = csv.writer(self._csv)
        self._writer.writerow(csv_header(n))

    def close_csv(self):
        if self._csv:
            self._csv.close()
            self._csv = None
            self._writer = None


def git_sha():
    try:
        return subprocess.run(["git", "-C", str(HERE.parent), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    except Exception:
        return "unknown"


def write_json(path, obj):
    pathlib.Path(path).write_text(json.dumps(clean(obj), indent=2) + "\n")


def snapshot(state):
    return {
        "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "position_rad": state["position"],
        "position_deg": deg(state["position"]),
        "tcp_pose": state.get("tcp_pose"),
        "effort": effort_of(state),
        "mode": state.get("mode"),
        "stamp": state.get("stamp"),
        "age_s": state.get("age_s"),
    }


def write_readme(run_dir, args, summary, sha):
    r = summary
    rate = None if r["poll_rate_hz"] is None else round(r["poll_rate_hz"], 1)
    text = f"""# {TASK}

Goal: save the current joint positions, move ONE joint a few degrees and back, and log how it moves (live readout and CSV).

- Cell: {CELL_NAME}, host {args.host}:{args.port}
- Code: `TASK-realization/code/cell/tools/joint_jog_log.py` at commit {sha}
- Parameters: joint {args.joint}, delta {args.delta:+g} deg, speed {args.speed:g} rad/s
- Result: {r['result']}
- Samples: {r['samples']} at about {rate} Hz
- Duration out / back: {r['duration_out_s']} s / {r['duration_back_s']} s
- Max |effort| of the moved joint: {r['max_abs_effort_moved_joint']} (Nm)
- Return error per joint (deg): {[None if e is None else round(e, 3) for e in r['return_error_deg']]}
- Final mode: {r['final_mode']}
- Recorder episode: {r['episode']} (125 Hz data stays on the cell; fetch with gcloud, see the tool's docstring)

Files: `start_state.json`, `poll_samples.csv`, `summary.json`, this README.
"""
    (pathlib.Path(run_dir) / "README.md").write_text(text)


def append_runs_md(path, args, summary, sha, run_dir):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text() if path.exists() else ""
    if not existing.strip():
        existing = RUNS_HEADER
    elif not existing.endswith("\n"):
        existing += "\n"
    when = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    what = f"{TASK}: joint {args.joint} {args.delta:+g} deg and back at {args.speed:g} rad/s"
    line = (f"| {when} | {socket.gethostname()} | {CELL_NAME} | joint_jog_log.py @ {sha} | {what} | {summary['result']} | "
            f"{pathlib.Path(run_dir).as_posix()} |\n")
    path.write_text(existing + line)


def not_ready_help(mode):
    hint = {
        "emergency_stop": "release the emergency stop, then call recover() (by hand, not by this tool)",
        "disabled": "call enable() (by hand, not by this tool)",
    }.get(mode, "bring the arm to mode ready by hand")
    return f"mode is {mode!r}, not 'ready': {hint}. Nothing was moved."


def run(cell, args, run_dir, runs_md, ask=input, log=print):
    try:
        state = cell.state()
    except Exception as e:
        log(f"the cell didn't answer: {e}")
        return 1
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "start_state.json", snapshot(state))
    log(f"start saved: {run_dir / 'start_state.json'}")
    log("start joints (deg): " + ", ".join(f"{v:.2f}" for v in deg(state["position"])) + f"; mode {state.get('mode')}")
    if state.get("mode") != "ready":
        log(not_ready_help(state.get("mode")))
        return 3
    n = len(state["position"])
    joint = args.joint - 1
    if not 0 <= joint < n:
        log(f"refused: --joint 1..{n}")
        return 2
    log(f"J{args.joint}: {math.degrees(state['position'][joint]):.2f} -> "
        f"{math.degrees(state['position'][joint]) + args.delta:.2f} deg and back, speed {args.speed:g} rad/s")
    if not args.yes and ask('type "go" to move (anything else cancels): ').strip() != "go":
        log("cancelled, nothing moved")
        return 0

    runner = Runner(cell, joint, args.delta, args.speed, run_dir, log)
    runner.cycles = getattr(args, "cycles", 1)
    runner.open_csv(n)
    episode, recording = None, False
    try:
        episode = cell.record_start(task=TASK)
        recording = True
        log(f"recording: {episode}")
    except Exception as e:
        log(f"WARNING: recorder not started, continuing: {e}")

    anomaly, rc = None, 0
    try:
        runner.execute(list(state["position"]))
    except Anomaly as e:
        anomaly, rc = str(e), 1
    except KeyboardInterrupt:
        anomaly, rc = "Ctrl-C", 130
    runner.close_csv()
    if anomaly:
        log(f"ANOMALY: {anomaly}; stop() sent, the arm stays where it is")

    record_result = None
    if recording:
        try:
            record_result = cell.record_stop(keep=True, outcome="failure" if anomaly else "success")
            log(f"recording stopped: {record_result}")
        except Exception as e:
            log(f"WARNING: record_stop failed: {e}")
    try:
        final = cell.state()
    except Exception as e:
        log(f"final state() failed: {e}")
        final = runner.samples[-1][2] if runner.samples else state
    summary = summarize(runner.samples, runner.phases, deg(state["position"]), deg(final["position"]), joint,
                        final.get("mode"), episode=episode, record_result=record_result, anomaly=anomaly)
    write_json(run_dir / "summary.json", summary)
    sha = git_sha()
    write_readme(run_dir, args, summary, sha)
    append_runs_md(runs_md, args, summary, sha, run_dir)
    log("summary: " + json.dumps(clean(summary)))
    if recording:
        log("125 Hz data: fetch the episode with gcloud (see the docstring of this tool); episode: " + str(episode))
    return rc


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Save the start pose, move ONE joint and back, report live. Token: env CELL_TOKEN.")
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--joint", type=int, default=6, help="1-based")
    ap.add_argument("--delta", type=float, default=5.0, help=f"degrees, 0 < |delta| <= {MAX_DELTA_DEG:g}")
    ap.add_argument("--speed", type=float, default=0.1, help=f"rad/s, 0 < speed <= {MAX_SPEED:g}")
    ap.add_argument("--run-dir", default=str(REPO / DEFAULT_RUN_DIR))
    ap.add_argument("--runs-md", default=str(REPO / DEFAULT_RUNS_MD))
    ap.add_argument("--yes", action="store_true", help='skip the "go" prompt')
    ap.add_argument("--cycles", type=int, default=1,
                    help=f"repeat out and back N times in one recording (continuous motion), 1..{MAX_CYCLES}")
    ap.add_argument("--wide", action="store_true",
                    help=f"allow |delta| <= {WIDE_MAX_DELTA_DEG:g} deg and speed <= {WIDE_MAX_SPEED:g} rad/s")
    return ap.parse_args(argv)


def main(argv=None):
    global TASK
    args = parse(argv)
    TASK = pathlib.Path(args.run_dir).name  # the run id follows the run folder
    max_delta = WIDE_MAX_DELTA_DEG if args.wide else MAX_DELTA_DEG
    max_speed = WIDE_MAX_SPEED if args.wide else MAX_SPEED
    if not 0 < abs(args.delta) <= max_delta:
        print(f"refused: 0 < |--delta| <= {max_delta:g}" + ("" if args.wide else " (--wide allows more)"))
        return 2
    if not 0 < args.speed <= max_speed:
        print(f"refused: 0 < --speed <= {max_speed:g}" + ("" if args.wide else " (--wide allows more)"))
        return 2
    if not 1 <= args.cycles <= MAX_CYCLES:
        print(f"refused: 1 <= --cycles <= {MAX_CYCLES}")
        return 2
    token = os.environ.get("CELL_TOKEN")
    if not token:
        print("set CELL_TOKEN first (export CELL_TOKEN=...)")
        return 2
    from cell_api import Cell

    cell = Cell(args.host, token, port=args.port, timeout_s=10.0)
    return run(cell, args, args.run_dir, args.runs_md)


if __name__ == "__main__":
    sys.exit(main())
