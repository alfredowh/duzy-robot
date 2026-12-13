#!/usr/bin/env python3
"""Replay a taught motion (teach_record.py run folder) on cell 04, with an anomaly guard (KIT-ADR-004).

    export CELL_TOKEN=<team token>          # ONLY from this variable; never printed or written
    ~/venvs/cell/bin/python replay.py <teach run folder> --dry-run          # print the plan, call no motion, no gripper
    ~/venvs/cell/bin/python replay.py <teach run folder>                    # key poses: move_j / move_l, gripper events in place
    ~/venvs/cell/bin/python replay.py <teach run folder> --servo            # the timed joint trajectory through the servo

Someone at the E-stop for every replay. Never starts without typing "go" (or --yes).

Default mode: key_poses.json in order; move_j to each pose's joints at --speed (rad/s, default 0.2, max 0.5), except the moves INTO
`insert` and `pull_out` and into any pose named lin_* : move_l to the recorded tcp_pose at --lin-speed (m/s, default 0.02, max 0.05),
into `insert` at most 0.005 m/s; a straight move with |J5| < 10 deg at either end runs as move_j (wrist singularity).
Gripper events run at their place in the sequence (gripper_move with the recorded ASKED width and force; open and close as recorded).
The first move goes to the first pose with move_j; if the arm is not near the recorded start it goes at the slow speed and says so.
--from-pose NAME starts the plan at that pose (events before it are skipped).
--to-pose NAME ends the plan at that pose (events after it are left for the next stage): a stage is --from-pose A --to-pose B.

--servo: the recorded joint trajectory (trajectory.json) resampled to the servo rate (at most 50 points/s, the cell interpolates at its own
rate) and sent as batches of timed targets (docs "The servo": times seconds from arrival, increasing, at most 3 s ahead, at most 1000 per
batch; each batch replaces the rest of the last; the cell ends the servo 1 s after the last batch ran out). The first batch holds the current
position. Refused when a joint speed in the trajectory exceeds 0.5 rad/s after --servo-scale (>= 1 slows the playback) or when the cell lists no
"servo" command. Gripper events fire at their recorded times (scaled). servo_stop() at the end.

Every target is checked against capabilities() joint_min / joint_max before any motion; one failure refuses the whole plan (exit 4).
Anomaly guard (state polled while moving): mode leaves ready; joints outside the segment envelope by > 3 deg (move_j / move_l), or > 5 deg from
the commanded sample (servo); estimated TCP force norm (wrench 0..2) above --force-limit (30 N) or differing by > 15 N from the recorded
value at that point -> cell.stop() at once (gripper untouched), exit 1 with the reason. Ctrl-C -> stop(), exit 130.

The replay run folder 2026-12-12-NN-replay-<name> is self-contained like a teach run: poll_samples.csv, summary.json, README.md,
code/, manifest.json, one RUNS.md line; record_start / record_stop wrap the motion (keep=True, outcome success or failure).
Exit codes: 0 done, 1 anomaly / error (stop sent), 2 bad arguments or no token, 3 not ready, 4 plan refused, 130 Ctrl-C.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime
import json
import math
import os
import pathlib
import socket
import sys
import threading
import time

import run_record
import teach_record as tr
from joint_jog_log import DEFAULT_RUNS_MD, REPO, clean, deg, git_sha, write_json
from run_record import iso_ms

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "vision"))  # code/vision, appended (no shadowing)
import board_ref  # noqa: E402  (KIT-ADR-012 am.: the board-reference gate before any motion)

# ----- constants
DEFAULT_SPEED, MAX_SPEED = 0.2, 0.5  # rad/s (the cell's servo cap is 0.5, its move cap 1.0)
SLOW_SPEED = 0.1  # rad/s: first move when the arm is far from the recorded start
DEFAULT_LIN_SPEED, MAX_LIN_SPEED = 0.02, 0.05  # m/s (the cell's tool cap is 0.25)
NEAR_START_DEG = 10.0  # "near the recorded start"
LIN_NAMES = ("insert", "pull_out")  # moves INTO these (and lin_*) are straight lines
ENVELOPE_DEG = 3.0  # move_j / move_l: joint outside the segment's [min, max] by more than this
LIN_ROT_EST_RAD_S = 0.03  # for the move_l time estimate: joint change at this rate
ENVELOPE_LIN_DEG = 15.0  # move_l: joints are not linear along a straight TCP line (a 300 mm move_l left J3 3 deg outside, 2026-12-12); the TCP check guards it
SERVO_DEV_DEG = 5.0  # servo: joint away from the commanded sample by more than this
SERVO_LAG_S = 0.15  # the arm is about 0.1 s behind the servo targets
LIN_TCP_DEV_M = 0.02  # move_l: TCP farther than this from the straight segment
MAX_MOVE_L_M = 0.25  # the cell refuses a move_l whose target is more than 0.25 m from the TCP (the SimCell guard has the same rule)
MOVE_L_PART_M = 0.20  # a longer move_l is split into straight parts of at most this length (margin for the 1-13 mm FK / TCP offsets)
FORCE_LIMIT_N = 30.0
FORCE_JUMP_N = 15.0
SERVO_CAP = 0.5  # rad/s per joint
SERVO_POINT_RATE_HZ = 50.0  # resampled points per second sent (the cell's own servo rate is higher)
SERVO_HOLD_S = 1.0  # the first batch: hold the current position this long
SERVO_AHEAD_S = 2.0  # a batch covers this much trajectory ahead (the cell takes at most 3 s)
SERVO_MIN_AHEAD_S = 0.1  # points nearer than this are dropped (already due when the batch arrives)
SERVO_BATCH_EVERY_S = 0.25
SERVO_END_WAIT_S = 0.5
SERVO_START_NEAR_DEG = 2.0
MOVE_TIMEOUT_FACTOR, MOVE_TIMEOUT_EXTRA_S = 3.0, 5.0
GRIPPER_EST_S = 1.5
MAX_STATE_FAILURES = 3
POLL_S = 0.0  # extra sleep between polls (the cell's own latency paces the loop)
CELL_NAME = tr.CELL_NAME


class Anomaly(Exception):
    pass


class PlanError(Exception):
    pass


# ----- loading and pure helpers
def load_run(run_dir):
    run_dir = pathlib.Path(run_dir)
    items = json.loads((run_dir / "key_poses.json").read_text())["items"]
    samples = json.loads((run_dir / "trajectory.json").read_text())["samples"]
    return items, samples


def source_name(run_dir):
    n = pathlib.Path(run_dir).name
    return n.split("-teach-", 1)[1] if "-teach-" in n else n


def max_diff_deg(a, b):
    return max(abs(math.degrees(x - y)) for x, y in zip(a, b))


def tcp_dist(a, b):
    return math.dist(a[:3], b[:3])


def force_at(samples, item):
    """Mean force norm (N) around the item's sample (+-3 samples); None when the recording has no wrench."""
    if not samples:
        return None
    idx = item.get("sample_index")
    if idx is None or not 0 <= idx < len(samples):
        ts = [s["t_s"] for s in samples]
        idx = min(range(len(ts)), key=lambda i: abs(ts[i] - item.get("t_s", 0)))
    vals = [tr.force_norm(s.get("wrench")) for s in samples[max(0, idx - 3): idx + 4]]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


WRIST_SING_DEG = 10.0  # |J5| below this at either end: wrist singularity; move_l spun J4/J6 into the J6 limit on 2026-12-12 -> move_j
INSERT_SPEED_M_S = 0.005  # the move INTO `insert` is the precise one (KIT-ADR-004 am.3): at most 5 mm/s


def is_lin(name):
    return name in LIN_NAMES or name.startswith("lin_")


def near_wrist_singularity(*joint_sets):
    return any(j is not None and len(j) > 4 and abs(math.degrees(j[4])) < WRIST_SING_DEG for j in joint_sets)


def build_key_plan(items, samples, speed, lin_speed, current=None, from_pose=None, to_pose=None):
    """Steps of the default mode. current: the arm's {"position", "tcp_pose"} now, or None (offline dry run)."""
    if from_pose is not None:
        names = [i.get("name") for i in items if i["kind"] == "pose"]
        if from_pose not in names:
            raise PlanError(f"--from-pose {from_pose!r}: not in the run (poses: {', '.join(n for n in names if n)})")
        items = items[[i.get("name") for i in items].index(from_pose):]
    if to_pose is not None:
        names = [i.get("name") for i in items if i["kind"] == "pose"]
        if to_pose not in names:
            where = f" at or after --from-pose {from_pose!r}" if from_pose is not None else ""
            raise PlanError(f"--to-pose {to_pose!r}: not in the run{where} (poses: {', '.join(n for n in names if n)})")
        items = items[:[i.get("name") if i["kind"] == "pose" else None for i in items].index(to_pose) + 1]
    steps, notes = [], []
    first = next((i for i in items if i.get("joints")), None)
    if first is None:
        raise PlanError("the run holds no key pose or gripper event with joints")
    prev_joints = list(current["position"]) if current else list(first["joints"])
    prev_tcp = list(current["tcp_pose"]) if current else list(first.get("tcp_pose") or [])
    prev_force, started = None, False
    for it in items:
        if not started and it is first:
            far = current is not None and max_diff_deg(current["position"], first["joints"]) > NEAR_START_DEG
            spd = min(speed, SLOW_SPEED) if far else speed
            name = it.get("name") or "start"
            if far:
                notes.append(f"the arm is {max_diff_deg(current['position'], first['joints']):.1f} deg from the recorded start: "
                             f"first move_j to {name} at the slow speed {spd:g} rad/s")
            steps.append(_move_step("move_j", name, it, prev_joints, prev_tcp, spd, None, None))
            prev_joints, prev_tcp, prev_force = list(it["joints"]), list(it.get("tcp_pose") or []), force_at(samples, it)
            steps[-1]["f1"] = prev_force
            started = True
            if it["kind"] == "pose":
                continue
        if it["kind"] == "gripper":
            steps.append({"kind": "gripper", "name": f"gripper_{it['op']}", "op": it["op"], "width_m": it.get("asked_width_m"),
                          "force_n": it.get("asked_force_n"), "est_s": GRIPPER_EST_S})
            continue
        if is_lin(it["name"]) and not near_wrist_singularity(it.get("joints"), prev_joints):
            if len(it.get("tcp_pose") or []) != 7:
                raise PlanError(f"pose {it['name']}: no tcp_pose recorded, cannot move_l")
            ls = min(lin_speed, INSERT_SPEED_M_S) if it["name"] == "insert" else lin_speed
            st = _move_step("move_l", it["name"], it, prev_joints, prev_tcp, ls, prev_force, force_at(samples, it))
            parts = split_move_l(st)
            if len(parts) > 1:
                notes.append(f"move_l {it['name']}: {tcp_dist(prev_tcp, it['tcp_pose']) * 1000:.0f} mm > {MAX_MOVE_L_M * 1000:.0f} mm (the cell's "
                             f"move_l limit): split into {len(parts)} straight parts on the same line")
                steps.extend(parts[:-1])
                st = parts[-1]
        else:
            st = _move_step("move_j", it["name"], it, prev_joints, prev_tcp, speed, prev_force, force_at(samples, it))
        steps.append(st)
        prev_joints, prev_tcp, prev_force = list(it["joints"]), list(it.get("tcp_pose") or []), st["f1"]
    return steps, notes


def _move_step(kind, name, it, from_joints, from_tcp, speed, f0, f1):
    to_tcp = list(it.get("tcp_pose") or [])
    if kind == "move_l":
        est = (tcp_dist(from_tcp, to_tcp) / speed if len(from_tcp) >= 3 and len(to_tcp) >= 3 else 0.0) + 1.0
        # the controller also limits the tool rotation on a straight move: 15 mm + 20 deg at 5 mm/s took 18 s (2026-12-12)
        est = max(est, max(abs(a - b) for a, b in zip(from_joints, it["joints"])) / LIN_ROT_EST_RAD_S + 1.0)
    else:
        est = max(abs(a - b) for a, b in zip(from_joints, it["joints"])) / speed + 1.0
    return {"kind": kind, "name": name, "joints": list(it["joints"]), "pose": to_tcp, "speed": speed, "from_joints": list(from_joints),
            "from_tcp": list(from_tcp), "f0": f0, "f1": f1, "est_s": est}


def _slerp(q0, q1, f):
    """quaternion [x, y, z, w] interpolation (shortest arc)"""
    d = sum(a * b for a, b in zip(q0, q1))
    if d < 0:
        q1, d = [-v for v in q1], -d
    if d > 0.9995:
        q = [a + f * (b - a) for a, b in zip(q0, q1)]
    else:
        th = math.acos(d)
        s0, s1 = math.sin((1 - f) * th) / math.sin(th), math.sin(f * th) / math.sin(th)
        q = [s0 * a + s1 * b for a, b in zip(q0, q1)]
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def split_move_l(st, part_m=MOVE_L_PART_M):
    """a move_l step longer than MAX_MOVE_L_M -> n straight parts on the same line (position linear, orientation slerp), each at most
    part_m long; the joints of an inner part are interpolated linearly (an approximation, used for the limit check and the joint envelope
    only: the cell solves the IK of every part). A step within the limit or without tcp poses comes back unchanged, as [st]."""
    a, b = st.get("from_tcp") or [], st.get("pose") or []
    if st["kind"] != "move_l" or len(a) < 7 or len(b) < 7 or tcp_dist(a, b) <= MAX_MOVE_L_M:
        return [st]
    n = math.ceil(tcp_dist(a, b) / part_m)
    out, prev_j, prev_p = [], list(st["from_joints"]), list(a)
    for k in range(1, n + 1):
        f = k / n
        pose = list(b) if k == n else [a[i] + f * (b[i] - a[i]) for i in range(3)] + _slerp(a[3:7], b[3:7], f)
        q = list(st["joints"]) if k == n else [x + f * (y - x) for x, y in zip(st["from_joints"], st["joints"])]
        f0 = None if st["f0"] is None or st["f1"] is None else st["f0"] + (k - 1) / n * (st["f1"] - st["f0"])
        f1 = st["f1"] if k == n or f0 is None else st["f0"] + f * (st["f1"] - st["f0"])
        part = _move_step("move_l", st["name"] if k == n else f"{st['name']} (part {k}/{n})", {"joints": q, "tcp_pose": pose}, prev_j, prev_p,
                          st["speed"], f0 if k > 1 else st["f0"], f1)
        if k < n:
            part["part"] = True  # inner part: its joints are interpolated, only the TCP error is meaningful (run_move, summary kind move_l_part)
        out.append(part)
        prev_j, prev_p = q, pose
    return out


def interp(ts, ys, t):
    """Linear interpolation of the joint list ys at t (clamped); ts increasing."""
    if t <= ts[0]:
        return list(ys[0])
    if t >= ts[-1]:
        return list(ys[-1])
    i = bisect.bisect_right(ts, t)
    f = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
    return [a + (b - a) * f for a, b in zip(ys[i - 1], ys[i])]


def build_servo_plan(items, samples, scale, rate_hz, current=None):
    """The recorded trajectory resampled to rate_hz at scale x its time. Returns the plan dict; PlanError over the speed cap."""
    pts = []
    for s in samples:
        if s.get("position") and (not pts or s["t_s"] > pts[-1][0] + 1e-6):
            pts.append((s["t_s"], list(s["position"])))
    if len(pts) < 2:
        raise PlanError("the trajectory has fewer than 2 samples")
    t0 = pts[0][0]
    ts = [(t - t0) * scale for t, _ in pts]
    qs = [q for _, q in pts]
    dur = ts[-1]
    dt = 1.0 / rate_hz
    n = max(2, int(math.ceil(dur / dt)) + 1)
    rt = [min(k * dt, dur) for k in range(n)]
    rq = [interp(ts, qs, t) for t in rt]
    vmax = 0.0
    for k in range(1, n):
        step = rt[k] - rt[k - 1]
        if step > 1e-9:
            vmax = max(vmax, max(abs(a - b) for a, b in zip(rq[k], rq[k - 1])) / step)
    if vmax > SERVO_CAP + 1e-6:
        raise PlanError(f"the trajectory peaks at {vmax:.3f} rad/s after --servo-scale {scale:g}, above the servo cap {SERVO_CAP:g} rad/s: raise --servo-scale")
    events = []
    for it in items:
        if it["kind"] == "gripper":
            events.append({"t": max(0.0, (it["t_s"] - t0) * scale), "op": it["op"], "width_m": it.get("asked_width_m"),
                           "force_n": it.get("asked_force_n")})
    forces = [(tr.force_norm(s.get("wrench"))) for s in samples if s.get("position")]
    return {"kind": "servo", "name": "servo", "t": rt, "q": rq, "duration_s": dur, "max_speed": vmax, "events": events, "scale": scale,
            "rate_hz": rate_hz, "ref_t": ts, "ref_force": forces[: len(ts)], "est_s": dur + SERVO_HOLD_S + 1.0,
            "joints": rq[0], "from_joints": list(current["position"]) if current else rq[0]}


def check_limits(steps, caps):
    """Every target inside joint_min / joint_max. Returns the list of problems (empty = ok)."""
    lo, hi = caps.get("joint_min"), caps.get("joint_max")
    if not lo or not hi:
        return ["capabilities() has no joint_min / joint_max: cannot verify the limits"]
    bad = []
    for si, st in enumerate(steps, 1):
        targets = []
        if st["kind"] in ("move_j", "move_l"):
            targets = [(st["name"], st["joints"])]
        elif st["kind"] == "servo":
            targets = [(f"servo point {k}", q) for k, q in enumerate(st["q"])]
        for label, q in targets:
            for j, v in enumerate(q):
                if not lo[j] <= v <= hi[j]:
                    bad.append(f"step {si} ({label}): J{j + 1} = {math.degrees(v):.2f} deg outside [{math.degrees(lo[j]):.1f}, {math.degrees(hi[j]):.1f}]")
                    break
            if len(bad) > 20:
                return bad + ["..."]
    return bad


def describe(steps, notes, args, caps=None):
    """The plan as text lines."""
    out = [f"plan: {len(steps)} step(s), mode {'servo' if args.servo else 'key poses'}, speed {args.speed:g} rad/s, lin speed {args.lin_speed:g} m/s"]
    out += [f"NOTE: {n}" for n in notes]
    total = 0.0
    for i, st in enumerate(steps, 1):
        total += st["est_s"]
        if st["kind"] in ("move_j", "move_l"):
            fj, tj = deg(st["from_joints"]), deg(st["joints"])
            call = (f"cell.move_j(joints, speed={st['speed']:g})" if st["kind"] == "move_j"
                    else f"cell.move_l({[round(v, 4) for v in st['pose']]}, speed={st['speed']:g})")
            tcp = ""
            if len(st["from_tcp"]) >= 3 and len(st["pose"]) >= 3:
                tcp = ("  TCP mm [" + ", ".join(f"{v * 1000:.0f}" for v in st["from_tcp"][:3]) + "] -> ["
                       + ", ".join(f"{v * 1000:.0f}" for v in st["pose"][:3]) + "]")
            out.append(f"{i:2d}. {st['kind']} {st['name']}: {call}  ~{st['est_s']:.1f} s\n      J deg [" + ", ".join(f"{v:.1f}" for v in fj)
                       + "] -> [" + ", ".join(f"{v:.1f}" for v in tj) + "]" + tcp)
        elif st["kind"] == "gripper":
            if st["op"] == "open":
                call = "cell.gripper_open()"
            elif st["op"] == "close":
                call = "cell.gripper_close()"
            else:
                call = f"cell.gripper_move({st['width_m']:.4f}, {st['force_n']:g})"
            out.append(f"{i:2d}. gripper {st['op']}: {call}  ~{st['est_s']:.1f} s")
        else:
            out.append(f"{i:2d}. servo: cell.servo_start(); first batch holds the current position {SERVO_HOLD_S:g} s; batches of {SERVO_AHEAD_S:g} s of "
                       f"{len(st['t'])} points ({st['rate_hz']:g} Hz) every {SERVO_BATCH_EVERY_S:g} s; duration {st['duration_s']:.1f} s "
                       f"(scale {st['scale']:g}), peak {st['max_speed']:.3f} rad/s; cell.servo_stop()\n      J deg [" + ", ".join(f"{v:.1f}" for v in deg(st["from_joints"]))
                       + "] -> start [" + ", ".join(f"{v:.1f}" for v in deg(st["joints"])) + "] -> end [" + ", ".join(f"{v:.1f}" for v in deg(st["q"][-1])) + "]")
            for e in st["events"]:
                out.append(f"      gripper {e['op']} at {e['t']:.1f} s")
    out.append(f"estimated total {total:.0f} s")
    return out


# ----- guard
def progress(pos, a, b):
    d = [y - x for x, y in zip(a, b)]
    nn = sum(v * v for v in d)
    if nn < 1e-12:
        return 1.0
    return min(1.0, max(0.0, sum((p - x) * v for p, x, v in zip(pos, a, d)) / nn))


def seg_dist(p, a, b):
    ab = [y - x for x, y in zip(a, b)]
    nn = sum(v * v for v in ab)
    t = 0.0 if nn < 1e-12 else min(1.0, max(0.0, sum((q - x) * v for q, x, v in zip(p, a, ab)) / nn))
    return math.dist(p, [x + t * v for x, v in zip(a, ab)])


def check_move(s, seg, force_limit, force_jump=FORCE_JUMP_N):
    """The reason to stop, or None. seg: kind, a / b (joint rad at the segment ends), tcp_a / tcp_b (m), f0 / f1 (N or None)."""
    if s.get("mode") != "ready":
        return f"mode left ready: {s.get('mode')}"
    pos = s["position"]
    for j, (p, x, y) in enumerate(zip(pos, seg["a"], seg["b"])):
        m = math.radians(ENVELOPE_LIN_DEG if seg["kind"] == "move_l" else ENVELOPE_DEG)
        lo, hi = min(x, y) - m, max(x, y) + m
        if not lo <= p <= hi:
            return f"joint {j + 1} at {math.degrees(p):.2f} deg, outside the segment envelope [{math.degrees(lo):.1f}, {math.degrees(hi):.1f}]"
    if seg["kind"] == "move_l" and len(seg.get("tcp_a") or []) >= 3 and len(seg.get("tcp_b") or []) >= 3 and s.get("tcp_pose"):
        d = seg_dist(s["tcp_pose"][:3], seg["tcp_a"][:3], seg["tcp_b"][:3])
        if d > LIN_TCP_DEV_M:
            return f"TCP {d * 1000:.1f} mm away from the straight segment (limit {LIN_TCP_DEV_M * 1000:.0f} mm)"
    return check_force(s, seg.get("f0"), seg.get("f1"), progress(pos, seg["a"], seg["b"]), force_limit, force_jump)


def check_force(s, f0, f1, frac, force_limit, force_jump):
    f = tr.force_norm(tr.wrench_of(s))
    if f is None:
        return None
    if f > force_limit:
        return f"TCP force {f:.1f} N above the limit {force_limit:g} N"
    if f0 is not None and f1 is not None and force_jump > 0:
        ref = f0 + (f1 - f0) * frac
        if abs(f - ref) > force_jump:
            return f"TCP force {f:.1f} N differs by {abs(f - ref):.1f} N from the recorded {ref:.1f} N (limit {force_jump:g} N)"
    return None


# ----- execution
class Executor:
    def __init__(self, cell, args, run_dir, log=print):
        self.cell, self.args, self.log = cell, args, log
        self.run_dir = pathlib.Path(run_dir)
        self.t0 = time.monotonic()
        self.wall0 = time.time()
        self.step_summaries = []
        self.n_polls = 0
        self.first_poll = self.last_poll = None
        self._csv = self._w = None
        self.force_limit = args.force_limit
        self.force_jump = getattr(args, "force_jump", FORCE_JUMP_N)

    def open_csv(self, n):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._csv = open(self.run_dir / "poll_samples.csv", "w", newline="")
        self._w = csv.writer(self._csv)
        self._w.writerow(["t_s", "t_wall_iso", "step"] + [f"pos{i + 1}_deg" for i in range(n)] + ["tcp_x_mm", "tcp_y_mm", "tcp_z_mm", "force_n", "mode", "moving"])

    def close_csv(self):
        if self._csv:
            self._csv.close()
            self._csv = None

    def poll(self, step):
        s = self.cell.state()
        t = time.monotonic() - self.t0
        f = tr.force_norm(tr.wrench_of(s))
        self.n_polls += 1
        self.first_poll = t if self.first_poll is None else self.first_poll
        self.last_poll = t
        if self._w:
            tcp = [v * 1000 for v in (s.get("tcp_pose") or [])[:3]] or [None] * 3
            self._w.writerow([f"{t:.4f}", iso_ms(self.wall0 + t), step] + [f"{v:.4f}" for v in deg(s["position"])]
                             + [("" if v is None else f"{v:.2f}") for v in tcp] + ["" if f is None else f"{f:.2f}", s.get("mode"), s.get("moving")])
            self._csv.flush()
        return s, f

    def stop_now(self):
        try:
            self.log(f"STOP: {self.cell.stop()}")
        except Exception as e:
            self.log(f"STOP failed: {e}")

    def run_steps(self, steps):
        for i, st in enumerate(steps, 1):
            self.log(f"step {i}/{len(steps)}: {st['kind']} {st['name']}")
            if st["kind"] in ("move_j", "move_l"):
                self.run_move(st)
            elif st["kind"] == "gripper":
                self.run_gripper(st)
            else:
                self.run_servo(st)

    def _fail_on_not_ready(self, step):
        s, _ = self.poll(step)
        if s.get("mode") != "ready":
            self.stop_now()
            raise Anomaly(f"mode not ready before {step}: {s.get('mode')}")
        return s

    def run_gripper(self, st):
        self._fail_on_not_ready(st["name"])
        t = time.monotonic()
        if st["op"] == "open":
            reply = self.cell.gripper_open()
        elif st["op"] == "close":
            reply = self.cell.gripper_close()
        else:
            reply = self.cell.gripper_move(st["width_m"], st["force_n"])
        self.log(f"  gripper: {reply}")
        self.step_summaries.append({"step": st["name"], "kind": "gripper", "duration_s": time.monotonic() - t, "max_force_n": None,
                                    "final_error": None, "reply": reply, "status": "ok"})

    def run_move(self, st):
        s0 = self._fail_on_not_ready(st["name"])
        seg = {"kind": st["kind"], "a": list(s0["position"]), "b": st["joints"], "tcp_a": list(s0.get("tcp_pose") or []),
               "tcp_b": st["pose"], "f0": st["f0"], "f1": st["f1"]}
        box = {}

        def work():
            try:
                box["reply"] = (self.cell.move_j(st["joints"], speed=st["speed"]) if st["kind"] == "move_j"
                                else self.cell.move_l(st["pose"], speed=st["speed"]))
            except BaseException as e:
                box["error"] = e

        timeout = MOVE_TIMEOUT_FACTOR * st["est_s"] + MOVE_TIMEOUT_EXTRA_S
        th = threading.Thread(target=work, daemon=True)
        t_start = time.monotonic()
        th.start()
        fmax, fails = 0.0, 0
        try:
            while th.is_alive():
                try:
                    s, f = self.poll(st["name"])
                    fails = 0
                except Exception as e:
                    fails += 1
                    if fails >= MAX_STATE_FAILURES:
                        raise Anomaly(f"state() failed {fails} times in a row: {e}")
                    continue
                if f is not None:
                    fmax = max(fmax, f)
                reason = check_move(s, seg, self.force_limit, self.force_jump)
                if reason is None and time.monotonic() - t_start > timeout:
                    reason = f"move took more than {timeout:.1f} s"
                if reason:
                    raise Anomaly(reason)
                if POLL_S:
                    time.sleep(POLL_S)
        except (Anomaly, KeyboardInterrupt):
            self.stop_now()
            th.join(5)
            raise
        th.join()
        if "error" in box:
            self.stop_now()
            raise Anomaly(f"{st['name']}: {st['kind']} failed: {box['error']}")
        dur = time.monotonic() - t_start
        final, _ = self.poll(st["name"])
        if st.get("part") and len(final.get("tcp_pose") or []) >= 3:
            err = {"tcp_mm": tcp_dist(final["tcp_pose"], st["pose"]) * 1000}  # interpolated joints: no joint error (split_move_l)
        elif st["kind"] == "move_l" and len(final.get("tcp_pose") or []) >= 3 and len(st["pose"]) >= 3:
            err = {"tcp_mm": tcp_dist(final["tcp_pose"], st["pose"]) * 1000, "max_joint_deg": max_diff_deg(final["position"], st["joints"])}
        else:
            err = {"max_joint_deg": max_diff_deg(final["position"], st["joints"])}
        self.log(f"  {box.get('reply')} in {dur:.2f} s, final error {err}, max force {fmax:.1f} N")
        self.step_summaries.append({"step": st["name"], "kind": "move_l_part" if st.get("part") else st["kind"], "duration_s": dur, "max_force_n": fmax, "final_error": err, "status": "ok"})

    def run_servo(self, st):
        s0 = self._fail_on_not_ready("servo")
        pos = list(s0["position"])
        if max_diff_deg(pos, st["joints"]) > SERVO_START_NEAR_DEG:
            raise Anomaly(f"servo start: the arm is {max_diff_deg(pos, st['joints']):.1f} deg from the trajectory start (the plan moves there first)")
        ts, qs, dur = st["t"], st["q"], st["duration_s"]
        gthreads, gerr = [], []
        pending = sorted(st["events"], key=lambda e: e["t"])
        fmax = 0.0
        t_begin = time.monotonic()
        self.cell.servo_start()
        started = True
        try:
            self.cell.servo([SERVO_HOLD_S], [pos])
            play0 = time.monotonic() + SERVO_HOLD_S
            next_batch = 0.0
            while True:
                now = time.monotonic() - play0
                s, f = self.poll("servo")
                if f is not None:
                    fmax = max(fmax, f)
                reason = None
                if s.get("mode") != "ready":
                    reason = f"mode left ready: {s.get('mode')}"
                else:
                    cmd = interp(ts, qs, max(0.0, now - SERVO_LAG_S))
                    dev = max_diff_deg(s["position"], cmd)
                    if dev > SERVO_DEV_DEG:
                        reason = f"servo: joint {dev:.1f} deg from the commanded sample (limit {SERVO_DEV_DEG:g} deg)"
                    if reason is None:
                        frac = [i for i in range(len(st["ref_t"])) if st["ref_t"][i] >= now]
                        ref = st["ref_force"][frac[0]] if frac and frac[0] < len(st["ref_force"]) else None
                        reason = check_force(s, ref, ref, 1.0, self.force_limit, self.force_jump)
                if reason is None and gerr:
                    reason = f"gripper event failed: {gerr[0]}"
                if reason:
                    raise Anomaly(reason)
                while pending and now >= pending[0]["t"]:
                    e = pending.pop(0)
                    th = threading.Thread(target=self._servo_gripper, args=(e, gerr), daemon=True)
                    th.start()
                    gthreads.append(th)
                if now >= next_batch and now <= dur + SERVO_END_WAIT_S:
                    lo = bisect.bisect_left(ts, now + SERVO_MIN_AHEAD_S)
                    hi = bisect.bisect_right(ts, now + SERVO_AHEAD_S)
                    idx = list(range(lo, hi))
                    if not idx:
                        idx = [len(ts) - 1] if now + SERVO_MIN_AHEAD_S > ts[-1] else []
                    if idx:
                        times = [max(0.02, ts[k] - now) for k in idx]
                        for a in range(1, len(times)):
                            times[a] = max(times[a], times[a - 1] + 1e-4)
                        self.cell.servo(times, [qs[k] for k in idx])
                    next_batch = now + SERVO_BATCH_EVERY_S
                if now > dur + SERVO_END_WAIT_S and not pending:
                    break
                if POLL_S:
                    time.sleep(POLL_S)
        except (Anomaly, KeyboardInterrupt):
            self.stop_now()
            raise
        finally:
            for th in gthreads:
                th.join(10)
            if started:
                try:
                    self.log(f"servo_stop: {self.cell.servo_stop()}")
                except Exception as e:
                    self.log(f"servo_stop: {e}")
        final, _ = self.poll("servo")
        err = {"max_joint_deg": max_diff_deg(final["position"], qs[-1])}
        self.log(f"  servo done in {time.monotonic() - t_begin:.1f} s, final error {err}, max force {fmax:.1f} N")
        self.step_summaries.append({"step": "servo", "kind": "servo", "duration_s": time.monotonic() - t_begin, "max_force_n": fmax,
                                    "final_error": err, "status": "ok"})

    def _servo_gripper(self, e, gerr):
        try:
            if e["op"] == "open":
                self.cell.gripper_open()
            elif e["op"] == "close":
                self.cell.gripper_close()
            else:
                self.cell.gripper_move(e["width_m"], e["force_n"])
        except Exception as ex:
            gerr.append(str(ex))


# ----- the run
def board_gate(source, items, steps):
    """KIT-ADR-012 am. (team, 2026-12-13): None when the program's board matches the world board (board_ref.py) or every move of the plan
    goes to a robot-relative key pose (start, home); otherwise the refusal text. Fail closed."""
    pose_names = {i.get("name") for i in items if i.get("kind") == "pose"}
    moves = [s for s in steps if s.get("kind") != "gripper"]
    if moves and all(s.get("kind") == "move_j" and s.get("name") in pose_names for s in moves) and \
            board_ref.robot_relative_only([s["name"] for s in moves]):
        return None
    ok, info = board_ref.check_program_board(source)
    if not ok:
        return info["reason"]
    if not board_ref.trajectory_for_replay(source) and not (moves and all(s.get("kind") == "move_j" and s.get("name") in pose_names for s in moves)):
        return (f"program {source}: board_ref.json marks trajectory.json NOT for replay (spans that the retarget could not solve continuously); "
                f"only move_j to key poses is allowed (rounds.py / the adaptive carry use the key poses and side_approach.json)")
    return None


def plan_for(args, items, samples, caps, current):
    if args.servo:
        if args.from_pose or getattr(args, "to_pose", None):
            raise PlanError("--from-pose / --to-pose are not available with --servo")
        if caps is not None and "servo" not in (caps.get("commands") or []):
            raise PlanError(f"the cell lists no servo command (its commands: {', '.join(caps.get('commands') or [])})")
        rate = min(float((caps or {}).get("servo_rate_hz") or SERVO_POINT_RATE_HZ), SERVO_POINT_RATE_HZ)
        sp = build_servo_plan(items, samples, args.servo_scale, rate, current)
        steps, notes = [], []
        first = {"kind": "pose", "name": "servo_start", "joints": sp["joints"], "tcp_pose": []}
        if current is None or max_diff_deg(current["position"], sp["joints"]) > SERVO_START_NEAR_DEG:
            spd = min(args.speed, SLOW_SPEED)
            steps.append(_move_step("move_j", "servo_start", first, list(current["position"]) if current else sp["joints"], [], spd, None, None))
            notes.append(f"move_j to the trajectory start at the slow speed {spd:g} rad/s, then the servo")
        steps.append(sp)
        return steps, notes
    steps, notes = build_key_plan(items, samples, args.speed, args.lin_speed, current, args.from_pose,
                                  getattr(args, "to_pose", None))
    if args.from_pose or getattr(args, "to_pose", None):
        notes.append(f"stage: from {args.from_pose or 'the first pose'} to {getattr(args, 'to_pose', None) or 'the last item'}")
    return steps, notes


def write_readme(run_dir, run_id, args, meta, summary):
    steps_txt = "\n".join(f"  - {s['step']}: {s['status']}, {s['duration_s']:.1f} s, max force {s['max_force_n'] if s['max_force_n'] is None else round(s['max_force_n'], 1)} N, final error {s['final_error']}"
                          for s in summary["steps"]) or "  - (none)"
    rate = meta["rate_hz"]
    cmd = f"~/venvs/cell/bin/python {run_record.HERE / 'replay.py'} {args.source}" + (" --servo" if args.servo else "")
    text = f"""# {run_id}

Replay of the taught run `{args.source}` (KIT-ADR-004), mode {'servo' if args.servo else 'key poses'}.

- Command line: `{meta['cmdline']}`
- Operator: {meta['operator']}; PC {meta['pc']}
- Cell: {CELL_NAME}, host {args.host}:{args.port}
- Start / end: {meta['start_iso']} / {meta['end_iso']}
- Code: copy in `code/` (`code/VERSION.txt`: git sha {meta['code_sha']}, dirty {meta['code_dirty']}, cell_api {meta['cell_api']})
- Result: {summary['result']}
- Steps: {summary['n_steps']} ({summary['n_gripper_events']} gripper events); polls: {summary['n_polls']} at about {None if rate is None else round(rate, 1)} Hz
- Recorder episode: {meta['episode']} (record_stop: {meta['record_stop']})
- Parameters: speed {args.speed:g} rad/s, lin speed {args.lin_speed:g} m/s, servo scale {args.servo_scale:g}, force limit {args.force_limit:g} N

Per step:
{steps_txt}

Files: `poll_samples.csv` (t_s monotonic since the run start + wall ISO time per poll), `summary.json`, `code/`, `manifest.json` (written last), this README.

Run it again (someone at the E-stop; dry run first):

    {cmd} --dry-run
    {cmd}
"""
    (pathlib.Path(run_dir) / "README.md").write_text(text)


def run(cell, args, run_dir, runs_md, ask=input, log=print):
    """cell may be None for an offline --dry-run."""
    try:
        items, samples = load_run(args.source)
    except Exception as e:
        log(f"cannot read the run folder {args.source}: {e}")
        return 2
    caps = current = None
    if cell is not None:
        try:
            caps = cell.capabilities()
            st = cell.state()
            current = {"position": list(st["position"]), "tcp_pose": list(st.get("tcp_pose") or []), "mode": st.get("mode")}
        except Exception as e:
            if not args.dry_run:
                log(f"the cell didn't answer: {e}")
                return 1
            log(f"NOTE: the cell didn't answer ({e}): offline plan from the recorded poses")
    else:
        log("NOTE: offline dry run (no CELL_TOKEN): limits not checked, 'from' is the recorded start")
    if not args.dry_run and current["mode"] != "ready":
        log(tr.not_ready_help(current["mode"]).replace("Nothing was started.", "Nothing was moved."))
        return 3
    try:
        steps, notes = plan_for(args, items, samples, caps, current)
    except PlanError as e:
        log(f"REFUSED: {e}")
        return 4
    problems = check_limits(steps, caps) if caps is not None else []
    for line in describe(steps, notes, args, caps):
        log(line)
    board_bad = board_gate(args.source, items, steps)
    if board_bad:
        if not args.dry_run:
            log(f"REFUSED before any motion: {board_bad}")
            return 4
        log(f"WARNING (dry run; a live replay is refused): {board_bad}")
    if problems:
        log("REFUSED, the plan leaves the joint limits (nothing was moved):")
        for p in problems:
            log("  " + p)
        return 4
    if args.dry_run:
        log("dry run: no motion and no gripper call was made")
        return 0
    log("*** the arm will MOVE. Someone at the E-stop. ***")
    if not args.yes and ask('type "go" to move (anything else cancels): ').strip() != "go":
        log("cancelled, nothing moved")
        return 0

    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    start_iso = iso_ms(time.time())
    n = len(current["position"])
    ex = Executor(cell, args, run_dir, log)
    ex.open_csv(n)
    episode, recording = None, False
    if getattr(args, "no_cell_record", False):
        log("--no-cell-record: no record_start / record_stop here (the caller records)")
    else:
        try:
            episode = cell.record_start(f"replay {source_name(args.source)}: pull the cable connector out of one port and insert it into another (script replay)")
            recording = True
            log(f"recording: {episode}")
        except Exception as e:
            log(f"WARNING: recorder not started, continuing: {e}")
    anomaly, rc = None, 0
    try:
        ex.run_steps(steps)
    except Anomaly as e:
        anomaly, rc = str(e), 1
    except KeyboardInterrupt:
        anomaly, rc = "Ctrl-C", 130
        ex.stop_now()
    except Exception as e:
        anomaly, rc = f"{type(e).__name__}: {e}", 1
        ex.stop_now()
    ex.close_csv()
    if anomaly:
        log(f"ANOMALY: {anomaly}; stop() sent, the arm stays where it is, the gripper was not touched")
    record_result = None
    if recording:
        try:
            record_result = cell.record_stop(keep=True, outcome="failure" if anomaly else "success")
            log(f"recording stopped: {record_result}")
        except Exception as e:
            log(f"WARNING: record_stop failed: {e}")
    result = "ok" if not anomaly else "ABORTED: " + anomaly
    span = (ex.last_poll - ex.first_poll) if ex.first_poll is not None else 0
    code = run_record.copy_code(run_dir)
    meta = {"start_iso": start_iso, "end_iso": iso_ms(time.time()), "operator": run_record.operator(), "pc": socket.gethostname(),
            "cmdline": getattr(args, "cmdline", " ".join(sys.argv)), "code_sha": code["git_sha"], "code_dirty": code["dirty"],
            "cell_api": run_record.cell_api_version(), "episode": episode, "record_stop": record_result,
            "rate_hz": (ex.n_polls - 1) / span if span > 0 else None}
    summary = {"run_id": run_dir.name, "source": str(args.source), "mode": "servo" if args.servo else "key_poses", "result": result, "anomaly": anomaly,
               "steps": ex.step_summaries, "n_steps": len(steps), "n_gripper_events": sum(1 for s in steps if s["kind"] == "gripper") + sum(len(s.get("events", [])) for s in steps),
               "n_polls": ex.n_polls, "episode": episode, "record_stop": record_result, "meta": meta,
               "params": {"speed": args.speed, "lin_speed": args.lin_speed, "servo_scale": args.servo_scale, "force_limit": args.force_limit}}
    write_json(run_dir / "summary.json", summary)
    write_readme(run_dir, run_dir.name, args, meta, summary)
    tr.append_runs_line(runs_md, run_dir.name, f"replay of {pathlib.Path(args.source).name} ({summary['mode']}, {len(steps)} steps)", result,
                        code["git_sha"][:7], run_dir, tool="replay.py")
    run_record.write_manifest(run_dir)
    log(f"saved: {run_dir}")
    return rc


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Replay a taught motion with an anomaly guard. Token: env CELL_TOKEN.")
    ap.add_argument("source", help="a teach run folder (key_poses.json + trajectory.json)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no motion, no gripper call")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED, help=f"rad/s, 0 < speed <= {MAX_SPEED:g}")
    ap.add_argument("--lin-speed", type=float, default=DEFAULT_LIN_SPEED, help=f"m/s, 0 < speed <= {MAX_LIN_SPEED:g}")
    ap.add_argument("--servo", action="store_true", help="replay the timed joint trajectory through the servo")
    ap.add_argument("--servo-scale", type=float, default=1.0, help="time scale >= 1 (slows the servo playback)")
    ap.add_argument("--from-pose", default=None, help="start the plan at this named pose")
    ap.add_argument("--to-pose", default=None, help="end the plan once this named pose is reached (stages: --from-pose A --to-pose B)")
    ap.add_argument("--force-limit", type=float, default=FORCE_LIMIT_N, help="N, estimated TCP force norm above it stops the arm")
    ap.add_argument("--force-jump", type=float, default=FORCE_JUMP_N, help="N, difference to the recorded force that stops the arm (0 = off)")
    ap.add_argument("--yes", action="store_true", help='skip the "go" prompt')
    ap.add_argument("--no-cell-record", action="store_true", help="skip record_start / record_stop only (a caller wraps one recording around several stages)")
    ap.add_argument("--host", default="192.168.252.29")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--run-dir", default=None, help="default: the next free <date>-NN-replay-<name> next to the source run")
    ap.add_argument("--runs-md", default=str(REPO / DEFAULT_RUNS_MD))
    args = ap.parse_args(argv)
    args.cmdline = " ".join([pathlib.Path(sys.argv[0]).name] + (list(argv) if argv is not None else sys.argv[1:]))
    return args


def validate(args):
    if not 0 < args.speed <= MAX_SPEED:
        return f"--speed must be in (0, {MAX_SPEED:g}] rad/s"
    if not 0 < args.lin_speed <= MAX_LIN_SPEED:
        return f"--lin-speed must be in (0, {MAX_LIN_SPEED:g}] m/s"
    if args.servo_scale < 1.0:
        return "--servo-scale must be >= 1"
    if args.force_limit <= 0 or args.force_jump < 0:
        return "--force-limit > 0 and --force-jump >= 0"
    return None


def main(argv=None):
    args = parse(argv)
    bad = validate(args)
    if bad:
        print("refused: " + bad)
        return 2
    args.source = str(pathlib.Path(args.source).resolve())
    token = os.environ.get("CELL_TOKEN")
    cell = None
    if token:
        from cell_api import Cell

        cell = Cell(args.host, token, port=args.port, timeout_s=10.0)
    elif not args.dry_run:
        print("set CELL_TOKEN first (export CELL_TOKEN=...)")
        return 2
    src = pathlib.Path(args.source)
    run_dir = args.run_dir or str(tr.next_run_dir(src.parent, "replay", source_name(src)))
    return run(cell, args, run_dir, args.runs_md)


if __name__ == "__main__":
    sys.exit(main())
