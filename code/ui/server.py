"""Twin console (P15 demo UI): a small local web app that drives rehearse -> replay on a target cell and shows the
twin, the plan, L0 values, the sync state and an event log. Design: docs/pitch/v3-twin-onepager.html (mock-up).

    cd code/twin && uv run python ../ui/server.py --gateway-port 15560          # target: sim_gateway.py on 127.0.0.1
    code/ui/run_demo.sh [--twin] [--local-l0]                                   # gateway + (twin) + this server

Targets: "sim" = sim_gateway.py on 127.0.0.1 with the fake token (always). "real" = the cell from configs/cell.yaml with
CELL_TOKEN from the environment; offered only if this server was started with --allow-real AND CELL_TOKEN is set.

STOP (POST /api/stop) is never gated: it sets the stop flag that every running play()'s monitor checks, then calls
stop() on the active target from a fresh Cell (cell_api opens a new REQ socket per call, so it never waits behind a
state() or servo() in flight), and stops the in-process twin SimCell. Each HTTP request runs in its own thread.

Runs on code/twin's uv env (Python 3.12: the organisers' FakeCell needs >= 3.11); code/twin is put on sys.path.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TWIN_DIR = ROOT / "code/twin"
if str(TWIN_DIR) not in sys.path:
    sys.path.insert(0, str(TWIN_DIR))

import yaml  # noqa: E402
from cell_api import Cell  # noqa: E402  # type: ignore[import-untyped]

from sim_cell import TWIN_ADDR, Lag, SimCell, fake  # noqa: E402
from trajectory import at, joint_band_monitor, joint_wiggle, lift_direction, peak_joint_speed, play  # noqa: E402

SIM_HOST = "127.0.0.1"  # the sim target is always the local sim gateway


def interp(log: list[tuple[float, list[float]]], t: float) -> list[float]:
    """Joints at t from a (t, q) log, linear between samples, held at the ends."""
    return at(log, t) if log else []


# ---------------------------------------------------------------- targets
class Targets:
    def __init__(self, args):
        self.args = args
        self.real_allowed = bool(args.allow_real and os.environ.get("CELL_TOKEN"))
        why = []
        if not args.allow_real:
            why.append("server not started with --allow-real")
        if not os.environ.get("CELL_TOKEN"):
            why.append("CELL_TOKEN not in the environment")
        self.real_why = "; ".join(why) or "enabled"

    def cell(self, target: str, timeout_s: float = 5.0, connect_s: float = 1.0) -> Cell:
        if target == "sim":
            return Cell(SIM_HOST, fake.FAKE_TOKEN, port=self.args.gateway_port, timeout_s=timeout_s,
                        connect_timeout_s=connect_s)
        if target == "real":
            if not self.real_allowed:
                raise PermissionError(f"real target disabled: {self.real_why}")
            cfg = yaml.safe_load((ROOT / "configs/cell.yaml").read_text())
            return Cell(cfg["host"], os.environ["CELL_TOKEN"], port=int(cfg.get("port", 5560)), timeout_s=timeout_s,
                        connect_timeout_s=connect_s)
        raise ValueError(f"unknown target {target!r}")

    def describe(self, target: str) -> str:
        if target == "sim":
            return f"sim gateway {SIM_HOST}:{self.args.gateway_port}"
        try:
            cfg = yaml.safe_load((ROOT / "configs/cell.yaml").read_text())
            return f"real cell {cfg.get('cell', '?')} {cfg['host']}:{cfg.get('port', 5560)}"
        except Exception:  # noqa: BLE001
            return "real cell (configs/cell.yaml unreadable)"


class TimedCell:
    """The run's Cell, with each state() call timed (L0's call latency) and servo batches counted."""

    def __init__(self, cell, on_latency):
        self._cell, self._on_latency = cell, on_latency
        self.batches = 0

    def state(self):
        t = time.monotonic()
        s = self._cell.state()
        self._on_latency((time.monotonic() - t) * 1000)
        return s

    def servo(self, times, positions):
        self.batches += 1
        return self._cell.servo(times, positions)

    def __getattr__(self, name):
        return getattr(self._cell, name)


# ---------------------------------------------------------------- motions
WIGGLE_NAMES = ["lift (J2)", "yaw left (J1)", "yaw right (J1)", "yaw back", "wrist (J6)", "wrist back", "lower (J2)"]


def wiggle_plan(q0, speed: float):
    """joint_wiggle's trajectory plus its named segments (same offsets and timing law as trajectory.joint_wiggle)."""
    traj = joint_wiggle(q0, speed_rad_s=speed)
    lift_rad, yaw, wrist = 0.08, 0.05, 0.2
    lift = lift_direction(q0) * lift_rad
    offs = [(0, 0, 0, 0, 0, 0), (0, lift, 0, 0, 0, 0), (yaw, lift, 0, 0, 0, 0), (-yaw, lift, 0, 0, 0, 0),
            (0, lift, 0, 0, 0, 0), (0, lift, 0, 0, 0, wrist), (0, lift, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0)]
    segs, t = [], 0.0
    for name, a, b in zip(WIGGLE_NAMES, offs[:-1], offs[1:], strict=True):
        d = 1.5 * max(abs(x - y) for x, y in zip(a, b, strict=True)) / speed
        segs.append({"name": name, "t0": t, "t1": t + d})
        t += d
    if abs(t - traj[-1][0]) > 1e-3:  # joint_wiggle changed: one segment, still correct
        segs = [{"name": "wiggle", "t0": 0.0, "t1": traj[-1][0]}]
    return traj, [], segs


def wave_plan(q0, speed: float, lift_rad: float = 0.08, yaw_rad: float = 0.05, wrist_rad: float = 0.15,
              step_s: float = 0.05):
    """A continuous joint-space wave, same envelope as the wiggle (J2 lifts, J1 yaws, J6 turns, all back), but every
    moving joint moves until the end: no joint comes to rest mid-motion. (The wiggle's joints stop one after another,
    which trips robot_sdk's ServoLoop freeze seen on the sim gateway, README_l0.md.) phi(s) = 2 pi (s - sin(2 pi s) /
    2 pi) starts and ends at rest; the duration is set so the fastest joint peaks at `speed`. UI-local motion."""
    lift = lift_direction(q0) * lift_rad

    def q_at(s):
        phi = 2 * math.pi * s - math.sin(2 * math.pi * s)
        off = [yaw_rad * math.sin(phi), lift * (1 - math.cos(phi)) / 2, 0, 0, 0, wrist_rad * math.sin(phi)]
        return [float(a + b) for a, b in zip(q0, off, strict=True)]

    n = 400
    unit = [(k / n, q_at(k / n)) for k in range(n + 1)]
    duration = peak_joint_speed(unit) / speed  # duration 1 s -> peak speed p; scale time to reach `speed`
    m = max(2, math.ceil(duration / step_s))
    traj = [(duration * k / m, q_at(k / m)) for k in range(m + 1)]
    traj[0], traj[-1] = (0.0, [float(v) for v in q0]), (duration, [float(v) for v in q0])
    segs = [{"name": "yaw left + lift", "t0": 0.0, "t1": duration / 4},
            {"name": "yaw right, wrist", "t0": duration / 4, "t1": 3 * duration / 4},
            {"name": "back + lower", "t0": 3 * duration / 4, "t1": duration}]
    return traj, [], segs


def pick_module():
    """code/twin/pick_plan.py if it exists (plan(connector, q_start) -> (traj, gripper_events)), else None."""
    path = TWIN_DIR / "pick_plan.py"
    if not path.exists():
        return None, "code/twin/pick_plan.py not there yet"
    try:
        mod = sys.modules.get("pick_plan")
        mod = importlib.reload(mod) if mod else importlib.import_module("pick_plan")
        if not callable(getattr(mod, "plan", None)):
            return None, "pick_plan.py has no plan(connector, q_start)"
        return mod, "ok"
    except Exception as e:  # noqa: BLE001
        return None, f"pick_plan.py import failed: {type(e).__name__}: {e}"


def gripper_event(ev) -> dict:
    """pick_plan's gripper event as {"t", "cmd", "width", "force"}: {"t", "cmd": "gripper_move", "width", "force"}
    (pick_plan.py), or the short forms (t, width_m) / (t, "open"|"close")."""
    if isinstance(ev, dict):
        out = {"t": float(ev["t"]), "cmd": ev.get("cmd", "gripper_move")}
        if out["cmd"] == "gripper_move":
            out["width"], out["force"] = float(ev["width"]), float(ev.get("force", 20.0))
        return out
    t, act = ev[0], ev[1]
    if act in ("open", "close"):
        return {"t": float(t), "cmd": f"gripper_{act}"}
    return {"t": float(t), "cmd": "gripper_move", "width": float(act), "force": 20.0}


# ---------------------------------------------------------------- the console's state and actions
class Console:
    def __init__(self, args):
        self.args = args
        self.targets = Targets(args)
        self.lock = threading.RLock()
        self.target = "sim"
        self.phase = "idle"  # idle, sync, rehearse, replay, done, stopped, error
        self.sync = "IDLE"  # IDLE, AGREE, SOFT, HARD, STOPPED, RESYNC
        self.motion = None
        self.plan = None  # {"name", "duration", "segments", "events", "points", "peak"}
        self.t_plan = None
        self.run_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.events: deque = deque(maxlen=200)
        self.spark: deque = deque(maxlen=600)  # (t_plan, err_rehearsal, err_plan)
        self.l0 = {}
        self.latency: deque = deque(maxlen=100)  # ms of the run's state() calls
        self.poll_latency: deque = deque(maxlen=50)
        self.target_state = {"ok": False, "error": "not read yet"}
        self.rehearsal: list = []
        self.last_resync = None
        self.last_stop = None
        self.last_result = None
        self.twin_sim: SimCell | None = None
        self.twin = {"online": False, "stats": None, "checked": None}
        self.jetson = {"configured": bool(args.jetson_l0), "address": args.jetson_l0, "state": "off"}
        self.ghost_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        self.run_end_mono = 0.0
        self.event("INFO", f"console up; target sim = {self.targets.describe('sim')}; real: {self.targets.real_why}")

    # -------- helpers
    def event(self, kind: str, text: str) -> None:
        with self.lock:
            self.seq += 1
            self.events.appendleft({"wall": time.time(), "kind": kind, "text": text, "n": self.seq})
        print(f"[ui {time.strftime('%H:%M:%S')}] {kind:5s} {text}", flush=True)

    def running(self) -> bool:
        return bool(self.run_thread and self.run_thread.is_alive())

    # -------- background threads
    def start_threads(self) -> None:
        for fn, name in ((self._poll, "target poll"), (self._feed, "twin feed"), (self._twin_check, "twin check")):
            threading.Thread(target=fn, name=name, daemon=True).start()

    def _poll(self) -> None:
        """The active target's state, on its own connection: the idle status and the twin's ghost."""
        while True:
            target = self.target
            period = 0.05 if target == "sim" else (0.25 if self.running() else 0.1)
            try:
                c = self.targets.cell(target, timeout_s=1.5, connect_s=0.5)
                t = time.monotonic()
                s = c.state()
                ms = (time.monotonic() - t) * 1000
                with self.lock:
                    if target == self.target:
                        self.poll_latency.append(ms)
                        self.target_state = {"ok": True, "position": s.get("position"), "velocity": s.get("velocity"),
                                             "mode": s.get("mode"), "age_s": s.get("age_s"), "moving": s.get("moving"),
                                             "latency_ms": ms, "read": time.time()}
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    was = self.target_state.get("ok")
                    self.target_state = {"ok": False, "error": f"{type(e).__name__}: {e}", "read": time.time()}
                if was:
                    self.event("ERR", f"target {target} not answering: {e}")
                time.sleep(0.5)
            time.sleep(period)

    def _feed(self) -> None:
        """30 Hz to the Isaac twin (UDP 127.0.0.1:5570): leader = the twin (rehearsal; during replay the rehearsal at
        the replay's time), ghost = the target's measured joints."""
        while True:
            msg = {"t": time.time()}
            with self.lock:
                phase, sim = self.phase, self.twin_sim
                if phase == "replay" and self.rehearsal and self.t_plan is not None:
                    msg["leader"] = interp(self.rehearsal, self.t_plan)
                elif sim is not None:
                    msg["leader"] = list(sim.gateway.arm.sample.position)
                if sim is not None:
                    msg["gripper"] = float(sim.gateway.width)
                if self.target_state.get("ok"):
                    msg["ghost"] = self.target_state["position"]
            try:
                self.ghost_sock.sendto(json.dumps(msg).encode(), TWIN_ADDR)
            except OSError:
                pass
            time.sleep(1 / 30)

    def _twin_check(self) -> None:
        while True:
            try:
                with urllib.request.urlopen(self.args.twin_http + "/stats", timeout=0.7) as r:
                    stats = json.loads(r.read() or b"{}")
                online = True
            except Exception:  # noqa: BLE001
                stats, online = None, False
            with self.lock:
                was = self.twin["online"]
                self.twin = {"online": online, "stats": stats, "checked": time.time()}
            if online != was:
                self.event("INFO", f"Isaac twin {'online' if online else 'offline'} ({self.args.twin_http})")
            time.sleep(1.0)

    # -------- actions
    def set_target(self, target: str) -> dict:
        if target not in ("sim", "real"):
            return {"ok": False, "error": f"unknown target {target!r}"}
        if self.running():
            return {"ok": False, "error": "a run is active: STOP first"}
        if target == "real" and not self.targets.real_allowed:
            return {"ok": False, "error": f"real target disabled: {self.targets.real_why}"}
        with self.lock:
            self.target = target
            self.target_state = {"ok": False, "error": "not read yet"}
            self.poll_latency.clear()
        self.event("OP", f"target -> {target} ({self.targets.describe(target)})")
        return {"ok": True}

    def stop(self, source: str = "button") -> dict:
        """Never gated. Flag first (ends every play() at its next state), then the target's stop() on a fresh Cell,
        then the in-process twin. Returns the stop() reply's latency and when the run thread ended."""
        t0 = time.monotonic()
        self.stop_event.set()
        th = self.run_thread
        was_running = bool(th and th.is_alive())
        target = self.target
        out = {"ok": True, "target": target, "source": source}
        try:
            reply = self.targets.cell(target, timeout_s=2.0, connect_s=1.0).stop()
            out["reply"] = str(reply)
        except Exception as e:  # noqa: BLE001  # still end the run and report
            out["ok"], out["reply"] = False, f"{type(e).__name__}: {e}"
        out["stop_reply_ms"] = round((time.monotonic() - t0) * 1000, 1)
        sim = self.twin_sim
        if sim is not None:
            try:
                sim.stop()
            except Exception:  # noqa: BLE001
                pass
        out["run_thread_ended_ms"] = None  # no run was active
        if was_running:
            th.join(timeout=2.0)
            out["run_thread_ended_ms"] = (round(max(0.0, self.run_end_mono - t0) * 1000, 1) if not th.is_alive()
                                          else f"still running after {time.monotonic() - t0:.1f} s")
        with self.lock:
            self.last_stop = {**out, "wall": time.time()}
            if self.phase not in ("idle", "done"):
                self.phase = "stopped"
            self.sync = "STOPPED"
        self.event("STOP", f"STOP ({source}) -> {target}: {out['reply']} | stop() {out['stop_reply_ms']} ms, "
                           f"run thread ended {out['run_thread_ended_ms']} ms")
        return out

    def resync(self, why: str = "operator") -> dict:
        if self.running():
            return {"ok": False, "error": "a run is active: STOP first"}
        try:
            q = self._resync(why)
        except Exception as e:  # noqa: BLE001
            self.event("ERR", f"resync failed: {e}")
            return {"ok": False, "error": str(e)}
        with self.lock:
            if self.phase in ("stopped", "error", "done"):
                self.phase = "idle"
            self.sync = "IDLE"
        return {"ok": True, "q": q}

    def _resync(self, why: str) -> list[float]:
        """Re-read the target's joints, restart the twin's SimCell there."""
        with self.lock:
            self.sync = "RESYNC"
        st = self.targets.cell(self.target, timeout_s=3.0).state()
        q = [float(v) for v in st["position"]]
        old = self.twin_sim
        sim = SimCell(start=q, lag=Lag(self.args.dead, self.args.tau), mirror=False)  # the console feeds the twin
        with self.lock:
            self.twin_sim = sim
            self.last_resync = {"wall": time.time(), "why": why, "q": q}
            if self.phase in ("idle", "done", "stopped", "error"):
                self.sync = "IDLE"
        if old is not None:
            old.close()
        self.event("OP", f"resync ({why}): twin SimCell restarted at the target's joints {[round(v, 3) for v in q]}")
        return q

    def motions(self) -> dict:
        mod, why = pick_module()
        picks = []
        if mod is not None:
            picks = [f"pick:{c}" for c in getattr(mod, "CONNECTORS", ["sc_plug"])]
        return {"motions": ["wave", "wiggle"], "picks": picks, "pick_status": why}

    def start_run(self, body: dict) -> dict:
        if self.running():
            return {"ok": False, "error": "a run is already active"}
        motion = body.get("motion", "wave")
        if self.target == "real":
            if not self.targets.real_allowed:
                return {"ok": False, "error": f"real target disabled: {self.targets.real_why}"}
            if body.get("clear") is not True:
                return {"ok": False, "error": "real target: tick 'cell clear, someone at the e-stop' first"}
            if body.get("jam"):
                return {"ok": False, "error": "the injected disagreement is for the sim target only"}
        if body.get("jam") and not motion.startswith(("wave", "wiggle")):
            return {"ok": False, "error": "the injected disagreement is for the wave / wiggle only"}
        speed = float(body.get("speed", 0.05))
        if not 0.01 <= speed <= 0.1:
            return {"ok": False, "error": "speed must be 0.01..0.1 rad/s"}
        self.stop_event.clear()
        with self.lock:
            self.motion = motion
            self.phase = "sync"
            self.sync = "RESYNC"
            self.plan, self.t_plan, self.rehearsal = None, None, []
            self.spark.clear()
            self.latency.clear()
            self.l0 = {}
            self.last_result = None
        opts = {"speed": speed, "jam": bool(body.get("jam")), "target": self.target}
        self.run_thread = threading.Thread(target=self._run, args=(motion, opts), name="run", daemon=True)
        self.run_thread.start()
        self.event("OP", f"run: {motion} on {self.target} (speed {speed} rad/s{', injected disagreement' if opts['jam'] else ''})")
        return {"ok": True}

    def _plan(self, motion: str, q0, speed: float):
        """(traj, gripper events [{"t", "cmd", "width", "force"}], segments [{"name", "t0", "t1"}])."""
        if motion == "wiggle":
            return wiggle_plan(q0, speed)
        if motion == "wave":
            return wave_plan(q0, speed)
        if motion.startswith("pick:"):
            mod, why = pick_module()
            if mod is None:
                raise RuntimeError(why)
            out = mod.plan(motion[5:], list(q0))
            traj, gev = out[0], out[1]
            traj = [(float(t), [float(v) for v in q]) for t, q in traj]
            segs = out[2] if len(out) > 2 and out[2] else [{"name": motion, "t0": 0.0, "t1": traj[-1][0]}]
            segs = [{"name": g["name"], "t0": float(g["t0"]), "t1": float(g["t1"])} for g in segs]
            return traj, [gripper_event(e) for e in (gev or [])], segs
        raise ValueError(f"unknown motion {motion!r}")

    def _gripper(self, cell, ev: dict, where: str) -> None:
        cmd = ev["cmd"]
        if cmd == "gripper_move":
            r = cell.gripper_move(ev["width"], ev["force"])
        elif cmd in ("gripper_open", "gripper_close"):
            r = getattr(cell, cmd)()
        else:
            raise ValueError(f"gripper event {cmd!r}")
        self.event("INFO", f"{where}: {cmd} {ev.get('width', '')} at plan t={ev['t']:.2f} s -> {r}")

    def _play_plan(self, cell, traj, segs, events, monitor, on_state, where: str, arm_l0=None):
        """play() the plan: in one stream when it has no gripper events; else segment by segment (as pick_plan
        prescribes), each gripper event between the segments where the plan holds still. Times passed to monitor and
        on_state are plan times. arm_l0(sub_traj) -> on_start hook: the Jetson watchdog armed per stream, so its clock
        never runs on through a gripper action. Returns (log in plan time, outcome)."""
        if not events:
            return play(cell, traj, monitor=monitor, on_state=on_state, on_start=arm_l0(traj) if arm_l0 else None)
        pending = sorted(events, key=lambda e: e["t"])
        full: list = []
        for g in segs:
            t0, t1 = g["t0"], g["t1"]
            while pending and pending[0]["t"] <= t0 + 1e-6:
                if self.stop_event.is_set():
                    return full, "stopped: operator STOP"
                self._gripper(cell, pending.pop(0), where)
            sub = [(t - t0, q) for t, q in traj if t0 - 1e-9 <= t <= t1 + 1e-9]
            if len(sub) < 2 or sub[-1][0] < 1e-6:
                continue
            if self.stop_event.is_set():
                return full, "stopped: operator STOP"
            log, outcome = play(cell, sub, monitor=lambda t, s, t0=t0: monitor(t + t0, s),
                                on_state=lambda t, s, t0=t0: on_state(t + t0, s),
                                on_start=arm_l0(sub) if arm_l0 else None)
            full += [(t + t0, *rest) for t, *rest in log]
            if outcome != "done":
                return full, f"{outcome} (segment '{g['name']}')"
        for ev in pending:
            self._gripper(cell, ev, where)
        return full, "done"

    def _run(self, motion: str, opts: dict) -> None:
        a = self.args
        target = opts["target"]
        l0 = None
        try:
            # 1 sync: the target's joints -> the twin's SimCell, then the plan from there
            if self.stop_event.is_set():
                raise _Stopped("before sync")
            q0 = self._resync("run start")
            st = self.targets.cell(target, timeout_s=3.0).state()
            if st.get("mode") != "ready":
                raise RuntimeError(f"the arm is not ready (mode {st.get('mode')}): nothing moved")
            with self.lock:
                self.phase = "planning"
            t_plan0 = time.monotonic()
            traj, gevents, segs = self._plan(motion, q0, opts["speed"])
            if self.stop_event.is_set():
                raise _Stopped("after planning")
            plan = {"name": motion, "duration": traj[-1][0], "segments": segs,
                    "events": [{"t": e["t"], "what": f"{e['cmd']} {e.get('width', '')}"} for e in gevents],
                    "points": len(traj), "peak": peak_joint_speed(traj)}
            if opts["jam"]:
                plan["events"].append({"t": a.jam_after, "what": "injected disagreement (J6)"})
            with self.lock:
                self.plan, self.phase, self.sync, self.t_plan = plan, "rehearse", "IDLE", 0.0
            self.event("INFO", f"plan {motion}: {traj[-1][0]:.1f} s, {len(traj)} points, {len(segs)} segments, "
                               f"{len(gevents)} gripper events, peak joint speed {plan['peak']:.3f} rad/s "
                               f"(planned in {time.monotonic() - t_plan0:.1f} s)")

            # 2 rehearse in the twin's SimCell
            sim = self.twin_sim

            def sim_state(t, s):
                with self.lock:
                    self.t_plan = t

            sim_log, outcome = self._play_plan(
                sim, traj, segs, gevents, lambda t, s: "operator STOP" if self.stop_event.is_set() else None,
                sim_state, "rehearsal")
            if outcome != "done":
                raise _Stopped(f"rehearsal {outcome}")
            rehearsal = [(t, q) for t, q, *_ in sim_log]
            err = max(max(abs(x - y) for x, y in zip(q, at(traj, t), strict=True)) for t, q in rehearsal)
            with self.lock:
                self.rehearsal = rehearsal
            if err > a.band:  # the twin itself left the plan: replaying it would replay a failure
                with self.lock:
                    self.phase, self.sync = "stopped", "HARD"
                self.event("HARD", f"rehearsal failed: the twin left the plan by {err * 1000:.1f} mrad "
                                   f"(> {a.band * 1000:.0f}): not replayed, nothing moved on the target")
                return
            self.event("OK", f"rehearsal done: sim tracking error vs plan max {err * 1000:.1f} mrad")
            if self.stop_event.is_set():
                raise _Stopped("after rehearsal")

            # 3 replay on the target, L0 watching
            stream = traj
            if opts["jam"]:  # the stream leaves the plan on J6 (like sim_gateway --inject-mode batch), ramped
                def jam(t, q):
                    d = a.jam_rad * min(1.0, max(0.0, (t - a.jam_after) / a.jam_ramp))
                    return [*q[:5], q[5] + d]
                stream = [(t, jam(t, q)) for t, q in traj]
            arm_l0 = None
            if a.jetson_l0:
                from l0_link import JetsonL0

                l0 = JetsonL0(a.jetson_l0)
                l0_band = a.jetson_band if a.jetson_band is not None else a.band

                def arm_l0(sub):
                    """Arm the watchdog with this stream's plan (refuses to start without its ack: nothing moves)."""
                    with self.lock:
                        self.jetson["state"] = "arming"
                    plan_sub = sub if sub is not stream else traj  # the watchdog checks against the PLAN
                    ack = l0.arm(plan_sub, l0_band, a.dead + a.tau)
                    with self.lock:
                        self.jetson["state"] = f"armed ({ack.get('points')} points)"
                    self.event("OK", f"Jetson L0 armed at {a.jetson_l0}: {ack}")

                    def on_start(b):
                        l0.on_start(b)
                        with self.lock:
                            self.jetson["state"] = "watching"
                    return on_start
            cell = TimedCell(self.targets.cell(target, timeout_s=5.0, connect_s=0.4), self.latency.append)  # a lost SYN: retried (play)
            band_check = joint_band_monitor(traj, a.band)
            with self.lock:
                self.phase, self.t_plan, self.sync = "replay", 0.0, "AGREE"
            prev = {"sync": "AGREE", "worst": 0.0}

            def on_state(t, s):
                q = s["position"]
                e_r = max(abs(x - y) for x, y in zip(q, interp(rehearsal, t), strict=True))
                e_p = max(abs(x - y) for x, y in zip(q, at(traj, t), strict=True))
                sync = "AGREE" if t < a.grace or e_r < a.soft else ("SOFT" if e_r < a.band else "HARD")
                with self.lock:
                    self.t_plan = t
                    self.spark.append((t, e_r, e_p))
                    self.l0 = {"err_rehearsal": e_r, "err_plan": e_p, "age_s": s.get("age_s"), "mode": s.get("mode"),
                               "batches": cell.batches}
                    self.target_state = {"ok": True, "position": q, "velocity": s.get("velocity"),
                                         "mode": s.get("mode"), "age_s": s.get("age_s"), "moving": s.get("moving"),
                                         "latency_ms": self.latency[-1] if self.latency else None, "read": time.time()}
                    if self.sync != "STOPPED":
                        self.sync = sync
                prev["worst"] = max(prev["worst"], e_r)
                if sync != prev["sync"]:
                    self.event(sync if sync != "AGREE" else "OK",
                               f"sim vs real {sync}: joint error vs rehearsal {e_r * 1000:.1f} mrad at t={t:.2f} s")
                    prev["sync"] = sync

            def monitor(t, s):
                if self.stop_event.is_set():
                    return "operator STOP"
                why = band_check(t, s)
                if why:
                    return f"L0 vs plan: {why}"
                if t >= a.grace and self.l0.get("err_rehearsal", 0.0) > a.band:
                    return f"L0 sim vs real: {self.l0['err_rehearsal']:.3f} rad > {a.band} rad at t={t:.2f} s"
                return None

            try:
                log, outcome = self._play_plan(cell, stream, segs, gevents, monitor, on_state, "replay", arm_l0)
            finally:
                if l0:
                    try:
                        l0.disarm()
                        with self.lock:
                            self.jetson["state"] = "disarmed"
                    except Exception as e:  # noqa: BLE001
                        with self.lock:
                            self.jetson["state"] = f"disarm failed: {e}"
                        self.event("ERR", f"Jetson L0 disarm: {e}")
            raw = max((max(abs(x - y) for x, y in zip(q, at(traj, t), strict=True)) for t, q, *_ in log), default=0)
            result = {"outcome": outcome, "err_plan_max": raw, "err_rehearsal_max": prev["worst"],
                      "batches": cell.batches}
            with self.lock:
                self.last_result = result
                if outcome == "done":
                    self.phase = "done"
                else:
                    self.phase, self.sync = "stopped", ("STOPPED" if "operator" in outcome else "HARD")
            self.event("OK" if outcome == "done" else "HARD" if "L0" in outcome else "STOP",
                       f"replay {outcome}; joint error vs plan max {raw * 1000:.1f} mrad, vs rehearsal "
                       f"{prev['worst'] * 1000:.1f} mrad, {cell.batches} batches")
            if outcome != "done" and "operator" not in outcome:  # a hard breach: make sure the arm stopped
                try:
                    self.targets.cell(target, timeout_s=2.0).stop()
                except Exception:  # noqa: BLE001
                    pass
        except _Stopped as e:
            with self.lock:
                self.phase, self.sync = "stopped", "STOPPED"
            self.event("STOP", f"run ended: {e}")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            with self.lock:
                self.phase = "error"
            self.event("ERR", f"run failed: {type(e).__name__}: {e}")
            try:  # anything unexpected: the arm stops
                self.targets.cell(target, timeout_s=2.0).stop()
            except Exception:  # noqa: BLE001
                pass
        finally:
            self.run_end_mono = time.monotonic()

    # -------- status
    def _twin_q(self):
        """What the twin shows as the leader: the rehearsal at the replay's time, else the twin SimCell's joints."""
        if self.phase == "replay" and self.rehearsal and self.t_plan is not None:
            return [round(v, 4) for v in interp(self.rehearsal, self.t_plan)]
        if self.twin_sim is None:
            return None
        return [round(v, 4) for v in self.twin_sim.gateway.arm.sample.position]

    def status(self) -> dict:
        def p50(d):
            v = sorted(d)
            return v[len(v) // 2] if v else None

        with self.lock:
            spark = [s for s in self.spark if self.t_plan is None or s[0] >= self.t_plan - 6.0]
            ts = dict(self.target_state)
            vel = ts.get("velocity") or []
            return {
                "now": time.time(),
                "target": self.target,
                "target_desc": self.targets.describe(self.target),
                "real_allowed": self.targets.real_allowed,
                "real_why": self.targets.real_why,
                "phase": self.phase,
                "running": self.running(),
                "sync": self.sync,
                "motion": self.motion,
                "plan": self.plan,
                "t_plan": self.t_plan,
                "l0": {**self.l0, "latency_p50_ms": p50(self.latency), "latency_max_ms": max(self.latency, default=None)},
                "poll": {"latency_p50_ms": p50(self.poll_latency)},
                "bands": {"soft": self.args.soft, "hard": self.args.band, "grace": self.args.grace},
                "spark": [[round(t, 3), round(r, 5), round(p, 5)] for t, r, p in spark[-300:]],
                "target_state": {**ts, "speed_max": max((abs(v) for v in vel), default=None)},
                "twin_sim": self._twin_q(),
                "twin": self.twin,
                "jetson": self.jetson,
                "last_resync": self.last_resync,
                "last_stop": self.last_stop,
                "last_result": self.last_result,
                "events": list(self.events)[:60],
            }


class _Stopped(Exception):
    pass


# ---------------------------------------------------------------- HTTP
def make_handler(console: Console, args):
    page = HERE / "static"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return {}

        def do_POST(self):
            path = self.path.split("?")[0]
            if path == "/api/stop":  # first, before reading anything else
                out = console.stop(self.headers.get("X-Stop-Source", "http"))
                self._body()
                return self._json(out)
            body = self._body()
            if path == "/api/run":
                return self._json(console.start_run(body))
            if path == "/api/resync":
                return self._json(console.resync("operator"))
            if path == "/api/target":
                return self._json(console.set_target(body.get("target", "")))
            return self._json({"ok": False, "error": "unknown"}, 404)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._file(page / "index.html", "text/html; charset=utf-8")
            if path == "/api/status":
                return self._json(console.status())
            if path == "/api/motions":
                return self._json(console.motions())
            if path == "/api/events":
                return self._sse()
            if path == "/twin/stream":
                return self._proxy_stream()
            if path == "/twin/frame.jpg":
                return self._proxy_once("/frame.jpg")
            if path == "/api/cam1.jpg":
                return self._cam1()
            self.send_error(404)

        def _file(self, p: Path, ctype: str):
            body = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while True:
                    self.wfile.write(b"data: " + json.dumps(console.status()).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _proxy_once(self, upath: str):
            try:
                with urllib.request.urlopen(args.twin_http + upath, timeout=1.0) as r:
                    body = r.read()
            except Exception:  # noqa: BLE001
                return self.send_error(503, "twin offline")
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _proxy_stream(self):
            try:
                up = urllib.request.urlopen(args.twin_http + "/stream", timeout=5.0)
            except Exception:  # noqa: BLE001
                return self.send_error(503, "twin offline")
            self.send_response(200)
            self.send_header("Content-Type", up.headers.get("Content-Type", "multipart/x-mixed-replace; boundary=frame"))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while True:
                    chunk = up.read1(65536) if hasattr(up, "read1") else up.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            except Exception:  # noqa: BLE001
                pass
            finally:
                up.close()

        def _cam1(self):
            try:
                jpeg = console.targets.cell(console.target, timeout_s=2.0).image("cam1")
            except Exception as e:  # noqa: BLE001
                return self.send_error(503, f"cam1: {e}"[:200])
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--gateway-port", type=int, default=15560, help="sim_gateway.py's port on 127.0.0.1")
    ap.add_argument("--twin-http", default="http://127.0.0.1:8080", help="the Isaac twin's MJPEG server")
    ap.add_argument("--allow-real", action="store_true", help="offer the real target (also needs CELL_TOKEN)")
    ap.add_argument("--jetson-l0", metavar="HOST[:PORT]", help="arm the L0 watchdog there before every replay")
    ap.add_argument("--jetson-band", type=float, help="rad, the watchdog's band (default: --band)")
    ap.add_argument("--band", type=float, default=0.05, help="rad: HARD, L0 stops (vs plan and vs rehearsal)")
    ap.add_argument("--soft", type=float, default=0.02, help="rad: SOFT from here (vs rehearsal)")
    ap.add_argument("--grace", type=float, default=0.3, help="s after start before the bands count")
    ap.add_argument("--dead", type=float, default=0.05, help="s, SimCell's dead time")
    ap.add_argument("--tau", type=float, default=0.05, help="s, SimCell's lag")
    ap.add_argument("--jam-after", type=float, default=4.0, help="s: injected disagreement starts (sim only)")
    ap.add_argument("--jam-rad", type=float, default=0.12, help="rad: injected J6 offset at full ramp")
    ap.add_argument("--jam-ramp", type=float, default=2.0, help="s: ramp of the injected offset")
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        print(f"WARNING: serving on {args.host}: anyone on that network can press Run", flush=True)

    console = Console(args)
    console.start_threads()
    try:
        console._resync("server start")
    except Exception as e:  # noqa: BLE001
        console.event("ERR", f"first resync failed (sim gateway running on {args.gateway_port}?): {e}")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(console, args))
    srv.daemon_threads = True
    print(f"twin console on http://{args.host}:{args.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            console.stop("server exit")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
