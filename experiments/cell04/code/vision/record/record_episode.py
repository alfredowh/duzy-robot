#!/usr/bin/env python3
"""Own episode recorder for VLA / ACT training data (KIT-ADR-010 amendment 3).

The organisers' episode recorder needs a GCS team key we do not have, so this records an episode ourselves:
  * cam1 and cam2 from BB's Jetson stream (MJPEG, http://127.0.0.1:8091/cam1.mjpg, /cam2.mjpg), NOT through the cell gateway.
    The gateway serialises grabs and a grab during motion made the arm stutter: this module never calls image() (the cell is wrapped
    in a read-only proxy that only lets state() and gripper_state() through).
  * robot state (position, velocity, target_position, tcp_pose, mode, moving) and gripper (width, grip_detected) from the cell, read-only.
One reader thread per camera keeps the latest frame and its arrival time; one poller thread each for state and gripper (separate cell
connections, because one state() plus one gripper_state() call take about 110 ms together, more than a 10 Hz tick). A sampler writes one tick
every 1/rate s from the latest of each source.

    with EpisodeRecorder(task="c02 pull the SFP plug out of its holder") as rec:
        ...                      # the arm does its thing
        rec.set_outcome("success", 1.0)
    # or:  record_episode.py record --task "..." [--duration S | until SIGTERM] [--outcome-file F]
    #      record_episode.py export --episodes <local-only/episodes_own> --out <intermediate> [--size 224] [--max-age-ms N]

EPISODE FOLDER  local-only/episodes_own/<YYYYmmdd-HHMMSS>-<task-slug>/   (of the MAIN checkout, resolved via the git common dir)
  meta.json      episode, task, task_norm, outcome, score, fps (tick rate), achieved_fps, joint_names, n_steps, cameras, size (null = native), source
                 (recorder facts: camera frame rates, frame ages, stale counts, stream stats before and after)
  steps.npz      the keys of act/episodes_to_lerobot.py's intermediate: t (N,) s, joints (N,6) rad, tcp_pose (N,7), width (N,) m,
                 action (N,7) = next tick's joints + next tick's gripper width (the final tick is dropped, so the last action is real);
                 plus extras: velocity (N,6), target_position (N,6), moving, grip_detected, mode, wall (epoch s), cam1_age_ms, cam2_age_ms,
                 state_age_ms, stale (N,) bool = a camera frame older than --max-age-ms (default 200)
  cam1/NNNNNN.jpg, cam2/NNNNNN.jpg   one JPEG per step (the latest frame at that tick, repeated while no newer one arrived), native size, quality 90
The stream may deliver far fewer than 10 frames/s: ticks keep the last frame and are FLAGGED stale (never silently dropped); `export` can drop them.
The episode folder is NOT yet a LeRobot input: images are native size. `export` writes the intermediate (index.json + resized squeezed JPEGs,
exactly the output of `episodes_to_lerobot.py extract`), which vla/prepare_dataset.py and `episodes_to_lerobot.py lerobot` consume unchanged.
"""
from __future__ import annotations

import argparse
import datetime
import http.client
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
sys.path.append(str(HERE.parent))  # code/vision, appended (no shadowing)
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim; sim episodes go to episodes_own-sim, source "sim")

DEFAULT_STREAM = backend.stream_url()
DEFAULT_TASK = "c02 pull the SFP plug out of its holder"
CAMERAS = ("cam1", "cam2")
JPEG_QUALITY = 90
N_JOINTS = 6
TASK_RUN_SUFFIX = re.compile(r",?\s*run\s+\d+\s*$", re.I)


def norm_task(task):
    return TASK_RUN_SUFFIX.sub("", task or "").strip() or "c02 cable insertion"


def slug(text, n=40):
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:n].strip("-") or "episode"


def episodes_root():
    """local-only/episodes_own of the MAIN checkout (same resolution as capture_frames_state.datasets_root), so data survives a worktree."""
    try:
        common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        root = pathlib.Path(common).parent / "TASK-realization"
        if root.is_dir():
            return root / "local-only" / ("episodes_own" + backend.state_dir_suffix())
    except (OSError, subprocess.CalledProcessError):
        pass
    return TASK / "local-only" / ("episodes_own" + backend.state_dir_suffix())


# ---------------------------------------------------------------- read-only cell
class ReadOnlyCell:
    """only state() and gripper_state() pass: no image(), no motion, no gripper command can leave this recorder"""
    ALLOWED = ("state", "gripper_state")

    def __init__(self, cell):
        object.__setattr__(self, "_cell", cell)

    def __getattr__(self, name):
        if name not in self.ALLOWED:
            raise PermissionError(f"record_episode is read-only: {name}() is not allowed")
        return getattr(self._cell, name)


def default_cell_factory(host=None, token=None, port=5560):
    sys.path.insert(0, str(TASK / "code" / "cell" / "forgisx-cell-api"))
    from cell_api import Cell
    if backend.is_sim():  # the SimCell: its own host, port and token (never the real cell's)
        ep = backend.endpoint()
        return lambda: Cell(ep["host"], ep["token"], port=ep["port"], timeout_s=3.0)
    host = host or os.environ.get("CELL_HOST", "192.168.252.29")
    token = token or os.environ.get("CELL_TOKEN")
    if not token:
        raise RuntimeError("CELL_TOKEN is not set (set -a; . ~/.config/forgis/cell.env; set +a)")
    return lambda: Cell(host, token, port=port, timeout_s=3.0)


# ---------------------------------------------------------------- sources
def encode_jpeg(data, quality=JPEG_QUALITY):
    """re-encode a stream JPEG at the given quality, native size; the original bytes when opencv is not there"""
    try:
        import cv2
    except ImportError:
        return data
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


def read_mjpeg_frame(f):
    """next JPEG of a multipart/x-mixed-replace stream (--frame / Content-Type / Content-Length / blank line / bytes); None at the end"""
    n = None
    while True:
        line = f.readline()
        if not line:
            return None
        s = line.strip()
        if s.lower().startswith(b"content-length:"):
            n = int(s.split(b":", 1)[1])
        elif not s and n is not None:
            data = f.read(n)
            return data if len(data) == n else None


class MjpegReader(threading.Thread):
    """keeps the latest frame (re-encoded at JPEG q90) and its arrival time; reconnects on any error"""

    def __init__(self, url, name, quality=JPEG_QUALITY, timeout=10.0, clock=time.monotonic):
        super().__init__(daemon=True, name=f"mjpeg-{name}")
        self.url, self.cam, self.quality, self.timeout, self.clock = url, name, quality, timeout, clock
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.latest = None            # (jpeg bytes, arrival (clock), seq)
        self.seq = 0
        self.arrivals = []            # clock times of every frame
        self.reconnects = 0
        self.last_error = None

    def run(self):
        while not self.stop_ev.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=self.timeout) as resp:
                    while not self.stop_ev.is_set():
                        data = read_mjpeg_frame(resp)
                        if data is None:
                            break
                        t = self.clock()
                        jpg = encode_jpeg(data, self.quality)
                        if jpg is None:
                            continue
                        with self.lock:
                            self.seq += 1
                            self.latest = (jpg, t, self.seq)
                            self.arrivals.append(t)
            except (OSError, http.client.HTTPException, ValueError) as e:
                self.last_error = f"{type(e).__name__}: {e}"
            if not self.stop_ev.is_set():
                self.reconnects += 1
                self.stop_ev.wait(1.0)

    def get(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.stop_ev.set()


class Poller(threading.Thread):
    """calls fn() at about `rate` Hz on its own cell connection; keeps the latest result and its arrival time"""

    def __init__(self, name, fn, rate, clock=time.monotonic, sleep=time.sleep):
        super().__init__(daemon=True, name=f"poll-{name}")
        self.fn, self.period, self.clock, self.sleep = fn, 1.0 / rate, clock, sleep
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.latest = None            # (value, arrival (clock), wall)
        self.arrivals = []
        self.errors = 0
        self.last_error = None

    def run(self):
        nxt = self.clock()
        while not self.stop_ev.is_set():
            try:
                v = self.fn()
                t = self.clock()
                with self.lock:
                    self.latest = (v, t, time.time())
                    self.arrivals.append(t)
            except Exception as e:  # noqa: BLE001 - a read error must not end the recording, it shows as an old state
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"
            nxt += self.period
            wait = nxt - self.clock()
            if wait > 0:
                self.stop_ev.wait(wait)
            else:
                nxt = self.clock()

    def get(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.stop_ev.set()


def rate_stats(arrivals, t0, t1):
    """frames/s over [t0, t1] from arrival times (clock seconds)"""
    a = [x for x in arrivals if t0 <= x <= t1]
    return round(len(a) / (t1 - t0), 3) if t1 > t0 else 0.0


# ---------------------------------------------------------------- the recorder
class EpisodeRecorder:
    def __init__(self, task=DEFAULT_TASK, root=None, stream=DEFAULT_STREAM, cell_factory=None, rate=10.0, max_age_ms=200.0, quality=JPEG_QUALITY,
                 cameras=CAMERAS, start_timeout=8.0, clock=time.monotonic, log=print, now=None):
        self.task, self.rate, self.max_age_ms, self.cameras, self.clock, self.log = task, float(rate), float(max_age_ms), tuple(cameras), clock, log
        self.stream, self.quality, self.start_timeout = stream.rstrip("/"), quality, start_timeout
        self.cell_factory = cell_factory or default_cell_factory()
        stamp = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
        self.dir = pathlib.Path(root or episodes_root()) / f"{stamp}-{slug(task)}"
        self.outcome, self.score = None, None
        self.readers, self.pollers, self.ticks = {}, {}, []
        self._sampler, self._stop = None, threading.Event()
        self.started = self.finished = None
        self.stream_before = self.stream_after = None
        self.summary = None

    # --- outcome
    def set_outcome(self, outcome, score=None):
        if outcome not in ("success", "failure"):
            raise ValueError("outcome is 'success' or 'failure'")
        self.outcome = outcome
        self.score = (1.0 if outcome == "success" else 0.0) if score is None else float(score)

    def _stream_stats(self):
        try:
            with urllib.request.urlopen(self.stream + "/stats.json", timeout=3) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001 - optional information
            return None

    # --- start / stop
    def start(self):
        self.dir.mkdir(parents=True, exist_ok=False)
        for c in self.cameras:
            (self.dir / c).mkdir()
        self.stream_before = self._stream_stats()
        for c in self.cameras:
            r = MjpegReader(f"{self.stream}/{c}.mjpg", c, self.quality, clock=self.clock)
            self.readers[c] = r
        cs, cg = ReadOnlyCell(self.cell_factory()), ReadOnlyCell(self.cell_factory())
        self.pollers["state"] = Poller("state", cs.state, self.rate, self.clock)
        self.pollers["gripper"] = Poller("gripper", cg.gripper_state, self.rate, self.clock)
        for t in (*self.readers.values(), *self.pollers.values()):
            t.start()
        t0 = self.clock()
        while self.clock() - t0 < self.start_timeout:
            if all(r.get() for r in self.readers.values()) and all(p.get() for p in self.pollers.values()):
                break
            time.sleep(0.02)
        else:
            missing = [n for n, s in {**self.readers, **self.pollers}.items() if not s.get()]
            self._halt()
            raise RuntimeError(f"no first data from {missing} within {self.start_timeout:g} s "
                               f"({ {n: getattr(s, 'last_error', None) for n, s in {**self.readers, **self.pollers}.items()} })")
        self.started, self.wall0 = self.clock(), time.time()
        self._sampler = threading.Thread(target=self._sample, daemon=True, name="sampler")
        self._sampler.start()
        self.log(f"recording {self.dir.name} at {self.rate:g} Hz")
        return self

    def _sample(self):
        period, k = 1.0 / self.rate, 0
        nxt = self.clock()
        overruns = 0
        self.overruns = 0
        while not self._stop.is_set():
            now = self.clock()
            st, gr = self.pollers["state"].get(), self.pollers["gripper"].get()
            row = {"t": now - self.started, "wall": time.time(), "state": st[0], "state_age_ms": (now - st[1]) * 1e3,
                   "gripper": gr[0], "gripper_age_ms": (now - gr[1]) * 1e3, "cams": {}}
            for c, r in self.readers.items():
                fr = r.get()
                jpg, arr, seq = fr
                row["cams"][c] = {"age_ms": (now - arr) * 1e3, "seq": seq}
                (self.dir / c / f"{k:06d}.jpg").write_bytes(jpg)
            row["stale"] = any(v["age_ms"] > self.max_age_ms for v in row["cams"].values())
            self.ticks.append(row)
            k += 1
            nxt += period
            wait = nxt - self.clock()
            if wait > 0:
                self._stop.wait(wait)
            else:
                overruns += 1
                self.overruns = overruns
                nxt = self.clock()

    def _halt(self):
        for t in (*self.readers.values(), *self.pollers.values()):
            t.stop()

    def stop(self, outcome=None, score=None):
        if outcome:
            self.set_outcome(outcome, score)
        self._stop.set()
        if self._sampler:
            self._sampler.join(timeout=5)
        self.finished = self.clock()
        self.stream_after = self._stream_stats()
        self._halt()
        self.summary = self._write()
        return self.summary

    def __enter__(self):
        return self.start()

    def __exit__(self, et, ev, tb):
        if self.outcome is None:
            self.set_outcome("failure" if et else "success")
        self.stop()
        return False

    # --- writing
    def _write(self):
        ticks = self.ticks
        if ticks:                       # the final tick is dropped: every kept step has a real next-joints action
            for c in self.cameras:
                p = self.dir / c / f"{len(ticks) - 1:06d}.jpg"
                if p.exists():
                    p.unlink()
        ticks = ticks[:-1]
        n = len(ticks)
        s = lambda key: np.array([t["state"][key] for t in ticks], dtype=np.float64).reshape(n, -1)  # noqa: E731
        joints = s("position")[:, :N_JOINTS].astype(np.float32) if n else np.zeros((0, N_JOINTS), np.float32)
        width = np.array([t["gripper"]["width"] for t in ticks], dtype=np.float32)
        nxt_j = np.vstack([joints[1:], joints[-1:]]) if n else joints
        nxt_w = np.concatenate([width[1:], width[-1:]])
        # the dropped final tick supplies the real next joints / width of the last kept step
        if self.ticks and n:
            last = self.ticks[-1]
            nxt_j[-1] = np.array(last["state"]["position"][:N_JOINTS], np.float32)
            nxt_w[-1] = np.float32(last["gripper"]["width"])
        action = np.column_stack([nxt_j, nxt_w]).astype(np.float32) if n else np.zeros((0, N_JOINTS + 1), np.float32)
        age = lambda c: np.array([t["cams"][c]["age_ms"] for t in ticks], dtype=np.float32)  # noqa: E731
        extras = {f"{c}_age_ms": age(c) for c in self.cameras}
        np.savez(self.dir / "steps.npz", t=np.array([t["t"] for t in ticks], np.float64), joints=joints,
                 tcp_pose=s("tcp_pose").astype(np.float32), width=width, action=action,
                 velocity=s("velocity").astype(np.float32), target_position=s("target_position").astype(np.float32),
                 moving=np.array([bool(t["state"].get("moving")) for t in ticks]), grip_detected=np.array([bool(t["gripper"].get("grip_detected")) for t in ticks]),
                 mode=np.array([str(t["state"].get("mode")) for t in ticks]), wall=np.array([t["wall"] for t in ticks], np.float64),
                 state_age_ms=np.array([t["state_age_ms"] for t in ticks], np.float32), stale=np.array([t["stale"] for t in ticks], bool), **extras)
        dur = (self.finished - self.started) if self.started else 0.0
        t0, t1 = self.started, self.finished
        stale_n = int(sum(t["stale"] for t in ticks))
        facts = {"tick_hz_target": self.rate, "duration_s": round(dur, 3), "ticks_written": n, "overruns": getattr(self, "overruns", 0),
                 "max_age_ms": self.max_age_ms, "stale_ticks": stale_n,
                 "stale_share": round(stale_n / n, 3) if n else None,
                 "cam_frames_per_s": {c: rate_stats(r.arrivals, t0, t1) for c, r in self.readers.items()},
                 "cam_reconnects": {c: r.reconnects for c, r in self.readers.items()},
                 "state_per_s": rate_stats(self.pollers["state"].arrivals, t0, t1), "gripper_per_s": rate_stats(self.pollers["gripper"].arrivals, t0, t1),
                 "state_errors": self.pollers["state"].errors, "gripper_errors": self.pollers["gripper"].errors,
                 "frame_age_ms": {c: _pct(age(c)) for c in self.cameras} if n else {},
                 "stream_stats_before": self.stream_before, "stream_stats_after": self.stream_after, "image_source": self.stream}
        t_arr = np.array([t["t"] for t in ticks])
        achieved = round(float(1.0 / np.median(np.diff(t_arr))), 3) if n > 1 else None
        meta = {"episode": self.dir.name, "task": self.task, "task_norm": norm_task(self.task), "outcome": self.outcome, "score": self.score,
                "fps": self.rate, "achieved_fps": achieved, "joint_names": (self.ticks[0]["state"].get("joint_names") if self.ticks else None),
                "n_steps": n, "cameras": list(self.cameras), "size": None, "image_quality": self.quality, "freedrive_share": None,
                "started_wall": getattr(self, "wall0", None), "source": {"recorder": "code/vision/record/record_episode.py", "backend": backend.name(), "origin": backend.source(), **facts}}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
        self.log(f"episode {self.dir.name}: {n} steps, outcome {self.outcome}, stale {stale_n}, cam fps {facts['cam_frames_per_s']}, state {facts['state_per_s']} Hz")
        return meta


def _pct(a):
    a = np.asarray(a, float)
    return {"median": round(float(np.median(a)), 1), "p95": round(float(np.percentile(a, 95)), 1), "max": round(float(a.max()), 1)}


# ---------------------------------------------------------------- export to the intermediate
def export_intermediate(episodes, out, outcomes=("success",), size=224, max_age_ms=None, min_steps=2, log=print):
    """episodes_own folder -> the intermediate of episodes_to_lerobot.py extract (index.json, <episode>/meta.json, steps.npz, cam1/, cam2/).
    Images are resized and squeezed to size x size with the same function as `extract`. max_age_ms: drop the steps whose camera frame is older
    (None keeps every step; stale ones stay flagged; the action of a kept step stays the recorded next tick's joints). Nothing in --episodes is changed."""
    import cv2
    episodes, out = pathlib.Path(episodes), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kept, skipped = [], []
    for d in sorted(p for p in episodes.iterdir() if p.is_dir() and (p / "meta.json").is_file()):
        meta = json.loads((d / "meta.json").read_text())
        oc = meta.get("outcome")
        if "any" not in outcomes and oc not in outcomes:
            skipped.append({"episode": d.name, "reason": f"outcome {oc!r} not in {sorted(outcomes)}"})
            continue
        z = np.load(d / "steps.npz")
        n = int(meta["n_steps"])
        keep = np.ones(n, bool)
        if max_age_ms is not None:
            for c in meta["cameras"]:
                keep &= z[f"{c}_age_ms"] <= max_age_ms
        idx = np.flatnonzero(keep)
        if len(idx) < min_steps:
            skipped.append({"episode": d.name, "reason": f"{len(idx)} usable step(s) after the age filter {max_age_ms}"})
            continue
        e = out / d.name
        e.mkdir(exist_ok=True)
        for c in meta["cameras"]:
            (e / c).mkdir(exist_ok=True)
            for j, k in enumerate(idx):
                img = cv2.imread(str(d / c / f"{int(k):06d}.jpg"))
                ok, buf = cv2.imencode(".jpg", cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
                (e / c / f"{j:06d}.jpg").write_bytes(buf.tobytes())
        cut = {k: z[k][idx] for k in z.files}
        np.savez(e / "steps.npz", **cut)
        m2 = {**meta, "n_steps": int(len(idx)), "size": size, "export": {"max_age_ms": max_age_ms, "dropped_steps": int(n - len(idx))}}
        (e / "meta.json").write_text(json.dumps(m2, indent=1, default=str) + "\n")
        kept.append({"episode": d.name, "n_steps": m2["n_steps"], "outcome": oc, "task_norm": meta["task_norm"],
                     "source": (meta.get("source") or {}).get("origin", "real")})
        log(f"exported {d.name}: {m2['n_steps']} of {n} steps")
    (out / "index.json").write_text(json.dumps({"kept": kept, "skipped": skipped, "filters": {"outcomes": list(outcomes), "min_score": None,
                                                "cameras": list(CAMERAS), "size": size, "max_age_ms": max_age_ms}}, indent=1) + "\n")
    log(f"{len(kept)} episode(s) exported, {len(skipped)} skipped -> {out}")
    return kept, skipped


# ---------------------------------------------------------------- CLI
def read_outcome_file(path):
    """'success' | 'failure' [score] on the first line; None when absent"""
    try:
        parts = pathlib.Path(path).read_text().split()
    except OSError:
        return None
    if parts and parts[0] in ("success", "failure"):
        return parts[0], (float(parts[1]) if len(parts) > 1 else None)
    return None


def cmd_record(a):
    rec = EpisodeRecorder(a.task, root=a.root, stream=a.stream, rate=a.rate, max_age_ms=a.max_age_ms)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    rec.start()
    print(f"EPISODE {rec.dir}", flush=True)
    done.wait(a.duration)
    oc = read_outcome_file(a.outcome_file) if a.outcome_file else None
    if oc is None and a.outcome:
        oc = (a.outcome, None)
    if oc is None:
        oc = ("failure", 0.0)
        print("no outcome given: recorded as failure", file=sys.stderr)
    meta = rec.stop(*oc)
    print(json.dumps({"episode": str(rec.dir), "n_steps": meta["n_steps"], "outcome": meta["outcome"], "stale": meta["source"]["stale_ticks"]}))
    return 0


def cmd_export(a):
    kept, _ = export_intermediate(a.episodes or episodes_root(), a.out, a.outcomes, a.size, a.max_age_ms)
    return 0 if kept else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record", help="record one episode until --duration or SIGTERM / Ctrl-C")
    p.add_argument("--task", default=DEFAULT_TASK)
    p.add_argument("--duration", type=float, default=None, help="seconds; default: until SIGTERM")
    p.add_argument("--outcome", choices=("success", "failure"), default=None)
    p.add_argument("--outcome-file", default=None, help="read 'success|failure [score]' from this file at stop (the caller writes it before SIGTERM)")
    p.add_argument("--root", default=None, help="episodes folder (default: local-only/episodes_own of the main checkout)")
    p.add_argument("--stream", default=DEFAULT_STREAM)
    p.add_argument("--rate", type=float, default=10.0)
    p.add_argument("--max-age-ms", type=float, default=200.0)
    p = sub.add_parser("export", help="episodes_own -> the intermediate of episodes_to_lerobot.py (input of prepare_dataset.py)")
    p.add_argument("--episodes", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--outcomes", nargs="+", default=["success"])
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--max-age-ms", type=float, default=None, help="drop steps whose camera frame is older (default: keep all, stale stays flagged)")
    a = ap.parse_args(argv)
    try:
        return cmd_record(a) if a.cmd == "record" else cmd_export(a)
    except RuntimeError as e:
        print(f"record_episode: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
