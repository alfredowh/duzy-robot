"""Shared helpers of teach_record.py and replay.py: self-contained run folders (KIT-ADR-004, owner order 2026-12-12).

A run folder holds: code/ (a copy of the exact scripts used + VERSION.txt), frames/ (still pairs from both cameras),
the data files, README.md and, written last, manifest.json (every file with size and sha256).
"""
from __future__ import annotations

import datetime
import getpass
import hashlib
import json
import pathlib
import queue
import shutil
import subprocess
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
CODE_FILES = ["teach_record.py", "replay.py", "run_record.py", "joint_jog_log.py"]  # the scripts and the helpers they import
CAMERAS = ("cam1", "cam2")
FRAME_DRAIN_S = 90.0  # how long the end waits for the image worker (an image takes 3-4 s per camera)


def iso_ms(wall):
    """Wall-clock epoch seconds -> local ISO 8601 with milliseconds."""
    return datetime.datetime.fromtimestamp(wall).astimezone().isoformat(timespec="milliseconds")


def operator():
    try:
        return getpass.getuser()
    except Exception:
        return "unknown"


def cell_api_version():
    try:
        import importlib.metadata as md

        return md.version("cell_api")
    except Exception:
        try:
            import cell_api

            return getattr(cell_api, "__version__", "unknown")
        except Exception:
            return "unknown"


def _git(args):
    try:
        return subprocess.run(["git", "-C", str(HERE)] + args, capture_output=True, text=True, timeout=15, check=True).stdout
    except Exception:
        return ""


def copy_code(run_dir, files=CODE_FILES):
    """code/<files> + code/VERSION.txt (git sha, `git status --porcelain` of those files, dirty flag, cell_api version)."""
    code = pathlib.Path(run_dir) / "code"
    code.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in files:
        src = HERE / f
        if src.exists():
            shutil.copy2(src, code / f)
            copied.append(f)
    sha = _git(["rev-parse", "HEAD"]).strip() or "unknown"
    porcelain = _git(["status", "--porcelain", "--"] + copied).strip()
    text = (f"git_sha: {sha}\ndirty: {'yes' if porcelain else 'no'}\ncell_api: {cell_api_version()}\n"
            f"files: {', '.join(copied)}\ngit status --porcelain (those files):\n{porcelain or '(clean)'}\n")
    (code / "VERSION.txt").write_text(text)
    return {"git_sha": sha, "dirty": bool(porcelain), "files": copied}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(run_dir):
    """manifest.json: every file of the run folder (except itself) with size and sha256. Call it LAST."""
    run_dir = pathlib.Path(run_dir)
    entries = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            entries.append({"file": p.relative_to(run_dir).as_posix(), "bytes": p.stat().st_size, "sha256": sha256_of(p)})
    (run_dir / "manifest.json").write_text(json.dumps({"run": run_dir.name, "written": iso_ms(time.time()), "files": entries}, indent=2) + "\n")
    return entries


class FrameGrabber:
    """Still pairs from both cameras, grabbed in a worker thread: image() takes 3-4 s per camera over Wi-Fi, so the caller
    only queues a request (with the moment it was made) and never waits. frames/<NN>_<label>_t<ms>ms_<cam>.jpg"""

    def __init__(self, cell, run_dir, t0_mono, cameras=CAMERAS, log=print):
        self.cell, self.dir, self.t0, self.cameras, self.log = cell, pathlib.Path(run_dir) / "frames", t0_mono, cameras, log
        self.sets = []  # one dict per request, filled by the worker (same objects the items point to by "seq")
        self._q = queue.Queue()
        self._seq = 0
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._work, daemon=True)
        self._th.start()

    def request(self, label):
        """Queue a pair NOW (the time index is taken here). Returns the set dict (its "files" fill in later)."""
        t, wall = time.monotonic() - self.t0, time.time()
        with self._lock:
            self._seq += 1
            fs = {"seq": self._seq, "label": label, "t_s": t, "wall_iso": iso_ms(wall), "files": {}, "errors": {}}
            self.sets.append(fs)
        self._q.put(fs)
        return fs

    def pending(self):
        return self._q.qsize()

    def _work(self):
        while True:
            fs = self._q.get()
            if fs is None:
                self._q.task_done()
                return
            self.dir.mkdir(parents=True, exist_ok=True)
            for cam in self.cameras:
                name = f"{fs['seq']:02d}_{fs['label']}_t{int(fs['t_s'] * 1000):07d}ms_{cam}.jpg"
                try:
                    data = self.cell.image(cam)
                    (self.dir / name).write_bytes(data)
                    fs["files"][cam] = f"frames/{name}"
                except Exception as e:
                    fs["errors"][cam] = str(e)
                    self.log(f"frame {cam} failed: {e}")
            fs["saved_wall_iso"] = iso_ms(time.time())
            fs["saved_t_s"] = time.monotonic() - self.t0
            self._q.task_done()

    def close(self, timeout=FRAME_DRAIN_S):
        """Wait for the queue (up to timeout), then end the worker. Returns the number of sets still unsaved."""
        end = time.monotonic() + timeout
        while self._q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.05)
        left = self._q.unfinished_tasks
        self._q.put(None)
        self._th.join(1)
        return left
