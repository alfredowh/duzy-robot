#!/usr/bin/env python3
"""Pose service (KIT-ADR-008 amendment 10): on every fresh frame of the Jetson stream (cam1, cam2) run the pose models that apply to the
look pose the arm is at and publish the latest estimate.

Loop (every --poll s): GET /stats.json; for each camera whose frame counter advanced, GET /camN.jpg and /stats.json again (the counter
after the fetch is recorded too); then ONE robot read for the tick (state() + gripper_state(), at most every --min-robot-s), shared by the
cameras of that tick; nearest taught pose (poses.py); the estimators of that camera and pose (estimators.py); the chosen estimate; write
latest.json atomically, append estimates.jsonl, serve GET http://127.0.0.1:8095/latest.

Chosen estimate: cam2 = goal_image (the measured fallback) unless <out>/winner.json names c1 ({"cam2": "c1"} or {"winner": "c1"});
cam1 = holder_numeric (KIT-ADR-008 am.7), Cosmos only as a logged second opinion (--cosmos).

Safety: the service holds the cell only through ReadOnlyCell (state, gripper_state). It never commands the arm and never calls
cell_api image(); frames come from the stream only.

Usage (~/venvs/ml: cv2 + onnxruntime + cell_api):  pose_service.py [--out DIR] [--port 8095] [--cosmos] [--no-cell] [--duration S]
Token: env CELL_TOKEN / CELL_HOST (never written anywhere).
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import pathlib
import sys
import threading
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import estimators as E  # noqa: E402
sys.path.append(str(HERE.parent))  # appended: code/vision/pose_service (the package) must not shadow this module
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim)
import poses as P  # noqa: E402

SCHEMA = "pose-service/1"
STREAM = backend.stream_url()
CAMS = ("cam1", "cam2")
JSONL_MAX_BYTES = 50 * 1024 * 1024


class ReadOnlyCell:
    """The only view of the cell the service holds: state() and gripper_state(); every other attribute raises."""
    ALLOWED = ("state", "gripper_state")

    def __init__(self, cell):
        object.__setattr__(self, "_cell", cell)

    def state(self):
        return self._cell.state()

    def gripper_state(self):
        return self._cell.gripper_state()

    def __getattr__(self, name):
        raise AttributeError(f"ReadOnlyCell: {name!r} is not allowed (read-only: {', '.join(self.ALLOWED)})")

    def __setattr__(self, name, value):
        raise AttributeError("ReadOnlyCell is immutable")


class Stream:
    def __init__(self, base=STREAM, timeout=5.0):
        self.base, self.timeout = base.rstrip("/"), timeout

    def stats(self):
        with urllib.request.urlopen(f"{self.base}/stats.json", timeout=self.timeout) as r:
            return json.load(r)

    def jpeg(self, cam):
        with urllib.request.urlopen(f"{self.base}/{cam}.jpg", timeout=self.timeout) as r:
            return r.read()


def write_json_atomic(path, obj):
    """tmp file in the same directory, fsync, os.replace: a reader sees the old or the new file, never a half-written one"""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(obj, indent=1, allow_nan=False, default=str)
    try:
        with open(tmp, "w") as f:
            f.write(data + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _clean(v):
    """JSON-safe: NaN / inf -> None"""
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


class PoseService:
    def __init__(self, stream, cell=None, estimators=None, out_dir=None, key_poses=None, tol_deg=P.TOL_DEG, min_robot_s=0.25,
                 cosmos=None, decode=None):
        self.stream = stream
        self.cell = ReadOnlyCell(cell) if cell is not None and not isinstance(cell, ReadOnlyCell) else cell
        self.estimators = estimators if estimators is not None else E.default_estimators()
        self.out_dir = pathlib.Path(out_dir) if out_dir else E.main_local_only() / "vision" / ("pose" + backend.state_dir_suffix())
        self.poses = key_poses if key_poses is not None else P.load_key_poses()
        self.tol_deg, self.min_robot_s = tol_deg, min_robot_s
        self.cosmos = cosmos
        self.decode = decode or _decode
        self.last_frame = {}
        self.latest = {"schema": SCHEMA, "updated_t": None, "cams": {}}
        self._robot_t, self._robot = 0.0, None
        self.lock = threading.Lock()
        self.latest_bytes = json.dumps(self.latest).encode()
        self.stats_counters = {"ticks": 0, "frames": {c: 0 for c in CAMS}, "robot_reads": 0, "errors": 0}
        self.started_t = time.time()

    # -------------------------------------------------------------- robot
    def read_robot(self):
        if self.cell is None:
            return None
        now = time.monotonic()
        if self._robot is not None and now - self._robot_t < self.min_robot_s:
            return self._robot
        t = time.time()
        try:
            s = self.cell.state()
            g = self.cell.gripper_state()
            rob = {"t": t, "joints": s.get("position"), "tcp_pose": s.get("tcp_pose"), "moving": bool(s.get("moving")),
                   "mode": s.get("mode"), "state_age_s": s.get("age_s"),
                   "gripper": {k: g.get(k) for k in ("width", "grip_detected", "busy") if k in g}}
        except Exception as e:  # noqa: BLE001  (cell unreachable: keep serving the frames, pose unknown)
            rob = {"t": t, "error": f"{type(e).__name__}: {e}"}
        self.stats_counters["robot_reads"] += 1
        self._robot, self._robot_t = _clean(rob), now
        return self._robot

    def winner(self):
        try:
            w = json.loads((self.out_dir / "winner.json").read_text())
            w = w.get("cam2") or w.get("winner")
            return w if w in ("c1", "goal_image") else "goal_image"
        except (OSError, ValueError, AttributeError):
            return "goal_image"

    # -------------------------------------------------------------- one tick
    def tick(self):
        """poll once; returns the list of camera records produced (empty when no counter advanced)"""
        self.stats_counters["ticks"] += 1
        try:
            st = self.stream.stats()
        except Exception as e:  # noqa: BLE001
            self.stats_counters["errors"] += 1
            self.stream_error = f"{type(e).__name__}: {e}"
            return []
        new = []
        for cam in CAMS:
            s = st.get(cam) or {}
            n = s.get("frames")
            if n is None or n == self.last_frame.get(cam):
                continue
            fetch_t0 = time.time()
            try:
                jpeg = self.stream.jpeg(cam)
                fetch_t = time.time()
                after = (self.stream.stats().get(cam) or {}).get("frames")
            except Exception as e:  # noqa: BLE001
                self.stats_counters["errors"] += 1
                continue
            self.last_frame[cam] = n
            age_ms = s.get("age_ms") or 0
            new.append({"cam": cam, "frame": n, "frame_after_fetch": after, "frame_changed_during_fetch": after != n,
                        "age_ms": age_ms, "fetch_t": round(fetch_t, 3), "fetch_ms": int((fetch_t - fetch_t0) * 1000),
                        "capture_t": round(fetch_t0 - age_ms / 1000.0, 3), "_jpeg": jpeg})
        if not new:
            return []
        robot = self.read_robot()
        joints = robot.get("joints") if robot else None
        match = P.match_pose(joints, self.poses, self.tol_deg, moving=bool(robot and robot.get("moving")))
        if robot is None:
            match["reason"] = "no cell"
        winner = self.winner()
        recs = []
        for f in new:
            recs.append(self._process(f, robot, match, winner))
        doc = {"schema": SCHEMA, "updated_t": round(time.time(), 3), "backend": backend.name(), "winner_cam2": winner,
               "service": {"pid": os.getpid(), "started_t": round(self.started_t, 3), "stream": getattr(self.stream, "base", None),
                           "cosmos": self.cosmos is not None},
               "cams": dict(self.latest.get("cams", {}))}
        for r in recs:
            doc["cams"][r["cam"]] = r
        doc = _clean(doc)
        data = json.dumps(doc, indent=1, allow_nan=False, default=str).encode()
        with self.lock:
            self.latest, self.latest_bytes = doc, data
        write_json_atomic(self.out_dir / "latest.json", doc)
        self._append_jsonl(recs)
        return recs

    def _process(self, f, robot, match, winner):
        cam = f["cam"]
        jpeg = f.pop("_jpeg")
        t0 = time.monotonic()
        rec = dict(f)
        rec.update(pose=match["pose"], pose_aliases=match.get("aliases", []), pose_nearest=match.get("nearest"),
                   pose_dist_deg=match.get("dist_deg"), robot=robot, estimators={})
        if match.get("reason"):
            rec["pose_reason"] = match["reason"]
        try:
            img = self.decode(jpeg)
            rec["shape"] = list(img.shape[:2])
        except Exception as e:  # noqa: BLE001
            rec.update(error=f"decode: {e}", chosen=None)
            return rec
        table = self.estimators.get(cam, {})
        ests = list(table.get("*", []))
        if match["pose"] is not None:
            ests += table.get(match["pose"], [])
        ctx = {"cam": cam, "pose": match["pose"], "frame": f["frame"]}
        for est in ests:
            name = getattr(est, "name", type(est).__name__)
            e0 = time.monotonic()
            try:
                out = est(img, jpeg, ctx)
            except Exception as e:  # noqa: BLE001
                out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            out = dict(out or {"ok": False})
            out["ms"] = round((time.monotonic() - e0) * 1000, 1)
            rec["estimators"][name] = out
        if cam == "cam1" and self.cosmos is not None:
            self.cosmos.submit(jpeg, f["frame"], f["capture_t"])
            last = self.cosmos.last()
            if last:
                rec["estimators"]["cosmos"] = last
        rec["chosen"] = self._choose(cam, rec, winner)
        rec["process_ms"] = round((time.monotonic() - t0) * 1000, 1)
        self.stats_counters["frames"][cam] = self.stats_counters["frames"].get(cam, 0) + 1
        return rec

    @staticmethod
    def _choose(cam, rec, winner):
        es = rec["estimators"]
        if cam == "cam2":
            e = es.get(winner)
            if not e:
                return None
            if not e.get("ok"):
                return {"source": winner, "ok": False, "error": e.get("error", "estimator answered nothing")}
            return {"source": winner, "ok": True, **{k: e.get(k) for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "conf")}}
        if cam == "cam1":
            h = es.get("holder_numeric")
            out = {}
            if h and h.get("ok"):
                out.update(source="holder_numeric", ok=True, holder=h["state"], margin=h.get("margin"))
            w = es.get("workspace_clear")
            if w and w.get("ok"):
                out["workspace_clear"] = w.get("clear")
            return out or None
        return None

    def _append_jsonl(self, recs):
        p = self.out_dir / "estimates.jsonl"
        try:
            if p.exists() and p.stat().st_size > JSONL_MAX_BYTES:
                os.replace(p, p.with_name("estimates.1.jsonl"))
            with open(p, "a") as fh:
                for r in recs:
                    fh.write(json.dumps({"backend": backend.name(), **r}, allow_nan=False, default=str) + "\n")
        except OSError:
            self.stats_counters["errors"] += 1

    def run(self, poll_s=0.25, duration_s=None, stop=None):
        stop = stop or threading.Event()
        t_end = time.time() + duration_s if duration_s else None
        while not stop.is_set() and (t_end is None or time.time() < t_end):
            t0 = time.monotonic()
            recs = self.tick()
            for r in recs:
                print(_summary(r), flush=True)
            stop.wait(max(0.0, poll_s - (time.monotonic() - t0)))


def _decode(jpeg):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a decodable JPEG")
    return img


def _summary(r):
    es = " ".join(f"{k}={v.get('ms')}ms" for k, v in r.get("estimators", {}).items())
    ch = r.get("chosen") or {}
    if r["cam"] == "cam2" and ch.get("ok"):
        c = f"{ch['source']} dx {ch['dx_mm']:+.2f} dy {ch['dy_mm']:+.2f} yaw {ch['dyaw_deg']:+.2f}"
    elif r["cam"] == "cam1" and ch:
        c = f"holder {ch.get('holder')} clear {ch.get('workspace_clear')}"
    else:
        c = "-"
    return (f"{time.strftime('%H:%M:%S')} {r['cam']} #{r['frame']} age {r['age_ms']}ms pose {r.get('pose')} "
            f"({r.get('pose_dist_deg')} deg) {es} -> {c}")


def make_server(service, host="127.0.0.1", port=8095):
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the pose service binds to localhost only")

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.split("?")[0] in ("/latest", "/latest.json"):
                with service.lock:
                    body = service.latest_bytes
            elif self.path.split("?")[0] == "/health":
                body = json.dumps({"ok": True, "schema": SCHEMA, **service.stats_counters}).encode()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, name="http", daemon=True).start()
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stream", default=None, help="frame stream (default: the backend's, Jetson 8091 or SimCell 8092)")
    ap.add_argument("--out", help="output dir (default <main checkout>/TASK-realization/local-only/vision/pose)")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--poll", type=float, default=0.25)
    ap.add_argument("--min-robot-s", type=float, default=0.25, help="at most one state()+gripper_state() pair per this many s")
    ap.add_argument("--cosmos", action="store_true", help="Cosmos holder state as a second opinion (worker thread)")
    ap.add_argument("--cosmos-period", type=float, default=15.0)
    ap.add_argument("--no-cell", action="store_true", help="no robot state (pose stays none)")
    ap.add_argument("--c1-threads", type=int, default=2)
    ap.add_argument("--duration", type=float, help="stop after S seconds (smoke test)")
    backend.add_cli(ap)
    a = ap.parse_args(argv)
    backend.apply_cli(a)
    a.stream = a.stream or backend.stream_url()
    cell = None
    if not a.no_cell:
        if not backend.is_sim() and not os.environ.get("CELL_TOKEN"):
            print("pose_service: no CELL_TOKEN in env; running without robot state (pose none)", flush=True)
        else:
            cell = backend.cell(timeout_s=2.0)
    cosmos = E.CosmosWorker(a.cosmos_period) if a.cosmos else None
    svc = PoseService(Stream(a.stream), cell=cell, estimators=E.default_estimators(a.c1_threads), out_dir=a.out, cosmos=cosmos,
                      min_robot_s=a.min_robot_s)
    srv = make_server(svc, port=a.port)
    print(f"pose_service: backend {backend.name()}, stream {a.stream}, out {svc.out_dir}, http://127.0.0.1:{a.port}/latest, cell {'yes' if cell else 'no'}, "
          f"cosmos {'yes' if cosmos else 'no'}", flush=True)
    try:
        svc.run(a.poll, a.duration)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        if cosmos:
            cosmos.stop()
    print(f"pose_service: stopped after {time.time() - svc.started_t:.0f} s, {json.dumps(svc.stats_counters)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
