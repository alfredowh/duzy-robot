#!/usr/bin/env python3
"""FakeSimCell: a local, kinematic stand-in for the Isaac Sim SimCell (KIT-ADR-015 am.1) with the SimCell's exact interface, so the
VISION_BACKEND=sim path can be tested before the real SimCell exists (sim-world ETA 2026-12-13 + 3 h). Never talks to a robot.

Interface (agreed with sim-world 2026-12-13; see backend.py):
  control  cell_api ZMQ protocol (code/cell/forgisx-cell-api/cell_api/protocol.py) on tcp://127.0.0.1:SIM_PORT (5561): state, move_j,
           move_l, move_c, stop, enable, recover, gripper_state, gripper_move, gripper_open, gripper_close, gripper_stop, capabilities,
           image. Requests are served concurrently (ROUTER + one thread per request), so state() answers while a move_j blocks, as on the
           real cell (monitored_move_j polls state() during the move). Moves block until done.
  frames   HTTP on 127.0.0.1:SIM_STREAM_PORT (8092), the Jetson stream's shape: /stats.json {"cam1": {"frames", "age_ms"}, "cam2": ...},
           /cam1.jpg, /cam2.jpg. Counters advance at --fps per camera; a move ends with a new frame.

Kinematics: joints are what was last commanded (move_j interpolates over max|dq| / speed * --time-scale s); tcp_pose = FK of world.py
(code/sim/world/world.py World.fk_tcp, via adaptive/correct.default_fk) anchored at the nearest taught pose of the program (the FK is good
relatively, 1-11 mm off absolutely; the same anchoring as adaptive/cells.FakeCell). move_l / move_c: damped least-squares IK on that
anchored FK from the current joints.

Plug: starts seated in its holder. Closing the gripper within --grasp-mm of the taught approach1 TCP takes it (width 0.0122 m, grip
detected); opening it within --grasp-mm of approach1 seats it again; opening elsewhere drops it (holder empty, not held).

Frames (saved 960x600 / 960x720 stream images, committed): cam1 = the arm at approach1 in the holder column (adaptive/refs_seated/cam1/
seated_at_approach1.jpg, op_check: OCCLUDED) when the arm is within --grasp-mm of approach1; otherwise holder FULL (autorun/refs/
cam1_clear.jpg, UPRIGHT) while the plug is seated and EMPTY otherwise (SYNTHETIC: cam1_clear.jpg with the measured empty-column background
autorun/refs/holder_column_bg.png pasted into op_check.COL_ROI, NOT_UPRIGHT; the board ROI of workspace_clear is untouched). cam2 = the
seated reference of the nearest of approach1 / pull_out (adaptive/refs_seated/cam2/), so the goal-image estimator sees a zero residual.
--frames DIR overrides them with DIR/cam1_full.jpg, cam1_empty.jpg, cam1_look.jpg, cam2_approach1.jpg, cam2_pull_out.jpg (any subset).
The workspace reference that matches these frames is autorun/refs/cam1_clear.jpg (WORKSPACE_REF=... for a FakeSimCell run).

    python sim_fake.py [--port 5561] [--stream-port 8092] [--fps 4] [--time-scale 0.05]
"""
from __future__ import annotations

import argparse
import http.server
import json
import math
import pathlib
import queue
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[1]
for p in (str(HERE), str(HERE / "adaptive"), str(TASK / "code" / "cell" / "forgisx-cell-api")):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
from cell_api import protocol  # noqa: E402

FRAMES = {"cam1_full": HERE / "autorun" / "refs" / "cam1_clear.jpg",
          "cam1_empty": None,  # synthetic, see the module docstring
          "cam1_look": HERE / "adaptive" / "refs_seated" / "cam1" / "seated_at_approach1.jpg",
          "cam2_approach1": HERE / "adaptive" / "refs_seated" / "cam2" / "seated_at_approach1.jpg",
          "cam2_pull_out": HERE / "adaptive" / "refs_seated" / "cam2" / "seated_at_pull_out.jpg"}
CAM_SIZE = {"cam1": (960, 600)}  # the stream's size; cam2 files are served as saved
COL_ROI = (100, 185, 600, 700)  # = autorun/op_check.COL_ROI (y0, y1, x0, x1 at 960x600), the column above the right holder
HELD_WIDTH, OPEN_WIDTH = 0.0122, 0.1


def load_frames(override=None) -> dict:
    import cv2
    out = {}
    for k, p in FRAMES.items():
        if override and (pathlib.Path(override) / f"{k}.jpg").is_file():
            p = pathlib.Path(override) / f"{k}.jpg"
        if p is None:
            img = synthetic_empty(cv2)
        else:
            img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(p)
        cam = k.split("_")[0]
        if cam in CAM_SIZE and (img.shape[1], img.shape[0]) != CAM_SIZE[cam]:
            img = cv2.resize(img, CAM_SIZE[cam], interpolation=cv2.INTER_AREA)
        out[k] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    return out


def synthetic_empty(cv2):
    """cam1_clear.jpg with the empty holder column (holder_column_bg.png at op_check.COL_ROI): the holder without the plug"""
    img = cv2.resize(cv2.imread(str(FRAMES["cam1_full"])), CAM_SIZE["cam1"], interpolation=cv2.INTER_AREA)
    bg = cv2.imread(str(HERE / "autorun" / "refs" / "holder_column_bg.png"), cv2.IMREAD_GRAYSCALE)
    y0, y1, x0, x1 = COL_ROI
    img[y0:y1, x0:x1] = cv2.cvtColor(cv2.resize(bg, (x1 - x0, y1 - y0)), cv2.COLOR_GRAY2BGR)
    return img


class SimArm:
    """the kinematic state: joints, mode, gripper, plug. Thread-safe."""

    def __init__(self, taught, fk, start=C.HOVER, time_scale=0.05, grasp_mm=15.0):
        self.taught, self.fk, self.time_scale, self.grasp_m = taught, fk, time_scale, grasp_mm / 1000.0
        self.refs = [(np.array(v["joints"], float), C.T_from_pose(v["tcp_pose"]) @ C.inv(fk(np.array(v["joints"], float))))
                     for v in taught.values()]
        self.q = np.array(taught[start]["joints"], float)
        self.mode, self.moving, self.stop_flag = "ready", False, False
        self.width, self.detect = OPEN_WIDTH, False
        self.plug = "holder"  # holder | gripper | dropped
        self.lock = threading.RLock()
        self.on_move_end = None
        self.log = []

    # ---------------------------------------------------------------- kinematics
    def tcp(self, q=None):
        q = np.asarray(self.q if q is None else q, float)
        corr = min(self.refs, key=lambda r: float(np.abs(r[0] - q).max()))[1]
        return C.pose_from_T(corr @ self.fk(q))

    def ik(self, pose, q0, iters=60):
        """damped least squares on (position m, rotation vector rad) from q0; raises CellError when it does not converge to 0.1 mm"""
        T_goal = C.T_from_pose(pose)
        q = np.array(q0, float)
        for _ in range(iters):
            e = self._err(T_goal, q)
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                return q
            J = np.zeros((6, 6))
            for i in range(6):
                dq = np.zeros(6)
                dq[i] = 1e-5
                J[:, i] = (self._err(T_goal, q) - self._err(T_goal, q + dq)) / 1e-5
            lam = 1e-4
            q = q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        raise protocol.CellError(f"move_l: no IK solution near the current joints (residual {np.linalg.norm(e[:3]) * 1000:.2f} mm)")

    def _err(self, T_goal, q):
        T = C.T_from_pose(self.tcp(q))
        dp = T_goal[:3, 3] - T[:3, 3]
        R = T_goal[:3, :3] @ T[:3, :3].T
        ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
        if ang < 1e-9:
            rv = np.zeros(3)
        else:
            rv = ang / (2 * math.sin(ang)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return np.concatenate([dp, rv])

    # ---------------------------------------------------------------- commands
    def state(self):
        with self.lock:
            return {"mode": self.mode, "position": [float(v) for v in self.q], "tcp_pose": self.tcp(), "moving": self.moving,
                    "extras": {"sim": "FakeSimCell"}}

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        target = np.array(joints, float)[:6]
        with self.lock:
            if self.mode != "ready":
                raise protocol.CellError(f"move_j: not ready (mode {self.mode})")
            if self.moving:
                raise protocol.CellError("move_j: already moving")
            q0 = self.q.copy()
            self.moving, self.stop_flag = True, False
        dur = float(np.abs(target - q0).max()) / (speed if speed and speed > 0 else 0.3) * self.time_scale
        steps = max(2, int(dur / 0.02))
        try:
            for k in range(1, steps + 1):
                with self.lock:
                    if self.stop_flag:
                        raise protocol.CellError("move_j: stopped")
                    self.q = q0 + (target - q0) * (k / steps)
                time.sleep(dur / steps)
        finally:
            with self.lock:
                self.moving = False
        self.log.append(("move_j", [round(float(v), 5) for v in target], speed))
        if self.on_move_end:
            self.on_move_end()
        return "done"

    def move_l(self, pose, speed=0.0, acceleration=0.0):
        with self.lock:
            q = self.ik(pose, self.q)
        return self.move_j(q, 0.1)

    def move_c(self, via, pose, speed=0.0, acceleration=0.0):
        return self.move_l(pose, speed, acceleration)

    def stop(self):
        with self.lock:
            self.stop_flag = True
            if self.mode == "ready":
                self.mode = "disabled"
        return "stopped"

    def enable(self, on=True):
        with self.lock:
            if self.mode != "error":
                self.mode = "ready" if on else "disabled"
        return "enabled" if on else "disabled"

    def recover(self):
        with self.lock:
            if self.mode == "error":
                self.mode = "disabled"
        return "recovered"

    def near_seat(self):
        p = np.array(self.tcp()[:3])
        return float(np.linalg.norm(p - np.array(self.taught[C.LOOK]["tcp_pose"][:3]))) <= self.grasp_m

    def gripper_move(self, width, force=20.0):
        with self.lock:
            if width >= 0.05:
                if self.plug == "gripper":
                    self.plug = "holder" if self.near_seat() else "dropped"
                self.width, self.detect = float(width), False
            elif self.plug == "holder" and self.near_seat():
                self.plug, self.width, self.detect = "gripper", HELD_WIDTH, True
            elif self.plug == "gripper":
                self.width, self.detect = HELD_WIDTH, True
            else:
                self.width, self.detect = max(0.0, float(width)), False
            self.log.append(("gripper_move", width, self.plug))
            return {"width": self.width, "grip_detected": self.detect}

    def gripper_state(self):
        with self.lock:
            return {"width": self.width, "grip_detected": self.detect, "busy": False, "stamp": time.time()}

    def nearest(self, names):
        return min(names, key=lambda n: float(np.abs(np.array(self.taught[n]["joints"], float) - self.q).max()))


class FakeSimCell:
    """the ZMQ control server + the HTTP frame server around a SimArm"""

    def __init__(self, port=5561, stream_port=8092, host="127.0.0.1", fps=4.0, time_scale=0.05, frames_dir=None, program=C.PROGRAM,
                 fk=None, grasp_mm=15.0):
        import correct
        self.host, self.port, self.stream_port, self.fps = host, port, stream_port, fps
        self.arm = SimArm(C.taught_poses(program), fk or correct.default_fk(), time_scale=time_scale, grasp_mm=grasp_mm)
        self.frames = load_frames(frames_dir)
        self.counter = {"cam1": 0, "cam2": 0}
        self.t_frame = {"cam1": time.time(), "cam2": time.time()}
        self.cur = {"cam1": b"", "cam2": b""}
        self.lock = threading.Lock()
        self.running = False
        self.arm.on_move_end = self.render
        self.requests = []
        self.render()

    # ---------------------------------------------------------------- frames
    def image_of(self, cam):
        a = self.arm
        if cam == "cam1":
            if a.near_seat():
                return self.frames["cam1_look"]
            return self.frames["cam1_full" if a.plug == "holder" else "cam1_empty"]
        return self.frames["cam2_" + a.nearest([C.LOOK, C.PULL])]

    def render(self):
        with self.lock:
            for cam in ("cam1", "cam2"):
                self.cur[cam] = self.image_of(cam)
                self.counter[cam] += 1
                self.t_frame[cam] = time.time()

    def stats(self):
        now = time.time()
        with self.lock:
            return {c: {"frames": self.counter[c], "age_ms": int((now - self.t_frame[c]) * 1000), "fps_10s": self.fps, "sim": True}
                    for c in ("cam1", "cam2")}

    # ---------------------------------------------------------------- control
    def handle(self, data: bytes) -> list[bytes]:
        try:
            _, command, args = protocol.parse_request(data)
        except protocol.ProtocolError as e:
            return [protocol.reply(error=str(e))]
        self.requests.append(command)
        a = self.arm
        try:
            if command == "image":
                if args["camera"] not in ("cam1", "cam2"):
                    raise protocol.CellError(f"image: unknown camera {args['camera']!r}")
                return [protocol.reply({"camera": args["camera"]}), self.image_of(args["camera"])]
            if command == "capabilities":
                res = {"sim": "FakeSimCell", "commands": sorted(protocol.COMMANDS), "cameras": ["cam1", "cam2"]}
            elif command == "gripper_open":
                res = a.gripper_move(OPEN_WIDTH)
            elif command == "gripper_close":
                res = a.gripper_move(0.0)
            elif command == "gripper_stop":
                res = "stopped"
            elif command in ("state", "move_j", "move_l", "move_c", "stop", "enable", "recover", "gripper_state", "gripper_move"):
                res = getattr(a, command)(**args)
            else:
                raise protocol.CellError(f"{command}: not simulated by FakeSimCell")
            return [protocol.reply(res)]
        except (protocol.CellError, ValueError, KeyError) as e:
            return [protocol.reply(error=str(e))]

    def _zmq_loop(self):
        import zmq
        ctx = zmq.Context.instance()
        s = ctx.socket(zmq.ROUTER)
        s.setsockopt(zmq.LINGER, 0)
        s.bind(f"tcp://{self.host}:{self.port}")
        out = queue.Queue()

        def work(ident, data):
            out.put([ident, b"", *self.handle(data)])

        try:
            while self.running:
                if s.poll(10):
                    msg = s.recv_multipart()
                    threading.Thread(target=work, args=(msg[0], msg[-1]), daemon=True).start()
                while not out.empty():
                    s.send_multipart(out.get())
        finally:
            s.close()

    def _ticker(self):
        while self.running:
            time.sleep(1.0 / self.fps)
            if not self.arm.moving:
                self.render()

    def _http(self):
        owner = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                p = self.path.split("?")[0]
                if p == "/stats.json":
                    body, ctype = json.dumps(owner.stats()).encode(), "application/json"
                elif p in ("/cam1.jpg", "/cam2.jpg"):
                    with owner.lock:
                        body = owner.cur[p[1:5]]
                    ctype = "image/jpeg"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer((self.host, self.stream_port), H)
        srv.daemon_threads = True
        return srv

    def start(self):
        self.running = True
        self.srv = self._http()
        self.threads = [threading.Thread(target=self._zmq_loop, daemon=True), threading.Thread(target=self._ticker, daemon=True),
                        threading.Thread(target=self.srv.serve_forever, daemon=True)]
        for t in self.threads:
            t.start()
        return self

    def close(self):
        self.running = False
        self.srv.shutdown()
        self.srv.server_close()
        for t in self.threads[:2]:
            t.join(2.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5561)
    ap.add_argument("--stream-port", type=int, default=8092)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--time-scale", type=float, default=0.05, help="move duration factor (1.0 = the commanded joint speed)")
    ap.add_argument("--frames", default=None, help="folder with cam1_full / cam1_empty / cam2_approach1 / cam2_pull_out .jpg overrides")
    ap.add_argument("--grasp-mm", type=float, default=15.0)
    ap.add_argument("--duration", type=float, default=None, help="stop after S seconds")
    a = ap.parse_args(argv)
    sim = FakeSimCell(a.port, a.stream_port, a.host, a.fps, a.time_scale, a.frames, grasp_mm=a.grasp_mm).start()
    print(f"FakeSimCell: control tcp://{a.host}:{a.port}, frames http://{a.host}:{a.stream_port}/stats.json (no robot)", flush=True)
    t0 = time.time()
    try:
        while a.duration is None or time.time() - t0 < a.duration:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        sim.close()
    print(f"FakeSimCell: stopped; plug {sim.arm.plug}; {len(sim.requests)} requests", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
