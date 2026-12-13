"""Shared parts of the real-cell wrist tools: cell I/O, model, pose math and a small OpenCV GUI.

Conventions are the same as in the training generator (generate_corrections.py):
- TCP uses the repaired jaw centre. Live converts poses to and from the controller TCP.
- grips.json gives G for each plug. V = TCP @ inv(G) is the action frame: origin at the nominal
  plug tip, axes aligned with the socket rim when the plug is aligned, +Z away from the socket.
- The model predicts a = [x, y, z mm, rotation vector deg] in V. The command is
  TCP_new = TCP @ inv(G) @ step(gain * a) @ G (relative_servo.apply_relative).
- For a measured pose, the true action toward an aligned pose V_A is inv(V) @ V_A. This is
  exact for any grasp, because the plug moves rigidly with the hand.
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CABLE_SIM = HERE.parent
sys.path.insert(0, str(CABLE_SIM))
from gripper_frames import CONTROLLER_FROM_REPAIRED_TCP, REPAIRED_TCP_FROM_CONTROLLER

REPO = CABLE_SIM.parent
DEFAULT_WEIGHTS = CABLE_SIM / "correction_data/hybrid_v5_v4"
FULL_SIZE = (1024, 768)
# Native crops of the training images, in the 1024 x 768 frame: x, y, w, h.
CROPS = {"relative256": (384, 152, 256, 256), "relative192": (416, 200, 192, 192)}


# ----------------------------------------------------------------------------- pose math
def pose_to_matrix(p):
    """[x, y, z, qx, qy, qz, qw] (m) to a 4 x 4 matrix."""
    x, y, z, qx, qy, qz, qw = p
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                 [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                 [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]
    m[:3, 3] = x, y, z
    return m


def matrix_to_pose(m):
    r = m[:3, :3]
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return [float(v) for v in (*m[:3, 3], x, y, z, w)]


def step_matrix(action, gain=1.0):
    """Action [mm, rotation vector deg] to a rigid step."""
    a = np.asarray(action, float) * gain
    s = np.eye(4)
    s[:3, 3] = a[:3] / 1000
    s[:3, :3] = cv2.Rodrigues(np.deg2rad(a[3:]).reshape(3, 1))[0]
    return s


def action_of(m):
    """Rigid transform to [mm, rotation vector deg]."""
    return np.r_[m[:3, 3] * 1000, np.rad2deg(cv2.Rodrigues(np.ascontiguousarray(m[:3, :3]))[0].ravel())]


def apply_relative(tcp, grip, action, gain=1.0):
    return tcp @ np.linalg.inv(grip) @ step_matrix(action, gain) @ grip


def true_action(tcp, aligned_tcp, grip):
    """Correct action at tcp toward the aligned pose, in the model's convention."""
    return action_of(np.linalg.inv(tcp @ np.linalg.inv(grip)) @ aligned_tcp @ np.linalg.inv(grip))


def load_grip(plug):
    return np.array(json.loads((HERE / "grips.json").read_text())[plug]["tcp_to_tip"])


# ----------------------------------------------------------------------------- model
class Model:
    def __init__(self, plug, weights, device):
        sys.path.insert(0, str(CABLE_SIM))
        if os.environ.get("CORRECTION_SITE"):
            sys.path.append(os.environ["CORRECTION_SITE"])
        import torch
        from predict_correction import Predictor
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(4)
        weights = Path(weights)
        for kind in ("relative192", "relative256"):
            if (weights / f"{plug}_{kind}.pt").is_file():
                break
        else:
            raise FileNotFoundError(f"No {plug}_relative192.pt or {plug}_relative256.pt in {weights}")
        self.kind, self.device, self.weights = kind, device, weights
        self.predictor = Predictor(plug, kind, weights, device=device)
        self.crop = CROPS[kind]
        self.predictor(np.zeros((768, 1024, 3), np.uint8))  # warm up: the first call is the slowest

    def __call__(self, bgr):
        return self.predictor(bgr).astype(float)


def make_model(args):
    """The CNN model, or the classical servo when --classic DIR is given."""
    if getattr(args, "classic", None):
        from classic_servo import ClassicModel
        return ClassicModel(args.classic)
    return Model(args.plug, args.weights, args.device)


def hint(model, tcp, grip):
    """Give the measured pose to models that use it (the classical servo takes rx, ry from it)."""
    if hasattr(model, "hint"):
        model.hint = (tcp, grip)


def normalize_frame(bgr):
    """Return the 1024 x 768 frame that the wrist calibration and the models use."""
    h, w = bgr.shape[:2]
    if (w, h) == FULL_SIZE:
        return bgr
    if (w, h) == (2048, 1536):  # full sensor: 2 x 2 binning gives the calibrated dataset mode
        return cv2.resize(bgr, FULL_SIZE, interpolation=cv2.INTER_AREA)
    raise ValueError(f"Wrist frame is {w} x {h}. The models need 1024 x 768 (or 2048 x 1536).")


# ----------------------------------------------------------------------------- cell
def find_env_file():
    """The nearest .env in the script folder or above it, else in the current folder."""
    for d in (HERE, *HERE.parents, Path.cwd()):
        if (d / ".env").is_file():
            return d / ".env"
    return None


def read_env_file(path):
    """KEY=VALUE lines. Comments, blank lines, 'export' and quotes are allowed."""
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        values[key.strip()] = value
    return values


def cell_settings(env_file=None):
    """Cell address and token. Order: shell environment, then the .env file.
    Names: ROBOT_IP and ROBOT_TOKEN (CELL_HOST and CELL_TOKEN also work)."""
    path = Path(env_file) if env_file else find_env_file()
    file = read_env_file(path) if path else {}
    def get(*names):
        for source in (os.environ, file):
            for n in names:
                if source.get(n):
                    return source[n]
        return None
    return get("ROBOT_IP", "CELL_HOST"), get("ROBOT_TOKEN", "CELL_TOKEN"), path


def add_cell_args(p):
    p.add_argument("--host", help="cell address (default: ROBOT_IP from the environment or .env)")
    p.add_argument("--token", help="team token (default: ROBOT_TOKEN from the environment or .env)")
    p.add_argument("--env-file", type=Path, help="file with ROBOT_IP and ROBOT_TOKEN "
                   "(default: the nearest .env above this folder)")
    p.add_argument("--camera", default="cam2", help="wrist camera name (calibration: cam2)")
    p.add_argument("--plug", choices=("SFP", "SC"), required=True)
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--classic", type=Path, help="use the classical servo with this reference folder "
                   "(from teach_classic.py) in place of the CNN weights")
    p.add_argument("--open-width", type=float, default=0.020, help="open jaw width, m")
    p.add_argument("--force", type=float, default=20.0, help="grip force, N")
    p.add_argument("--speed", type=float, default=0.005, help="linear speed for moves, m/s")
    p.add_argument("--settle", type=float, default=0.8, help="wait after a move before images, s")
    p.add_argument("--frames", type=int, default=3, help="images averaged per prediction")
    p.add_argument("--out", type=Path, help="output folder (default: real/runs/<tool>_<time>)")
    # Test options. --sim-cell replaces the robot with a rendered stand-in (sim_cell.py): nothing
    # is sent to a cell. --script presses keys in order, --headless draws no window.
    p.add_argument("--sim-cell", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--sim-start", type=float, nargs=6, default=None, help=argparse.SUPPRESS)
    p.add_argument("--sim-grasp", type=float, nargs=6, default=None, help=argparse.SUPPRESS)
    p.add_argument("--script", default="", help=argparse.SUPPRESS)
    p.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)


def connect(args):
    if args.sim_cell:
        from sim_cell import SimCell
        return SimCell(args.plug, args.sim_start, args.sim_grasp, getattr(args, "sim_mode", "align"))
    host, token, path = cell_settings(args.env_file)
    args.host, args.token = args.host or host, args.token or token
    if not args.host or not args.token:
        sys.exit(f"No cell address or token. Put ROBOT_IP and ROBOT_TOKEN in a .env file "
                 f"(searched from {HERE} upward), export them, or give --host and --token.")
    print(f"Cell {args.host} (settings: {path or 'environment or command line'})", flush=True)
    try:
        from cell_api import Cell
    except ImportError:
        sys.exit("No cell_api module. See cable-sim/real/README.md, Install.")
    return Cell(args.host, args.token, timeout_s=10)


class Live:
    """Read the wrist camera and the robot state in a background thread."""

    def __init__(self, cell, camera):
        self.cell, self.camera = cell, camera
        self.frame, self.frame_time = None, 0.0
        self.state, self.error = None, None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._images, daemon=True).start()
        threading.Thread(target=self._states, daemon=True).start()

    def _images(self):
        while self.running:
            try:
                f = normalize_frame(self.cell.image_array(self.camera))
                with self.lock:
                    self.frame, self.frame_time = f, time.monotonic()
                self.error = None
            except Exception as e:  # keep the GUI alive, show the reason
                self.error = f"camera: {e}"
                time.sleep(0.5)

    def _states(self):
        while self.running:
            try:
                self.state = self.cell.state()
            except Exception as e:
                self.error = f"state: {e}"
            time.sleep(0.1)

    def fresh_frames(self, n, after, timeout=10.0):
        """n different frames, all received after the monotonic time 'after'."""
        frames, last, end = [], after, time.monotonic() + timeout
        while len(frames) < n:
            if time.monotonic() > end:
                raise TimeoutError("No fresh wrist frames")
            with self.lock:
                f, t = self.frame, self.frame_time
            if f is not None and t > last:
                frames.append(f.copy())
                last = t
            else:
                time.sleep(0.02)
        return frames

    def tcp(self):
        s = self.cell.state()
        p = s["tcp_pose"]
        if any(math.isnan(v) for v in p):
            raise RuntimeError("The cell does not measure the TCP pose.")
        return pose_to_matrix(p) @ CONTROLLER_FROM_REPAIRED_TCP

    def move_tcp(self, target, speed):
        controller_target = target @ REPAIRED_TCP_FROM_CONTROLLER
        return self.cell.move_l(matrix_to_pose(controller_target), speed=speed)


def predict(model, frames):
    preds = np.array([model(f) for f in frames])
    return preds.mean(0), preds


def out_dir(args, tool):
    d = args.out or HERE / "runs" / f"{tool}_{args.plug}_{time.strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fmt(a):
    return (f"x {a[0]:+.3f} y {a[1]:+.3f} z {a[2]:+.3f} mm | "
            f"r {a[3]:+.2f} {a[4]:+.2f} {a[5]:+.2f} deg")


# ----------------------------------------------------------------------------- GUI
class Gui:
    """Live wrist view with clickable buttons. Actions run in a worker thread; STOP always works."""

    VIEW = 0.75
    PANEL = 300
    LOG = 150

    def __init__(self, title, live, model, stop, script="", headless=False, snapshot=None):
        self.title, self.live, self.model, self.stop_cb = title, live, model, stop
        self.script = [k for k in script.split(",") if k]
        self.headless, self.snapshot = headless, snapshot
        self.buttons = []  # (key, label, callback, enabled_fn)
        self.lines = []
        self.status = ""
        self.overlay = None  # function(img) for extra drawing
        self.busy = None
        self.quit = False
        self.rects = []
        self.armed = {}  # confirm-twice buttons: key -> time of first click
        if not headless:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(title, self._mouse)

    def add(self, key, label, callback, enabled=lambda: True, confirm=False):
        self.buttons.append((key, label, callback, enabled, confirm))

    def log(self, text):
        print(text, flush=True)
        self.lines = (self.lines + [text])[-7:]

    def run_action(self, label, fn):
        if self.busy:
            self.log(f"Busy with: {self.busy}")
            return

        def work():
            self.busy = label
            try:
                fn()
            except Exception as e:
                self.log(f"{label} stopped: {e}")
            finally:
                self.busy = None
        threading.Thread(target=work, daemon=True).start()

    def _press(self, key):
        if key == "stop":
            self.stop_cb()
            self.log("STOP sent")
            return
        for k, label, cb, enabled, confirm in self.buttons:
            if k != key:
                continue
            if self.busy or not enabled():
                return
            if confirm and time.monotonic() - self.armed.get(k, 0) > 3:
                self.armed[k] = time.monotonic()
                self.log(f"Click '{label}' again within 3 s to confirm")
                return
            self.armed.pop(k, None)
            self.run_action(label, cb)

    def _mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for key, (x0, y0, x1, y1) in self.rects:
            if x0 <= x <= x1 and y0 <= y <= y1:
                self._press(key)

    def draw(self):
        vw, vh = int(FULL_SIZE[0] * self.VIEW), int(FULL_SIZE[1] * self.VIEW)
        canvas = np.full((vh + self.LOG, vw + self.PANEL, 3), 30, np.uint8)
        frame = self.live.frame
        if frame is not None:
            img = frame.copy()
            x, y, w, h = self.model.crop
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 255), 2)
            if self.overlay:
                self.overlay(img)
            canvas[:vh, :vw] = cv2.resize(img, (vw, vh), interpolation=cv2.INTER_AREA)
            crop = frame[y:y + h, x:x + w]
            canvas[10:266, vw + 22:vw + 278] = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_NEAREST)
        else:
            cv2.putText(canvas, "waiting for wrist frames ...", (20, 40), 0, 0.8, (200, 200, 200), 2)
        self.rects = []
        y = 280
        for key, label, cb, enabled, confirm in [("stop", "STOP [space]", None, lambda: True, False)] + self.buttons:
            on = key == "stop" or (not self.busy and enabled())
            color = (40, 40, 200) if key == "stop" else ((70, 110, 70) if on else (60, 60, 60))
            if key in self.armed and time.monotonic() - self.armed[key] < 3:
                color = (0, 140, 220)
            r = (vw + 12, y, vw + self.PANEL - 12, y + 32)
            cv2.rectangle(canvas, r[:2], r[2:], color, -1)
            text = label if key == "stop" else f"{label} [{key}]"
            cv2.putText(canvas, text, (r[0] + 8, y + 22), 0, 0.5, (255, 255, 255) if on else (140, 140, 140), 1)
            self.rects.append((key, r))
            y += 38
        s = self.live.state or {}
        mode = s.get("mode", "?")
        head = f"{self.title} | robot {mode} | {'BUSY: ' + self.busy if self.busy else 'idle'}"
        cv2.putText(canvas, head, (10, vh + 22), 0, 0.55, (0, 255, 255), 1)
        if self.status:
            cv2.putText(canvas, self.status, (10, vh + 44), 0, 0.5, (255, 255, 255), 1)
        if self.live.error:
            cv2.putText(canvas, self.live.error[:120], (10, vh + 66), 0, 0.5, (80, 80, 255), 1)
        for i, line in enumerate(self.lines[-4:]):
            cv2.putText(canvas, line[:150], (10, vh + 88 + 16 * i), 0, 0.42, (200, 200, 200), 1)
        return canvas

    def _scripted(self):
        """Press the next scripted key when idle. 'q' ends; 'wN' waits N seconds."""
        if self.busy or not self.script or time.monotonic() < getattr(self, "_wait", 0):
            return 255
        key = self.script.pop(0)
        if key.startswith("w") and key[1:].replace(".", "").isdigit():
            self._wait = time.monotonic() + float(key[1:])
            return 255
        self._wait = time.monotonic() + 0.3
        return ord(key[0])

    def loop(self):
        while not self.quit:
            canvas = self.draw()
            if self.headless:
                time.sleep(0.04)
                k = self._scripted()
            else:
                cv2.imshow(self.title, canvas)
                k = cv2.waitKey(40) & 0xFF
                if k == 255:
                    k = self._scripted()
            if k == 255:
                continue
            if k == ord(" "):
                self._press("stop")
            elif k in (27, ord("q")):
                if self.busy:
                    self.log("Busy: press STOP first, then q")
                else:
                    self.quit = True
            else:
                self._press(chr(k))
            if not self.headless and cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1 and not self.busy:
                self.quit = True
        if self.snapshot:
            cv2.imwrite(str(self.snapshot), self.draw())
        self.live.running = False
        if not self.headless:
            cv2.destroyAllWindows()


def parser(doc):
    return argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
