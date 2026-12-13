"""Test stand-in for cell_api.Cell. Renders the wrist view from the simulation scene. Sends nothing.

Used by --sim-cell in align.py and bias_check.py to test the tools offline with known ground truth.
Needs the simulation environment (OpenUSD, PyOpenGL with EGL). The hand and the plug follow the
commanded TCP exactly. An optional grasp error moves the plug in the hand (tip frame, mm and deg).
"""
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from gripper_frames import CONTROLLER_FROM_REPAIRED_TCP, REPAIRED_TCP_FROM_CONTROLLER
from real_common import matrix_to_pose, pose_to_matrix  # noqa: E402


class SimCell:
    def __init__(self, plug, start=None, grasp=None, mode="align"):
        self.plug, self.mode = plug, "ready"
        self.jobs = queue.Queue()
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.stopped = False
        self.history = []
        self._start, self._grasp, self._kind = start, grasp, mode
        threading.Thread(target=self._render_loop, daemon=True).start()
        self.ready.wait(120)
        if not self.ready.is_set():
            raise RuntimeError("The simulated cell did not start")

    # The OpenGL context belongs to this thread only.
    def _render_loop(self):
        from pxr import Gf
        from generate_corrections import Samples, frame, pose
        from sim_camera import WristCrop
        self.Gf, self.frame, self.pose = Gf, frame, pose
        s = self.s = Samples()
        s.prepare(self.plug)
        self.cam = WristCrop(s.motion.stage)
        self.tool_ref = frame(s.camera) @ s.flip @ np.linalg.inv(s.tool_camera)
        g = self._grasp or [0.0] * 6
        self.E = s.seated @ pose(g[:3], g[3:]) @ np.linalg.inv(s.seated)  # error in the tip frame
        if self._kind == "entry":
            tip = s.rim @ pose([0, 0, -3]) @ s.seated
        else:
            a = self._start if self._start is not None else [0.8, -0.6, 15, 0.4, -0.3, 0.8]
            tip = s.rim @ pose(a[:3], a[3:]) @ s.seated
        self.T = tip @ np.linalg.inv(self.E) @ s.rel
        self.ready.set()
        while True:
            job, out = self.jobs.get()
            try:
                out.put(job())
            except Exception as e:  # return the error to the caller
                out.put(e)

    def _call(self, fn):
        out = queue.Queue()
        self.jobs.put((fn, out))
        r = out.get()
        if isinstance(r, Exception):
            raise r
        return r

    def _render(self):
        s, T = self.s, self.T
        delta = T @ np.linalg.inv(self.tool_ref)
        tip = T @ np.linalg.inv(s.rel) @ self.E
        for name in ("WSG50", "LeftJaw", "RightJaw", "link6"):
            s.ops[name].Set(self.Gf.Matrix4d((delta @ s.reference[name]).T.tolist()))
        s.ops[s.plug].Set(self.Gf.Matrix4d((tip @ s.inv_tip @ s.reference[s.plug]).T.tolist()))
        crop = self.cam.render(s.motion.cam)[:, :, ::-1]
        img = np.full((768, 1024, 3), 90, np.uint8)
        img[152:408, 384:640] = crop
        return img

    def truth(self):
        """Actual tip in the rim frame: x, y, height (mm) and tilt from the socket axis (deg)."""
        s = self.s
        tip = self.T @ np.linalg.inv(s.rel) @ self.E
        rel = np.linalg.inv(s.rim) @ tip @ np.linalg.inv(s.seated)
        angle = np.degrees(np.arccos(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1)))
        return rel[:3, 3] * 1000, angle

    # ---- the cell_api.Cell calls the tools use
    def state(self):
        with self.lock:
            return dict(tcp_pose=matrix_to_pose(self.T @ REPAIRED_TCP_FROM_CONTROLLER), mode=self.mode, position=[0.0] * 6)

    def image_array(self, camera):
        time.sleep(0.05)
        with self.lock:
            return self._call(self._render)

    def move_l(self, pose, speed=0, acceleration=0):
        if self.mode == "freedrive":
            raise RuntimeError("refused: freedrive is on")
        target = pose_to_matrix(pose) @ CONTROLLER_FROM_REPAIRED_TCP
        dist = np.linalg.norm(target[:3, 3] - self.T[:3, 3])
        time.sleep(min(2.0, dist / max(speed, 1e-3)) if speed else 0.2)
        if self.stopped:
            self.stopped = False
            raise RuntimeError("stopped")
        with self.lock:
            self.T = target
        xyz, angle = self.truth()
        self.history.append((xyz, angle))
        print(f"[sim cell] true tip vs socket: x {xyz[0]:+.3f} y {xyz[1]:+.3f} mm, height {xyz[2]:.2f} mm, "
              f"tilt {angle:.2f} deg", flush=True)
        return "done"

    def freedrive(self, on):
        self.mode = "freedrive" if on else "ready"
        return f"freedrive {'on' if on else 'off'} (simulated)"

    def gripper_move(self, width, force):
        return {"width": width, "holding": width < 0.01, "reached_goal": True}

    def stop(self):
        self.stopped = True
        return "stopped (simulated)"
