"""Estimators of the pose service. Each is a callable est(img_bgr, jpeg, ctx) -> dict (JSON-safe), ctx = {"cam", "pose", "frame"}.
Every output carries "ok" (bool); "ms" is added by the service. Nothing here commands the arm or calls cell_api image().

cam2 (look poses approach1, pull_out):
  goal_image  servo/offset.estimate_offset against code/vision/adaptive/refs_seated/cam2/seated_at_<pose>.jpg, as a CORRECTION
              (dx_mm, dy_mm = -Jinv @ [dx_px, dy_px], dyaw_deg = -rot_deg): measured local-only/vision/jacobians/<pose>.json of the main
              checkout when it exists, else NOMINAL 3 px/mm (uncalibrated; mm only meaningful near 0 px). The measured fallback.
  c1          C1 ResNet-18 ONNX (local-only/models/c1/c1.onnx), stage "grasp", the same crop and input as bench/pullout/adapters/c1.py.
              Known real-frame bias (bench P.T5, 2026-12-13): about -1.3 / -5.9 mm and +2.8 deg; logged, NOT subtracted.
              Trained at approach1 only: at pull_out the output is flagged out_of_training_pose.
cam1 (any pose):
  holder_numeric  solution/runtime/seg_check.holder_check, nearest reference: FULL if d_full_min < d_empty (KIT-ADR-008 am.7 decides).
  workspace_clear autorun/workspace_clear.measure (diff / skin against the clear reference).
  cosmos          optional, off the hot path: CosmosWorker (supervisor/cosmos_check.holder_state, 5 votes, ~2 s), a second opinion only.
"""
from __future__ import annotations

import os
import pathlib
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
VISION = HERE.parent
for p in (VISION, VISION / "c1", VISION / "solution" / "runtime", VISION / "autorun", VISION / "supervisor"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

SEATED_REFS = VISION / "adaptive" / "refs_seated"
C1_KNOWN_BIAS = {"dx_mm": -1.3, "dy_mm": -5.9, "dyaw_deg": 2.8, "source": "bench/pullout/reports/2026-12-13-pt5 (real approach1)"}


def main_local_only():
    from servo import jacobian as jac
    return pathlib.Path(os.environ.get("POSE_LOCAL_ONLY") or jac.local_only_root())


# ------------------------------------------------------------------ cam2
class GoalImage:
    name = "goal_image"

    def __init__(self, refs_dir=None, nominal_px_per_mm=3.0, jacobian_root=None):
        self.refs_dir = pathlib.Path(refs_dir) if refs_dir else SEATED_REFS / "cam2"
        self.nominal = float(nominal_px_per_mm)
        self.jacobian_root = jacobian_root
        self._refs, self._jac = {}, {}

    def _ref(self, pose):
        if pose not in self._refs:
            import cv2
            self._refs[pose] = cv2.imread(str(self.refs_dir / f"seated_at_{pose}.jpg"))
        return self._refs[pose]

    def _jacobian(self, pose, frame_wh=None):
        if pose not in self._jac:
            from servo import jacobian as jac
            j = None
            try:
                root = self.jacobian_root or (main_local_only() / "vision" / "jacobians")
                j = jac.load_jacobian(pose, root=root)
            except (OSError, ValueError):
                j = None
            pf = j.get("pixel_frame") if j else None
            if j and j.get("Jinv") and (not pf or frame_wh is None or list(pf) == list(frame_wh)):
                self._jac[pose] = (np.array(j["Jinv"], float), f"MEASURED {jac.jacobian_path(pose, root)}")
            elif j and j.get("Jinv"):
                self._jac[pose] = (np.eye(2) / self.nominal, f"NOMINAL {self.nominal} px/mm, UNCALIBRATED (measured file is for "
                                                             f"{pf}, reference is {list(frame_wh)})")
            else:
                self._jac[pose] = (np.eye(2) / self.nominal, f"NOMINAL {self.nominal} px/mm, UNCALIBRATED")
        return self._jac[pose]

    def __call__(self, img, jpeg, ctx):
        from servo import offset as off
        pose = ctx.get("pose")
        ref = self._ref(pose)
        if ref is None:
            return {"ok": False, "error": f"no seated reference for pose {pose}"}
        cur = img
        if cur.shape[:2] != ref.shape[:2]:
            import cv2
            cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        r = off.estimate_offset(cur, ref)
        Jinv, src = self._jacobian(pose, [ref.shape[1], ref.shape[0]])
        v = Jinv @ (-np.array([r["dx_px"], r["dy_px"]], float))
        ok = r["method"] != "none" and not r.get("error")
        return {"ok": bool(ok), "dx_mm": round(float(v[0]), 3), "dy_mm": round(float(v[1]), 3), "dz_mm": 0.0,
                "dyaw_deg": round(-float(r["rot_deg"]), 3), "conf": round(float(r["conf"]), 4), "method": r["method"],
                "dx_px": round(float(r["dx_px"]), 2), "dy_px": round(float(r["dy_px"]), 2), "rot_deg": round(float(r["rot_deg"]), 3),
                "scale": round(float(r["scale"]), 4), "jacobian": src, "reference": f"seated_at_{pose}.jpg",
                **({"error": r["error"]} if r.get("error") else {})}


class C1:
    name = "c1"
    STAGES = ("grasp", "pre_insert")

    def __init__(self, model_path=None, threads=2):
        self.model_path = model_path
        self.threads = threads
        self.sess = None
        self.load_error = None

    def _load(self):
        import onnxruntime as ort  # lazy: ~/venvs/cell has no onnxruntime
        import preprocess as pp
        path = self.model_path or os.environ.get("POSE_C1_MODEL") or str(main_local_only() / "models" / "c1" / "c1.onnx")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(self.threads)
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.outs = [x.name for x in self.sess.get_outputs()]
        self.stage = pp.stage_onehot("grasp", self.STAGES)
        self.model_path = path

    def __call__(self, img, jpeg, ctx):
        if self.sess is None:
            if self.load_error:
                return {"ok": False, "error": self.load_error}
            try:
                self._load()
            except Exception as e:  # noqa: BLE001  (missing onnxruntime or model: report, keep serving the others)
                self.load_error = f"{type(e).__name__}: {e}"
                return {"ok": False, "error": self.load_error}
        import preprocess as pp
        x = pp.to_input(pp.crop_cam2_u8(img))
        r = self.sess.run(None, {"image": x, "stage": self.stage})
        o = np.asarray(r[0]).reshape(-1)
        sigma = float(np.exp(0.5 * o[4]))
        out = {"ok": True, "dx_mm": round(float(o[0]), 3), "dy_mm": round(float(o[1]), 3), "dz_mm": round(float(o[2]), 3),
               "dyaw_deg": round(float(o[3]), 3), "conf": round(float(np.exp(-sigma)), 4), "sigma": round(sigma, 4), "stage": "grasp",
               "out_of_training_pose": ctx.get("pose") != "approach1", "known_real_bias": C1_KNOWN_BIAS, "bias_subtracted": False}
        if "state" in self.outs:
            p = float(np.asarray(r[self.outs.index("state")]).reshape(-1)[0])
            out.update(p_full=round(p, 4), state="FULL" if p > 0.5 else "EMPTY")
        return out


# ------------------------------------------------------------------ cam1
class HolderNumeric:
    name = "holder_numeric"

    def __init__(self):
        self._refs = None

    def __call__(self, img, jpeg, ctx):
        import seg_check
        if self._refs is None:
            self._refs = seg_check.load_refs()  # four 1920x1200 frames: once, not per frame
        r = seg_check.holder_check(img, self._refs)
        st = r.get("state") or ("FULL" if r["d_full_min"] < r["d_empty"] else "EMPTY")  # F6: FULL | EMPTY | UNSURE
        return {"ok": True, "state": st, "ratio": r.get("ratio"), "d_full_min": r["d_full_min"], "d_empty": r["d_empty"],
                "margin": round(abs(r["d_empty"] - r["d_full_min"]), 2), "rule": "nearest reference with the F6 UNSURE band (KIT-ADR-008 am.7)"}


class WorkspaceClear:
    name = "workspace_clear"

    def __call__(self, img, jpeg, ctx):
        import workspace_clear as wc
        m = wc.measure(img)
        return {"ok": True, **m}


class CosmosWorker:
    """Second opinion on the cam1 holder state, in its own thread, at most one request every `period_s` (a shared vLLM). The service
    submits every cam1 frame; the worker takes the newest one when it is free. last() is the newest finished answer with its frame."""

    def __init__(self, period_s=15.0, holder_state=None):
        self.period_s = float(period_s)
        self._fn = holder_state
        self._lock = threading.Lock()
        self._pending = None
        self._last = None
        self._next_t = 0.0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self.thread = threading.Thread(target=self._run, name="cosmos", daemon=True)
        self.thread.start()

    def submit(self, jpeg, frame, capture_t):
        with self._lock:
            self._pending = (jpeg, frame, capture_t)
        self._wake.set()

    def last(self):
        with self._lock:
            return dict(self._last) if self._last else None

    def stop(self):
        self._stop.set()
        self._wake.set()

    def _run(self):
        fn = self._fn
        if fn is None:
            import cosmos_check
            fn = cosmos_check.holder_state
        while not self._stop.is_set():
            self._wake.wait(1.0)
            self._wake.clear()
            if time.time() < self._next_t:
                continue
            with self._lock:
                job, self._pending = self._pending, None
            if job is None:
                continue
            self._next_t = time.time() + self.period_s
            jpeg, frame, capture_t = job
            t0 = time.monotonic()
            try:
                a = fn(jpeg)
            except Exception as e:  # noqa: BLE001
                a = {"error": f"{type(e).__name__}: {e}"}
            rec = {"frame": frame, "capture_t": capture_t, "answered_t": time.time(), "ms": int((time.monotonic() - t0) * 1000)}
            if a is None:
                rec.update(ok=False, error="cosmos unreachable")
            elif "error" in a and "state" not in a:
                rec.update(ok=False, error=a["error"])
            else:
                rec.update(ok=a.get("state") is not None, state=a.get("state"), votes=a.get("votes"), confidence=a.get("confidence"),
                           decides=False)
            with self._lock:
                self._last = rec


def default_estimators(c1_threads=2):
    """{cam: {pose_or_*: [estimators]}}; '*' = any pose (also none)"""
    gi, c1 = GoalImage(), C1(threads=c1_threads)
    return {"cam2": {"approach1": [gi, c1], "pull_out": [gi, c1]},
            "cam1": {"*": [HolderNumeric(), WorkspaceClear()]}}
