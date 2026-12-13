"""Offset estimators for the adaptive round: the pull-out benchmark adapters (code/vision/bench/pullout/adapters/) behind one interface.

    est = load("goal_image")           # or "c1" / "c2" (c2_yolox); unknown or not yet present -> EstimatorUnavailable (refused before motion)
    net = load_fusion(cfg)             # --fusion: Kosma's + Michal's networks, estimate(cam2_bgr, cam1_bgr, tcp_pose) (fusion_estimator.py)
    a = est.estimate(cam2_bgr)         # {"dx_mm","dy_mm","dz_mm","dyaw_deg","conf","info"} or None (no answer)
    r = residual(a, desired, est.ref)  # tool-frame move from where the image was taken to the pose the round wants

What an answer means (est.ref):
  "taught"   the correction back to the TAUGHT approach1 view (goal_image, and C1 / C2 trained on synthetic or commanded-offset data). They
             register the arm against the scene above the masked bottom half of cam2 (holder, board, table), not the plug between the fingers.
             The round wants taught + prior, so residual = compose(answer, desired): raw answers would undo the prior.
  "success"  the correction to the pose where the grasp WORKED (a C1 fine-tuned on real rounds by retrain.sh, sidecar "target_ref":
             "success"): residual = answer.
Default refs: goal_image taught, c1 taught unless its sidecar says success, c2 taught; --estimator-ref overrides.

goal_image needs the cam2 Jacobian at approach1 (local-only/vision/jacobians/approach1.json); without it the adapter falls back to a NOMINAL
3 px/mm (uncalibrated): est.calibrated is False and the live round measures J first (round.py, measure_jacobian). Frames of another size than the
goal frame (stream 960x720 vs teach 1024x768) are resized to the goal frame by the adapter; pixel numbers are goal-frame pixels.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import sys
import types

from common import TASK, VISION, compose, models_dir, program_dir, PROGRAM

BENCH = VISION / "bench" / "pullout"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

ADAPTERS = {"goal_image": "goal_image", "c1": "c1", "c2": "c2_yolox", "c2_yolox": "c2_yolox"}
DEFAULT_REF = {"goal_image": "taught", "c1": "taught", "c2_yolox": "taught"}


class EstimatorUnavailable(RuntimeError):
    pass


from common import seated_dir  # noqa: E402

SEATED_GOAL = seated_dir() / "cam2" / "seated_at_approach1.jpg"  # refs_seated, or refs_seated_sim under VISION_BACKEND=sim


def load_goal(goal=None, program=PROGRAM):
    """(bgr, path) of the goal cam2 frame: `goal` (a file, or "teach" for the program's taught approach1 frame of run 5) or by default the
    seated reference at approach1 captured from the stream by the main session (refs_seated/cam2/seated_at_approach1.jpg: same 960x720
    stream frame, today's scene, no ChArUco board in view)"""
    import cv2
    if goal is None and SEATED_GOAL.is_file():
        goal = SEATED_GOAL
    if goal == "teach":
        goal = None
    if goal:
        img = cv2.imread(str(goal))
        if img is None:
            raise FileNotFoundError(goal)
        return img, str(goal)
    from servo import goals
    img, info = goals.load_goal(str(program_dir(program)), "grasp")
    return img, info["path"]


class Estimator:
    def __init__(self, name, method, goal_bgr, goal_path, ref, notes):
        self.name, self.method, self.goal, self.goal_path, self.ref, self.notes = name, method, goal_bgr, goal_path, ref, notes

    @property
    def calibrated(self):
        src = getattr(self.method, "source", None)
        return src is None or not str(src).startswith("NOMINAL")

    def estimate(self, cam2_bgr, cam1_bgr=None, tcp_pose=None):   # tcp_pose: for the 6-DoF networks (load_fusion); ignored here
        view = types.SimpleNamespace(id="live", pose="approach1", source="adaptive", state_hint=None, cam2=cam2_bgr, cam1=cam1_bgr,
                                     goal_cam2=self.goal, goal_cam1=None, intrinsics=None)
        try:
            a = self.method.estimate(view)
        except Exception as e:  # noqa: BLE001  (an adapter error is "no answer", logged by the caller)
            return {"error": f"{type(e).__name__}: {e}"}
        if a is None:
            return None
        a = dict(a)
        a.setdefault("dz_mm", 0.0)
        a.setdefault("conf", 1.0)
        return a


def _model_options(adapter):
    """options for a learned adapter: the current model of local-only/models (c1_current.onnx), its sidecar ref"""
    opts, ref = {}, None
    if adapter == "c1":
        m = models_dir() / "c1_current.onnx"
        if m.is_file():
            opts["model"] = str(m)
            side = m.with_suffix(".json")
            if side.is_file():
                ref = json.loads(side.read_text()).get("target_ref")
    return opts, ref


def load(name="goal_image", ref=None, goal=None, program=PROGRAM, options=None, jacobian_file=None):
    adapter = ADAPTERS.get(name)
    if adapter is None:
        raise EstimatorUnavailable(f"unknown estimator {name!r} (known: {', '.join(sorted(ADAPTERS))})")
    try:
        mod = importlib.import_module(f"adapters.{adapter}")
    except ModuleNotFoundError as e:
        raise EstimatorUnavailable(f"estimator {name}: adapters/{adapter}.py is not there yet ({e}); use --estimator goal_image") from e
    from method import Context
    opts, side_ref = _model_options(adapter)
    opts.update(options or {})
    if jacobian_file:
        opts["jacobian"] = str(jacobian_file)
    goal_bgr, goal_path = load_goal(goal, program)
    notes = []
    ctx = Context(dataset=None, calibration=[], options=opts, workdir=None, log=notes.append, notes=notes)
    cls = mod.METHOD[0] if isinstance(mod.METHOD, (list, tuple)) else mod.METHOD
    m = cls()
    m.setup(ctx)
    return Estimator(name, m, goal_bgr, goal_path, ref or side_ref or DEFAULT_REF.get(adapter, "taught"), notes)


def load_fusion(cfg=None):
    """the team's insertion networks (Kosma's fused cam1 + cam2 net, Michal's wrist net) behind the same estimate() call, with
    estimate(cam2_bgr, cam1_bgr, tcp_pose): see fusion_estimator.py (KIT-ADR-008 am.21 add.1). ref "success": residual = answer. Missing
    weights do not raise: that network answers with its error and insert_stage's agreement gate falls back to our estimate."""
    import fusion_estimator
    return fusion_estimator.load(cfg)


def residual(answer, desired, ref):
    """tool-frame move from the pose the image was taken at to the pose the round wants (see the module text)"""
    a = {k: float(answer.get(k, 0.0)) for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}
    if ref == "success":
        return a
    r = compose(a, desired)
    return {k: r[k] for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}
