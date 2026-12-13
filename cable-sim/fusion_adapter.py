"""The fused network behind PR #11's estimator interface (experiments/cell04/code/vision/adaptive/estimators.py).

    from fusion_adapter import FusionEstimator
    est = FusionEstimator(weights_dir, plug="SFP")            # est.ref == "success": residual = answer (no compose with a prior)
    a = est.estimate(cam2_bgr, cam1_bgr, tcp_pose=state["tcp_pose"])
    a -> {"dx_mm","dy_mm","dz_mm","dyaw_deg","conf","info"} in the TOOL frame, as PR #11 expects, plus
         info["D"]          the full 4x4 relative tool move (X_new = X @ D), tilt included,
         info["tilt_deg"]   the part of the rotation PR #11's tool_delta_T (x, y, z, yaw) cannot express,
         info["status"]     the controller's decision: move | look_again | aligned | give_up, info["socket"] the raw network answer.
For a tilt above ~0.3 deg use info["D"] with correct.solve_relative(fk, q_now, D) and guard.check_target(X @ D) instead of the
four numbers, or the tilt is left uncorrected.
The adapter keeps the controller state (coarse/fine stage, averaging): call reset() at the start of every approach.
"""
import json
import math
import pathlib

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import fusion_controller as fc
from fusion_model import Estimator

HERE = pathlib.Path(__file__).resolve().parent
KEYS = ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")


class FusionEstimator:
    ref = "success"
    calibrated = True

    def __init__(self, weights, plug, frames=HERE / "fusion_frames.json", cam1_calibration=HERE.parent / "calibrations/cam1_20261213.json",
                 **controller):
        self.plug, self.name = plug, f"fusion_{plug}"
        self.frames = fc.Frames.load(frames)
        self.cal = json.loads(pathlib.Path(cam1_calibration).read_text())
        self.nets = {s: Estimator(pathlib.Path(weights) / f"{plug}_{s}.pt") for s in ("coarse", "fine")}
        self.ctl = fc.Controller(**controller)

    def reset(self, stage="coarse"):
        self.ctl.reset(stage)

    def estimate(self, cam2_bgr, cam1_bgr=None, tcp_pose=None):
        if tcp_pose is None:
            return {"error": "fusion estimator needs tcp_pose (cam1 crop centre and the tool move)"}
        try:
            centre = fc.cam1_centre(tcp_pose, self.frames, self.plug, self.cal) if cam1_bgr is not None else None
            stage = self.ctl.stage
            r = self.nets[stage].estimate(cam2_bgr, cam1_bgr, centre)
            mu = [r[k] for k in KEYS]
            sg = [r["sigma"][k] for k in KEYS]
            act = self.ctl.update(mu, sg)
            D = fc.tool_delta(tcp_pose, self.frames, self.plug, act["d_mm"], act["phi_deg"], act["height_mm"])
        except Exception as e:  # noqa: BLE001  (an error is "no answer" for the caller)
            return {"error": f"{type(e).__name__}: {e}"}
        rv = Rot.from_matrix(D[:3, :3]).as_rotvec()
        yaw, tilt = math.degrees(rv[2]), math.degrees(float(np.linalg.norm(rv[:2])))
        conf = float(math.exp(-(np.linalg.norm(sg[:2]) / 1.0 + np.linalg.norm(sg[2:5]) / 3.0)))
        return {"dx_mm": float(D[0, 3] * 1000), "dy_mm": float(D[1, 3] * 1000), "dz_mm": float(D[2, 3] * 1000), "dyaw_deg": yaw,
                "conf": conf,
                "info": {"status": act["status"], "stage": stage, "next_stage": act["stage"], "views": r["views_used"],
                         "socket": dict(zip(KEYS, mu)), "sigma": dict(zip(KEYS, sg)), "tilt_deg": tilt, "D": D.tolist(),
                         "cam1_centre": None if centre is None else [float(v) for v in centre]}}
