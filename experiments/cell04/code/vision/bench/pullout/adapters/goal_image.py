"""Goal-image offset (code/vision/servo/offset.py) as a benchmark method.

estimate_offset(cam2, goal_cam2) gives the pixel shift and the image rotation of the current view against the goal view. Pixels become a
tool-frame move with a Jacobian J (px per mm, [dx_px, dy_px] = J @ [tx_mm, ty_mm]; servo/jacobian.py): correction_mm = -Jinv @ [dx_px, dy_px].
The yaw correction is -rot_deg / k, k = image degrees per tool degree (default 1.0).

Where J comes from (the report says which one was used), in this order:
  (a) MEASURED: local-only/vision/jacobians/<pose>.json (servo/jacobian.py, four +-2 mm test moves at the look pose), used when it exists and
      has a usable Jinv. --opt goal_image.jacobian=<file> names another file; --opt goal_image.jacobian=fit skips (a).
  (b) FITTED from the dataset: a least-squares fit on the calibration split (ctx.calibration): shift_px = -J @ gt_correction_mm (moving by the
      correction undoes the shift), and k from rot_deg = -k * gt_dyaw. Needs >= 6 calibration samples whose gt spans > 0.5 mm / 0.5 deg
      (cond(J) < 50). The fit is on samples the benchmark does not score.
  (c) NOMINAL (fallback so the harness still runs, e.g. on a taught-pose set where gt is 0 and nothing can be fitted): J = 3 px/mm * I,
      k = 1. UNCALIBRATED: mm numbers are only meaningful when the pixel shift is ~0. The report flags it.
Options (--opt goal_image.<key>=<value>): jacobian, bottom_frac (0.5), undistort (0/1), yaw_k, nominal_px_per_mm, min_conf (0.0).
Frames of a size other than the goal's are resized to the goal; pixels are goal-frame pixels.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
VISION = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, VISION)

from method import Method  # noqa: E402
from servo import jacobian as jac  # noqa: E402
from servo import offset as off  # noqa: E402


class GoalImage(Method):
    name = "goal_image"
    needs = {"cam2", "goal"}
    uses_calibration = True
    description = "goal-image offset (ECC / phase correlation / ORB) + Jacobian"

    def setup(self, ctx):
        o = ctx.options
        self.bottom = float(o.get("bottom_frac", off.DEFAULT_MASK_BOTTOM))
        self.undist = str(o.get("undistort", "0")) in ("1", "true", "yes")
        self.min_conf = float(o.get("min_conf", 0.0))
        self.k = float(o.get("yaw_k", 1.0))
        self.source = None
        self.Jinv = None
        pose = (ctx.dataset.meta.get("pose") if ctx.dataset is not None else None) or "approach1"
        want = o.get("jacobian", "auto")
        if want != "fit":
            j = self._measured(want, pose)
            if j is not None:
                self.Jinv, self.J = np.array(j["Jinv"], float), np.array(j["J"], float)
                self.source = f"MEASURED ({j['_path']}, cond {j.get('cond', float('nan')):.1f}, rms {j.get('rms_px', float('nan')):.2f} px)"
        if self.Jinv is None and want != "measured":
            self._fit(ctx)
        if self.Jinv is None:
            a = float(o.get("nominal_px_per_mm", 3.0))
            self.J, self.Jinv = a * np.eye(2), np.eye(2) / a
            self.source = f"NOMINAL {a} px/mm * I, UNCALIBRATED (no measured file, no usable calibration split)"
        ctx.notes.append(f"goal_image Jacobian: {self.source}; yaw k = {self.k:.3f} image deg per tool deg; J = {np.round(self.J, 3).tolist()}")

    @staticmethod
    def _measured(want, pose):
        import json
        import pathlib
        p = pathlib.Path(want) if want not in ("auto", "measured") else jac.jacobian_path(pose)
        if not p.is_file():
            return None
        j = json.loads(p.read_text())
        if not j.get("Jinv") or not j.get("J"):
            return None
        j["_path"] = str(p)
        return j

    def _raw(self, s):
        """estimate_offset result for a Sample (calibration) or a SampleView"""
        cur, goal = getattr(s, "cam2", None), getattr(s, "goal_cam2", None)
        if cur is None or goal is None:
            return {"method": "none", "error": "missing image"}
        if cur.shape[:2] != goal.shape[:2]:
            import cv2
            cur = cv2.resize(cur, (goal.shape[1], goal.shape[0]), interpolation=cv2.INTER_AREA)
        return off.estimate_offset(cur, goal, bottom_frac=self.bottom, undistort=self.undist)

    def _fit(self, ctx):
        M, P, Y, R = [], [], [], []
        for s in ctx.calibration:
            v = s.view({"cam2", "goal"})
            r = self._raw(v)
            if r["method"] == "none":
                continue
            M.append([s.gt["dx_mm"], s.gt["dy_mm"]])
            P.append([-r["dx_px"], -r["dy_px"]])
            Y.append(s.gt["dyaw_deg"])
            R.append(r["rot_deg"])
        M, P = np.array(M), np.array(P)
        if len(M) >= 6 and M.std(axis=0).min() > 0.5:
            fit = jac.fit_jacobian(M, P)
            if fit["Jinv"] is not None and fit["cond"] < 50:
                self.J, self.Jinv = np.array(fit["J"]), np.array(fit["Jinv"])
                self.source = (f"FITTED on {len(M)} calibration samples of the dataset by least squares (cond {fit['cond']:.1f}, "
                               f"rms {fit['rms_px']:.2f} px)")
                Y, R = np.array(Y), np.array(R)
                if "yaw_k" not in ctx.options and Y.std() > 0.5:
                    self.k = float(-(R * Y).sum() / (Y * Y).sum()) or 1.0
                return
        ctx.notes.append(f"goal_image: calibration split unusable for a fit ({len(M)} answered samples, need >= 6 with gt spread > 0.5 mm)")

    def estimate(self, s):
        r = self._raw(s)
        if r["method"] == "none" or r.get("error") or r["conf"] < self.min_conf:
            return None
        dx, dy = jac.px_to_mm((r["dx_px"], r["dy_px"]), self.Jinv)
        return {"dx_mm": dx, "dy_mm": dy, "dz_mm": 0.0, "dyaw_deg": -r["rot_deg"] / self.k, "conf": float(r["conf"]),
                "info": {"method": r["method"], "dx_px": r["dx_px"], "dy_px": r["dy_px"], "rot_deg": r["rot_deg"]}}


METHOD = GoalImage
