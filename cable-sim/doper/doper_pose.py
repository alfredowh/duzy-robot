"""Parked plug pose from one overhead RGB image with a trained DOPER model.

The DOPER model detects one plug, predicts 48 image keypoints and solves PnP.
This module converts that pose to the frames that the simulator controller uses
(parked_pose.Estimate):

  plug   = camera-to-world @ DOPER pose @ doper_from_usd_model
  holder = plug @ inverse(holder_from_usd_model)      (nominal seating)
  pick   = plug @ Grip, with the rotation from grasp.grasp_axes(label)
  pull   = holder rotation @ mount rotation @ grasp.pull_axis(label)

Only the RGB image, the 3 x 4 camera projection and local CAD data go in.
No simulator pose goes into inference.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import rq

DOPER = Path(__file__).resolve().parent
SIM = DOPER.parent
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))
UPSTREAM = DOPER / "upstream"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from grasp import grasp_axes, pull_axis  # noqa: E402

LABELS = {"sfp": "SFP", "sc": "SC"}


@dataclass
class Estimate:
    holder: np.ndarray
    plug: np.ndarray
    pick: np.ndarray
    pull: np.ndarray
    scores: tuple
    # DOPER outputs that set the grasp, for the run record.
    detection_score: float = 0.0
    reproj_error_px: float = float("nan")
    keypoints_used: int = 0
    bbox_xyxy: tuple = ()
    inference_s: float = 0.0


def decompose(P):
    """Split a 3 x 4 world-to-pixel projection into K and the world-to-camera transform."""
    K, Rm = rq(P[:, :3])
    S = np.diag(np.sign(np.diag(K)))
    K, Rm = K @ S, S @ Rm
    t = np.linalg.solve(K, P[:, 3])
    if np.linalg.det(Rm) < 0:
        Rm, t = -Rm, -t
    scale = K[2, 2]
    K = K / scale
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rm, t
    return K, T


def gray_world(bgr):
    """Scale each channel so that the three channel means are equal."""
    f = bgr.astype(np.float32)
    mean = f.reshape(-1, 3).mean(0)
    return np.clip(f * (mean.mean() / np.maximum(mean, 1e-3)), 0, 255).astype(np.uint8)


class DoperPlugEstimator:
    def __init__(self, label, checkpoint, objects=DOPER / "work/objects", device="cuda",
                 score_thr=0.3, kp_score_thr=0.3, max_reproj_px=4.0, min_keypoints=12,
                 tile=640, stride=None, white_balance=True):
        import cv2  # noqa: F401
        from doper.config import DataConfig, DoperConfig, ModelConfig
        from doper.infer import load_model
        from doper.keypoints import load_keypoints_3d
        from doper.performance import resolve_device

        self.label = label.lower()
        obj = Path(objects) / self.label
        frames = json.loads((obj / "usd_frame.json").read_text())
        self.doper_from_model = np.array(frames["doper_from_usd_model"])
        self.mount = np.array(frames["holder_from_usd_model"])
        grasp = np.array(frames["grip_in_usd_model"])
        grasp[:3, :3] = grasp_axes(LABELS[self.label])
        self.grasp = grasp
        self.pull = pull_axis(LABELS[self.label])
        self.device = resolve_device(device)
        self.cfg = DoperConfig(data=DataConfig(root="."),
                               model=ModelConfig(pretrained=False, num_keypoints=48))
        self.model = load_model(checkpoint, self.cfg, self.device)
        self.keypoints_3d = load_keypoints_3d(str(obj / "keypoints_3d.json"))
        self.score_thr, self.kp_score_thr = score_thr, kp_score_thr
        self.max_reproj_px, self.min_keypoints = max_reproj_px, min_keypoints
        # The plug is about 150 px long in the 1920 x 1200 overhead image. A full-frame
        # detection pass (640 px input) sees it at only about 50 px, so run DOPER on
        # overlapping square tiles at full resolution. Set tile=0 for one full-frame pass.
        self.tile, self.stride = tile, stride or max(tile // 2, 1)
        # The training renders have neutral light. The Isaac Sim overhead frames have a
        # strong yellow cast, and the model then detects nothing. A gray-world white
        # balance on the full frame removes the cast.
        self.white_balance = white_balance

    def detect(self, bgr, K):
        from doper.infer import infer_image

        def run(image, Kc):
            return infer_image(self.model, image, self.cfg, self.device, score_thr=self.score_thr,
                               keypoints_3d=self.keypoints_3d, camera_matrix=Kc,
                               dist_coeffs=np.zeros(5))
        h, w = bgr.shape[:2]
        if not self.tile or max(h, w) <= self.tile:
            return run(bgr, K)

        def starts(n):
            last = max(n - self.tile, 0)
            return sorted({*range(0, last + 1, self.stride), last})
        dets = []
        for y0 in starts(h):
            for x0 in starts(w):
                Kc = K.copy()
                Kc[0, 2] -= x0
                Kc[1, 2] -= y0
                crop = np.ascontiguousarray(bgr[y0:y0 + self.tile, x0:x0 + self.tile])
                for d in run(crop, Kc):
                    # PnP used the crop intrinsics, so the pose is already in camera axes.
                    d.bbox_xyxy = d.bbox_xyxy + np.array([x0, y0, x0, y0])
                    d.keypoints = d.keypoints + np.array([x0, y0])
                    x1, y1, x2, y2 = d.bbox_xyxy
                    # Drop boxes cut by an inner tile edge; a neighbouring tile sees them whole.
                    margin = 4
                    if ((x1 < x0 + margin and x0 > 0) or (y1 < y0 + margin and y0 > 0)
                            or (x2 > x0 + self.tile - margin and x0 + self.tile < w)
                            or (y2 > y0 + self.tile - margin and y0 + self.tile < h)):
                        continue
                    dets.append(d)
        return sorted(dets, key=lambda d: -d.score)

    def estimate(self, rgb, P):
        """Return an Estimate, or raise RuntimeError when the frame is rejected."""
        import cv2
        import torch
        K, T_cw = decompose(np.asarray(P, float))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        if self.white_balance:
            bgr = gray_world(bgr)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        dets = self.detect(bgr, K)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        dets = [d for d in dets if d.rvec is not None]
        if not dets:
            raise RuntimeError(f"{self.label}: no detection with a PnP pose ({dt*1e3:.0f} ms)")
        d = max(dets, key=lambda d: d.score)
        used = int((d.keypoint_scores >= self.kp_score_thr).sum())
        if d.reproj_error_px > self.max_reproj_px or used < self.min_keypoints:
            raise RuntimeError(f"{self.label}: rejected, reprojection {d.reproj_error_px:.2f} px, "
                               f"{used} keypoints, score {d.score:.2f}")
        T_co = np.eye(4)
        T_co[:3, :3] = cv2.Rodrigues(np.asarray(d.rvec, float))[0]
        T_co[:3, 3] = np.asarray(d.tvec, float).reshape(3)
        plug = np.linalg.inv(T_cw) @ T_co @ self.doper_from_model
        holder = plug @ np.linalg.inv(self.mount)
        pull = (holder @ self.mount)[:3, :3] @ self.pull
        return Estimate(holder, plug, plug @ self.grasp, pull,
                        (float(d.score), float(d.score)), float(d.score),
                        float(d.reproj_error_px), used,
                        tuple(float(v) for v in d.bbox_xyxy), dt)
