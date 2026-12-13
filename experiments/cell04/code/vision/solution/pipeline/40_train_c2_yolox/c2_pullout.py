"""C2 (YOLOX boxes) -> pull-out correction (plan pose-pullout-benchmark P.T5). numpy + cv2 + onnxruntime; the same code runs on the
Brev instance (fit) and in the benchmark adapter on the laptop CPU (bench/pullout/adapters/c2_yolox.py).

The exported YOLOX graph (train.sh: --decode_in_inference) takes images (1,3,S,S) float BGR 0-255, letterboxed with pad 114 at the
top-left (YOLOX preproc: ratio r = min(S/h, S/w), no centring), and returns (1, N, 5 + C) = cx cy w h obj cls.. in input pixels.
`detect` undoes the letterbox and applies score filter + per-class NMS.

Vanilla YOLOX has no keypoints, so the offset comes from boxes. At approach1 cam2 sees the two plug holders (plug_holder, 2 boxes, left one
holds plug 1) and the lower edge of the board. Features (cam2 pixels): centres of the left and right holder, angle and length of the line
through them (image rotation and scale), board box x1, x2, y2 (the top is cut by the frame). A ridge-regularised affine map features ->
(dx_mm, dy_mm, dz_mm, dyaw_deg) is fitted on the TRAINING frames only (fit_offset.py) and stored in c2_offset.json. State FULL when an
sfp_plug box (score >= state_thr) has its centre inside the left holder box widened by 50 percent, else EMPTY.
"""
from __future__ import annotations

import json
import math

import numpy as np

CLASSES = ("sfp_plug", "sc_plug", "plug_holder", "port_a_cage", "port_b_adapter", "board")
FEATURES = ("hl_cx", "hl_cy", "hr_cx", "hr_cy", "h_angle_deg", "h_len", "b_x1", "b_x2", "b_y2")
KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")


def letterbox(bgr, size):
    h, w = bgr.shape[:2]
    r = min(size / h, size / w)
    import cv2
    img = cv2.resize(bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    out = np.full((size, size, 3), 114.0, np.float32)
    out[: img.shape[0], : img.shape[1]] = img
    return out.transpose(2, 0, 1)[None].copy(), r


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        order = order[1:][inter / (a + b - inter + 1e-9) <= thr]
    return keep


def decode(pred, r, score_thr=0.3, nms_thr=0.45):
    """pred (N, 5+C) decoded YOLOX output -> list of {"category", "xyxy" (original pixels), "score"}"""
    p = pred.reshape(-1, pred.shape[-1])
    cls = p[:, 5:].argmax(1)
    sc = p[:, 4] * p[:, 5:].max(1)
    m = sc >= score_thr
    p, cls, sc = p[m], cls[m], sc[m]
    xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1) / r
    out = []
    for c in np.unique(cls):
        ix = np.where(cls == c)[0]
        for k in nms(xyxy[ix], sc[ix], nms_thr):
            out.append({"category": CLASSES[int(c)], "xyxy": [float(v) for v in xyxy[ix[k]]], "score": float(sc[ix[k]])})
    return out


class Detector:
    def __init__(self, onnx_path, size=640, threads=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = int(self.sess.get_inputs()[0].shape[2] or size)

    def __call__(self, bgr, score_thr=0.3):
        x, r = letterbox(bgr, self.size)
        return decode(self.sess.run(None, {self.inp: x})[0], r, score_thr)


def _centre(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def features(dets):
    """detections (or ground-truth boxes with score 1) -> (feature vector, info) or (None, reason)"""
    hold = sorted((d for d in dets if d["category"] == "plug_holder"), key=lambda d: -d.get("score", 1.0))[:2]
    board = max((d for d in dets if d["category"] == "board"), key=lambda d: d.get("score", 1.0), default=None)
    if len(hold) < 2:
        return None, f"{len(hold)} plug_holder boxes"
    if board is None:
        return None, "no board box"
    hl, hr = sorted(hold, key=lambda d: _centre(d["xyxy"])[0])
    (lx, ly), (rx, ry) = _centre(hl["xyxy"]), _centre(hr["xyxy"])
    v = [lx, ly, rx, ry, math.degrees(math.atan2(ry - ly, rx - lx)), math.hypot(rx - lx, ry - ly),
         board["xyxy"][0], board["xyxy"][2], board["xyxy"][3]]
    return np.array(v, float), {"hl": hl["xyxy"], "hr": hr["xyxy"]}


def state_of(dets, hl_xyxy, thr=0.5):
    x1, y1, x2, y2 = hl_xyxy
    w, h = x2 - x1, y2 - y1
    for d in dets:
        if d["category"] == "sfp_plug" and d.get("score", 1.0) >= thr:
            cx, cy = _centre(d["xyxy"])
            if x1 - 0.25 * w <= cx <= x2 + 0.25 * w and y1 - 0.25 * h <= cy <= y2 + 0.75 * h:
                return "FULL"
    return "EMPTY"


def fit(X, Y, ridge=1e-3):
    """standardised ridge least squares; -> dict for c2_offset.json"""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    A = np.linalg.solve(Z.T @ Z + ridge * len(X) * np.diag([1.0] * X.shape[1] + [0.0]), Z.T @ Y)
    res = Y - Z @ A
    return {"features": list(FEATURES), "outputs": list(KEYS), "mu": mu.tolist(), "sd": sd.tolist(), "A": A.tolist(), "ridge": ridge,
            "n": int(len(X)), "train_mae": dict(zip(KEYS, np.abs(res).mean(0).tolist()))}


def predict(model, x):
    z = np.append((np.asarray(x, float) - np.array(model["mu"])) / np.array(model["sd"]), 1.0)
    return dict(zip(KEYS, (z @ np.array(model["A"])).tolist()))


def load_offset(path):
    return json.loads(open(path).read())
