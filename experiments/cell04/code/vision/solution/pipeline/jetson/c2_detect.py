#!/usr/bin/env python3
"""C2 detector service logic for the Jetson: POST /detect (KIT-ADR-008 am.2, YOLOX ONNX with decoded boxes from 40_train_c2_yolox).

    POST /detect {"camera": "cam1"|"cam2", "jpeg_b64": "<JPEG, base64>", "conf": 0.3 (optional), "nms": 0.45 (optional)}
              -> {"detections": [{"cls": "sfp_plug", "cls_id": 0, "score": 0.91, "box_xyxy": [x1, y1, x2, y2]}, ...],   (original image px,
                  sorted by score, at most 50)
                  "image_size": [w, h], "ms": 12.3, "model": "yolox-s:onnx", "backend": "onnx"|"stub", "camera": "cam1"}
    GET  /health additionally lists "c2": {"backend", "model", "classes"} (see infer_server_c2.py).
A "stub" backend (no model / no runtime) answers detections [] and backend "stub": the caller treats that as "no detection" and falls back
to the classical segmentation (cam1) or the goal-image servo. Any target derived from a detection still passes guard.py (KIT-ADR-012).
Model files in ~/team04/vision/models/: c2.onnx + c2.json (sidecar: classes, input size; written by 40_train_c2_yolox/train.sh).
Needs numpy + cv2 (present on the Jetson host); onnxruntime only for the onnx backend (NOT on the host: it runs inside the container or a
venv under ~/team04, see the runbook). stdlib + numpy + cv2 only otherwise. Never talks to the cell.
"""
from __future__ import annotations

import base64
import binascii
import json
import pathlib
import threading
import time

import numpy as np

DEFAULT_CLASSES = ["sfp_plug", "sc_plug", "plug_holder", "port_a_cage", "port_b_adapter", "board"]
MAX_DET = 50


def letterbox(img_bgr, size):
    """YOLOX preproc: resize keeping the aspect ratio into the top-left of a size x size canvas padded with 114. Returns (CHW float32 0-255, ratio)."""
    import cv2
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    res = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = res
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32), r


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(a_i + a_r - inter, 1e-9)
        order = rest[iou <= thr]
    return keep


def decode(out, ratio, img_wh, classes, conf=0.3, nms_thr=0.45):
    """out (1, N, 5 + C): cx cy w h obj cls... in input pixels (YOLOX with --decode_in_inference). Class-wise NMS. Boxes clipped to the image."""
    o = np.asarray(out, dtype=np.float64).reshape(-1, 5 + len(classes))
    scores_all = o[:, 4:5] * o[:, 5:]
    cls_id = scores_all.argmax(1)
    score = scores_all[np.arange(len(o)), cls_id]
    m = (score >= conf) & np.all(np.isfinite(o[:, :4]), axis=1)
    o, cls_id, score = o[m], cls_id[m], score[m]
    if not len(o):
        return []
    xyxy = np.stack([o[:, 0] - o[:, 2] / 2, o[:, 1] - o[:, 3] / 2, o[:, 0] + o[:, 2] / 2, o[:, 1] + o[:, 3] / 2], 1) / ratio
    w, h = img_wh
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    dets = []
    for c in np.unique(cls_id):
        idx = np.where(cls_id == c)[0]
        for k in nms(xyxy[idx], score[idx], nms_thr):
            j = idx[k]
            dets.append({"cls": classes[int(c)], "cls_id": int(c), "score": round(float(score[j]), 4), "box_xyxy": [round(float(v), 1) for v in xyxy[j]]})
    dets.sort(key=lambda d: -d["score"])
    return dets[:MAX_DET]


class StubDetector:
    name = "stub"
    providers = []
    size = 640

    def run(self, chw):
        return None


class OnnxDetector:
    name = "onnx"

    def __init__(self, path, size=640):
        import onnxruntime as ort
        avail = ort.get_available_providers()
        self.providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = 2, 1
        self.sess = ort.InferenceSession(str(path), so, providers=self.providers)
        self.input = self.sess.get_inputs()[0].name
        self.size = size

    def run(self, chw):
        return self.sess.run(None, {self.input: chw[None]})[0]


def load_detector(model_dir, log=print):
    d = pathlib.Path(model_dir)
    side = {"model": "none", "classes": DEFAULT_CLASSES, "input": [1, 3, 640, 640]}
    if (d / "c2.json").is_file():
        side.update(json.loads((d / "c2.json").read_text()))
    try:
        if not (d / "c2.onnx").is_file():
            raise FileNotFoundError("no c2.onnx")
        return OnnxDetector(d / "c2.onnx", int(side["input"][-1])), side
    except Exception as e:  # missing runtime or file: stub, never an error for the caller
        log(f"c2 backend onnx not available: {type(e).__name__}: {e}")
    return StubDetector(), {**side, "model": "stub"}


class DetectService:
    def __init__(self, detector, side, log=print):
        self.det, self.side, self.log = detector, side, log
        self.classes = list(side.get("classes") or DEFAULT_CLASSES)
        self.lock = threading.Lock()
        self.model_name = "stub" if detector.name == "stub" else f"{side.get('model', 'c2')}:{detector.name}"

    def health(self):
        return {"backend": self.det.name, "model": self.model_name, "classes": self.classes}

    def detect(self, req):
        import cv2
        t0 = time.perf_counter()
        if not isinstance(req, dict):
            raise ValueError("body must be a JSON object")
        cam = req.get("camera", "cam2")
        if cam not in ("cam1", "cam2"):
            raise ValueError("camera must be cam1 or cam2")
        try:
            jpeg = base64.b64decode(req.get("jpeg_b64") or "", validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("jpeg_b64 is not valid base64")
        if jpeg[:2] != b"\xff\xd8":
            raise ValueError("jpeg_b64 is not a JPEG")
        conf, nms_thr = float(req.get("conf", 0.3)), float(req.get("nms", 0.45))
        if not (0.0 < conf < 1.0 and 0.0 < nms_thr < 1.0):
            raise ValueError("conf and nms must be in (0, 1)")
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("JPEG did not decode")
        h, w = img.shape[:2]
        with self.lock:
            if self.det.name == "stub":
                dets = []
            else:
                chw, r = letterbox(img, self.det.size)
                dets = decode(self.det.run(chw), r, (w, h), self.classes, conf, nms_thr)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        self.log(f"detect cam={cam} backend={self.det.name} n={len(dets)} {ms} ms")
        return {"detections": dets, "image_size": [w, h], "ms": ms, "model": self.model_name, "backend": self.det.name, "camera": cam}
