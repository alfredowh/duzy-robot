"""Shared helpers for the Cosmos3-Nano-Sim-Transfer pipeline (letterbox in, un-letterbox out).

Geometry contract: a still of size (W, H) is scaled by s = min(cw / W, ch / H), centred on the model
canvas (cw, ch) with black padding. The generated frame is cropped back to the same window and resized
to (W, H), so every pixel label of the source frame stays valid (up to the model's own fidelity).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

# 480-tier canvases of Cosmos3-Nano-Sim-Transfer (cosmos-framework, prepare_static_controls.py).
CANVASES = {
    "16,9": (832, 480),
    "4,3": (736, 544),
    "1,1": (640, 640),
    "3,4": (544, 736),
    "9,16": (480, 832),
}
# Canny presets of the framework (AddControlInputEdge); "medium" is the inference default.
EDGE_PRESETS = {"very_low": (20, 50), "low": (50, 100), "medium": (100, 200), "high": (200, 300)}
DEFAULT_ASPECT = {"cam2": "4,3", "cam1": "16,9"}


@dataclass
class Letterbox:
    src_w: int
    src_h: int
    canvas_w: int
    canvas_h: int
    x: int
    y: int
    w: int
    h: int

    @classmethod
    def fit(cls, src_w: int, src_h: int, canvas_w: int, canvas_h: int) -> "Letterbox":
        s = min(canvas_w / src_w, canvas_h / src_h)
        w, h = max(1, round(src_w * s)), max(1, round(src_h * s))
        return cls(src_w, src_h, canvas_w, canvas_h, (canvas_w - w) // 2, (canvas_h - h) // 2, w, h)

    def apply(self, img: np.ndarray) -> np.ndarray:
        out = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
        out[self.y : self.y + self.h, self.x : self.x + self.w] = cv2.resize(
            img, (self.w, self.h), interpolation=cv2.INTER_AREA
        )
        return out

    def invert(self, canvas_img: np.ndarray) -> np.ndarray:
        ch, cw = canvas_img.shape[:2]
        if (cw, ch) != (self.canvas_w, self.canvas_h):
            canvas_img = cv2.resize(canvas_img, (self.canvas_w, self.canvas_h), interpolation=cv2.INTER_CUBIC)
        crop = canvas_img[self.y : self.y + self.h, self.x : self.x + self.w]
        return cv2.resize(crop, (self.src_w, self.src_h), interpolation=cv2.INTER_CUBIC)

    def to_dict(self) -> dict:
        return asdict(self)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_static_video(path: Path, frame_bgr: np.ndarray, frames: int, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame_bgr.shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not wr.isOpened():
        raise RuntimeError(f"cannot open writer {path}")
    for _ in range(frames):
        wr.write(frame_bgr)
    wr.release()


def read_video_frame(path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return frames[index]
