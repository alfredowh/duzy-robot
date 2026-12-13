"""cam2 frame -> network input, the SAME code for training (Brev), the Jetson server and the laptop (KIT-ADR-010). numpy + cv2 (PIL fallback).

cam2 is eye-in-hand: the lower part of the frame shows the gripper plate, fingers and the held plug on fixed pixels, so it is cut off
(`mask_bottom` = 0.5 of the height, the same as servo/offset.py DEFAULT_MASK_BOTTOM). The remaining top band (full width) is resized to
224 x 224 (aspect is squeezed, identically everywhere). No undistortion (the model learns it); no geometric augmentation anywhere.
"""
from __future__ import annotations

import numpy as np

SIZE = 224
MASK_BOTTOM = 0.5


def decode_jpeg(data: bytes):
    """JPEG bytes -> BGR uint8 array (cv2, else PIL)"""
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("not a decodable image")
        return img
    except ImportError:
        import io
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))[:, :, ::-1].copy()


def crop_cam2_u8(bgr, mask_bottom: float = MASK_BOTTOM, size: int = SIZE):
    """BGR frame (any size) -> uint8 RGB (size, size, 3)"""
    h = bgr.shape[0]
    top = bgr[: max(8, int(round(h * (1.0 - mask_bottom))))]
    try:
        import cv2
        small = cv2.resize(top, (size, size), interpolation=cv2.INTER_AREA)
    except ImportError:
        from PIL import Image
        small = np.asarray(Image.fromarray(top[:, :, ::-1]).resize((size, size), Image.BILINEAR))[:, :, ::-1]
    return np.ascontiguousarray(small[:, :, ::-1])


def to_input(rgb_u8):
    """uint8 RGB (H, W, 3) -> float32 (1, 3, H, W) in [0, 1] (ImageNet normalisation is inside the exported model)"""
    return (rgb_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()


def stage_onehot(stage: str, stages) -> np.ndarray:
    v = np.zeros((1, len(stages)), np.float32)
    v[0, list(stages).index(stage)] = 1.0
    return v
