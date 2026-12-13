"""Network input for the fused insertion-correction model: the same code runs on sim renders and on live frames.

A crop is defined in the camera's reference pixel grid (cam1 1920x1200, cam2 1024x768) by a centre and a square box
size. A live frame of any size with the same aspect ratio (cam2 640x480, 960x720, 1280x960; cam1 960x600, 1280x800)
is cropped at the scaled position and resized to OUT x OUT, so the network sees the same field of view whatever
the stream resolution is. prep() then equalises the brightness with CLAHE on the L channel (Lab), which removes most
of the exposure and colour-cast difference between the cell and the renders. It cannot recover clipped pixels: the
training images are clipped too (fusion_render.photometric).
"""
import cv2
import numpy as np

OUT = 256
REF = {"cam1": (1920, 1200), "cam2": (1024, 768)}
CAM2_CENTRE = (512.0, 280.0)   # Michał's wrist crop centre (pixel-boundary coordinates of the 1024x768 frame)
CLAHE_CLIP, CLAHE_TILES = 2.0, 4


def scale_of(frame_shape, cam):
    """frame pixels per reference pixel; refuses a different aspect ratio (a crop or letterbox changes the geometry)"""
    h, w = frame_shape[:2]
    rw, rh = REF[cam]
    s = w / rw
    if abs(h / rh - s) > 0.01 * s:
        raise ValueError(f"{cam}: frame {w}x{h} does not have the aspect ratio of {rw}x{rh}")
    return s


def crop(frame, cam, centre_ref, box_ref, out=OUT):
    """square crop: centre (x, y) and box size in reference pixels -> out x out image (edges replicated)"""
    s = scale_of(frame.shape, cam)
    cx, cy = np.asarray(centre_ref, float) * s
    b = box_ref * s
    # Pixel-boundary coordinates: the crop covers [cx-b/2, cx+b/2). Map output pixel centres to input coordinates.
    k = b / out
    M = np.array([[k, 0, cx - b / 2 + k / 2 - 0.5], [0, k, cy - b / 2 + k / 2 - 0.5]])
    src = frame
    if k > 1.25:   # shrinking: low-pass first so the result does not alias (INTER_AREA-like)
        src = cv2.GaussianBlur(frame, (0, 0), 0.45 * k)
    return cv2.warpAffine(src, M, (out, out), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


_clahe = None


def prep(bgr):
    """CLAHE on L of Lab; returns uint8 BGR of the same size"""
    global _clahe
    if _clahe is None:
        _clahe = cv2.createCLAHE(CLAHE_CLIP, (CLAHE_TILES, CLAHE_TILES))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def project_cam1(K, D, base_from_cam, point_base):
    """reference-grid pixel of a 3D point (robot base frame, m) in cam1 with its calibration (K, D for 1920x1200)"""
    T = np.linalg.inv(np.asarray(base_from_cam, float))
    p = T[:3, :3] @ np.asarray(point_base, float) + T[:3, 3]
    uv, _ = cv2.projectPoints(p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(K, float), np.asarray(D, float))
    return uv.ravel() + 0.5   # to pixel-boundary coordinates, as crop() expects
