"""Goal-image offset for the eye-in-hand cam2 (KIT-ADR-008, KIT-ADR-010).

    estimate_offset(current_bgr, goal_bgr, mask=None) -> dict(dx_px, dy_px, rot_deg, scale, conf, method, ...)

Convention: the result describes how the CURRENT view differs from the GOAL view: the scene content that sits at pixel p in the goal image
sits at p + (dx_px, dy_px) in the current image at the image centre, rotated by rot_deg (counter-clockwise in image coordinates with y down
is positive in cv2's sense, see `rot_deg` below) and enlarged by `scale`. dx_px, dy_px are in FULL-RESOLUTION pixels of the input.

cam2 is eye-in-hand: the gripper plate, the fingers and the held plug sit on fixed pixels and must not take part, so a fixed region is
excluded from every estimate. DEFAULT_MASK_BOTTOM = 0.5 of the image height from the bottom (the plate starts at about 60 percent of the
height, the finger tips and the plug reach up to about 42 percent: measured on run 5 frames, 2026-12-12; the order said "start with 35
percent", 35 percent would leave the finger tips in). `bottom_frac` and `extra_rects` (x0, y0, x1, y1 in fractions) are parameters.

Method: grayscale, downscale to `width` (512), CLAHE, blur; phase correlation (translation + response, the sanity check), then ECC
(MOTION_EUCLIDEAN) coarse to fine from that start, conf = ECC correlation coefficient; scale from an ORB + RANSAC similarity fit
(cv2.estimateAffinePartial2D) when enough inliers exist, else 1.0 with `scale_src`="none". When ECC does not converge or its
correlation is below `ecc_min_cc`, the ORB similarity is the result (method "orb", conf = inlier ratio scaled to 0..1 by
min(1, inliers / 30)). A frame that is flat or empty gives conf 0, method "none".
"""
from __future__ import annotations

import math
import pathlib
import subprocess

import cv2
import numpy as np

DEFAULT_MASK_BOTTOM = 0.5
DEFAULT_WIDTH = 512
ECC_MIN_CC = 0.45
CALIBRATION_YAML = "configs/calibration/cell04_cameras.yaml"
_UNDIST = {}
ORB_MIN_INLIERS = 12
CAM2_CALIB_SIZE = (2048, 1536)  # the size cell04_cameras.yaml gives K for
KNOWN_SCALES = (1.0, 0.5)  # cam2 frames arrive at 2048x1536 or 1024x768 (KIT-ADR-011 root cause note)


class FrameSizeError(ValueError):
    """a cam2 frame whose size is not the calibrated size scaled by a known factor: the intrinsics would be wrong"""


def check_frame_size(w, h, calib_size=CAM2_CALIB_SIZE, tol=0.005):
    """Return the scale of a (w, h) frame against the calibrated size, or raise FrameSizeError unless it is the calibrated size times
    1 or 1/2 with the same aspect (so K can be scaled by w / calib_w and is right in x and y)."""
    sx, sy = w / float(calib_size[0]), h / float(calib_size[1])
    if abs(sx - sy) > tol or not any(abs(sx - k) <= tol for k in KNOWN_SCALES):
        raise FrameSizeError(f"cam2 frame {w}x{h} is not the calibrated size {calib_size[0]}x{calib_size[1]} scaled by "
                             f"{' or '.join(str(k) for k in KNOWN_SCALES)}: K cannot be scaled safely")
    return sx


def _calibration_path():
    here = pathlib.Path(__file__).resolve()
    for root in (here.parents[3], ):
        p = root / CALIBRATION_YAML
        if p.is_file():
            return p
    try:  # a worktree that lacks the file: the main checkout of the same repo
        common = subprocess.run(["git", "-C", str(here.parent), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        p = pathlib.Path(common).parent / "TASK-realization" / CALIBRATION_YAML
        return p if p.is_file() else None
    except (OSError, subprocess.CalledProcessError):
        return None


def undistort_cam2(img, yaml_path=None):
    """Undistort a cam2 frame with our own calibration (KIT-ADR-011; rational model, K given at 2048x1536 and scaled to the frame; a frame that is not 2048x1536 or 1024x768 raises FrameSizeError).
    Loaded lazily and cached; returns the image unchanged (and sets undistort_cam2.last_error) when the file, PyYAML or the data is missing."""
    undistort_cam2.last_error = None
    h, w = img.shape[:2]
    key = (str(yaml_path), w, h)
    if key not in _UNDIST:
        try:
            import yaml

            p = pathlib.Path(yaml_path) if yaml_path else _calibration_path()
            if p is None or not p.is_file():
                raise FileNotFoundError(CALIBRATION_YAML)
            c = yaml.safe_load(p.read_text())["cam2"]
            K = np.array(c["K"], np.float64)
            f = check_frame_size(w, h, c["size"])  # raises FrameSizeError: a wrong frame size must never be undistorted with a wrong K
            K[:2] *= f
            D = np.array(c["D"], np.float64)
            m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)
            _UNDIST[key] = (m1, m2)
        except FrameSizeError:
            raise
        except Exception as e:  # keep working without the file
            _UNDIST[key] = str(e)
    v = _UNDIST[key]
    if isinstance(v, str):
        undistort_cam2.last_error = v
        return img
    return cv2.remap(img, v[0], v[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


undistort_cam2.last_error = None


def make_mask(shape, bottom_frac=DEFAULT_MASK_BOTTOM, extra_rects=()):
    """uint8 mask (255 = use) for an image of `shape` (h, w[, c]); the bottom `bottom_frac` and every extra rect (fractions) are excluded."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    if bottom_frac > 0:
        m[int(round(h * (1.0 - bottom_frac))):, :] = 0
    for x0, y0, x1, y1 in extra_rects:
        m[int(y0 * h):int(math.ceil(y1 * h)), int(x0 * w):int(math.ceil(x1 * w))] = 0
    return m


def _prep(img, width):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = width / g.shape[1]
    if s != 1.0:
        g = cv2.resize(g, (width, int(round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return cv2.GaussianBlur(g, (0, 0), 1.0), s


def _center_shift(W, w, h):
    """displacement of the image centre under the 2x3 warp W (template -> input), and its rotation in degrees"""
    c = np.array([w / 2.0, h / 2.0])
    c2 = W[:, :2] @ c + W[:, 2]
    return float(c2[0] - c[0]), float(c2[1] - c[1]), math.degrees(math.atan2(W[1, 0], W[0, 0]))


def _ecc(goal, cur, mask, init_t, levels=3, iters=80, eps=1e-5):
    """coarse-to-fine Euclidean ECC; returns (W 2x3 at full prep scale, cc) or (None, 0)"""
    W = np.array([[1, 0, init_t[0]], [0, 1, init_t[1]]], np.float32)
    cc = 0.0
    for lv in range(levels - 1, -1, -1):
        f = 2 ** lv
        if f > 1:
            g, c, m = (cv2.resize(x, None, fx=1.0 / f, fy=1.0 / f, interpolation=cv2.INTER_AREA) for x in (goal, cur, mask))
            m = (m > 127).astype(np.uint8) * 255
        else:
            g, c, m = goal, cur, mask
        Wl = W.copy()
        Wl[:, 2] /= f
        try:
            cc, Wl = cv2.findTransformECC(g, c, Wl, cv2.MOTION_EUCLIDEAN,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps), m, 5)
        except cv2.error:
            return None, 0.0
        W = Wl.copy()
        W[:, 2] *= f
    return W, float(cc)


def _orb(goal, cur, mask):
    """similarity (scale, rot_deg, tx, ty, inliers, n_matches) of cur relative to goal about the image centre, or None"""
    orb = cv2.ORB_create(1500)
    k1, d1 = orb.detectAndCompute(goal, mask)
    k2, d2 = orb.detectAndCompute(cur, mask)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(ms) < 8:
        return None
    p1 = np.float32([k1[m.queryIdx].pt for m in ms])
    p2 = np.float32([k2[m.trainIdx].pt for m in ms])
    A, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None:
        return None
    n = int(inl.sum())
    s = math.hypot(A[0, 0], A[1, 0])
    return {"A": A, "scale": s, "rot_deg": math.degrees(math.atan2(A[1, 0], A[0, 0])), "inliers": n, "matches": len(ms)}


def estimate_offset(current_bgr, goal_bgr, mask=None, bottom_frac=DEFAULT_MASK_BOTTOM, extra_rects=(), width=DEFAULT_WIDTH,
                    ecc_min_cc=ECC_MIN_CC, undistort=False):
    """Offset of `current_bgr` relative to `goal_bgr`. mask: uint8 (255 = use) at the goal's resolution, or None (make_mask defaults)."""
    out = {"dx_px": 0.0, "dy_px": 0.0, "rot_deg": 0.0, "scale": 1.0, "conf": 0.0, "method": "none", "scale_src": "none",
           "phase_dx_px": None, "phase_dy_px": None, "phase_response": None, "ecc_cc": None, "orb_inliers": 0}
    if current_bgr is None or goal_bgr is None or current_bgr.shape[:2] != goal_bgr.shape[:2]:
        out["error"] = "missing image or size mismatch"
        return out
    if undistort:
        current_bgr, goal_bgr = undistort_cam2(current_bgr), undistort_cam2(goal_bgr)
        out["undistorted"] = undistort_cam2.last_error is None
        if undistort_cam2.last_error:
            out["undistort_error"] = undistort_cam2.last_error
    if mask is None:
        mask = make_mask(goal_bgr.shape, bottom_frac, extra_rects)
    goal, s = _prep(goal_bgr, width)
    cur, _ = _prep(current_bgr, width)
    m = cv2.resize(mask, (goal.shape[1], goal.shape[0]), interpolation=cv2.INTER_NEAREST)
    h, w = goal.shape
    if min(float(goal[m > 0].std()), float(cur[m > 0].std())) < 3.0:
        out["error"] = "flat image"
        return out
    # phase correlation on the masked images (the excluded part is zeroed, Hann window)
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    gm = np.where(m > 0, goal, int(goal[m > 0].mean())).astype(np.float32)
    cm = np.where(m > 0, cur, int(cur[m > 0].mean())).astype(np.float32)
    (px, py), resp = cv2.phaseCorrelate(gm, cm, win)
    out.update(phase_dx_px=px / s, phase_dy_px=py / s, phase_response=float(resp))
    orb = _orb(goal, cur, m)
    sc = 1.0
    if orb is not None and orb["inliers"] >= ORB_MIN_INLIERS:
        sc = orb["scale"]
        out["scale"], out["scale_src"], out["orb_inliers"] = sc, "orb", orb["inliers"]
    elif orb is not None:
        out["orb_inliers"] = orb["inliers"]
    # ECC (Euclidean has no scale): undo the ORB scale about the centre first, then ECC from the phase start and from zero; keep the better
    cur_e = cur
    if abs(sc - 1.0) > 0.005 and 0.5 < sc < 2.0:
        cur_e = cv2.warpAffine(cur, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0, 1.0 / sc), (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
    best = (None, 0.0)
    for init in ((px / sc, py / sc), (0.0, 0.0)):
        W, cc = _ecc(goal, cur_e, m, init)
        if W is not None and cc > best[1]:
            best = (W, cc)
    W, cc = best
    out["ecc_cc"] = cc if W is not None else None
    if W is not None and cc >= ecc_min_cc:
        dx, dy, rot = _center_shift(W, w, h)  # in the scale-compensated frame; x sc gives the shift in the current frame
        out.update(dx_px=sc * dx / s, dy_px=sc * dy / s, rot_deg=rot, conf=min(1.0, cc), method="ecc")
    elif orb is not None and orb["inliers"] >= ORB_MIN_INLIERS:
        dx, dy, rot = _center_shift(orb["A"], w, h)
        out.update(dx_px=dx / s, dy_px=dy / s, rot_deg=orb["rot_deg"], conf=min(1.0, orb["inliers"] / 30.0), method="orb")
    else:
        out.update(conf=max(0.0, cc) * 0.5 if W is not None else 0.0, method="none")
        if W is not None:
            dx, dy, rot = _center_shift(W, w, h)
            out.update(dx_px=dx / s, dy_px=dy / s, rot_deg=rot)
    return out
