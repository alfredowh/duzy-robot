"""cam1 precondition checks of the C02 runtime (S0 PRECHECK): is the plug in the right holder, is the board region free.

Method (classical OpenCV, grayscale, no learning): cam1 is fixed, the arm is at home, so the right plug holder looks the same every
time it is EMPTY and looks different when a plug sits in it. The plug does NOT sit the same way twice (tilted with its cable on 1 frame,
upright with its label on another), so comparing against a FULL reference is unreliable (measured full vs full: 16.9 grey levels).
Comparing against EMPTY references is reliable:
  mean absolute grey difference of the holder ROI to the nearest EMPTY reference
    empty frames   1.8   (r1/r2 lift_up, plug held by the gripper, holder empty, repeat-pull-2239)
    full frames   12.7 .. 13.9  (r1/r2 start, plug in the holder)
  threshold 6.5: below = EMPTY, above = PLUG PRESENT.
Path free: the board region (x 900-1560, y 360-1120 px, holder ROI cut out) is compared with the reference frames; blue/grey tape and the
NIC are static. Largest connected blob of |diff| > 35 after a 5x5 opening: 0 .. 248 px at home (reference pairs), 2200-2340 px when the arm
stands in the board region (approach1). Threshold 1500 px = FOREIGN OBJECT.
ROIs are in pixels of the reference frame size 1920x1200 (cam1 as of repeat-pull-2239, after cam1 was moved); another frame size is resized.
Per backend (KIT-ADR-015 am.1): the constants below are the real cell 04; VISION_BACKEND=sim takes them from autorun/refs/sim/roi_sim.json
(params(), backend.cam1_params), and refuses (BackendError) without that file.
"""
from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path.append(str(HERE.parents[1]))  # code/vision (backend.py), appended: no shadowing
REFS = HERE / "refs"
EMPTY_REFS = ("cam1_r1_1_lift_up.jpg", "cam1_r2_1_lift_up.jpg")
FULL_REFS = ("cam1_r1_0_start.jpg", "cam1_r2_0_start.jpg")
REF_SIZE = (1920, 1200)
HOLDER_ROI = (1230, 290, 1440, 500)  # x0, y0, x1, y1 around the right grey holder and the plug body above it
BOARD_ROI = (900, 360, 1560, 1120)
PRESENT_MIN = 6.5      # grey levels
BLOB_MAX_PX = 1500
DIFF_THR = 35


def params():
    """the ROIs, thresholds and reference files of the selected backend (backend.cam1_params): cell = the constants above, unchanged;
    sim = refs/sim/roi_sim.json "seg_check" (BackendError when missing: fail closed)"""
    import backend
    return backend.cam1_params("seg_check", {"REFS_DIR": str(REFS), "EMPTY_REFS": EMPTY_REFS, "FULL_REFS": FULL_REFS, "REF_SIZE": REF_SIZE,
                                             "HOLDER_ROI": HOLDER_ROI, "BOARD_ROI": BOARD_ROI, "PRESENT_MIN": PRESENT_MIN,
                                             "BLOB_MAX_PX": BLOB_MAX_PX, "DIFF_THR": DIFF_THR})


def _gray(img, size=REF_SIZE):
    if img.shape[1] != size[0] or img.shape[0] != size[1]:
        img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (0, 0), 2).astype(np.float32)


def load_refs(refs_dir=None):
    p = params()
    d = pathlib.Path(refs_dir) if refs_dir else pathlib.Path(p["REFS_DIR"])
    out = {}
    for kind, names in (("empty", p["EMPTY_REFS"]), ("full", p["FULL_REFS"])):
        out[kind] = [cv2.imread(str(d / n)) for n in names]
        if any(im is None for im in out[kind]):
            raise FileNotFoundError(f"cam1 reference frames missing in {d}")
    return out


def holder_check(img, refs=None):
    """{plug_present, d_empty (min over the empty refs), d_full_min, threshold}"""
    p = params()
    refs = refs or load_refs()
    x0, y0, x1, y1 = p["HOLDER_ROI"]
    sz = p["REF_SIZE"]
    g = _gray(img, sz)[y0:y1, x0:x1]
    de = [float(np.abs(g - _gray(r, sz)[y0:y1, x0:x1]).mean()) for r in refs["empty"]]
    df = [float(np.abs(g - _gray(r, sz)[y0:y1, x0:x1]).mean()) for r in refs["full"]]
    return {"plug_present": min(de) > p["PRESENT_MIN"], "d_empty": round(min(de), 2), "d_full_min": round(min(df), 2),
            "threshold": p["PRESENT_MIN"]}


def path_check(img, refs=None):
    """{path_free, blob_px (smallest over all refs of the largest foreign blob), threshold}"""
    p = params()
    refs = refs or load_refs()
    sz = p["REF_SIZE"]
    mask = np.zeros((sz[1], sz[0]), np.uint8)
    bx0, by0, bx1, by1 = p["BOARD_ROI"]
    mask[by0:by1, bx0:bx1] = 1
    hx0, hy0, hx1, hy1 = p["HOLDER_ROI"]
    mask[hy0:hy1, hx0:hx1] = 0
    g = _gray(img, sz)
    best = None
    for r in refs["empty"] + refs["full"]:
        bw = ((np.abs(g - _gray(r, sz)) > p["DIFF_THR"]) & (mask > 0)).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(bw)
        size = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
        best = size if best is None else min(best, size)
    return {"path_free": best <= p["BLOB_MAX_PX"], "blob_px": best, "threshold": p["BLOB_MAX_PX"]}


def check(img, refs=None):
    refs = refs or load_refs()
    return {"holder": holder_check(img, refs), "path": path_check(img, refs)}
