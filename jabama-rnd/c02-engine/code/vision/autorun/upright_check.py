"""upright_check.py - cam1 "plug upright in the SFP holder" check for the NEW cam1 mount (calibration cell04_cam1_20261213-0539).

The old op_check column test (a vertical strip above the holder in the old side view) does not apply to the new view. The plug sits in
the holder along the PULL AXIS (about 42 deg from vertical, from the program's key poses approach1 -> pull_out), not vertically.

Method (reference based): project the plug axis g + t*u (g = the parked grip point sfp_grip_parked, BB's datum; u = the unit pull
direction of the program) into cam1 with the world model, difference the frame against the EMPTY-holder reference of the SAME backend
(grey, blurred, per-image gain/offset fit outside the search box = exposure robust), take the largest blob in the search box (= the
plug) and compare its principal axis, centroid, length and top end with the projected axis.

check(img_bgr, empty_ref_bgr, program, world=None) -> {"state": UPRIGHT | NOT_UPRIGHT | UNSURE, "reason": str, <all numbers>}

All decision constants below are PROVISIONAL: first set from the sim refs and synthetic tilts (2026-12-13), to be confirmed on the
first real EMPTY / FULL reference pair of the new mount.
"""
from __future__ import annotations

import json
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]                          # TASK-realization
sys.path.insert(0, str(TASK / "code" / "sim" / "world"))

PROGRAM_DEFAULT = "programs/pullplace-reference-world-1020"
AXIS_FROM, AXIS_TO = "approach1", "pull_out"    # u = normalize(tcp(AXIS_TO) - tcp(AXIS_FROM))
GRIP_POINT = "sfp_grip_parked"
REF_W = 1920.0                                  # the world model's cam1 image width

# geometry (m)
T_HOLDER_END, T_TOP = -0.030, 0.030             # plug body along the axis: holder end ... LC top end
T_BOX = (-0.045, 0.055)                         # search box along the axis
LATERAL_BOX_M = 0.025                           # search box half width
BODY_WIDTH_M = 0.0134                           # SFP top face 13.4 mm
BOX_PAD_PX = 15

# image processing (PROVISIONAL)
BLUR_SIGMA = 1.5
DIFF_THRESHOLD = 22.0                           # grey levels after the gain/offset fit
FIT_MAX_ABS = 40.0                              # pixels with a larger residual are left out of the second fit pass
MIN_BLOB_AREA_FRAC = 0.05                       # of the expected body area (length x width in px): smaller = no plug
UNSURE_AREA_RATIO = 3.0                         # blob area / expected body area above this: occluded or arm in view (seated 1.2, tilted 1.2-1.5)
UNSURE_AREA_FRAC = 0.25                         # blob area / search box area above this: occluded or arm in view (seated 0.04)
UNSURE_EDGE_SIDES = 3                           # blob touches this many sides of the search box: occluded or arm in view

# decision (PROVISIONAL)
UPRIGHT_ANGLE_DEG = 12.0
UPRIGHT_OFFSET_MM = 7.0                         # sim blob sits 4.0 mm (3.6 px) off the projection; real projection error 5-6 px at 960x600
UPRIGHT_LEN_RATIO = (0.6, 1.5)
TILTED_ANGLE_DEG = 20.0
TILTED_TOP_MM = 10.0                            # sim seated top offset 4.4 mm; a 15 deg tilt moves the top about 14 mm


def _world(world):
    if world is not None:
        return world
    from world import World
    return World.load()


def axis_from_program(program) -> np.ndarray:
    """unit pull direction in base from the program's key_poses.json (programs/<name>, relative to TASK-realization)"""
    p = pathlib.Path(program)
    if not p.is_absolute():
        p = TASK / p
    if p.is_dir():
        p = p / "key_poses.json"
    items = json.loads(p.read_text())["items"]
    tcp = {i["name"]: np.array(i["tcp_pose"][:3], float) for i in items if i.get("kind") == "pose" and "tcp_pose" in i}
    d = tcp[AXIS_TO] - tcp[AXIS_FROM]
    return d / np.linalg.norm(d)


def geometry(w, u, size_wh):
    """projected axis points and the search box in pixels of an image of size (w, h)"""
    s = size_wh[0] / REF_W
    g = (w.T("base", "board") @ np.append(w.point(GRIP_POINT, "board"), 1.0))[:3]

    def pr(p):
        return np.asarray(w.project("cam1", p), float) * s

    a = np.cross(u, [0, 0, 1.0])
    a /= np.linalg.norm(a)
    b = np.cross(u, a)
    pts = [g + t * u + la * LATERAL_BOX_M * a + lb * LATERAL_BOX_M * b
           for t in T_BOX for la in (-1, 1) for lb in (-1, 1)]
    uv = np.array([pr(p) for p in pts])
    x0, y0 = np.floor(uv.min(0) - BOX_PAD_PX).astype(int)
    x1, y1 = np.ceil(uv.max(0) + BOX_PAD_PX).astype(int)
    box = (max(x0, 0), max(y0, 0), min(x1, size_wh[0]), min(y1, size_wh[1]))
    p_end, p_top = pr(g + T_HOLDER_END * u), pr(g + T_TOP * u)
    pxmm = max(np.linalg.norm(pr(g + 0.001 * a) - pr(g)), np.linalg.norm(pr(g + 0.001 * b) - pr(g)))
    return {"g": g, "end_px": p_end, "top_px": p_top, "box": box, "px_per_mm": float(pxmm), "scale": s,
            "len_px": float(np.linalg.norm(p_top - p_end))}


def _grey(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.GaussianBlur(g.astype(np.float32), (0, 0), BLUR_SIGMA)


def difference(img, ref, box):
    """|gain * img + offset - ref| over the frame; the gain/offset is fitted OUTSIDE the search box (two passes, outliers dropped)"""
    gi, gr = _grey(img), _grey(ref)
    x0, y0, x1, y1 = box
    keep = np.ones(gi.shape, bool)
    keep[y0:y1, x0:x1] = False
    a, b = gi[keep].astype(np.float64), gr[keep].astype(np.float64)
    gain, off = 1.0, 0.0
    for _ in range(2):
        A = np.stack([a, np.ones_like(a)], 1)
        (gain, off), *_ = np.linalg.lstsq(A, b, rcond=None)
        m = np.abs(gain * a + off - b) < FIT_MAX_ABS
        if m.sum() < 1000:
            break
        a, b = a[m], b[m]
    return np.abs(gain * gi + off - gr), float(gain), float(off)


def _angle_between_lines(a, b):
    d = abs((a - b + 90.0) % 180.0 - 90.0)
    return float(d)


SEAT_T = (-0.035, 0.035)        # the seat corridor along the axis (the plug body of a seated SFP)
SEAT_HALF_PAD_M = 0.002         # corridor half width = BODY_WIDTH_M / 2 + this
SEAT_EMPTY_MAX = 0.15           # PROVISIONAL: corridor fraction changed vs the EMPTY reference; sim: seated 0.60, empty 0.00, lift_up 0.00
SEAT_FULL_MIN = 0.40            # PROVISIONAL


def seat_occupancy(img_bgr, empty_ref_bgr, program=PROGRAM_DEFAULT, world=None) -> dict:
    """after the pull: is the holder EMPTY? The fraction of the seat corridor (the projected body polygon of a seated plug) that differs
    from the EMPTY reference. The whole-box blob of check() reads the gripper and the held plug above the holder at lift_up as "something
    lying there" (M4b sim rehearsal 12:43: angle 32 deg, top 66 mm); the corridor is not reached by them (lift_up 0.00).
    -> {"state": "EMPTY" | "FULL" | "UNSURE", "occupancy", "reason"}"""
    if empty_ref_bgr is None:
        return {"state": "UNSURE", "reason": "no EMPTY reference for this backend / mount"}
    h, wd = img_bgr.shape[:2]
    if empty_ref_bgr.shape[:2] != (h, wd):
        empty_ref_bgr = cv2.resize(empty_ref_bgr, (wd, h), interpolation=cv2.INTER_AREA)
    w = _world(world)
    u = axis_from_program(program)
    G = geometry(w, u, (wd, h))
    a = np.cross(u, [0, 0, 1.0])
    a /= np.linalg.norm(a)
    half = BODY_WIDTH_M / 2 + SEAT_HALF_PAD_M
    poly = np.array([np.asarray(w.project("cam1", G["g"] + t * u + l * half * a), float) * G["scale"]
                     for t, l in ((SEAT_T[0], -1), (SEAT_T[0], 1), (SEAT_T[1], 1), (SEAT_T[1], -1))], np.int32)
    diff, gain, off = difference(img_bgr, empty_ref_bgr, G["box"])
    m = np.zeros(diff.shape, np.uint8)
    cv2.fillConvexPoly(m, poly, 1)
    if m.sum() < 50:
        return {"state": "UNSURE", "reason": "seat corridor outside the image"}
    occ = float((diff[m > 0] > DIFF_THRESHOLD).mean())
    state = "EMPTY" if occ <= SEAT_EMPTY_MAX else ("FULL" if occ >= SEAT_FULL_MIN else "UNSURE")
    return {"state": state, "occupancy": round(occ, 3), "corridor_px": int(m.sum()), "gain": round(gain, 3), "offset": round(off, 1),
            "reason": f"seat corridor {occ:.2f} changed vs EMPTY (EMPTY <= {SEAT_EMPTY_MAX}, FULL >= {SEAT_FULL_MIN}, PROVISIONAL)"}


def check(img_bgr, empty_ref_bgr, program=PROGRAM_DEFAULT, world=None) -> dict:
    out = {"state": "UNSURE", "reason": ""}
    if empty_ref_bgr is None:
        out["reason"] = "no EMPTY reference for this backend / mount"
        return out
    h, wd = img_bgr.shape[:2]
    if empty_ref_bgr.shape[:2] != (h, wd):
        empty_ref_bgr = cv2.resize(empty_ref_bgr, (wd, h), interpolation=cv2.INTER_AREA)
    w = _world(world)
    u = axis_from_program(program)
    G = geometry(w, u, (wd, h))
    x0, y0, x1, y1 = G["box"]
    out.update({"box": [int(x0), int(y0), int(x1), int(y1)], "px_per_mm": round(G["px_per_mm"], 3),
                "axis_deg_from_vertical": round(float(np.degrees(np.arccos(abs(u[2])))), 1)})
    if x1 - x0 < 10 or y1 - y0 < 10:
        out["reason"] = "search box outside the image"
        return out
    diff, gain, off = difference(img_bgr, empty_ref_bgr, G["box"])
    out.update({"gain": round(gain, 3), "offset": round(off, 1)})
    m = (diff[y0:y1, x0:x1] > DIFF_THRESHOLD).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    exp_area = G["len_px"] * BODY_WIDTH_M * 1000.0 * G["px_per_mm"]
    out["expected_area_px"] = int(exp_area)
    out["changed_frac"] = round(float(m.mean()), 3)
    if n < 2:
        out.update(state="NOT_UPRIGHT", reason="no plug (holder empty)", area_px=0)
        return out
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[k, cv2.CC_STAT_AREA])
    out["area_px"] = area
    if area < MIN_BLOB_AREA_FRAC * exp_area:
        out.update(state="NOT_UPRIGHT", reason="no plug (holder empty)")
        return out
    ys, xs = np.nonzero(lab == k)
    pts = np.stack([xs + x0, ys + y0], 1).astype(np.float64)
    c = pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov((pts - c).T))
    ax = evec[:, 1]
    # axis direction pointing away from the holder end
    e, tp = G["end_px"], G["top_px"]
    ref_dir = (tp - e) / np.linalg.norm(tp - e)
    if ax @ ref_dir < 0:
        ax = -ax
    s = (pts - e) @ ax
    length = float(s.max() - s.min())
    top = pts[int(np.argmax((pts - e) @ ref_dir))]
    blob_ang = float(np.degrees(np.arctan2(ax[1], ax[0])))
    ref_ang = float(np.degrees(np.arctan2(ref_dir[1], ref_dir[0])))
    dev = _angle_between_lines(blob_ang, ref_ang)
    nrm = np.array([-ref_dir[1], ref_dir[0]])
    off_px = float(abs((c - e) @ nrm))
    pxmm = G["px_per_mm"]
    top_off_px = float(np.linalg.norm(top - tp))
    sides = int(stats[k, cv2.CC_STAT_LEFT] == 0) + int(stats[k, cv2.CC_STAT_TOP] == 0) \
        + int(stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH] == x1 - x0) \
        + int(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] == y1 - y0)
    out.update({"angle_dev_deg": round(dev, 1), "blob_angle_deg": round(blob_ang, 1), "axis_angle_deg": round(ref_ang, 1),
                "centroid_px": [round(float(c[0]), 1), round(float(c[1]), 1)],
                "offset_px": round(off_px, 1), "offset_mm": round(off_px / pxmm, 2),
                "length_px": round(length, 1), "len_ratio": round(length / G["len_px"], 2),
                "top_px": [round(float(top[0]), 1), round(float(top[1]), 1)],
                "top_offset_px": round(top_off_px, 1), "top_offset_mm": round(top_off_px / pxmm, 2),
                "box_sides_touched": sides, "area_ratio": round(area / exp_area, 2), "area_frac_of_box": round(area / float(m.size), 3)})
    if area / float(m.size) > UNSURE_AREA_FRAC or area > UNSURE_AREA_RATIO * exp_area or sides >= UNSURE_EDGE_SIDES:
        out["reason"] = "occluded or arm in view"
        return out
    lr, om, tm = out["len_ratio"], out["offset_mm"], out["top_offset_mm"]
    if dev <= UPRIGHT_ANGLE_DEG and om <= UPRIGHT_OFFSET_MM and UPRIGHT_LEN_RATIO[0] <= lr <= UPRIGHT_LEN_RATIO[1]:
        out.update(state="UPRIGHT", reason="plug blob on the projected pull axis")
    elif dev > TILTED_ANGLE_DEG or tm > TILTED_TOP_MM or (om > 2 * UPRIGHT_OFFSET_MM and lr > UPRIGHT_LEN_RATIO[1]):
        out.update(state="NOT_UPRIGHT", reason=f"plug tilted or lying (angle dev {dev:.1f} deg, top off {tm:.1f} mm)")
    else:
        out["reason"] = "in between: not clearly upright, not clearly tilted"
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("empty_ref")
    ap.add_argument("--program", default=PROGRAM_DEFAULT)
    a = ap.parse_args()
    print(json.dumps(check(cv2.imread(a.image), cv2.imread(a.empty_ref), a.program), indent=1))
