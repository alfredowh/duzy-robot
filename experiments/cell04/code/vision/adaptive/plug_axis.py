#!/usr/bin/env python3
"""Geometric plug-axis estimator from single frames (KIT-ADR-008 am.17 part a): absolute angles from edges, not a goal-image registration.

cam2 (fisheye on the gripper, 960x720 stream or 1024x768 teach frames; K and D rational from configs/calibration/cell04_cameras.yaml,
K scaled by width / 2048, D unchanged). Edge points are found in the raw frame (subpixel threshold crossings) and undistorted with
cv2.undistortPoints; lines are fitted in the undistorted pinhole image, robustly (iterated 3-sigma MAD rejection).

What the camera geometry lets us measure (cam2 optical axis is about 38 deg off the tool z axis, hand-eye T_tcp_cam):
  * the plug's LONG edges are lines parallel to the tool z axis while the plug stands upright; they converge to the tool-z vanishing
    point, so their image angle mostly encodes the plug's lateral position and its LEAN (tilt about the tool x axis), and only weakly
    the yaw (measured within rounds 0254 / 0259: about 0.6 image deg per ECC deg). -> `plug.axis_deg`, `lean_deg`.
  * the YAW about the tool axis (the rotation the gripper would apply) shows on lines perpendicular to the tool z: the front edge of the
    board directly under the holder (the opening's rim line, about 300 px long). `board.angle_deg` against the same line in the seated
    reference frame gives `yaw_deg`, in the ECC convention of estimators.goal_image (dyaw_deg = -image rotation: the logged look yaw);
    the hand-eye prediction of that line (through the tool-x vanishing point) is reported as `yaw_he_deg`, a second zero.
  * the plug CENTRE: mid point of the two body edges over the first body rows below the holder rim (raw px), against the seated
    reference's centre; mm through the measured approach1 Jacobian Jinv (measured on raw 960x720 frames, so raw px are used).

Measured on today's real approach1 looks (see _analysis/2026-12-12-trajectory-automation/2026-12-13-insert-planner-replay.md):
board-edge yaw vs the logged ECC look yaw: correlation 0.88, slope 0.89, mean abs difference 0.34 deg.

cam1 (fixed, 960x600 stream): `analyse_cam1` fits the plug body in the holder column of op_check (COL_ROI) and reports its image angle
against the seated reference refs_seated/cam1/seated_at_pull_out.jpg (`tilt_deg`); a plug that is not in the column (lying above or
beside the holder) is searched in a wider window and reported with its long-axis angle (`state` LYING).

    python plug_axis.py FRAME.jpg [...]            # JSON per frame (cam2 unless the path holds /cam1/)
    python plug_axis.py --validate                 # per-frame table on today's real runs (approach1 looks + S stills)

Confidence (0..1) falls with few edge rows, large fit residuals and a missing board line; `ok` is False when the plug edges or the
board line are not found: then the planner must not rotate on this frame.
"""
from __future__ import annotations

import functools
import glob
import json
import math
import pathlib
import re
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
CALIB = TASK / "configs" / "calibration" / "cell04_cameras.yaml"
REF_CAM2 = HERE / "refs_seated" / "cam2" / "seated_at_approach1.jpg"
REF_CAM2_PULL = HERE / "refs_seated" / "cam2" / "seated_at_pull_out.jpg"   # the put-back look (plug held: board line only)
REF_CAM1 = HERE / "refs_seated" / "cam1" / "seated_at_pull_out.jpg"
RUNS = TASK / "_tasks" / "2026-12-12-c03-kitting" / "01-cell-grasp" / "part-1" / "runs"

# cam2 search windows in 960x720 pixels (scaled by width / 960)
PLUG_BAND_Y = (300, 480)       # rows searched for the plug body against the white table
PLUG_WIN_X = (400, 600)        # columns searched for the plug
PLUG_HALF_W = 42               # half window around the plug centre column
PLUG_WIDTH = (26, 48)          # plug body width, px (35 on all real frames)
WHITE_MIN = 215                # background level on both sides of a body row
DARK_DROP = 60                 # body pixel = background - this
SAT_MAX = 110                  # fibre (yellow / orange) excluded by saturation
CENTRE_ROWS = 15               # rows below the rim used for the plug centre
BOARD_Y = (265, 375)           # rows searched for the board front edge
BOARD_X0 = 345                 # the clean segment of the board front edge: from here to BOARD_GAP left of the plug (the segment right of
BOARD_GAP = 50                 # the plug is crossed by tape, the second holder and the fingers; measured edge sd 0.06-0.2 px on the left)
MIN_PLUG_ROWS = 25
MIN_BOARD_PTS = 40
BOARD_SD_MAX = 0.6             # the clean edge fits with sd 0.06-0.2 px on every real approach1 look

# cam1 (960x600): op_check's holder column and a wider search for a plug that is out of the column
CAM1_SIZE = (960, 600)
COL_ROI = (100, 185, 600, 700)        # y0, y1, x0, x1 (op_check.COL_ROI)
WIDE_ROI = (20, 178, 540, 780)       # above the board top (the board is dark from y ~185)
CAM1_SAT_MAX = 200                    # the orange fibre is S 230+
CAM1_DROP = 45
CAM1_BODY_W = (14, 32)                # plug body width in the column, px (about 24)
CAM1_BODY_X0 = 660                    # expected body centre x (op_check COL_BODY_X 640-662 is the strip edge)
CAM1_MIN_ROWS = 30


# ------------------------------------------------------------------ calibration
@functools.lru_cache(maxsize=None)
def cam2_calib(path=str(CALIB)):
    import yaml
    c = yaml.safe_load(open(path))["cam2"]
    q = c["hand_eye"]["T_tcp_cam"]["quat_xyzw"]
    return {"K": np.asarray(c["K"], float), "D": np.asarray(c["D"], float), "size": tuple(c["size"]), "R_tcp_cam": _rot(q)}


def _rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def scaled_K(width, cal=None):
    cal = cal or cam2_calib()
    K = cal["K"].copy()
    K[:2] *= width / float(cal["size"][0])
    return K


def undistort(pts, width, cal=None):
    """raw pixel points (N,2) of a frame of this width -> undistorted pixel points of the same frame (pinhole with the scaled K)"""
    cal = cal or cam2_calib()
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2))
    K = scaled_K(width, cal)
    return cv2.undistortPoints(pts, K, cal["D"], P=K).reshape(-1, 2)


def vanishing_point(axis, width, cal=None):
    """undistorted pixel position of the vanishing point of a tool axis ("x", "y", "z") in cam2, from the hand-eye rotation"""
    cal = cal or cam2_calib()
    v = cal["R_tcp_cam"].T @ np.eye(3)["xyz".index(axis)]
    p = scaled_K(width, cal) @ v
    return p[:2] / p[2] if abs(p[2]) > 1e-9 else None


# ------------------------------------------------------------------ line fitting
def _crossing(prof, i0, i1, level):
    """first subpixel crossing of `level` walking from i0 to i1"""
    st = 1 if i1 > i0 else -1
    for i in range(i0, i1, st):
        a, b = float(prof[i]), float(prof[i + st])
        if (a - level) * (b - level) <= 0 and a != b:
            return i + st * (a - level) / (a - b)
    return None


def robust_line(pts, x_of_y=True):
    """fit x = m*y + c (x_of_y) or y = m*x + c, iterated 3-sigma MAD rejection -> (m, c, n_inliers, sd_px)"""
    P = np.asarray(pts, float)
    if len(P) < 3:
        return None
    u, v = (P[:, 1], P[:, 0]) if x_of_y else (P[:, 0], P[:, 1])
    keep = np.ones(len(u), bool)
    for _ in range(4):
        if keep.sum() < 3:
            return None
        m, c = np.polyfit(u[keep], v[keep], 1)
        r = v - (m * u + c)
        s = 1.4826 * np.median(np.abs(r[keep])) + 0.05
        keep = np.abs(r) < 3 * s
    return float(m), float(c), int(keep.sum()), float(np.std(r[keep]))


# ------------------------------------------------------------------ cam2 features
def _gray(bgr):
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(float), (3, 3), 0)


def plug_edges(bgr):
    """subpixel left / right edge points (raw px) of the plug body rows that have the white table on both sides, and the centre column"""
    h, w = bgr.shape[:2]
    s = w / 960.0
    g = _gray(bgr)
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    x0, x1 = int(PLUG_WIN_X[0] * s), int(PLUG_WIN_X[1] * s)
    rows = [y for y in range(int(PLUG_BAND_Y[0] * s), min(h - 1, int(PLUG_BAND_Y[1] * s))) if np.percentile(g[y, x0:x1], 80) > WHITE_MIN + 10]
    if len(rows) < MIN_PLUG_ROWS:
        return [], [], None
    band = np.array(rows)
    dark = ((g[band, x0:x1] < 170) & (sat[band, x0:x1] < SAT_MAX)).mean(axis=0)
    k = max(3, int(34 * s))
    c = x0 + int(np.argmax(np.convolve(dark, np.ones(k) / k, "same")))
    hw = int(PLUG_HALF_W * s)
    if c - hw < 0 or c + hw + 1 > w:
        return [], [], None
    L, R = [], []
    for y in band:
        row = g[y, c - hw:c + hw + 1]
        sr = sat[y, c - hw:c + hw + 1]
        bgl, bgr_ = np.median(row[:4]), np.median(row[-4:])
        if min(bgl, bgr_) < WHITE_MIN:
            continue
        idx = np.where((row < min(bgl, bgr_) - DARK_DROP) & (sr < SAT_MAX))[0]
        if len(idx) < 2:
            continue
        i0, i1 = int(idx[0]), int(idx[-1])
        if not (PLUG_WIDTH[0] * s <= i1 - i0 <= PLUG_WIDTH[1] * s):
            continue
        a = _crossing(row, max(i0 - 4, 0), i0 + 3, (bgl + np.min(row[i0:i0 + 4])) / 2)
        b = _crossing(row, min(i1 + 4, len(row) - 2), i1 - 3, (bgr_ + np.min(row[i1 - 3:i1 + 1])) / 2)
        if a is None or b is None:
            continue
        L.append((c - hw + a, float(y)))
        R.append((c - hw + b, float(y)))
    return L, R, c


def board_edge(bgr, plug_c=None):
    """subpixel points (raw px) of the board's front edge (dark board above, bright table below), left of the plug"""
    h, w = bgr.shape[:2]
    s = w / 960.0
    g = _gray(bgr)
    y0, y1 = int(BOARD_Y[0] * s), int(BOARD_Y[1] * s)
    xe = int((plug_c if plug_c is not None else 495 * s) - BOARD_GAP * s)
    pts = []
    for x in range(int(BOARD_X0 * s), xe):
        col = g[y0:y1, x]
        d = np.diff(col)
        i = int(np.argmax(d))
        lo, hi = float(np.min(col[max(0, i - 8):i + 1])), float(np.max(col[i + 1:i + 10]))
        if hi - lo < 80 or lo > 120:
            continue
        yc = _crossing(col, max(0, i - 6), min(len(col) - 1, i + 7), (lo + hi) / 2)
        if yc is not None:
            pts.append((float(x), y0 + yc))
    return pts


def _deg(m):
    return math.degrees(math.atan(m))


def measure_cam2(bgr):
    """raw cam2 features of one frame: plug axis / edges / centre, board angle (no reference needed)"""
    h, w = bgr.shape[:2]
    out = {"size": [w, h], "notes": []}
    L, R, c = plug_edges(bgr)
    plug = None
    if len(L) >= MIN_PLUG_ROWS:
        Lu, Ru = undistort(L, w), undistort(R, w)
        fl, fr, fm = robust_line(Lu), robust_line(Ru), robust_line((Lu + Ru) / 2)
        if fl and fr and fm:
            n = min(CENTRE_ROWS, len(L))
            craw = np.mean([((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(L[:n], R[:n])], axis=0)
            mid_raw = robust_line([((a[0] + b[0]) / 2, a[1]) for a, b in zip(L, R)])   # raw x = m*y + c of the body mid line
            cu = ((Lu + Ru) / 2).mean(axis=0)
            plug = {"axis_deg": _deg(fm[0]), "left_deg": _deg(fl[0]), "right_deg": _deg(fr[0]), "rows": len(L),
                    "rows_y": [L[0][1], L[-1][1]], "sd_px": max(fl[3], fr[3]), "mid_sd_px": fm[3],
                    "width_px": float(np.mean([b[0] - a[0] for a, b in zip(L, R)])),
                    "centre_px": [float(craw[0]), float(craw[1])], "centre_und": [float(cu[0]), float(cu[1])], "col": c,
                    "mid_raw": mid_raw[:2] if mid_raw else None}
    if plug is None:
        out["notes"].append(f"plug body edges not found ({len(L)} rows with the table on both sides; >= {MIN_PLUG_ROWS} needed)")
    out["plug"] = plug
    bp = board_edge(bgr, plug["col"] if plug else c)
    board = None
    if len(bp) >= MIN_BOARD_PTS:
        f = robust_line(undistort(bp, w), x_of_y=False)
        if f and f[2] >= MIN_BOARD_PTS and f[3] > BOARD_SD_MAX:
            out["notes"].append(f"board front edge too ragged (sd {f[3]:.2f} px > {BOARD_SD_MAX}): something lies on it")
        elif f and f[2] >= MIN_BOARD_PTS:
            board = {"angle_deg": _deg(f[0]), "n": f[2], "sd_px": f[3], "y_at_plug": None}
            if plug:
                board["y_at_plug"] = f[0] * plug["centre_und"][0] + f[1]
            vp = vanishing_point("x", w)
            if vp is not None and plug:
                # hand-eye prediction: a line of the board plane parallel to tool x, through the rim point under the plug, passes the VP of tool x
                px, py = plug["centre_und"][0], board["y_at_plug"]
                board["he_angle_deg"] = math.degrees(math.atan2(vp[1] - py, vp[0] - px)) % 180.0
                if board["he_angle_deg"] > 90:
                    board["he_angle_deg"] -= 180.0
    if board is None and not any("ragged" in n for n in out["notes"]):
        out["notes"].append(f"board front edge not found ({len(bp)} points)")
    elif plug and plug["mid_raw"]:
        # plug centre at the rim: the body mid line (raw px) where it meets the board front edge (raw line, extrapolated to the plug)
        fb = robust_line(bp, x_of_y=False)
        if fb:
            mm_, cm_ = plug["mid_raw"]
            mb, cb = fb[0], fb[1]
            y_r = (mb * cm_ + cb) / (1.0 - mb * mm_)
            plug["centre_px"] = [float(mm_ * y_r + cm_), float(y_r)]
            plug["centre_at"] = "rim"
    out["board"] = board
    return out


@functools.lru_cache(maxsize=None)
def reference_cam2(path=str(REF_CAM2)):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    m = measure_cam2(img)
    if not m["board"]:
        raise RuntimeError(f"reference {path}: {m['notes']}")
    m["path"] = path
    return m


def _px_to_mm(dpx, jac):
    if jac and jac.get("Jinv"):
        v = np.asarray(jac["Jinv"], float) @ np.asarray(dpx, float)
        return [float(v[0]), float(v[1])], "measured Jinv"
    return [float(dpx[0]) / 3.0, float(dpx[1]) / 3.0], "NOMINAL 3 px/mm (no Jacobian)"


def analyse_cam2(bgr, ref=None, jac=None, label=None):
    """one cam2 frame -> {ok (the board line, i.e. the yaw, was measured), yaw_deg, yaw_he_deg, axis_rel_deg, lean_deg, centre_offset_px, centre_offset_mm, conf, plug, board, notes}

    yaw_deg: ECC convention (estimators.goal_image dyaw_deg = -image rotation vs the aligned view), from the board front edge against the
    seated reference; None when the board line is missing. axis_rel_deg: plug long axis vs the reference plug axis (image deg);
    lean_deg: the same minus the perspective change from the plug's new position (tool-z vanishing point), i.e. a lean of the plug in
    the image plane, which still holds ~0.6 x the yaw (measured). centre_offset_*: plug centre vs the reference plug centre (current -
    reference, raw px; mm through Jinv of the pose, the same convention as the Jacobian: image = J @ tool move)."""
    ref = ref or reference_cam2()
    m = measure_cam2(bgr)
    w = m["size"][0]
    s = w / float(ref["size"][0])
    out = {"label": label, "ok": False, "yaw_deg": None, "yaw_he_deg": None, "axis_rel_deg": None, "lean_deg": None,
           "centre_offset_px": None, "centre_offset_mm": None, "conf": 0.0, "plug": m["plug"], "board": m["board"],
           "notes": list(m["notes"]), "ref": ref.get("path")}
    conf = 1.0
    if m["board"]:
        db = m["board"]["angle_deg"] - ref["board"]["angle_deg"]
        out["yaw_deg"] = -db
        if "he_angle_deg" in m["board"]:
            out["yaw_he_deg"] = -(m["board"]["angle_deg"] - m["board"]["he_angle_deg"])
        conf *= min(1.0, m["board"]["n"] / 80.0) * (1.0 if m["board"]["sd_px"] < 1.0 else 0.6)
    else:
        conf *= 0.3
    if m["plug"] and ref.get("plug"):
        p, rp = m["plug"], ref["plug"]
        out["axis_rel_deg"] = p["axis_deg"] - rp["axis_deg"]
        vp = vanishing_point("z", w)
        if vp is not None:
            def persp(cu):
                return math.degrees(math.atan2(cu[0] - vp[0], cu[1] - vp[1]))
            rcu = [rp["centre_und"][0] * s, rp["centre_und"][1] * s]
            out["lean_deg"] = out["axis_rel_deg"] - (persp(p["centre_und"]) - persp(rcu))
        d = [p["centre_px"][0] - rp["centre_px"][0] * s, p["centre_px"][1] - rp["centre_px"][1] * s]
        d960 = [d[0] * 960.0 / w, d[1] * 960.0 / w]   # the Jacobian was measured on 960x720 frames
        out["centre_offset_px"] = d960
        out["centre_offset_mm"], out["mm_source"] = _px_to_mm(d960, jac)
        conf *= min(1.0, p["rows"] / 80.0) * (1.0 if p["sd_px"] < 1.5 else 0.6)
    else:
        conf *= 0.6          # the yaw (board line) does not need the plug edges; a held plug between closed fingers has none
    out["ok"] = bool(m["board"])
    out["conf"] = round(float(conf), 3)
    return out


# ------------------------------------------------------------------ cam1
def _cam1_body(bgr, roi):
    """(mask of plug-body pixels in roi, roi origin): clearly darker than the bright background and not the saturated orange fibre
    (cam1 frames are yellow-tinted, so saturation alone does not separate the grey body: body V 100-175, background V ~240)"""
    img = cv2.resize(bgr, CAM1_SIZE, interpolation=cv2.INTER_AREA) if (bgr.shape[1], bgr.shape[0]) != CAM1_SIZE else bgr
    y0, y1, x0, x1 = roi
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1].astype(float), hsv[..., 2].astype(float)
    bg_val = np.percentile(val, 70)
    mask = ((val < bg_val - CAM1_DROP) & (val > 60) & (sat < CAM1_SAT_MAX)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask, (x0, y0)


def analyse_cam1(bgr, ref_axis=None, label=None):
    """cam1: the plug body in the holder column -> {state UPRIGHT_BODY|LYING|NOT_FOUND, axis_deg, tilt_deg (vs the seated reference),
    body_x, rows, lying_angle_deg}"""
    if ref_axis is None:
        ref_axis = reference_cam1_axis()
    out = {"label": label, "state": "NOT_FOUND", "axis_deg": None, "tilt_deg": None, "body_x": None, "rows": 0, "lying_angle_deg": None}
    mask, (x0, y0) = _cam1_body(bgr, COL_ROI)
    pts, prev = [], None
    for yy in range(mask.shape[0]):
        idx = np.where(mask[yy])[0]
        if len(idx) == 0:
            continue
        runs = [r for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if CAM1_BODY_W[0] <= r[-1] - r[0] + 1 <= CAM1_BODY_W[1]]
        if not runs:
            continue
        ref_x = prev if prev is not None else (CAM1_BODY_X0 - x0)
        r = min(runs, key=lambda r: abs((r[0] + r[-1]) / 2.0 - ref_x))
        mid = (r[0] + r[-1]) / 2.0
        if abs(mid - ref_x) > (6 if prev is not None else 25):
            continue
        prev = mid
        pts.append((mid + x0, float(yy + y0)))
    f = robust_line(pts) if len(pts) >= CAM1_MIN_ROWS else None
    if f:
        out.update(state="UPRIGHT_BODY", axis_deg=_deg(f[0]), rows=len(pts), body_x=float(np.median([p[0] for p in pts])), sd_px=f[3])
        out["tilt_deg"] = None if ref_axis is None or ref_axis != ref_axis else out["axis_deg"] - ref_axis
        return out
    # not standing in the column: a silver body (low saturation, bright) or a dark body above the holder, long axis by PCA
    img = cv2.resize(bgr, CAM1_SIZE, interpolation=cv2.INTER_AREA) if (bgr.shape[1], bgr.shape[0]) != CAM1_SIZE else bgr
    y0, y1, x0, x1 = WIDE_ROI
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1].astype(float), hsv[..., 2].astype(float)
    bs, bv = np.percentile(sat, 50), np.percentile(val, 50)
    mask = ((((sat < bs - 25) & (val > 180)) | ((val < bv - CAM1_DROP) & (val > 60))) & (sat < CAM1_SAT_MAX)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    cands = [i for i in range(1, n) if st[i][4] >= 120]
    if cands:
        i = max(cands, key=lambda k: st[k][4])
        ys, xs = np.where(lab == i)
        P = np.c_[xs + x0, ys + y0].astype(np.float64)
        ev, evec = np.linalg.eigh(np.cov(P.T))
        if ev[1] > 6.0 * max(ev[0], 1e-6):                     # elongated: aspect > ~2.4
            vx, vy = evec[:, 1]
            out.update(state="LYING", lying_angle_deg=float(math.degrees(math.atan2(vx, vy) if vy >= 0 else math.atan2(-vx, -vy))),
                       body_x=float(P[:, 0].mean()), area=int(st[i][4]))
    return out


@functools.lru_cache(maxsize=None)
def reference_cam1_axis(path=str(REF_CAM1)):
    img = cv2.imread(path)
    if img is None:
        return None
    r = analyse_cam1(img, ref_axis=float("nan"))
    return r["axis_deg"] if r["state"] == "UPRIGHT_BODY" else None


# ------------------------------------------------------------------ validation on the real runs
def logged_look_yaw(run_dir):
    """{(round, look): (dx_mm, dy_mm, yaw_deg)} from the run's report.md look lines (the residual of the live ECC estimator)"""
    out, rnd = {}, None
    rep = pathlib.Path(run_dir) / "report.md"
    if not rep.is_file():
        return out
    for line in rep.read_text().splitlines():
        m = re.match(r"## Round (\d+)", line)
        if m:
            rnd = int(m.group(1))
        m = re.match(r"- look (\d+): residual \(([-+\d.]+), ([-+\d.]+), [-+\d.]+\) mm yaw ([-+\d.]+) deg", line)
        if m and rnd:
            out[(rnd, int(m.group(1)))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return out


def approach1_frames(runs=RUNS, pattern="2026-12-13-adaptive-0*"):
    """[(run, round, look, path)] of every real approach1 look (sim runs excluded)"""
    out = []
    for f in sorted(glob.glob(str(pathlib.Path(runs) / pattern / "cam2" / "r*_1_approach1_i*.jpg"))):
        m = re.search(r"/(2026-12-13-adaptive-[^/]+)/cam2/r(\d+)_1_approach1_i(\d+)\.jpg$", f)
        if m and "-sim-" not in m.group(1):
            out.append((m.group(1), int(m.group(2)), int(m.group(3)), f))
    return out


def load_jac(pose="approach1"):
    try:
        sys.path.insert(0, str(HERE.parent))
        from servo import jacobian as _jac
        return _jac.load_jacobian(pose)
    except Exception:  # noqa: BLE001  (offline: no Jacobian = nominal mm, flagged in mm_source)
        return None


def validate(out=sys.stdout):
    jac = load_jac()
    rows = []
    print("| run | frame | geom yaw | ECC yaw | yaw vs hand-eye | plug axis rel | lean | centre px | centre mm | ECC mm | conf |", file=out)
    print("|---|---|---|---|---|---|---|---|---|---|---|", file=out)
    logs = {}
    for run, rnd, look, f in approach1_frames():
        logs.setdefault(run, logged_look_yaw(RUNS / run))
        a = analyse_cam2(cv2.imread(f), jac=jac)
        e = logs[run].get((rnd, look))
        rows.append((a, e))
        fm = lambda v, k="{:+.2f}": "-" if v is None else k.format(v)  # noqa: E731
        cpx = "-" if a["centre_offset_px"] is None else "({:+.1f}, {:+.1f})".format(*a["centre_offset_px"])
        cmm = "-" if a["centre_offset_mm"] is None else "({:+.2f}, {:+.2f})".format(*a["centre_offset_mm"])
        print(f"| {run[-4:] if not run.endswith('resume') else run[-11:]} | r{rnd}_i{look} | {fm(a['yaw_deg'])} | {fm(e and e[2])} | "
              f"{fm(a['yaw_he_deg'])} | {fm(a['axis_rel_deg'])} | {fm(a['lean_deg'])} | {cpx} | {cmm} | "
              f"{'-' if not e else '({:+.2f}, {:+.2f})'.format(e[0], e[1])} | {a['conf']:.2f} |", file=out)
    pairs = np.array([(a["yaw_deg"], e[2]) for a, e in rows if e and a["yaw_deg"] is not None])
    if len(pairs) >= 3:
        g, x = pairs[:, 0], pairs[:, 1]
        print(f"\nyaw: n {len(pairs)}, corr {np.corrcoef(g, x)[0, 1]:.2f}, slope {np.polyfit(x, g, 1)[0]:.2f}, bias {np.mean(g - x):+.2f} deg, "
              f"mean abs diff {np.mean(np.abs(g - x)):.2f} deg, sign agreement where |ECC| > 0.5: "
              f"{int(np.sum((np.sign(g) == np.sign(x)) & (np.abs(x) > 0.5)))}/{int(np.sum(np.abs(x) > 0.5))}", file=out)
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("frames", nargs="*")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args(argv)
    if a.validate:
        validate()
        return 0
    jac = load_jac()
    for f in a.frames:
        img = cv2.imread(f)
        if img is None:
            print(json.dumps({"label": f, "error": "unreadable"}))
            continue
        r = analyse_cam1(img, label=f) if "/cam1/" in f else analyse_cam2(img, jac=jac, label=f)
        print(json.dumps(r, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
