#!/usr/bin/env python3
"""Task-board shift from cam1 (KIT-ADR-011 am. 2, KIT-ADR-008): where the C02 task board lies now against a reference image.

The dark task board on the white table is segmented in cam1, its 4 corners (min-area rectangle of the largest dark blob)
are back-projected onto the board's top plane with the cam1 calibration (configs/calibration/cell04_cameras.yaml), and the
planar rigid motion (dx, dy, dyaw about base z) from the reference corners to the current ones is fitted. The result is a
base-frame 4x4 D: T_base_anchor_now = D @ T_base_anchor_ref for every anchor fixed on the board. Differential, so cam1's
nominal intrinsics and the board-top height mostly cancel.

    ~/venvs/sim/bin/python board_shift.py --ref ref_cam1.jpg --now now_cam1.jpg [--debug out.jpg]
"""
from __future__ import annotations

import argparse, json, math, pathlib

import cv2
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
CAL = ROOT / "configs" / "calibration" / "cell04_cameras.yaml"
TABLE_Z = -0.061
BOARD_TOP_DZ = 0.010          # board plate thickness estimate (m) above the table; enters only as a ~2 % scale on the shift


def T7(d):
    x, y, z = d["xyz"]; qx, qy, qz, qw = d["quat_xyzw"]
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                 [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                 [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]
    T[:3, 3] = [x, y, z]; return T


def load_cam1(path=CAL):
    c = yaml.safe_load(pathlib.Path(path).read_text())["cam1"]
    return np.array(c["K"], float), np.array(c["D"], float), T7(c["T_base_cam"])


def segment_board(img, v_max=90, min_area_frac=0.01, join_px=350):
    """The dark task board -> 4 corners (px, float32 4x2) of the min-area rectangle of its blobs, and the mask.

    cam1 has a yellow cast (hue/saturation do not separate the board), so: V < v_max inside the lens circle; blobs touching
    the image border (vignette, the pedal) are dropped; the tape across the board splits it, so every large blob whose
    centroid is within join_px of the largest one's is joined."""
    h, w = img.shape[:2]
    v = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2], (5, 5), 0)
    yy, xx = np.mgrid[:h, :w]
    circle = np.hypot(xx - w / 2, yy - h / 2) < 0.88 * math.hypot(w / 2, h / 2)
    m = ((v < v_max) & circle).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    keep = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if area < min_area_frac * h * w or x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3:
            continue
        keep.append(i)
    if not keep:
        raise ValueError("no dark blob for the task board")
    big = max(keep, key=lambda i: st[i, 4])
    keep = [i for i in keep if np.hypot(*(cen[i] - cen[big])) < join_px + 0.5 * max(st[big, 2], st[big, 3])]
    mask = np.isin(lab, keep).astype(np.uint8) * 255
    pts = cv2.findNonZero(mask)
    box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    return box, mask, pts


def to_plane(px, K, D, T_base_cam, z):
    """Back-project pixels onto the base plane z = const."""
    rays = cv2.undistortPoints(px.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    d_cam = np.c_[rays, np.ones(len(rays))]
    d_base = (T_base_cam[:3, :3] @ d_cam.T).T; o = T_base_cam[:3, 3]
    s = (z - o[2]) / d_base[:, 2]
    return o + s[:, None] * d_base


def order_like(ref, now):
    """Cyclic order of `now` corners that best matches `ref` (both 4x2 in the plane)."""
    best, err = None, 1e9
    for k in range(4):
        for seq in (now, now[::-1]):
            c = np.roll(seq, k, axis=0); e = np.sum((c - c.mean(0) - (ref - ref.mean(0))) ** 2)
            if e < err:
                best, err = c, e
    return best


def rigid2d(a, b):
    """R, t minimising |R a + t - b| (Kabsch in 2-D)."""
    ca, cb = a.mean(0), b.mean(0); H = (a - ca).T @ (b - cb); U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; R = Vt.T @ U.T
    return R, cb - R @ ca


def match_board(ref_img, now_img, ref_mask, n_features=6000, ratio=0.8):
    """Image motion of the board region ref -> now: ORB features inside the (dilated) reference board mask, ratio-test
    matches, RANSAC similarity (rotation, translation, scale). Hands, cables and parts moved on the board are outliers."""
    g1, g2 = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (ref_img, now_img))
    clahe = cv2.createCLAHE(2.0, (8, 8)); g1, g2 = clahe.apply(g1), clahe.apply(g2)
    m1 = cv2.dilate(ref_mask, np.ones((61, 61), np.uint8))
    orb = cv2.ORB_create(n_features)
    k1, d1 = orb.detectAndCompute(g1, m1); k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        raise ValueError("no features")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 12:
        raise ValueError(f"only {len(good)} feature matches on the board")
    a = np.float32([k1[m.queryIdx].pt for m in good]); b = np.float32([k2[m.trainIdx].pt for m in good])
    A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000, confidence=0.999)
    if A is None:
        raise ValueError("RANSAC found no board motion")
    return A, int(inl.sum()), len(good)


def board_shift(ref_img, now_img, cal=CAL, z=TABLE_Z + BOARD_TOP_DZ, min_inliers=25):
    """Base-frame rigid shift of the task board from ref_img (board where the world model has it, unoccluded) to now_img."""
    K, D, Tbc = load_cam1(cal)
    box_ref, mask_ref, _ = segment_board(ref_img)
    A, n_in, n_good = match_board(ref_img, now_img, mask_ref)
    if n_in < min_inliers:
        raise ValueError(f"only {n_in} RANSAC inliers on the board (of {n_good} matches): board not found reliably")
    box_now = (A[:, :2] @ box_ref.T).T + A[:, 2]
    a = to_plane(box_ref, K, D, Tbc, z)[:, :2]; b = to_plane(box_now.astype(np.float32), K, D, Tbc, z)[:, :2]
    R, t = rigid2d(a, b)
    resid = np.linalg.norm((R @ a.T).T + t - b, axis=1) * 1000
    Dm = np.eye(4); Dm[:2, :2] = R; Dm[:2, 3] = t
    img_scale = float(math.hypot(A[0, 0], A[1, 0]))
    return dict(D=Dm.tolist(), dyaw_deg=math.degrees(math.atan2(R[1, 0], R[0, 0])), centre_shift_mm=((b.mean(0) - a.mean(0)) * 1000).tolist(),
                corner_fit_mm=resid.tolist(), inliers=n_in, matches=n_good, image_scale=img_scale,
                ref_px=box_ref.tolist(), now_px=box_now.tolist())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--now", required=True); ap.add_argument("--debug")
    a = ap.parse_args()
    ref, now = cv2.imread(a.ref), cv2.imread(a.now)
    r = board_shift(ref, now)
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("_px")}, indent=1))
    if a.debug:
        im = now.copy()
        cv2.polylines(im, [np.int32(r["ref_px"])], True, (255, 0, 0), 4); cv2.polylines(im, [np.int32(r["now_px"])], True, (0, 0, 255), 4)
        cv2.imwrite(a.debug, im)


if __name__ == "__main__":
    main()
