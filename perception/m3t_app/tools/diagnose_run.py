#!/usr/bin/env python3
"""
diagnose_run.py - per-frame view of a tracking run: error curves + contact sheet.

Usage
  python diagnose_run.py <sequence_dir>          # e.g. sim_sfp
Expects <dir>/gt_poses.csv, <dir>/out/poses.csv, <dir>/images/, <dir>/out/overlays/.

Writes
  <dir>/diag_errors.png     lateral / depth / rotation error vs frame
  <dir>/diag_sheet.png      input image + overlay for 6 frames spread over the run
and prints the first frame where the error exceeds 2 mm / 5 deg (loss of track).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R


def main():
    d = Path(sys.argv[1])
    gt = pd.read_csv(d / "gt_poses.csv")
    est = pd.read_csv(d / "out" / "poses.csv")
    df = est.merge(gt, on="frame", suffixes=("", "_gt")).sort_values("frame")
    dt = (df[["tx_m", "ty_m", "tz_m"]].values - df[["tx_m_gt", "ty_m_gt", "tz_m_gt"]].values) * 1e3
    rot = (R.from_quat(df[["qx_gt", "qy_gt", "qz_gt", "qw_gt"]].values).inv()
           * R.from_quat(df[["qx", "qy", "qz", "qw"]].values)).magnitude() * 180 / np.pi
    lat = np.linalg.norm(dt[:, :2], axis=1)
    frames = df.frame.values

    print("frame  lateral[mm]  depth[mm]  rot[deg]")
    for i in range(0, len(frames), max(1, len(frames) // 12)):
        print(f"{frames[i]:5d}  {lat[i]:10.2f}  {dt[i, 2]:+9.2f}  {rot[i]:8.2f}")
    bad = np.where((lat > 2.0) | (rot > 5.0))[0]
    if len(bad):
        print(f"\nfirst frame with lateral > 2 mm or rotation > 5 deg: {frames[bad[0]]}")
        print("  frame 0 already bad -> likely ground-truth / camera-convention mismatch"
              if bad[0] == 0 else "  -> tracking was lost during the run")
    else:
        print("\nno frame exceeds 2 mm / 5 deg (no loss of track)")

    # error plot (drawn with OpenCV to avoid extra dependencies)
    W, H, m = 900, 600, 50
    img = np.full((H, W, 3), 255, np.uint8)
    panels = [("lateral [mm]", lat, 5.0), ("depth error [mm]", dt[:, 2], 20.0), ("rotation [deg]", rot, 20.0)]
    ph = (H - 2 * m) // 3
    for k, (name, y, ylim) in enumerate(panels):
        top = m + k * ph
        cv2.rectangle(img, (m, top), (W - m, top + ph - 15), (200, 200, 200), 1)
        cv2.putText(img, f"{name} (axis +-{ylim:g})" if name.startswith("depth") else f"{name} (axis 0..{ylim:g})",
                    (m + 5, top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        lo = -ylim if name.startswith("depth") else 0.0
        yc = np.clip(y, lo, ylim)
        xs = m + (frames - frames.min()) / max(np.ptp(frames), 1) * (W - 2 * m)
        ys = top + ph - 15 - (yc - lo) / (ylim - lo) * (ph - 15)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, (180, 60, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "frame ->", (W - m - 70, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(d / "diag_errors.png"), img)

    # contact sheet: input | overlay for 6 frames
    pick = np.linspace(0, len(frames) - 1, 6).astype(int)
    rows = []
    for i in pick:
        f = int(frames[i])
        a = cv2.imread(str(d / "images" / f"frame_{f}.png"))
        b = cv2.imread(str(d / "out" / "overlays" / f"viewer_image_{f}.png"))
        if a is None or b is None:
            continue
        a = cv2.resize(a, (320, 240)); b = cv2.resize(b, (320, 240))
        row = np.hstack([a, b])
        cv2.putText(row, f"frame {f}: lat {lat[i]:.1f} mm, depth {dt[i, 2]:+.1f} mm, rot {rot[i]:.1f} deg",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    if rows:
        sheet = np.vstack([np.hstack(rows[j:j + 2]) if j + 1 < len(rows) else
                           np.hstack([rows[j], np.zeros_like(rows[j])]) for j in range(0, len(rows), 2)])
        cv2.imwrite(str(d / "diag_sheet.png"), sheet)
    print(f"\nwrote {d / 'diag_errors.png'} and {d / 'diag_sheet.png'}")


if __name__ == "__main__":
    main()
