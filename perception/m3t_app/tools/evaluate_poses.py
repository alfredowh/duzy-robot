#!/usr/bin/env python3
"""
evaluate_poses.py - compare tracker poses (poses.csv from m3t_port_tracker)
with ground truth (gt_poses.csv), per frame.

Usage
  python evaluate_poses.py gt_poses.csv out/poses.csv [--body NAME] [--skip 5]

Reports translation error per camera axis (x, y: in the image plane; z: along
the optical axis) in mm, rotation error in degrees, and the tracker's own
1-sigma estimate for comparison.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt")
    ap.add_argument("est")
    ap.add_argument("--body", default=None)
    ap.add_argument("--skip", type=int, default=5, help="ignore first N frames (convergence)")
    a = ap.parse_args()

    gt = pd.read_csv(a.gt)
    est = pd.read_csv(a.est)
    if a.body:
        est = est[est.body == a.body]
    df = est.merge(gt, on="frame", suffixes=("", "_gt"))
    df = df[df.frame >= a.skip]

    dt = (df[["tx_m", "ty_m", "tz_m"]].values - df[["tx_m_gt", "ty_m_gt", "tz_m_gt"]].values) * 1e3
    q_est = df[["qx", "qy", "qz", "qw"]].values
    q_gt = df[["qx_gt", "qy_gt", "qz_gt", "qw_gt"]].values
    rot_err = (R.from_quat(q_gt).inv() * R.from_quat(q_est)).magnitude() * 180 / np.pi

    print(f"frames evaluated: {len(df)} (skipped first {a.skip})")
    for k, ax in enumerate("xyz"):
        print(f"  t_{ax} error [mm]: mean {dt[:, k].mean():+.3f}  std {dt[:, k].std():.3f}  "
              f"max |e| {np.abs(dt[:, k]).max():.3f}")
    print(f"  rotation error [deg]: mean {rot_err.mean():.3f}  max {rot_err.max():.3f}")
    print("  tracker 1-sigma (median): "
          f"t = [{df.sig_tx_mm.median():.3f}, {df.sig_ty_mm.median():.3f}, {df.sig_tz_mm.median():.3f}] mm, "
          f"r = [{df.sig_rx_deg.median():.3f}, {df.sig_ry_deg.median():.3f}, {df.sig_rz_deg.median():.3f}] deg")
    print(f"  time per frame [ms]: median {df.time_ms.median():.1f}  max {df.time_ms.max():.1f}")


if __name__ == "__main__":
    main()
