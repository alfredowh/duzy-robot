#!/usr/bin/env python3
"""Offline check (KIT-ADR-008 am.6 deliverable 7): estimator + correction planning on the saved cam2 approach1 frames, no motion.

    python offline_check.py [--estimator goal_image] [--goal FILE|teach] [frames ...]     (default: every <runs>/2026-12-13-*-pull-*/cam2/*_1_approach1.jpg)

Per frame: the estimator answer (pixels and mm), the first clamped step and the joint plan (correct.py, guard) the round would send, and the
total after the full residual (clamped to 8 mm / 6 deg). Without a measured cam2 Jacobian (local-only/vision/jacobians/approach1.json) the mm
come from the NOMINAL 3 px/mm and are UNCALIBRATED: compare the pixels.
"""
from __future__ import annotations

import argparse
import glob
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import correct  # noqa: E402
import estimators  # noqa: E402

RUNS = C.TASK / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="*")
    ap.add_argument("--estimator", default="goal_image")
    ap.add_argument("--goal", default=None)
    a = ap.parse_args(argv)
    import cv2
    frames = a.frames or sorted(glob.glob(str(RUNS / "2026-12-13-*-pull-*" / "cam2" / "*_1_approach1.jpg")))
    est = estimators.load(a.estimator, goal=a.goal)
    A = C.taught_poses()[C.LOOK]
    print(f"estimator {est.name}, goal {est.goal_path}, Jacobian {'measured' if est.calibrated else 'NOMINAL 3 px/mm (UNCALIBRATED)'}")
    print("| frame | dx px | dy px | rot deg | conf | method | correction mm (dx, dy) yaw deg | first step plan | guard |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in frames:
        ans = est.estimate(cv2.imread(f))
        name = "/".join(pathlib.Path(f).parts[-3::2])
        if not ans or ans.get("error"):
            print(f"| {name} | - | - | - | - | none | no answer ({(ans or {}).get('error', 'None')}) | - | - |")
            continue
        i = ans.get("info", {})
        new, step, hit = correct.step_toward({"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0}, ans)
        p = correct.joint_delta_for_tool_delta(A["joints"], new["dx_mm"], new["dy_mm"], new["dz_mm"], new["dyaw_deg"], tcp_taught=A["tcp_pose"],
                                               tcp_current=A["tcp_pose"])
        print(f"| {name} | {i.get('dx_px', 0):+.1f} | {i.get('dy_px', 0):+.1f} | {i.get('rot_deg', 0):+.2f} | {ans['conf']:.2f} | {i.get('method')} | "
              f"({ans['dx_mm']:+.2f}, {ans['dy_mm']:+.2f}) {ans['dyaw_deg']:+.2f} | step ({step['dx_mm']:+.2f}, {step['dy_mm']:+.2f}) "
              f"{step['dyaw_deg']:+.2f}{' clamped' if hit else ''}, max dq {max(abs(v) for v in p['dq_deg']):.2f} deg, FK err "
              f"{p['pred_err_mm']:.3f} mm | {'OK' if p['ok'] else 'REJECT ' + '; '.join(p['reasons'])} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
