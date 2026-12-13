"""Run the DOPER plug estimator on one saved overhead image (separate process).

The Isaac Sim run calls this with the DOPER environment, so PyTorch and the DOPER
packages stay out of the Isaac Sim Python.

    .venv/bin/python infer_cli.py --label SFP --image SFP.png --projection P.json --out est.json

projection.json holds {"projection": 3 x 4}. The output has holder, plug, pick and
pull in world coordinates, or {"error": "..."} if the frame is rejected.
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from doper_pose import DOPER, DoperPlugEstimator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["SFP", "SC"])
    ap.add_argument("--image", required=True)
    ap.add_argument("--projection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs-dir", default=str(DOPER / "work/runs"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--max-reproj-px", type=float, default=4.0)
    ap.add_argument("--no-white-balance", action="store_true")
    ap.add_argument("--tile", type=int, default=int(os.environ.get("DOPER_TILE", 640)),
                    help="Square tile size in px (stride: half the tile). 0: one full-frame pass.")
    args = ap.parse_args()
    P = np.array(json.loads(Path(args.projection).read_text())["projection"])
    rgb = cv2.imread(args.image)[:, :, ::-1]
    est = DoperPlugEstimator(args.label.lower(), Path(args.runs_dir) / args.label.lower() / "best.pth",
                             device=args.device, score_thr=args.score_thr,
                             max_reproj_px=args.max_reproj_px,
                             white_balance=not args.no_white_balance, tile=args.tile)
    try:
        e = est.estimate(rgb, P)
        out = dict(holder=e.holder, plug=e.plug, pick=e.pick, pull=e.pull, scores=e.scores,
                   detection_score=e.detection_score, reproj_error_px=e.reproj_error_px,
                   keypoints_used=e.keypoints_used, bbox_xyxy=e.bbox_xyxy,
                   inference_s=e.inference_s, projection=P, estimator="DOPER")
    except RuntimeError as exc:
        out = {"error": str(exc)}
    Path(args.out).write_text(json.dumps(out, default=lambda a: np.asarray(a).tolist(), indent=2))
    print(json.dumps({k: v for k, v in out.items() if k in ("error", "detection_score",
                      "reproj_error_px", "keypoints_used", "inference_s")}))


if __name__ == "__main__":
    main()
