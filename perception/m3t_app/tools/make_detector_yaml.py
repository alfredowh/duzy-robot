#!/usr/bin/env python3
"""
make_detector_yaml.py - write the initial pose of a body in the camera frame
(<body>_detector.yaml, M3T StaticDetector format) from robot + calibration data.

    T_cam_body = inv(T_base_flange @ T_flange_cam) @ T_base_board @ T_board_body

Inputs are 4x4 homogeneous matrices in metres, each given as a .npy file or as
16 comma-separated numbers (row-major):
  --base-flange   robot flange pose in the base frame (forward kinematics)
  --flange-cam    hand-eye calibration
  --base-board    board pose in the base frame (from A1 / scene camera)
  --board-body    body pose in the board/CAD frame (T_cad_body in bodies.yaml
                  written by prep_meshes.py)

Example
  python make_detector_yaml.py --body portB_assembly \
      --base-flange flange.npy --flange-cam handeye.npy \
      --base-board board.npy --board-body-yaml meshes/bodies.yaml --out data/
"""
import argparse
from pathlib import Path

import numpy as np
import yaml


def load_T(s):
    p = Path(s)
    if p.suffix == ".npy" and p.exists():
        T = np.load(p)
    else:
        T = np.array([float(v) for v in s.split(",")])
    return T.reshape(4, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True)
    ap.add_argument("--base-flange", required=True)
    ap.add_argument("--flange-cam", required=True)
    ap.add_argument("--base-board", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--board-body")
    g.add_argument("--board-body-yaml", help="bodies.yaml from prep_meshes.py")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    if a.board_body_yaml:
        T_board_body = np.array(yaml.safe_load(open(a.board_body_yaml))["bodies"][a.body]["T_cad_body"])
    else:
        T_board_body = load_T(a.board_body)
    T_base_cam = load_T(a.base_flange) @ load_T(a.flange_cam)
    T = np.linalg.inv(T_base_cam) @ load_T(a.base_board) @ T_board_body

    vals = ", ".join(f"{v:.9f}" for v in T.ravel())
    out = Path(a.out) / f"{a.body}_detector.yaml"
    out.write_text("%YAML:1.2\nlink2world_pose: !!opencv-matrix\n  rows: 4\n  cols: 4\n"
                   f"  dt: d\n  data: [ {vals} ]\n")
    print(f"wrote {out}\nbody in camera frame: t = {np.round(T[:3, 3] * 1e3, 2)} mm")


if __name__ == "__main__":
    main()
