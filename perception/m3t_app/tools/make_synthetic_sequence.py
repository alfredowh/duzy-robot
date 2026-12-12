#!/usr/bin/env python3
"""
make_synthetic_sequence.py - render a test sequence for m3t_port_tracker with
known ground-truth poses, so the whole chain (mesh -> tracker -> CSV) can be
checked without the robot.

It renders one body (an .obj in its body frame, metres, as written by
prep_meshes.py) in front of a dark textured board plane, with a simple
flat-shaded rasteriser (painter's algorithm: correct for one convex body).
The camera is a pinhole camera; the body moves along a small smooth trajectory.

Writes into --out:
  images/frame_<i>.png        the sequence
  camera.yaml                 M3T LoaderColorCamera metafile
  <body>_detector.yaml        initial pose = ground truth of frame 0 + a known error
  gt_poses.csv                ground-truth pose per frame (camera frame)
  config.yaml                 config for m3t_port_tracker (mesh_directory = --body-dir: the mesh is not copied,
                              so every sequence reuses the region models in <body-dir>/m3t_models)

Usage
  python make_synthetic_sequence.py --body-dir meshes --body portB_assembly --out synth
  xvfb-run -a ./m3t_port_tracker synth/config.yaml
  python evaluate_poses.py synth/gt_poses.csv synth/out/poses.csv
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R


def opencv_matrix(T):
    vals = ", ".join(f"{v:.9f}" for v in np.asarray(T).ravel())
    return f"!!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: d\n  data: [ {vals} ]\n"


def render(mesh, T_cam_body, K, size, body_bgr, board_bgr, board_tex, board_depth, ss=4):
    """Supersampled (ss x ss) to avoid the ~0.5 px silhouette growth of cv2.fillPoly."""
    w0, h0 = size
    K = K.copy(); K[:2] *= ss; K[:2, 2] += (ss - 1) / 2.0   # pixel-centre convention
    w, h = w0 * ss, h0 * ss
    board_tex = cv2.resize(board_tex, (w, h), interpolation=cv2.INTER_LINEAR)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = board_bgr
    img = cv2.add(img, board_tex)                    # dark textured board as background
    V = (T_cam_body[:3, :3] @ mesh.vertices.T).T + T_cam_body[:3, 3]
    F = mesh.faces
    tri = V[F]                                        # (n, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    centre = tri.mean(axis=1)
    visible = np.einsum("ij,ij->i", n, -centre) > 0   # facing the camera
    light = np.array([0.3, -0.4, -1.0]); light /= np.linalg.norm(light)
    order = np.argsort(-centre[:, 2])                 # far to near
    shift = 4
    for i in order:
        if not visible[i]:
            continue
        p = (K @ tri[i].T).T
        uv = p[:, :2] / p[:, 2:3]
        shade = 0.35 + 0.65 * abs(float(n[i] @ light))
        col = tuple(int(c * shade) for c in body_bgr)
        pts = np.round(uv * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(img, [pts], col, lineType=cv2.LINE_AA, shift=shift)
    img = cv2.resize(img, (w0, h0), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    noise = np.random.normal(0, 3.0, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body-dir", required=True)
    ap.add_argument("--body", required=True)
    ap.add_argument("--out", default="synth")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--f", type=float, default=400.0, help="focal length [px]")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--z", type=float, default=0.11, help="mean distance [m]")
    ap.add_argument("--init-error-mm", type=float, default=2.0)
    ap.add_argument("--init-error-deg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--body-bgr", type=str, default="200,110,30",
                    help="body colour B,G,R 0-255 (silver metal: 175,172,168)")
    ap.add_argument("--tilt-deg", type=float, default=0.0,
                    help="view the body obliquely (rotation about camera x) so side faces are visible")
    a = ap.parse_args()
    np.random.seed(a.seed)

    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    src = Path(a.body_dir).expanduser().resolve()
    for ext in (".obj", ".yaml"):
        if not (src / f"{a.body}{ext}").exists():
            raise SystemExit(f"{src / (a.body + ext)} not found (run prep_meshes.py first)")
    mesh = trimesh.load(src / f"{a.body}.obj", force="mesh")

    K = np.array([[a.f, 0, a.width / 2], [0, a.f, a.height / 2], [0, 0, 1.0]])
    tex = cv2.GaussianBlur(np.random.randint(0, 25, (a.height, a.width, 3), np.uint8), (0, 0), 2)

    rows = []
    for i in range(a.frames):
        s = i / a.frames * 2 * np.pi
        t = np.array([0.003 * np.sin(s), 0.002 * np.cos(2 * s), a.z + 0.005 * np.sin(0.5 * s)])
        rpy = np.deg2rad([4 * np.sin(s), 3 * np.cos(s), 8 * np.sin(0.5 * s)])
        T = np.eye(4); T[:3, 3] = t
        T[:3, :3] = R.from_euler("x", a.tilt_deg, degrees=True).as_matrix() @ R.from_euler("xyz", rpy).as_matrix()
        img = render(mesh, T, K, (a.width, a.height), tuple(int(v) for v in a.body_bgr.split(",")), (25, 25, 28), tex, None)
        cv2.imwrite(str(out / "images" / f"frame_{i}.png"), img)
        q = R.from_matrix(T[:3, :3]).as_quat()  # x y z w
        rows.append([i, *t, q[3], q[0], q[1], q[2]])
        if i == 0:
            T0 = T.copy()

    np.savetxt(out / "gt_poses.csv", np.array(rows), delimiter=",",
               header="frame,tx_m,ty_m,tz_m,qw,qx,qy,qz", comments="", fmt="%.9f")

    # initial pose with a known error
    d = np.random.normal(size=3); d *= a.init_error_mm * 1e-3 / np.linalg.norm(d)
    ax = np.random.normal(size=3); ax /= np.linalg.norm(ax)
    Ti = T0.copy()
    Ti[:3, :3] = R.from_rotvec(ax * np.deg2rad(a.init_error_deg)).as_matrix() @ T0[:3, :3]
    Ti[:3, 3] += d
    (out / f"{a.body}_detector.yaml").write_text("%YAML:1.2\nlink2world_pose: " + opencv_matrix(Ti))

    (out / "camera.yaml").write_text(
        "%YAML:1.2\n"
        'load_directory: "images"\n'
        "intrinsics:\n"
        f"  f_u: {a.f}\n  f_v: {a.f}\n  pp_x: {a.width / 2}\n  pp_y: {a.height / 2}\n"
        f"  width: {a.width}\n  height: {a.height}\n"
        "camera2world_pose: " + opencv_matrix(np.eye(4)).replace("dt: d", "dt: f") +
        'image_name_pre: "frame_"\nload_index: 0\nn_leading_zeros: 0\n'
        'image_name_post: ""\nload_image_type: "png"\n')

    (out / "config.yaml").write_text(
        "%YAML:1.0\n"
        'camera_mode: "loader"\n'
        'camera_metafile: "camera.yaml"\n'
        'data_directory: "."\n'
        f'mesh_directory: "{src}"\n'
        'output_directory: "out"\n'
        f'bodies: [ "{a.body}" ]\n'
        f"model_sphere_radius: {a.z}\n"
        "n_corr_iterations: 5\n"
        "save_overlays: 1\n"
        "max_frames: -1\n")
    print(f"wrote {a.frames} frames to {out}/")


if __name__ == "__main__":
    main()
