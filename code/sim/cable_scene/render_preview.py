"""Render a quick preview of scene.usda without Isaac Sim: reads the composed stage (references, transforms, colours,
cameras) and draws flat-shaded triangles with matplotlib. A check that the scene is put together right, not a
renderer.

    cd code/sim && uv run cable_scene/render_preview.py [--scene ...] [--out preview.png]
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
CUBE_TRIS = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
CUBE_PTS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])


def gather(stage: Usd.Stage):
    """World-space triangles and their colours of every rendered Mesh and Cube."""
    cache = UsdGeom.XformCache()
    tris, cols, back = [], [], []
    for prim in stage.Traverse():
        img = UsdGeom.Imageable(prim)
        if not img or img.ComputePurpose() != UsdGeom.Tokens.default_ or img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            pts = np.array(m.GetPointsAttr().Get(), float)
            idx = np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        elif prim.IsA(UsdGeom.Cube):
            pts = CUBE_PTS * UsdGeom.Cube(prim).GetSizeAttr().Get()
            idx = CUBE_TRIS
        else:
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim)).T
        pw = pts @ M[:3, :3].T + M[:3, 3]
        c = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        tris.append(pw[idx])
        cols.append(np.tile(np.array(c[0] if c else (0.7, 0.7, 0.7)), (len(idx), 1)))
        back.append(np.full(len(idx), prim.GetPath().pathString == "/World/Table"))
    return np.concatenate(tris), np.concatenate(cols), np.concatenate(back)


def look_at(eye, target, up=(0, 0, 1)) -> np.ndarray:
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[:3, :3] = np.column_stack([r, u, -f])          # camera looks down its -z, y up (USD convention)
    M[:3, 3] = eye
    return M


def draw(ax, tris, cols, back, cam_to_world, focal_over_aperture, aspect, title):
    W = np.linalg.inv(cam_to_world)
    pc = tris @ W[:3, :3].T + W[:3, 3]                # camera frame
    depth = -pc[..., 2]
    keep = (depth > 0.02).all(axis=1)
    pc, depth, c, bk = pc[keep], depth[keep], cols[keep], back[keep]
    n = np.cross(tris[keep][:, 1] - tris[keep][:, 0], tris[keep][:, 2] - tris[keep][:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.4, -0.3, 0.85])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    xy = pc[..., :2] / depth[..., None] * focal_over_aperture * 2   # normalised: horizontal extent -1..1
    order = np.lexsort((-depth.mean(axis=1), ~bk))   # the table first (big triangles sort badly), then far to near
    ax.add_collection(PolyCollection(xy[order], facecolors=np.clip(c[order] * shade[order, None], 0, 1), edgecolors="none", antialiased=False))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1 / aspect, 1 / aspect)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)


def main() -> None:
    layout = yaml.safe_load((HERE / "layout.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(REPO / layout["out_dir"] / "scene.usda"))
    ap.add_argument("--out")
    a = ap.parse_args()
    stage = Usd.Stage.Open(a.scene)
    tris, cols, back = gather(stage)
    board = np.array(layout["taskboard"]["center_xy"] + [0.03])

    fig, axs = plt.subplots(2, 3, figsize=(22, 12), facecolor="white")
    draw(axs[0, 0], tris, cols, back, look_at(np.array([1.35, -1.05, 0.95]), (0.25, 0, 0.3)), 0.9, 4 / 3, "overview")
    draw(axs[0, 1], tris, cols, back, look_at(board + [0.30, -0.35, 0.30], board), 1.4, 4 / 3, "taskboard")
    draw(axs[1, 0], tris, cols, back, look_at(board + [-0.32, 0.12, 0.14], board + [0.02, 0, 0.0]), 1.6, 4 / 3, "taskboard from the robot's side")
    cache = UsdGeom.XformCache()
    for k, (path, title) in enumerate([("/World/Objects/sc_plug", "SC plug in cable end A"), ("/World/Objects/sfp_module", "SFP module in cable end B")]):
        p = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation())
        draw(axs[k, 2], tris, cols, back, look_at(p + [-0.06, -0.13, 0.05], p - [0, 0, 0.02]), 1.8, 4 / 3, title)
    cam = stage.GetPrimAtPath("/World/Cameras/context_cam")
    if cam:
        gc = UsdGeom.Camera(cam).GetCamera()
        M = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(cam)).T
        draw(axs[1, 1], tris, cols, back, M, gc.focalLength / gc.horizontalAperture, gc.horizontalAperture / gc.verticalAperture,
             f"context camera (cam1, ESTIMATE pose), f={gc.focalLength:g} mm")
    plt.tight_layout()
    out = pathlib.Path(a.out) if a.out else pathlib.Path(a.scene).with_name("preview.png")
    plt.savefig(out, dpi=80)
    print(f"preview: {out} ({len(tris)} triangles)")


if __name__ == "__main__":
    main()
