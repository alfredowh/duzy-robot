#!/usr/bin/env python3
"""
render_m3t_sequence_isaac.py - render a test sequence of the task board in
Isaac Sim (RTX) with exact ground truth, in the format m3t_port_tracker reads.

Run it with Isaac Sim's / Isaac Lab's Python (from a terminal, not the GUI
Script Editor, because it starts its own SimulationApp):

    ./isaaclab.sh -p tools/render_m3t_sequence_isaac.py --meshes meshes \
        --target portB_assembly --out sim_portB --frames 120
    # or: <isaac-sim>/python.sh tools/render_m3t_sequence_isaac.py ...

Then copy the output folder to the laptop and run:
    cd sim_portB && xvfb-run -a ../build/m3t_port_tracker config.yaml
    python tools/evaluate_poses.py sim_portB/gt_poses.csv sim_portB/out/poses.csv

Inputs: the output folder of prep_meshes.py (<body>.obj in body frames, metres,
and bodies.yaml with T_cad_body). The board is placed with its CAD frame at the
world origin (Z up). A pinhole camera (default f = 400 px, 640 x 480) moves on a
smooth path around the target body, looking at it from distance --standoff with
tilt --tilt-deg from the vertical. Lighting is randomised per frame.

Outputs (in --out): images/frame_<i>.png, camera.yaml, gt_poses.csv (target in
the OpenCV camera frame: x right, y down, z forward), cam_poses_world.csv,
<target>.obj/.yaml, <target>_detector.yaml (frame-0 truth + known error),
config.yaml.

--dry-run skips Isaac Sim entirely and only writes poses/metadata, to check the
geometry on any machine.

Written against the Isaac Sim 4.5-6.x Python APIs (pxr USD + omni.replicator).
NOT tested here (no RTX GPU available) - if a call fails, the traceback names
the line to adapt.
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import yaml

# ----------------------------------------------------------------------------- geometry helpers
CV_FROM_USD_CAM = np.diag([1.0, -1.0, -1.0, 1.0])   # USD camera looks along -Z, +Y up


def look_at_usd(cam_pos, target, up=np.array([0.0, 1.0, 0.0])):
    """World pose of a USD camera at cam_pos looking at target (column-vector 4x4)."""
    f = target - cam_pos
    f /= np.linalg.norm(f)
    z = -f                                   # USD camera +Z points backwards
    if abs(np.dot(up, z)) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, cam_pos
    return T


def rot_to_quat_wxyz(Rm):
    """Rotation matrix -> quaternion (w, x, y, z), numerically safe."""
    m = Rm
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def axis_angle(axis, angle):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def read_obj(path):
    """Minimal OBJ reader: vertices and triangles (handles 'f a/b/c' syntax, polygons fanned)."""
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(v) for v in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            for k in range(1, len(idx) - 1):
                F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V, float), np.array(F, int)


def opencv_matrix(T, dt="d"):
    vals = ", ".join(f"{v:.9f}" for v in np.asarray(T).ravel())
    return f"!!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: {dt}\n  data: [ {vals} ]\n"


DEFAULT_COLOURS = [  # (substring, linear RGB)
    ("board", (0.03, 0.03, 0.035)), ("base", (0.03, 0.03, 0.035)),
    ("adapter", (0.05, 0.25, 0.75)), ("portb", (0.05, 0.25, 0.75)),
    ("sfp", (0.55, 0.56, 0.58)), ("card", (0.55, 0.56, 0.58)),
    ("lc", (0.75, 0.70, 0.55)), ("sc", (0.75, 0.70, 0.55)),
]


def colour_for(name):
    n = name.lower()
    for key, c in DEFAULT_COLOURS:
        if key in n:
            return c
    return (0.4, 0.4, 0.4)


# ----------------------------------------------------------------------------- trajectory
def camera_path(p_target, n, standoff, tilt_deg, seed):
    """Smooth camera poses (USD convention, world frame) looking at p_target."""
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        s = i / max(n - 1, 1)
        phi = 2 * np.pi * (0.15 + 0.5 * s)                       # slow azimuth sweep
        tilt = np.deg2rad(tilt_deg + 3.0 * np.sin(2 * np.pi * s))
        d = standoff + 0.005 * np.sin(4 * np.pi * s)
        c = p_target + d * np.array([np.sin(tilt) * np.cos(phi), np.sin(tilt) * np.sin(phi), np.cos(tilt)])
        aim = p_target + 0.002 * np.array([np.sin(6 * np.pi * s), np.cos(5 * np.pi * s), 0.0])
        poses.append(look_at_usd(c, aim))
    return poses


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", required=True, help="prep_meshes.py output folder")
    ap.add_argument("--target", required=True, help="body to track, e.g. portB_assembly")
    ap.add_argument("--out", default="sim_sequence")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--f", type=float, default=400.0, help="focal length [px]")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--standoff", type=float, default=0.11, help="camera-target distance [m]")
    ap.add_argument("--tilt-deg", type=float, default=25.0, help="view tilt from vertical [deg]")
    ap.add_argument("--init-error-mm", type=float, default=2.0)
    ap.add_argument("--init-error-deg", type=float, default=2.0)
    ap.add_argument("--rt-subframes", type=int, default=8)
    ap.add_argument("--lighting", choices=["fixed", "slow", "per-frame"], default="slow",
                    help="fixed: random once; slow: random once + smooth +-20%% drift (realistic); "
                         "per-frame: independent random light every frame (only for detection datasets)")
    ap.add_argument("--metallic", type=float, default=0.8, help="metallic value for SFP/card parts (0..1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    meshes = Path(a.meshes)
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    bodies = yaml.safe_load(open(meshes / "bodies.yaml"))["bodies"]
    if a.target not in bodies:
        raise SystemExit(f"target '{a.target}' not in bodies.yaml: {list(bodies)}")
    T_world_body = {n: np.array(b["T_cad_body"]) for n, b in bodies.items()}
    p_target = T_world_body[a.target][:3, 3]
    cams_usd = camera_path(p_target, a.frames, a.standoff, a.tilt_deg, a.seed)

    # ground truth: target in OpenCV camera frame
    gt = []
    for T_w_cusd in cams_usd:
        T_w_ccv = T_w_cusd @ CV_FROM_USD_CAM
        gt.append(np.linalg.inv(T_w_ccv) @ T_world_body[a.target])

    # --- metadata for m3t_port_tracker (written BEFORE rendering: Isaac's app.close()
    #     may terminate the Python process)
    for ext in (".obj", ".yaml"):
        shutil.copy(meshes / f"{a.target}{ext}", out / f"{a.target}{ext}")
    with open(out / "gt_poses.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame", "tx_m", "ty_m", "tz_m", "qw", "qx", "qy", "qz"])
        for i, T in enumerate(gt):
            w.writerow([i, *np.round(T[:3, 3], 9), *np.round(rot_to_quat_wxyz(T[:3, :3]), 9)])
    with open(out / "cam_poses_world.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame"] + [f"T{r}{c}" for r in range(4) for c in range(4)])
        for i, T in enumerate(cams_usd):
            w.writerow([i, *np.round((T @ CV_FROM_USD_CAM).ravel(), 9)])

    rng = np.random.default_rng(a.seed + 1)
    d = rng.normal(size=3); d *= a.init_error_mm * 1e-3 / np.linalg.norm(d)
    Ti = gt[0].copy()
    Ti[:3, :3] = axis_angle(rng.normal(size=3), np.deg2rad(a.init_error_deg)) @ Ti[:3, :3]
    Ti[:3, 3] += d
    (out / f"{a.target}_detector.yaml").write_text("%YAML:1.2\nlink2world_pose: " + opencv_matrix(Ti))

    pp_x, pp_y = a.width / 2, a.height / 2
    (out / "camera.yaml").write_text(
        "%YAML:1.2\n"
        'load_directory: "images"\n'
        "intrinsics:\n"
        f"  f_u: {a.f}\n  f_v: {a.f}\n  pp_x: {pp_x}\n  pp_y: {pp_y}\n"
        f"  width: {a.width}\n  height: {a.height}\n"
        "camera2world_pose: " + opencv_matrix(np.eye(4), "f") +
        'image_name_pre: "frame_"\nload_index: 0\nn_leading_zeros: 0\n'
        'image_name_post: ""\nload_image_type: "png"\n')
    (out / "config.yaml").write_text(
        "%YAML:1.0\n"
        'camera_mode: "loader"\ncamera_metafile: "camera.yaml"\n'
        'data_directory: "."\noutput_directory: "out"\n'
        f'bodies: [ "{a.target}" ]\n'
        f"model_sphere_radius: {a.standoff}\n"
        "n_corr_iterations: 5\nsave_overlays: 1\nmax_frames: -1\n")

    # sanity check: target origin should project near the image centre (aim jitter <= 2 mm)
    uv = []
    for T in gt:
        p = T[:3, 3]
        uv.append([a.f * p[0] / p[2] + pp_x, a.f * p[1] / p[2] + pp_y])
    uv = np.array(uv)
    print(f"target origin in image: u {uv[:, 0].min():.1f}..{uv[:, 0].max():.1f}, "
          f"v {uv[:, 1].min():.1f}..{uv[:, 1].max():.1f} px (centre {pp_x}, {pp_y}); "
          f"distance {min(T[2, 3] for T in gt)*1e3:.0f}..{max(T[2, 3] for T in gt)*1e3:.0f} mm")
    print(f"wrote metadata for {a.frames} frames to {out}/" + ("  (dry run: no images)" if a.dry_run else ""))
    if not a.dry_run:
        render_isaac(a, meshes, bodies, T_world_body, cams_usd, out)
        print(f"rendered {a.frames} frames to {out}/images")


def render_isaac(a, meshes, bodies, T_world_body, cams_usd, out):
    from isaacsim import SimulationApp  # Isaac Sim >= 4.5
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting",
                         "width": a.width, "height": a.height})

    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    def gf(T):  # column-vector 4x4 -> USD row-vector Gf.Matrix4d
        return Gf.Matrix4d(*np.asarray(T).T.ravel().tolist())

    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")

    def material(name, rgb, rough=0.6, metal=0.0):
        mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
        sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    zmin = 0.0
    for name in bodies:
        V, F = read_obj(meshes / f"{name}.obj")
        prim_path = f"/World/Board/{name}"
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in V])
        mesh.CreateFaceVertexCountsAttr([3] * len(F))
        mesh.CreateFaceVertexIndicesAttr(F.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.Xformable(mesh).AddTransformOp().Set(gf(T_world_body[name]))
        rgb = colour_for(name)
        metal = a.metallic if any(k in name.lower() for k in ("sfp", "card")) else 0.0
        UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material(f"mat_{name}", rgb, 0.5, metal))
        Vw = (T_world_body[name][:3, :3] @ V.T).T + T_world_body[name][:3, 3]
        zmin = min(zmin, Vw[:, 2].min())

    # table plane under the board
    table = UsdGeom.Mesh.Define(stage, "/World/Table")
    s = 1.0
    table.CreatePointsAttr([Gf.Vec3f(-s, -s, zmin - 1e-4), Gf.Vec3f(s, -s, zmin - 1e-4),
                            Gf.Vec3f(s, s, zmin - 1e-4), Gf.Vec3f(-s, s, zmin - 1e-4)])
    table.CreateFaceVertexCountsAttr([4]); table.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI(table.GetPrim()).Bind(material("mat_table", (0.35, 0.33, 0.30), 0.8))

    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun_xf = UsdGeom.Xformable(sun).AddRotateXYZOp()

    # camera: f_px = focal_length * width / horizontal_aperture (square pixels, centred)
    cam = UsdGeom.Camera.Define(stage, "/World/WristCam")
    h_ap = 20.955
    cam.CreateHorizontalApertureAttr(h_ap)
    cam.CreateVerticalApertureAttr(h_ap * a.height / a.width)
    cam.CreateFocalLengthAttr(a.f * h_ap / a.width)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
    cam_op = UsdGeom.Xformable(cam).AddTransformOp()

    rp = rep.create.render_product("/World/WristCam", (a.width, a.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([rp])

    for _ in range(30):            # warm-up: load, compile shaders
        app.update()

    rng = np.random.default_rng(a.seed)
    base = dict(dome=rng.uniform(300, 1200), sun=rng.uniform(1000, 4000),
                rx=rng.uniform(-40, 40), ry=rng.uniform(-40, 40))
    n = len(cams_usd)
    for i, T in enumerate(cams_usd):
        cam_op.Set(gf(T))
        if a.lighting == "per-frame":
            L = dict(dome=rng.uniform(300, 1200), sun=rng.uniform(1000, 4000),
                     rx=rng.uniform(-40, 40), ry=rng.uniform(-40, 40))
        elif a.lighting == "slow":
            ph = 2 * np.pi * i / max(n, 1)
            L = dict(dome=base["dome"] * (1 + 0.2 * np.sin(ph)), sun=base["sun"] * (1 + 0.2 * np.cos(ph)),
                     rx=base["rx"] + 5 * np.sin(ph), ry=base["ry"] + 5 * np.cos(ph))
        else:
            L = base
        dome.CreateIntensityAttr(float(L["dome"]))
        sun.CreateIntensityAttr(float(L["sun"]))
        sun_xf.Set(Gf.Vec3f(float(L["rx"]), float(L["ry"]), 0.0))
        rep.orchestrator.step(rt_subframes=a.rt_subframes)
        img = np.asarray(rgb.get_data())[..., :3]
        Image.fromarray(img).save(out / "images" / f"frame_{i}.png")
        if i % 20 == 0:
            print(f"rendered frame {i}/{len(cams_usd)}", flush=True)

    print(f"rendered {len(cams_usd)} frames to {out}/images", flush=True)
    app.close()   # may end the process - nothing important after this


if __name__ == "__main__":
    main()
