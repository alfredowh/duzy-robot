"""Generate DOPER training data for one plug with Isaac Sim Replicator.

Run with the Isaac Sim Python (local install or pip install on Brev):
    python generate.py --label SFP --out ../work/isaac_data/sfp --split train --frames 20000 --envs 16

One stage holds N identical environments, 30 m apart. Each environment has its own
camera. All cameras go to one tiled render product, so one RTX step renders N images.
All assets come from cable_cell.usda by internal reference, so the plugs keep their
textures. Each frame, each environment selects one of two modes:

- free: the plug floats in free space with a random pose (or near the parked, upright
  pose), with a cable stub, distractors (holders, ports, the other plug, the gripper,
  primitives), a random backdrop and random lights.
- cell: a copy of the station (board, holders, ports, cable, table) under a camera
  near the calibrated overhead pose. The plug is parked with a small jitter or lifted.

Output is DOPER COCO data: images/*.jpg, masks/*.png and annotations.json. The object
pose is camera-from-object in OpenCV axes, in the DOPER model frame
(work/objects/<label>/keypoints_3d.json). Keypoint visibility comes from the depth image.
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DOPER = HERE.parent
SIM = DOPER.parent

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--label", required=True, choices=["SFP", "SC"])
ap.add_argument("--out", type=Path, required=True, help="Dataset root. Writes <out>/<split>/.")
ap.add_argument("--split", default="train")
ap.add_argument("--frames", type=int, default=1000, help="Images to write (annotated tiles).")
ap.add_argument("--envs", type=int, default=16, help="Environments (tiles) per render step.")
ap.add_argument("--tile", type=int, default=1024, help="Square tile size in px.")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--subframes", type=int, default=4, help="RTX subframes per step (removes ghosting).")
ap.add_argument("--fx-scale", type=float, default=1.0,
                help="Focal length in px for a 1024 px tile, relative to the overhead camera.")
ap.add_argument("--cell-fraction", type=float, default=0.3)
ap.add_argument("--sensor-fraction", type=float, default=0.6, help="Tiles with the random sensor model.")
ap.add_argument("--stage", type=Path, default=SIM / "cable_cell.usda")
ap.add_argument("--objects", type=Path, default=DOPER / "work/objects")
ap.add_argument("--textures", type=Path, nargs="*",
                default=[SIM / "textures", DOPER / "work/backgrounds/images"])
ap.add_argument("--benchmark", type=int, default=0, metavar="STEPS",
                help="Render STEPS steps without writing and print the throughput.")
ap.add_argument("--check", type=int, default=0, metavar="N",
                help="Also write N overlay images with the projected keypoints.")
ap.add_argument("--prefix", default="", help="File name prefix. With a prefix the annotations go to "
                "annotations_<prefix>.json; merge_coco.py joins the chunks.")
ap.add_argument("--jpeg-quality", type=int, default=95)
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": args.tile, "height": args.tile})

import carb  # noqa: E402
import cv2  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdSemantics, UsdShade, Vt  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

LABEL = args.label
OTHER = "SC" if LABEL == "SFP" else "SFP"
BASE = "/World/Station/Baseplate/"
SPACING = 30.0
rng = np.random.default_rng(args.seed)

settings = carb.settings.get_settings()
settings.set("/rtx/post/motionblur/enabled", False)
settings.set("/rtx/post/dof/enabled", False)
settings.set("/omni/replicator/captureOnPlay", False)

context = omni.usd.get_context()
if not context.open_stage(str(args.stage)):
    raise RuntimeError(f"Cannot open {args.stage}")
for _ in range(10):
    app.update()
stage = context.get_stage()
cache = UsdGeom.XformCache()
# Rendering only: no physics may move the copied rigid bodies.
import omni.timeline  # noqa: E402
omni.timeline.get_timeline_interface().stop()
physics = stage.GetPrimAtPath("/World/Physics")
if physics.IsValid():
    physics.SetActive(False)


# ----------------------------------------------------------------------------- math
def world(path):
    return np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T


def rigid(T):
    out = np.array(T, float)
    out[:3, :3] /= np.linalg.norm(out[:3, :3], axis=0)
    return out


def trans(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def rot(Rm):
    T = np.eye(4)
    T[:3, :3] = Rm
    return T


def gf(T):
    return Gf.Matrix4d(np.asarray(T, float).T.tolist())


QUEUE = []


def put(op, T):
    """Queue a transform write. Env.randomize() moves the queued poses into the frame
    of the fixed camera, because a camera pose change reaches the tiled render one step late."""
    QUEUE.append((op, np.asarray(T, float)))


def look_at(eye, target, up):
    """USD camera pose (looks along -Z, +Y up) at eye, looking at target."""
    f = target - eye
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(f, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, -f, eye
    return T


def random_dir(rng, max_polar_deg=180.0):
    """Unit vector within max_polar_deg of +Z, uniform on the sphere cap."""
    c = rng.uniform(math.cos(math.radians(max_polar_deg)), 1.0)
    phi = rng.uniform(0, 2 * math.pi)
    s = math.sqrt(1 - c * c)
    return np.array([s * math.cos(phi), s * math.sin(phi), c])


def bbox_world(path):
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = bc.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


# ----------------------------------------------------------------------------- source data
obj = args.objects / LABEL.lower()
frames = json.loads((obj / "usd_frame.json").read_text())
kp3d = np.array(json.loads((obj / "keypoints_3d.json").read_text())["keypoints_3d"], float)
usd_model_from_doper = np.array(frames["usd_model_from_doper"])
MODEL_SRC = frames["usd_model_prim"]
PLUG_SRC = BASE + "Parked" + LABEL              # rigid body root
GEOM_SRC = PLUG_SRC + "/Geometry"
OTHER_SRC = BASE + "Parked" + OTHER + "/Geometry"
STATION_SRC = "/World/Station"
CAM_SRC = "/World/Cell/CameraPost/Camera/RGB"

world_doper_src = rigid(world(MODEL_SRC)) @ usd_model_from_doper   # parked plug, DOPER frame
tip = np.array(frames["tip_in_doper"])[:3, 3]
axis = tip / np.linalg.norm(tip)                                  # plug axis toward the tip
# The cable leaves the plug at the end opposite to the tip. Find that end from the geometry.
ends = []
for g in Usd.PrimRange(stage.GetPrimAtPath(GEOM_SRC)):
    if not g.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(g).ComputeVisibility() == UsdGeom.Tokens.invisible:
        continue
    ext = UsdGeom.Boundable(g).ComputeExtent(Usd.TimeCode.Default())
    if not ext:
        continue
    lo, hi = np.array(ext[0]), np.array(ext[1])
    local = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pts = (np.linalg.inv(world_doper_src) @ world(str(g.GetPath())) @ local.T).T[:, :3]
    ends.append(float((pts @ axis).min()))
exit_depth = min(ends)
strand_offsets = [np.zeros(3)]
if LABEL == "SFP":
    boots = [BASE + "ParkedSFP/Geometry/Boot0", BASE + "ParkedSFP/Geometry/Boot1"]
    strand_offsets = []
    for b in boots:
        c = (np.linalg.inv(world_doper_src) @ world(b)[:, 3])[:3]
        strand_offsets.append(c - (c @ axis) * axis)
length = float(np.ptp(kp3d @ axis))
print(f"{LABEL}: length {length*1000:.1f} mm, cable exit {exit_depth*1000:.1f} mm, "
      f"{len(strand_offsets)} strand(s)", flush=True)

cam_src = world(CAM_SRC)
station_src = world(STATION_SRC)
cam_in_station = np.linalg.inv(rigid(station_src)) @ cam_src     # rigid station frame
cam_api = UsdGeom.Camera(stage.GetPrimAtPath(CAM_SRC))
overhead_fx = cam_api.GetFocalLengthAttr().Get() / cam_api.GetHorizontalApertureAttr().Get() * 1920


# ----------------------------------------------------------------------------- materials
def preview_material(path, color=(0.5, 0.5, 0.5), texture=None, tiling=1.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if texture is None:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    else:
        st = UsdShade.Shader.Define(stage, path + "/ST")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat, sh


texture_files = sorted(p for d in args.textures if d.exists() for p in d.iterdir()
                       if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
UsdGeom.Scope.Define(stage, "/World/DR")
texture_mats = [preview_material(f"/World/DR/Tex{i:03d}", texture=p)[0] for i, p in enumerate(texture_files)]
print(f"{len(texture_mats)} background textures", flush=True)
cable_mats = [UsdShade.Material(stage.GetPrimAtPath(p)) for p in
              ("/World/Looks/Black", "/World/Looks/Fibre", "/World/Looks/Ivory", "/World/Looks/Grey",
               "/World/Looks/Red")]
cable_mats = [m for m in cable_mats if m.GetPrim().IsValid()]


def copy_prim(dst, src):
    """Reference src under dst and bind each copied gprim to the source material."""
    prim = stage.DefinePrim(dst, "Xform")
    prim.GetReferences().AddInternalReference(src)
    src_root = Sdf.Path(src)
    for p in Usd.PrimRange(stage.GetPrimAtPath(src)):
        if not p.IsA(UsdGeom.Gprim):
            continue
        mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
        if not mat:
            continue
        q = stage.GetPrimAtPath(p.GetPath().ReplacePrefix(src_root, Sdf.Path(dst)))
        if q.IsValid():
            UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    return prim


class Placed:
    """A wrapper Xform with one matrix op. place() applies a rigid placement to the copy."""

    def __init__(self, path, sources, parent_src):
        self.prim = UsdGeom.Xform.Define(stage, path)
        self.op = self.prim.AddTransformOp()
        for name, src in sources:
            copy_prim(f"{path}/{name}", src)
        self.parent = world(parent_src)   # world of the source parent, with scale
        lo, hi = bbox_world(sources[0][1] if len(sources) == 1 else parent_src)
        if len(sources) > 1:
            boxes = [bbox_world(s) for _, s in sources]
            lo = np.min([b[0] for b in boxes], axis=0)
            hi = np.max([b[1] for b in boxes], axis=0)
        self.center = (lo + hi) / 2
        self.size = float(np.linalg.norm(hi - lo))
        self.visible = True

    def place(self, placement):
        """placement: rigid world transform applied to the source copy."""
        put(self.op, placement @ self.parent)

    def place_center(self, position, rotation):
        self.place(trans(position) @ rot(rotation) @ trans(-self.center))

    def show(self, on):
        if on != self.visible:
            img = UsdGeom.Imageable(self.prim)
            img.MakeVisible() if on else img.MakeInvisible()
            self.visible = on


def parent_path(p):
    return str(Sdf.Path(p).GetParentPath())


DISTRACTORS = [("SFPHolder", [("H", BASE + "SFPPark")]),
               ("SCHolder", [("H", BASE + "SCPark")]),
               ("NIC", [("H", BASE + "PortA_NIC")]),
               ("SCPort", [("H", BASE + "PortB_SC")]),
               ("OtherPlug", [("H", OTHER_SRC)])]
GRIPPER = [("Body", "/World/Cell/UF850/WSG50"), ("Left", "/World/Cell/UF850/LeftJaw"),
           ("Right", "/World/Cell/UF850/RightJaw")]
PRIMS = ["Cube", "Cylinder", "Sphere", "Cone", "Capsule", "Cube"]


def quad(path, half=3.0):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation("vertex")
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                  UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([(0, 0), (1, 0), (1, 1), (0, 1)]))
    mesh.CreateDoubleSidedAttr(True)
    return mesh, pv


class Env:
    def __init__(self, i):
        self.i = i
        n = math.ceil(math.sqrt(args.envs))
        self.origin = np.array([100.0 + (i % n) * SPACING, 100.0 + (i // n) * SPACING, 10.0])
        root = f"/World/Env{i:03d}"
        UsdGeom.Xform.Define(stage, root)
        self.target = Placed(root + "/Target", [("Plug", GEOM_SRC)], parent_path(GEOM_SRC))
        model_rel = MODEL_SRC[len(GEOM_SRC):]
        target_model = stage.GetPrimAtPath(root + "/Target/Plug" + model_rel)
        labels = UsdSemantics.LabelsAPI.Apply(target_model, "class")
        labels.CreateLabelsAttr().Set(["target"])
        self.station = Placed(root + "/Station", [("S", STATION_SRC)], parent_path(STATION_SRC))
        # The target plug replaces the parked plug of the station copy.
        UsdGeom.Imageable(stage.GetPrimAtPath(root + "/Station/S/Baseplate/Parked" + LABEL)).MakeInvisible()
        self.station_other = UsdGeom.Imageable(stage.GetPrimAtPath(root + "/Station/S/Baseplate/Parked" + OTHER))
        cable = stage.GetPrimAtPath(root + "/Station/S/Cable")
        self.station_cable = UsdGeom.Imageable(cable) if cable.IsValid() else None
        self.distractors = [Placed(f"{root}/{name}", src, parent_path(src[0][1])) for name, src in DISTRACTORS]
        self.gripper = Placed(root + "/Gripper", GRIPPER, "/World/Cell/UF850")
        self.prims = []
        for k, kind in enumerate(PRIMS):
            g = getattr(UsdGeom, kind).Define(stage, f"{root}/Prim{k}")
            op = g.AddTransformOp()
            mat, sh = preview_material(f"{root}/PrimMat{k}")
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
            self.prims.append((g, op, sh))
        self.strands = []
        for s in range(2):
            segs = []
            for k in range(5):
                c = UsdGeom.Capsule.Define(stage, f"{root}/Cable{s}_{k}")
                c.CreateAxisAttr("Z")
                segs.append((c, c.AddTransformOp()))
            self.strands.append(segs)
        self.backdrop, self.backdrop_st = quad(root + "/Backdrop")
        self.backdrop_op = self.backdrop.AddTransformOp()
        self.flat_mat, self.flat_sh = preview_material(f"{root}/FlatMat")
        self.lights = []
        for k in range(3):
            light = UsdLux.SphereLight.Define(stage, f"{root}/Light{k}")
            light.CreateEnableColorTemperatureAttr(True)
            self.lights.append((light, light.AddTransformOp()))
        self.camera = UsdGeom.Camera.Define(stage, root + "/Camera")
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 60.0))
        self.camera.CreateHorizontalApertureAttr(20.0)
        self.camera.CreateVerticalApertureAttr(20.0)
        self.cam_op = self.camera.AddTransformOp()
        self.cam_fixed = look_at(self.origin + [0, 0, 1.0], self.origin, np.array([0, 1.0, 0]))
        self.cam_op.Set(gf(self.cam_fixed))
        # The tiled render product uses the intrinsics of the first camera for all
        # tiles, so all environments share one focal length (vary it per run).
        self.fx = overhead_fx * args.fx_scale * args.tile / 1024
        self.camera.CreateFocalLengthAttr(float(self.fx / args.tile * 20.0))
        self.cam_path = root + "/Camera"

    # ------------------------------------------------------------------ randomization
    def randomize(self, rng):
        o = self.origin
        cell = rng.random() < args.cell_fraction
        self.station.show(cell)
        if cell:
            target_world, cam_pose, fx = self.cell_layout(rng)
        else:
            target_world, cam_pose, fx = self.free_layout(rng)
        self.target.place(target_world @ np.linalg.inv(world_doper_src))
        self.world_doper = target_world
        self.cables(rng, target_world)
        self.lighting(rng, target_world[:3, 3], cam_pose[:3, 3])
        self.backdrop_place(rng, target_world[:3, 3], cam_pose, cell)
        X = self.cam_fixed @ np.linalg.inv(cam_pose)
        for op, T in QUEUE:
            op.Set(gf(X @ T))
        QUEUE.clear()
        self.world_doper = X @ target_world
        self.cam_pose, self.fx, self.mode = self.cam_fixed, fx, "cell" if cell else "free"
        return o

    def aim(self, rng, eye, point, fx, dist, up):
        """Aim at a point near the plug, so the plug is not always in the tile centre."""
        clip = rng.random() < 0.12
        half = args.tile / 2
        off_px = rng.uniform(-1, 1, 2) * half * (0.95 if clip else 0.6)
        T = look_at(eye, point, up)
        lateral = T[:3, 0] * off_px[0] + T[:3, 1] * off_px[1]
        return look_at(eye, point - lateral * dist / fx, up)

    def free_layout(self, rng):
        o = self.origin
        if rng.random() < 0.35:
            # Near the parked attitude, seen from above (as on the board), any heading.
            Rt = R.from_euler("z", rng.uniform(0, 360), degrees=True) * \
                R.from_rotvec(rng.normal(0, 0.18, 3)) * R.from_matrix(world_doper_src[:3, :3])
            view = random_dir(rng, 45)
        else:
            Rt = R.random(random_state=rng)
            view = random_dir(rng, 180 if rng.random() < 0.5 else 70)
        T = np.eye(4)
        T[:3, :3] = Rt.as_matrix()
        T[:3, 3] = o + rng.normal(0, 0.02, 3)
        fx = self.fx
        size_px = rng.uniform(45, 420) * args.tile / 1024
        dist = float(np.clip(fx * length / size_px, 0.06, 3.0))
        eye = T[:3, 3] + view * dist
        up = random_dir(rng)
        cam = self.aim(rng, eye, T[:3, 3], fx, dist, up)
        self.free_distractors(rng, T[:3, 3], eye)
        return T, cam, fx

    def cell_layout(self, rng):
        o = self.origin
        yaw = R.from_euler("z", rng.uniform(-15, 15), degrees=True).as_matrix()
        station = trans(o + np.r_[rng.uniform(-0.04, 0.04, 2), 0]) @ rot(yaw) @ trans(-station_src[:3, 3])
        self.station.place(station)
        self.station_other.MakeVisible() if rng.random() < 0.75 else self.station_other.MakeInvisible()
        if self.station_cable is not None:
            self.station_cable.MakeVisible() if rng.random() < 0.6 else self.station_cable.MakeInvisible()
        T = station @ world_doper_src
        if rng.random() < 0.4:
            # Lifted out of the holder, as during the pick.
            Rt = R.from_rotvec(rng.normal(0, 0.35, 3)) * R.from_matrix(T[:3, :3])
            T = trans(T[:3, 3] + np.r_[rng.normal(0, 0.03, 2), rng.uniform(0.02, 0.15)]) @ rot(Rt.as_matrix())
        else:
            jitter = R.from_rotvec(rng.normal(0, 0.03, 3)).as_matrix()
            T = trans(T[:3, 3] + rng.normal(0, 0.0015, 3)) @ rot(jitter @ T[:3, :3])
        cam = station @ rigid(station_src) @ cam_in_station
        eye = cam[:3, 3] + rng.normal(0, 0.08, 3)
        eye = T[:3, 3] + (eye - T[:3, 3]) * rng.uniform(0.6, 1.5)
        fx = self.fx
        dist = float(np.linalg.norm(eye - T[:3, 3]))
        up = cam[:3, 1] + rng.normal(0, 0.15, 3)
        pose = self.aim(rng, eye, T[:3, 3], fx, dist, up)
        for d in self.distractors:
            d.show(False)
        for g, op, sh in self.prims:
            UsdGeom.Imageable(g).MakeInvisible()
        if rng.random() < 0.3:
            self.gripper.show(True)
            self.gripper.place_center(T[:3, 3] + rng.normal(0, 0.05, 3) + [0, 0, 0.06],
                                      R.random(random_state=rng).as_matrix())
        else:
            self.gripper.show(False)
        return T, pose, fx

    def free_distractors(self, rng, target, eye):
        items = self.distractors + [self.gripper]
        occluder = rng.random() < 0.3
        for k, d in enumerate(items):
            on = rng.random() < 0.45
            d.show(on)
            if on:
                d.place_center(self.near(rng, target, eye, occluder and k == 0), R.random(random_state=rng).as_matrix())
        for k, (g, op, sh) in enumerate(self.prims):
            on = rng.random() < 0.5
            UsdGeom.Imageable(g).MakeVisible() if on else UsdGeom.Imageable(g).MakeInvisible()
            if not on:
                continue
            s = rng.uniform(0.004, 0.05, 3)
            p = self.near(rng, target, eye, occluder and k == 0 and rng.random() < 0.5)
            put(op, trans(p) @ rot(R.random(random_state=rng).as_matrix()) @ np.diag([*s, 1]))
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(*rng.uniform(0, 1, 3)))
            sh.GetInput("roughness").Set(float(rng.uniform(0.1, 1)))
            sh.GetInput("metallic").Set(float(rng.uniform(0, 1) ** 3))

    def near(self, rng, target, eye, occlude):
        if occlude:
            # Between the camera and the plug, near the line of sight: partial occlusion.
            u = rng.uniform(0.2, 0.7)
            return target + (eye - target) * u + rng.normal(0, 0.012, 3)
        d = random_dir(rng)
        return target + d * rng.uniform(0.04, 0.25)

    def cables(self, rng, T):
        on = rng.random() < 0.8
        n_strands = len(strand_offsets) if rng.random() < 0.8 else 1
        radius = rng.uniform(0.0008, 0.0018)
        mat = cable_mats[rng.integers(len(cable_mats))] if cable_mats else None
        bend = rng.normal(0, 0.35, 3)
        for s, segs in enumerate(self.strands):
            show = on and s < n_strands
            start = T @ np.r_[exit_depth * axis + strand_offsets[min(s, len(strand_offsets) - 1)], 1]
            p = start[:3]
            d = -(T[:3, :3] @ axis)
            for c, op in segs:
                UsdGeom.Imageable(c).MakeVisible() if show else UsdGeom.Imageable(c).MakeInvisible()
                if not show:
                    continue
                seg = rng.uniform(0.008, 0.025)
                d = R.from_rotvec(bend * seg / 0.02 + rng.normal(0, 0.1, 3)).apply(d)
                d /= np.linalg.norm(d)
                c.GetRadiusAttr().Set(float(radius))
                c.GetHeightAttr().Set(float(seg))
                z = np.array([0, 0, 1.0])
                rv = np.cross(z, d)
                ang = math.atan2(np.linalg.norm(rv), z @ d)
                Rm = R.from_rotvec(rv / (np.linalg.norm(rv) + 1e-12) * ang).as_matrix()
                put(op, trans(p + d * seg / 2) @ rot(Rm))
                if mat:
                    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
                p = p + d * seg

    def lighting(self, rng, target, eye):
        warm = rng.random() < 0.4
        for k, (light, op) in enumerate(self.lights):
            on = k == 0 or rng.random() < 0.6
            light.GetIntensityAttr().Set(float(10 ** rng.uniform(3.6, 5.2) if on else 0.0))
            light.GetRadiusAttr().Set(float(rng.uniform(0.02, 0.3)))
            light.GetColorTemperatureAttr().Set(float(rng.uniform(2200, 4000) if warm else rng.uniform(3500, 9000)))
            light.GetColorAttr().Set(Gf.Vec3f(*(1 - rng.uniform(0, 0.35, 3))))
            d = random_dir(rng, 80) if rng.random() < 0.7 else random_dir(rng)
            if rng.random() < 0.4:   # Near the camera, as with a ring or ceiling light.
                d = (eye - target) / np.linalg.norm(eye - target) + rng.normal(0, 0.3, 3)
                d /= np.linalg.norm(d)
            put(op, trans(target + d * rng.uniform(0.3, 1.6)))

    def backdrop_place(self, rng, target, cam, cell):
        fwd = -cam[:3, 2]
        if cell:
            n = np.array([0, 0, 1.0])
            pos = np.r_[target[:2], self.origin[2] - rng.uniform(0.03, 0.3)]
        else:
            if rng.random() < 0.1:
                pos, n = target + 50 * fwd, -fwd     # Out of view: plain void.
            else:
                n = -fwd + rng.normal(0, 0.35, 3)
                n /= np.linalg.norm(n)
                pos = target + fwd * rng.uniform(0.03, 1.5)
        Rm = look_at(np.zeros(3), -n, random_dir(rng))[:3, :3]   # Plane +Z along n.
        put(self.backdrop_op, trans(pos) @ rot(Rm))
        if texture_mats and rng.random() < 0.65:
            mat = texture_mats[rng.integers(len(texture_mats))]
            k = float(rng.uniform(2, 12))
            self.backdrop_st.Set(Vt.Vec2fArray([(0, 0), (k, 0), (k, k), (0, k)]))
        else:
            mat = self.flat_mat
            self.flat_sh.GetInput("diffuseColor").Set(Gf.Vec3f(*rng.uniform(0, 1, 3)))
            self.flat_sh.GetInput("roughness").Set(float(rng.uniform(0.2, 1)))
        UsdShade.MaterialBindingAPI.Apply(self.backdrop.GetPrim()).Bind(mat)


# Global lights of the cell: random per step, shared by all environments.
dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Fill"))
key = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Key"))

t0 = time.time()
envs = [Env(i) for i in range(args.envs)]
print(f"Built {args.envs} environments in {time.time()-t0:.1f} s", flush=True)

tiled = rep.create.render_product_tiled([e.cam_path for e in envs], (args.tile, args.tile))
annots = {name: rep.AnnotatorRegistry.get_annotator(name, **kw) for name, kw in
          [("rgb", {}), ("distance_to_image_plane", {}), ("semantic_segmentation", {"init_params": {"colorize": False}})]}
for a in annots.values():
    a.attach([tiled])
side = math.ceil(math.sqrt(args.envs))


def randomize_all():
    with Sdf.ChangeBlock():
        for e in envs:
            e.randomize(rng)
        if dome:
            dome.GetIntensityAttr().Set(float(10 ** rng.uniform(1.5, 3.3)))
            dome.GetColorAttr().Set(Gf.Vec3f(*(1 - rng.uniform(0, 0.3, 3))))
        if key:
            key.GetIntensityAttr().Set(float(10 ** rng.uniform(1.5, 3.5)))
            UsdGeom.Xformable(key).MakeMatrixXform().Set(gf(rot(R.random(random_state=rng).as_matrix())))


def sensor(img, rng):
    """Random colour balance, exposure falloff, vignette, blur and noise (as sim_camera.expose)."""
    h, w = img.shape[:2]
    x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    r2 = x * x + y * y
    gx, gy = rng.normal(0, 0.06, 2)
    exposure = rng.uniform(0.75, 1.2) + gx * x + gy * y - rng.uniform(0, 0.15) * r2
    vig = np.clip((rng.uniform(1.2, 2.2) - r2) / rng.uniform(0.15, 0.6), 0, 1) if rng.random() < 0.5 else 1.0
    if rng.random() < 0.5:
        balance = np.array([1.0, rng.uniform(0.9, 1.02), rng.uniform(0.5, 0.75)])   # Warm, as the overhead.
    else:
        balance = rng.uniform(0.8, 1.15, 3)
    gain = (exposure * vig)[:, :, None] * balance[None, None, ::-1].astype(np.float32)  # BGR
    sigma = rng.uniform(0, 1.2)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    out = img.astype(np.float32) * gain + rng.normal(0, rng.uniform(0, 5), (h, w, 1)).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def step():
    rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0, pause_timeline=True)


# ----------------------------------------------------------------------------- run
randomize_all()
# On a new machine the RTX shaders compile first, and the annotators return empty
# buffers until then. Step until the tiled RGB buffer has data.
t0 = time.time()
for k in range(10000):
    step()
    data = annots["rgb"].get_data()
    if k >= 2 and getattr(data, "ndim", 0) == 3 and data.shape[0] >= side * args.tile:
        break
    if time.time() - t0 > 1800:
        raise RuntimeError("The tiled render product gives no RGB data.")
print(f"Renderer ready after {k+1} steps, {time.time()-t0:.0f} s", flush=True)

if args.benchmark:
    t0 = time.time()
    for _ in range(args.benchmark):
        randomize_all()
        step()
        _ = annots["rgb"].get_data(), annots["distance_to_image_plane"].get_data(), \
            annots["semantic_segmentation"].get_data()
    dt = time.time() - t0
    rate = args.benchmark * args.envs / dt
    print(f"BENCHMARK envs {args.envs} tile {args.tile} subframes {args.subframes}: "
          f"{dt/args.benchmark*1000:.0f} ms/step, {rate:.2f} images/s", flush=True)
    app.close()
    sys.exit(0)

out = args.out / args.split
for d in ("images", "masks", "overlays"):
    (out / d).mkdir(parents=True, exist_ok=True)
(out / "keypoints_3d.json").write_text((obj / "keypoints_3d.json").read_text())
images, anns = [], []
pool = ThreadPoolExecutor(8)
pending = []
written, steps, t_start = 0, 0, time.time()
names = [f"KP_object_{k:03d}" for k in range(len(kp3d))]
flip = np.diag([1.0, -1.0, -1.0, 1.0])


def write_tile(idx, rgb, mask, overlay):
    cv2.imwrite(str(out / "images" / f"{args.prefix}{idx:06d}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
    cv2.imwrite(str(out / "masks" / f"{args.prefix}{idx:06d}.png"), mask)
    if overlay is not None:
        cv2.imwrite(str(out / "overlays" / f"{args.prefix}{idx:06d}.jpg"), overlay)


while written < args.frames:
    randomize_all()
    step()
    steps += 1
    rgb_all = annots["rgb"].get_data()
    depth_all = annots["distance_to_image_plane"].get_data()
    seg = annots["semantic_segmentation"].get_data()
    ids = [int(k) for k, v in seg["info"]["idToLabels"].items()
           if "target" in json.dumps(v)]
    seg_all = np.isin(seg["data"], ids)
    t = args.tile
    for e in envs:
        if written >= args.frames:
            break
        r, c = divmod(e.i, side)
        sl = (slice(r * t, (r + 1) * t), slice(c * t, (c + 1) * t))
        rgb = np.ascontiguousarray(rgb_all[sl][:, :, 2::-1])     # RGBA -> BGR
        depth = depth_all[sl]
        mask = seg_all[sl]
        visible = int(mask.sum())
        if visible < 120:
            continue
        cam_cv = e.cam_pose @ flip                                  # OpenCV camera to world
        pose = np.linalg.inv(cam_cv) @ e.world_doper                # camera from DOPER model
        pc = (pose[:3, :3] @ kp3d.T).T + pose[:3, 3]
        K = np.array([[e.fx, 0, t / 2], [0, e.fx, t / 2], [0, 0, 1]])
        uv = (K @ pc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        inside = (pc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < t) & (uv[:, 1] >= 0) & (uv[:, 1] < t)
        vis = np.zeros(len(kp3d))
        for k in np.where(inside)[0]:
            u, v = int(uv[k, 0]), int(uv[k, 1])
            zz = depth[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2]
            near = np.nanmin(np.where(np.isfinite(zz), zz, np.inf))
            # Visible: not occluded in depth and on the mask pixel (DOPER checks the
            # floor pixel against the mask with no tolerance).
            unoccluded = near >= pc[k, 2] - (0.0015 + 0.005 * pc[k, 2])
            vis[k] = 2 if unoccluded and mask[v, u] else 1
        if (vis == 2).sum() < 4:
            continue
        if rng.random() < args.sensor_fraction:
            rgb = sensor(rgb, rng)
        ys, xs = np.nonzero(mask)
        pts = uv[inside]
        x0, y0 = np.clip(pts.min(0), 0, t - 1)
        x1, y1 = np.clip(pts.max(0), 0, t - 1)
        idx = len(images)
        kps = np.c_[np.where(inside[:, None], uv, 0), vis].reshape(-1)
        images.append(dict(id=idx, file_name=f"{args.prefix}{idx:06d}.jpg", width=t, height=t, pair_id=None,
                           view="mono", camera_index=0))
        anns.append(dict(id=idx, image_id=idx, category_id=1, keypoints=[round(float(v), 2) for v in kps],
                         num_keypoints=int((vis > 0).sum()),
                         bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)], area=visible, iscrowd=0,
                         camera_intrinsics=dict(fx=float(e.fx), fy=float(e.fx), cx=t / 2, cy=t / 2),
                         object_pose=pose.tolist(), view="mono", camera_index=0,
                         mask_file=f"masks/{args.prefix}{idx:06d}.png", mask_type="visible_object",
                         generator=dict(mode=e.mode, step=steps, env=e.i, seed=args.seed,
                                        visible_bbox=[int(xs.min()), int(ys.min()),
                                                      int(xs.max() - xs.min()), int(ys.max() - ys.min())])))
        overlay = None
        if idx < args.check:
            overlay = rgb.copy()
            for k in range(len(kp3d)):
                if inside[k]:
                    col = (0, 255, 0) if vis[k] == 2 else (0, 0, 255)
                    cv2.circle(overlay, (int(uv[k, 0]), int(uv[k, 1])), 3, col, -1)
            cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cnt, -1, (255, 0, 255), 1)
        pending.append(pool.submit(write_tile, idx, rgb, (mask * 255).astype(np.uint8), overlay))
        written += 1
    if steps % 20 == 0:
        el = time.time() - t_start
        print(f"step {steps}: {written}/{args.frames} images, {written/el:.2f} images/s, "
              f"{steps*args.envs/el:.2f} tiles/s", flush=True)
for p in pending:
    p.result()
coco = dict(info=dict(description=f"DOPER Isaac Sim Replicator data, {LABEL}", num_samples=len(images),
                      images_per_sample=1, stereo=None, render_masks=True, mask_dir="masks",
                      generator=dict(label=LABEL, seed=args.seed, envs=args.envs, tile=args.tile,
                                     subframes=args.subframes, fx_scale=args.fx_scale, cell_fraction=args.cell_fraction,
                                     stage=str(args.stage))),
            categories=[dict(id=1, name="object", keypoints=names, skeleton=[])],
            images=images, annotations=anns)
(out / (f"annotations_{args.prefix.strip('_')}.json" if args.prefix else "annotations.json")).write_text(json.dumps(coco))
(out / "camera_intrinsics.json").write_text(json.dumps(dict(
    image_width=args.tile, image_height=args.tile, note="Per-annotation intrinsics vary; see annotations.")))
el = time.time() - t_start
print(f"DONE {written} images in {el:.0f} s ({written/el:.2f} images/s, {steps} steps)", flush=True)
app.close()
