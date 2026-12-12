"""Build the cable insertion USD scene from the organisers' CAD and the UF850's URDF meshes.

    cd code/sim
    uv run cable_scene/fetch_cad.py           # once: the organisers' CAD into local-only/cad/cable-insertion/
    uv run cable_scene/build_scene.py         # -> local-only/sim/cable-insertion/scene.usda (+ parts/*.usdc)
    uv run cable_scene/render_preview.py      # -> preview.png next to the scene (no Isaac Sim needed)

What the scene has (poses in cable_scene/layout.yaml, every guess marked ESTIMATE there):
- /World/UF850: an articulation (UsdPhysics) built from cell_description's uf850.urdf.xacro: links base..link6 with
  UFactory's visual and collision STLs, revolute joints J1..J6 with their limits and position drives, started in a
  home pose solved by IK (tool down above the board); a WSG 50-110 of datasheet-size boxes with two prismatic fingers.
- /World/Taskboard: the board and its holders, the NIC card and the SC port (static colliders).
- /World/Objects: the SC plug and the SFP module (free rigid bodies) in their cable-end clamps.
- /World/Cameras: the context camera (cam1) and a wrist camera, both at estimated poses.
- Table, lights and a physics scene (z up, metres, kg).

Open scene.usda in Isaac Sim (File > Open) and press Play: the arm holds its home pose with its drives.
The cable between the two plugs is not modelled (a deformable body is a later step).
"""

from __future__ import annotations

import argparse
import math
import pathlib
import shutil

import numpy as np
import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REPO = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent

# UF850 kinematics: cell_description/urdf/uf850.urdf.xacro (UFactory's nominal model). name, parent, child, xyz, rpy,
# lower, upper (rad), effort (N m). All joints turn about their own z.
UF850_JOINTS = [
    ("J1", "base", "link1", (0, 0, 0.364), (0, 0, 0), -2 * math.pi, 2 * math.pi, 382.5),
    ("J2", "link1", "link2", (0, 0, 0), (1.5708, -1.5708, 0), -2.3038346, 2.3038346, 382.5),
    ("J3", "link2", "link3", (0.39, 0, 0), (-3.1416, 0, -1.5708), -4.2236968, 0.061087, 243.525),
    ("J4", "link3", "link4", (0.15, 0.426, 0), (-1.5708, 0, 0), -2 * math.pi, 2 * math.pi, 117.3),
    ("J5", "link4", "link5", (0, 0, 0), (-1.5708, 0, 0), -2.1642, 2.1642, 38.25),
    ("J6", "link5", "link6", (0, -0.09, 0), (1.5708, 0, 0), -2 * math.pi, 2 * math.pi, 38.25),
]
UF850_MESH = {"base": "link_base", **{f"link{i}": f"link{i}" for i in range(1, 7)}}


# ---------------------------------------------------------------- maths

def rpy_matrix(rpy) -> np.ndarray:
    """URDF rpy: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return Rotation.from_euler("xyz", rpy).as_matrix()


def tf(xyz=(0, 0, 0), R=None) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = xyz
    if R is not None:
        T[:3, :3] = R
    return T


def rz(q) -> np.ndarray:
    return tf(R=Rotation.from_euler("z", q).as_matrix())


def axes_matrix(axes) -> np.ndarray:
    """["+y", "-z", "+x"] or [[0,1,0], ...]: where the part's x, y, z point in the parent frame (the columns)."""
    cols = []
    for a in axes:
        if isinstance(a, str):
            v = np.zeros(3)
            v["xyz".index(a[1])] = -1.0 if a[0] == "-" else 1.0
        else:
            v = np.asarray(a, float)
        cols.append(v / np.linalg.norm(v))
    R = np.column_stack(cols)
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
        raise ValueError(f"axes {axes} are not a right-handed rotation")
    return R


def pose_matrix(spec: dict, scale: float) -> np.ndarray:
    """A layout entry's xyz (x scale) and axes / rpy_deg as a 4x4."""
    if "axes" in spec:
        R = axes_matrix(spec["axes"])
    else:
        R = Rotation.from_euler("xyz", spec.get("rpy_deg", [0, 0, 0]), degrees=True).as_matrix()
    return tf(np.asarray(spec.get("xyz", [0, 0, 0]), float) * scale, R)


def fk(q) -> dict[str, np.ndarray]:
    """World-from-link transforms of the UF850 (base at the origin) for joint angles q (rad)."""
    T = {"base": np.eye(4)}
    for (name, parent, child, xyz, rpy, *_), qi in zip(UF850_JOINTS, q):
        T[child] = T[parent] @ tf(xyz, rpy_matrix(rpy)) @ rz(qi)
    return T


def solve_home(target_xyz, tcp_z) -> np.ndarray:
    """Joint angles that put the TCP at target_xyz with the tool's z pointing straight down."""
    down = np.array([0, 0, -1.0])

    def residual(q):
        T = fk(q)["link6"] @ tf((0, 0, tcp_z))
        return np.concatenate([T[:3, 3] - target_xyz, 0.3 * (T[:3, 2] - down), [0.05 * q[0], 0.05 * q[3], 0.05 * q[5]]])

    lo = [j[5] for j in UF850_JOINTS]
    hi = [j[6] for j in UF850_JOINTS]
    best = None
    for guess in ([0, -0.6, -1.2, 0, 1.0, 0], [0, 0.3, -1.6, 0, 1.3, 0], [0, -0.3, -2.0, 0, 0.7, 0]):
        sol = least_squares(residual, guess, bounds=(lo, hi))
        if best is None or sol.cost < best.cost:
            best = sol
    T = fk(best.x)["link6"] @ tf((0, 0, tcp_z))
    err = np.linalg.norm(T[:3, 3] - target_xyz)
    if err > 2e-3:
        raise RuntimeError(f"home pose: IK missed the target by {err * 1000:.1f} mm; change robot.home_tcp_xyz")
    return best.x


# ---------------------------------------------------------------- USD helpers

def set_pose(prim: Usd.Prim, T: np.ndarray) -> None:
    """translate + orient (Isaac Sim's convention), no scale."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*T[:3, 3].tolist()))
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(w), float(x), float(y), float(z)))


def set_joint_state(prim: Usd.Prim, kind: str, position: float) -> None:
    """PhysX's joint state (PhysicsJointStateAPI:<kind>): the joint's position at the authored pose (deg or m)."""
    prim.AddAppliedSchema(f"PhysicsJointStateAPI:{kind}")
    prim.CreateAttribute(f"state:{kind}:physics:position", Sdf.ValueTypeNames.Float).Set(position)
    prim.CreateAttribute(f"state:{kind}:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)


def quatf(R: np.ndarray) -> Gf.Quatf:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return Gf.Quatf(float(w), float(x), float(y), float(z))


def load_mesh(path: pathlib.Path, scale: float) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh")
    m.merge_vertices()
    m.apply_scale(scale)
    return m


def write_part_layer(path: pathlib.Path, name: str, mesh: trimesh.Trimesh) -> None:
    """One mesh in its own layer (defaultPrim /<name>, child "mesh"), in metres, flat-shaded (CAD edges)."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(stage, f"/{name}/mesh")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh.vertices.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.faces.astype(np.int32).ravel()))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(mesh.face_normals.astype(np.float32)))
    m.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*mesh.bounds[0].tolist()), Gf.Vec3f(*mesh.bounds[1].tolist())]))
    stage.GetRootLayer().Save()


class Builder:
    def __init__(self, layout: dict, out_dir: pathlib.Path):
        self.L = layout
        self.out = out_dir
        self.parts = out_dir / "parts"
        if self.parts.exists():
            shutil.rmtree(self.parts)
        self.parts.mkdir(parents=True)
        self.cad = REPO / layout["cad_dir"]
        self.stage = Usd.Stage.CreateNew(str(out_dir / "scene.usda"))
        s = self.stage
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(s, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(s, 1.0)
        world = UsdGeom.Xform.Define(s, "/World")
        s.SetDefaultPrim(world.GetPrim())
        s.GetRootLayer().customLayerData = {"generator": "code/sim/cable_scene/build_scene.py", "layout": "code/sim/cable_scene/layout.yaml"}
        self.materials: dict[tuple, UsdShade.Material] = {}
        UsdGeom.Scope.Define(s, "/World/Looks")

    # -- materials
    def material(self, rgb, metallic=0.0, roughness=0.5) -> UsdShade.Material:
        key = (tuple(round(c, 3) for c in rgb), metallic, roughness)
        if key not in self.materials:
            path = f"/World/Looks/mat_{len(self.materials):02d}"
            mat = UsdShade.Material.Define(self.stage, path)
            sh = UsdShade.Shader.Define(self.stage, path + "/shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            self.materials[key] = mat
        return self.materials[key]

    def physics_material(self) -> UsdShade.Material:
        path = "/World/Looks/rubbery_grip"
        prim = self.stage.GetPrimAtPath(path)
        if not prim:
            mat = UsdShade.Material.Define(self.stage, path)
            pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            pm.CreateStaticFrictionAttr(1.0)
            pm.CreateDynamicFrictionAttr(0.8)
            pm.CreateRestitutionAttr(0.0)
            return mat
        return UsdShade.Material(prim)

    def bind(self, prim: Usd.Prim, mat: UsdShade.Material, purpose=UsdShade.Tokens.allPurpose) -> None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, purpose)

    # -- a referenced mesh part
    def mesh_ref(self, prim_path: str, asset: str, mesh: trimesh.Trimesh | None, color=None, metallic=0.0) -> Usd.Prim:
        layer = self.parts / f"{asset}.usdc"
        if not layer.exists():
            write_part_layer(layer, asset, mesh)
        prim = UsdGeom.Xform.Define(self.stage, prim_path).GetPrim()
        prim.GetReferences().AddReference(f"./parts/{asset}.usdc")
        if color is not None:
            mesh_prim = self.stage.GetPrimAtPath(prim_path + "/mesh")
            UsdGeom.Mesh(mesh_prim).CreateDisplayColorAttr([Gf.Vec3f(*color)])
            self.bind(prim, self.material(color, metallic))
        return prim

    def collide(self, prim_path: str, approximation: str) -> None:
        mesh_prim = self.stage.GetPrimAtPath(prim_path + "/mesh")
        UsdPhysics.CollisionAPI.Apply(mesh_prim)
        UsdPhysics.MeshCollisionAPI.Apply(mesh_prim).CreateApproximationAttr(approximation)

    # ------------------------------------------------------------ scene pieces
    def physics_and_lights(self) -> None:
        s = self.stage
        scene = UsdPhysics.Scene.Define(s, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        dome = UsdLux.DomeLight.Define(s, "/World/Lights/Dome")
        dome.CreateIntensityAttr(600.0)
        sun = UsdLux.DistantLight.Define(s, "/World/Lights/Sun")
        sun.CreateIntensityAttr(2500.0)
        sun.CreateAngleAttr(1.0)
        set_pose(sun.GetPrim(), tf(R=Rotation.from_euler("xyz", [35, 20, 0], degrees=True).as_matrix()))

    def table(self) -> None:
        t = self.L["table"]
        sx, sy, sz = t["size"]
        cube = UsdGeom.Cube.Define(self.stage, "/World/Table")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.36, 0.38)])
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(t["center_xy"][0], t["center_xy"][1], -sz / 2))
        xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
        self.bind(cube.GetPrim(), self.material((0.35, 0.36, 0.38), roughness=0.8))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    def robot(self) -> dict[str, np.ndarray]:
        R = self.L["robot"]
        s = self.stage
        base_T = tf(R["base_xyz"], Rotation.from_euler("z", R["base_yaw_deg"], degrees=True).as_matrix())
        q_home = solve_home(np.linalg.inv(base_T)[:3, :3] @ (np.array(R["home_tcp_xyz"]) - base_T[:3, 3]), R["tcp_z"])
        self.q_home = q_home
        T_link = {k: base_T @ v for k, v in fk(q_home).items()}

        root = UsdGeom.Xform.Define(s, "/World/UF850").GetPrim()
        UsdPhysics.ArticulationRootAPI.Apply(root)
        root.AddAppliedSchema("PhysxArticulationAPI")
        root.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
        mesh_dir = REPO / R["urdf_meshes"]
        white = (0.95, 0.95, 0.95)
        for link, mesh_name in UF850_MESH.items():
            lp = f"/World/UF850/{link}"
            prim = UsdGeom.Xform.Define(s, lp).GetPrim()
            set_pose(prim, T_link[link])
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(R["link_mass"][link])
            self.mesh_ref(lp + "/visual", f"uf850_{link}_visual", load_mesh(mesh_dir / "visual" / f"{mesh_name}.stl", 1.0), white)
            col = self.mesh_ref(lp + "/collision", f"uf850_{link}_collision", load_mesh(mesh_dir / "collision" / f"{mesh_name}.stl", 1.0))
            UsdGeom.Imageable(col).CreatePurposeAttr(UsdGeom.Tokens.guide)
            self.collide(lp + "/collision", "convexHull")

        UsdGeom.Scope.Define(s, "/World/UF850/joints")
        fix = UsdPhysics.FixedJoint.Define(s, "/World/UF850/joints/fix_base")
        fix.CreateBody1Rel().SetTargets(["/World/UF850/base"])
        fix.CreateLocalPos0Attr(Gf.Vec3f(*base_T[:3, 3].tolist()))
        fix.CreateLocalRot0Attr(quatf(base_T[:3, :3]))
        fix.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        fix.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        d = R["drive"]
        for (name, parent, child, xyz, rpy, lo, hi, effort), q in zip(UF850_JOINTS, q_home):
            j = UsdPhysics.RevoluteJoint.Define(s, f"/World/UF850/joints/{name}")
            j.CreateBody0Rel().SetTargets([f"/World/UF850/{parent}"])
            j.CreateBody1Rel().SetTargets([f"/World/UF850/{child}"])
            j.CreateAxisAttr(UsdPhysics.Tokens.z)
            j.CreateLocalPos0Attr(Gf.Vec3f(*xyz))
            j.CreateLocalRot0Attr(quatf(rpy_matrix(rpy)))
            # the child's frame is the joint frame at q = 0 (URDF convention): the joint angle reads the real
            # J1..J6 angle; the links are authored at the home pose and the joint state says so
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            j.CreateLowerLimitAttr(math.degrees(lo))
            j.CreateUpperLimitAttr(math.degrees(hi))
            drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), UsdPhysics.Tokens.angular)
            drive.CreateTypeAttr(UsdPhysics.Tokens.force)
            drive.CreateStiffnessAttr(d["stiffness"])
            drive.CreateDampingAttr(d["damping"])
            drive.CreateMaxForceAttr(effort)
            drive.CreateTargetPositionAttr(math.degrees(q))
            set_joint_state(j.GetPrim(), "angular", math.degrees(q))
        return T_link

    def gripper(self, T_flange: np.ndarray) -> np.ndarray:
        """WSG 50-110 as boxes: body on the flange, two fingers on prismatic joints along the tool's x."""
        G = self.L["gripper"]
        tcp_z = self.L["robot"]["tcp_z"]
        s = self.stage
        bx, by, bz = G["body_size"]
        body_p = "/World/UF850/wsg_body"
        body = UsdGeom.Xform.Define(s, body_p).GetPrim()
        set_pose(body, T_flange)
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(G["mass"] - 0.1)
        dark, steel = (0.18, 0.2, 0.24), (0.7, 0.72, 0.75)
        for name, size, z0, color in [("adapter", (0.08, 0.08, G["adapter_z"]), 0.0, steel), ("housing", (bx, by, bz), G["adapter_z"], dark)]:
            c = UsdGeom.Cube.Define(s, f"{body_p}/{name}")
            c.CreateSizeAttr(1.0)
            c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            xf = UsdGeom.Xformable(c)
            xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, z0 + size[2] / 2))
            xf.AddScaleOp().Set(Gf.Vec3f(*size))
            self.bind(c.GetPrim(), self.material(color, metallic=0.6 if color == steel else 0.2, roughness=0.4))
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        fix = UsdPhysics.FixedJoint.Define(s, "/World/UF850/joints/wsg_mount")
        fix.CreateBody0Rel().SetTargets(["/World/UF850/link6"])
        fix.CreateBody1Rel().SetTargets([body_p])

        fz0 = G["adapter_z"] + bz              # fingers hang from the housing's face down to the TCP
        flen = tcp_z - fz0
        ft, fw = G["finger_size"]
        half = G["home_width"] / 2
        for side, sign in (("left", 1.0), ("right", -1.0)):
            fp = f"/World/UF850/wsg_finger_{side}"
            f = UsdGeom.Xform.Define(s, fp).GetPrim()
            # finger frame = the jaw's inner face at x = sign * half, z = housing face
            set_pose(f, T_flange @ tf((sign * half, 0, fz0)))
            UsdPhysics.RigidBodyAPI.Apply(f)
            UsdPhysics.MassAPI.Apply(f).CreateMassAttr(0.05)
            c = UsdGeom.Cube.Define(s, fp + "/geom")
            c.CreateSizeAttr(1.0)
            c.CreateDisplayColorAttr([Gf.Vec3f(*steel)])
            xf = UsdGeom.Xformable(c)
            xf.AddTranslateOp().Set(Gf.Vec3d(sign * ft / 2, 0, flen / 2))
            xf.AddScaleOp().Set(Gf.Vec3f(ft, fw, flen))
            self.bind(c.GetPrim(), self.material(steel, metallic=0.6, roughness=0.4))
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
            self.bind(c.GetPrim(), self.physics_material(), "physics")
            j = UsdPhysics.PrismaticJoint.Define(s, f"/World/UF850/joints/wsg_finger_{side}")
            j.CreateBody0Rel().SetTargets([body_p])
            j.CreateBody1Rel().SetTargets([fp])
            j.CreateAxisAttr(UsdPhysics.Tokens.x)
            # joint position = how far this jaw's face is from the centre, along sign * x (0 .. stroke / 2)
            j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, fz0))
            j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0) if sign > 0 else Gf.Quatf(0, 0, 0, 1))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))     # joint zero = the jaw's face at the centre
            j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0) if sign > 0 else Gf.Quatf(0, 0, 0, 1))
            j.CreateLowerLimitAttr(0.0)
            j.CreateUpperLimitAttr(G["stroke"] / 2)
            drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), UsdPhysics.Tokens.linear)
            drive.CreateTypeAttr(UsdPhysics.Tokens.force)
            drive.CreateStiffnessAttr(G["drive"]["stiffness"])
            drive.CreateDampingAttr(G["drive"]["damping"])
            drive.CreateMaxForceAttr(G["max_force"])
            drive.CreateTargetPositionAttr(half)
            set_joint_state(j.GetPrim(), "linear", half)
        tcp = UsdGeom.Xform.Define(s, body_p + "/tcp")
        UsdGeom.Xformable(tcp).AddTranslateOp().Set(Gf.Vec3d(0, 0, tcp_z))
        return T_flange

    def cameras(self) -> None:
        s = self.stage
        for name, c in self.L["cameras"].items():
            parent = f"/World/UF850/{c['parent']}" if "parent" in c else "/World/Cameras"
            if parent == "/World/Cameras":
                UsdGeom.Xform.Define(s, parent)
            cam = UsdGeom.Camera.Define(s, f"{parent}/{name}_cam")
            set_pose(cam.GetPrim(), tf(c["xyz"], Rotation.from_euler("xyz", c["rpy_deg"], degrees=True).as_matrix()))
            cam.CreateFocalLengthAttr(c["focal_mm"])
            cam.CreateHorizontalApertureAttr(c["aperture_mm"][0])
            cam.CreateVerticalApertureAttr(c["aperture_mm"][1])
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))

    def taskboard(self) -> dict[str, np.ndarray]:
        B = self.L["taskboard"]
        s = self.stage
        mm = 0.001
        T_board = tf((B["center_xy"][0], B["center_xy"][1], 0), Rotation.from_euler("z", B["yaw_deg"], degrees=True).as_matrix())
        board_mesh = load_mesh(self.cad / B["stl"], mm)
        ext = board_mesh.bounds[1] - board_mesh.bounds[0]
        T_board = T_board @ tf((-ext[0] / 2, -ext[1] / 2, 0))      # centre -> front-left bottom corner
        root = UsdGeom.Xform.Define(s, "/World/Taskboard").GetPrim()
        set_pose(root, T_board)
        self.mesh_ref("/World/Taskboard/board", "taskboard", board_mesh, B["color"])
        self.collide("/World/Taskboard/board", "none")
        frames = {"board": np.eye(4)}           # in the board's frame (m)
        for name, p in self.L["parts"].items():
            frames[name] = frames[p.get("parent", "board")] @ pose_matrix(p, mm)
            prim = self.mesh_ref(f"/World/Taskboard/{name}", pathlib.Path(p["stl"]).stem, load_mesh(self.cad / p["stl"], mm), p["color"])
            set_pose(prim, frames[name])
            self.collide(f"/World/Taskboard/{name}", "none")      # static: exact triangle mesh
        self.T_board, self.board_frames = T_board, frames
        return frames

    def movable(self) -> None:
        s = self.stage
        mm = 0.001
        UsdGeom.Xform.Define(s, "/World/Objects")
        for name, p in self.L["movable"].items():
            T = self.T_board @ self.board_frames[p.get("parent", "board")] @ pose_matrix(p, mm)
            metallic = 0.7 if name.startswith("sfp") else 0.0
            prim = self.mesh_ref(f"/World/Objects/{name}", pathlib.Path(p["stl"]).stem, load_mesh(self.cad / p["stl"], mm), p["color"], metallic)
            set_pose(prim, T)
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(bool(p.get("kinematic", False)))
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(p["mass"])
            self.collide(f"/World/Objects/{name}", "convexDecomposition")
            self.bind(self.stage.GetPrimAtPath(f"/World/Objects/{name}/mesh"), self.physics_material(), "physics")

    def save(self) -> pathlib.Path:
        self.stage.GetRootLayer().Save()
        return self.out / "scene.usda"


def check_joints(stage: Usd.Stage) -> float:
    """Every joint's two frames must meet in world space at the authored pose (else PhysX snaps the links)."""
    cache = UsdGeom.XformCache()
    worst = 0.0
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b0 or not b1:
            continue

        def world(body, pos_attr, rot_attr):
            M = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body))).T
            q = rot_attr.Get() or Gf.Quatf(1, 0, 0, 0)
            R = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
            return M @ tf(np.array(pos_attr.Get() or (0, 0, 0)), R)

        A = world(b0[0], j.GetLocalPos0Attr(), j.GetLocalRot0Attr())
        B = world(b1[0], j.GetLocalPos1Attr(), j.GetLocalRot1Attr())
        # move frame 0 by the joint state: then both frames must meet
        if prim.IsA(UsdPhysics.RevoluteJoint):
            A = A @ rz(math.radians(prim.GetAttribute("state:angular:physics:position").Get()))
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            A = A @ tf((prim.GetAttribute("state:linear:physics:position").Get(), 0, 0))
        dpos = np.linalg.norm(A[:3, 3] - B[:3, 3])
        drot = np.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude())
        worst = max(worst, dpos * 1000)
        if dpos > 1e-4 or drot > 0.05:
            raise RuntimeError(f"{prim.GetPath()}: frames apart by {dpos * 1000:.2f} mm, {drot:.2f} deg")
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default=str(HERE / "layout.yaml"))
    ap.add_argument("--out", help="output folder (default: out_dir in the layout)")
    a = ap.parse_args()
    layout = yaml.safe_load(pathlib.Path(a.layout).read_text())
    out = pathlib.Path(a.out) if a.out else REPO / layout["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    if not (REPO / layout["cad_dir"]).exists():
        raise SystemExit(f"no CAD in {layout['cad_dir']}: run  uv run cable_scene/fetch_cad.py  first")

    b = Builder(layout, out)
    b.physics_and_lights()
    b.table()
    T_link = b.robot()
    b.gripper(T_link["link6"])
    b.cameras()
    b.taskboard()
    b.movable()
    path = b.save()
    worst = check_joints(Usd.Stage.Open(str(path)))
    print(f"scene: {path}")
    print("home pose (deg): " + "  ".join(f"{j[0]}={math.degrees(q):.1f}" for j, q in zip(UF850_JOINTS, b.q_home)))
    print(f"joints consistent (worst {worst:.3f} mm); parts: {len(list(b.parts.glob('*.usdc')))} layers")


if __name__ == "__main__":
    main()
