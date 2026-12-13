"""Renderer-free test of sim_server.set_world on a prim with translate + rotateXYZ (like the parked plugs). ~/venvs/sim (usd-core)."""
import ast
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.spatial.transform import Rotation as R

SRC = (Path(__file__).parent / "sim_server.py").read_text()


def load_set_world(stage):
    fn = next(n for n in ast.parse(SRC).body if isinstance(n, ast.FunctionDef) and n.name == "set_world")
    ns = {"stage": stage, "xcache": UsdGeom.XformCache(), "np": np, "R": R, "Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom}
    exec(compile(ast.Module([fn], []), "set_world", "exec"), ns)
    return ns["set_world"]


def test_set_world_replaces_rotate_xyz():
    st = Usd.Stage.CreateInMemory()
    par = UsdGeom.Xform.Define(st, "/W")
    par.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.2, 0.0))
    p = UsdGeom.Xform.Define(st, "/W/Plug")
    p.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    p.AddRotateXYZOp().Set(Gf.Vec3f(45, 0, 180))
    set_world = load_set_world(st)
    target = np.eye(4)
    target[:3, :3] = R.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix()
    target[:3, 3] = [0.5, -0.1, 0.3]
    for _ in range(3):  # repeated calls (every frame while carried)
        set_world("/W/Plug", target)
    got = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath("/W/Plug"))).T
    np.testing.assert_allclose(got, target, atol=1e-6)


def test_set_world_existing_quatf_orient():
    """Michal's parked plugs: translate + rotateXYZ in the op order AND an orient attribute of type quatf."""
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/W")
    p = UsdGeom.Xform.Define(st, "/W/Plug")
    p.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    p.AddRotateXYZOp().Set(Gf.Vec3f(45, 0, 180))
    p.GetPrim().CreateAttribute("xformOp:orient", Sdf.ValueTypeNames.Quatf).Set(Gf.Quatf(1, 0, 0, 0))
    set_world = load_set_world(st)
    target = np.eye(4)
    target[:3, :3] = R.from_euler("xyz", [5, -30, 60], degrees=True).as_matrix()
    target[:3, 3] = [0.2, 0.1, 0.05]
    for _ in range(3):
        set_world("/W/Plug", target)
    got = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath("/W/Plug"))).T
    np.testing.assert_allclose(got, target, atol=1e-5)


def test_set_world_reset_xform_stack_under_scaled_parent():
    """Michal's ParkedSFP: !resetXformStack!, translate (m) + orient quatf, under a Baseplate scaled 0.001."""
    st = Usd.Stage.CreateInMemory()
    par = UsdGeom.Xform.Define(st, "/W")
    par.AddTranslateOp().Set(Gf.Vec3d(-0.106, -0.125, 0))
    par.AddScaleOp().Set(Gf.Vec3f(0.001, 0.001, 0.001))
    p = UsdGeom.Xform.Define(st, "/W/Plug")
    p.SetResetXformStack(True)
    p.AddTranslateOp().Set(Gf.Vec3d(-0.044, -0.069, 0.048))
    p.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
    set_world = load_set_world(st)
    target = np.eye(4)
    target[:3, :3] = R.from_euler("xyz", [45, 0, 180], degrees=True).as_matrix()
    target[:3, 3] = [-0.028, -0.112, 0.048]
    for _ in range(3):
        set_world("/W/Plug", target)
    got = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath("/W/Plug"))).T
    np.testing.assert_allclose(got, target, atol=1e-6)
