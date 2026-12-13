"""Build the tip meshes from the print files and select both tips together."""
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from cad_mesh import mesh
from gripper_frames import GRASP_POINT, JAW_CENTER_X

ASSETS = Path(__file__).resolve().parent / "assets/gripper"
PARTS = {
    "Catalog": ("catalog-contact-tip.stl", 0.0),
    "Flush": ("flush-flat-tip.stl", -3.0),
    "FullCover": ("full-length-flat-cover.stl", 0.0),
}


def add_tip_variants(stage, parent, jaws, asset, physics=False):
    variants = stage.GetPrimAtPath(parent).GetVariantSets().AddVariantSet("fingerTips")
    for choice in ("Bare", *PARTS):
        variants.AddVariant(choice)
        variants.SetVariantSelection(choice)
        if choice == "Bare":
            continue
        with variants.GetVariantEditContext():
            for jaw in jaws:
                tip = stage.DefinePrim(f"{parent}/{jaw}/Geometry/InstalledTip", "Mesh")
                tip.GetReferences().AddReference(asset, f"/Tips/{choice}")
                if physics:
                    UsdPhysics.CollisionAPI.Apply(tip)
                    UsdPhysics.MeshCollisionAPI.Apply(tip).CreateApproximationAttr("convexDecomposition")
                    tip.AddAppliedSchema("PhysxCollisionAPI")
                    for name, value in [("contactOffset", .00005), ("restOffset", 0.0)]:
                        tip.CreateAttribute("physxCollision:" + name, Sdf.ValueTypeNames.Float).Set(value)
    variants.SetVariantSelection("FullCover")


def build_tip_assets():
    stage = Usd.Stage.CreateNew(str(ASSETS / "tips.usdc"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Tips").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for name, (file, front_x) in PARTS.items():
        data = (ASSETS / "print" / file).read_bytes()
        facets = np.frombuffer(data, offset=84, dtype=[
            ("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attribute", "<u2")])
        points, indices = np.unique(facets["points"].reshape(-1, 3), axis=0, return_inverse=True)
        # The print face is on the bed. The CAD contact face points along +X.
        xyz = np.column_stack((front_x - points[:, 2], points[:, 0], points[:, 1] - 71)) * .001
        path = "/Tips/" + name
        mat = UsdShade.Material.Define(stage, path + "/Plastic")
        shader = UsdShade.Shader.Define(stage, path + "/Plastic/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = (.90, .18, .015)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.47)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        shape = mesh(stage, path, xyz, indices.reshape(-1, 3)[:, ::-1], mat)
        shape.CreateDisplayColorAttr([color])
        shape.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(shape.GetPointsAttr().Get()))
    stage.GetRootLayer().Save()

    gripper = Usd.Stage.Open(str(ASSETS / "wsg50.usda"))
    for label in ("LeftFinger", "RightFinger"):
        finger = UsdGeom.Xformable(gripper.GetPrimAtPath("/WSG50/" + label))
        bias = finger.GetPrim().GetAttribute("xformOp:translate:repair")
        if not bias:
            bias = finger.AddTranslateOp(opSuffix="repair").GetAttr()
        bias.Set((JAW_CENTER_X, 0., 0.))
    tcp = UsdGeom.Xform.Define(gripper, "/WSG50/GraspTCP")
    position = tcp.GetPrim().GetAttribute("xformOp:translate")
    if not position:
        position = tcp.AddTranslateOp().GetAttr()
    position.Set(GRASP_POINT)
    add_tip_variants(gripper, "/WSG50", ("LeftFinger", "RightFinger"), "./tips.usdc")
    gripper.GetRootLayer().Save()


if __name__ == "__main__":
    build_tip_assets()
