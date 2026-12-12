"""Build the moving parts in metres. Use kilograms for mass."""
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from scipy.interpolate import CubicHermiteSpline


def physx(prim, api, prefix, properties):
    """Write PhysX settings with standard OpenUSD."""
    prim.AddAppliedSchema(api)
    for name, kind, value in properties:
        prim.CreateAttribute(prefix + ":" + name, kind, custom=False).Set(value)


def rigid_body(prim, mass):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    physx(prim, "PhysxRigidBodyAPI", "physxRigidBody", [
        ("solverPositionIterationCount", Sdf.ValueTypeNames.Int, 32),
        ("solverVelocityIterationCount", Sdf.ValueTypeNames.Int, 8),
        ("linearDamping", Sdf.ValueTypeNames.Float, 0.15),
        ("angularDamping", Sdf.ValueTypeNames.Float, 1.5),
        ("enableCCD", Sdf.ValueTypeNames.Bool, True),
    ])


def moving_plug(stage, path, mass):
    """Keep the original pose. Put millimetre geometry under a metre-scale body."""
    body = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    matrix = body.ComputeLocalToWorldTransform(0)
    body.ClearXformOpOrder()
    body.SetResetXformStack(True)
    body.AddTranslateOp().Set(matrix.ExtractTranslation())
    rot = matrix.RemoveScaleShear().ExtractRotationQuat()
    body.AddOrientOp().Set(Gf.Quatf(rot))
    rigid_body(body.GetPrim(), mass)
    geo = UsdGeom.Xform.Define(stage, path.AppendChild("Geometry"))
    geo.AddScaleOp().Set((.001, .001, .001))
    return geo.GetPath()


def joint(stage, path, first, second, point):
    link = UsdPhysics.SphericalJoint.Define(stage, path)
    for target, relation, anchor in [
        (first, link.CreateBody0Rel(), link.CreateLocalPos0Attr()),
        (second, link.CreateBody1Rel(), link.CreateLocalPos1Attr()),
    ]:
        relation.SetTargets([target])
        pose = UsdGeom.Xformable(stage.GetPrimAtPath(target)).ComputeLocalToWorldTransform(0)
        anchor.Set(Gf.Vec3f(pose.GetInverse().Transform(point)))
    link.CreateCollisionEnabledAttr(False)


def strand(stage, path, points_mm, first, last, material):
    """Place short capsules along the cable and join their ends."""
    paths = np.array(points_mm) * .001
    center = paths.mean(axis=0)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
    samples = np.linspace(0, knots[-1], int(np.ceil(knots[-1]/.022)) + 1)
    strands = []
    for points in paths:
        spline = CubicHermiteSpline(knots, points, np.gradient(points, knots, axis=0))
        positions = spline(samples)
        positions[:, 2] = np.maximum(positions[:, 2], .002)
        strands.append(positions)
    points = np.mean(strands, axis=0)
    root = UsdGeom.Xform.Define(stage, path)
    root.SetResetXformStack(True)
    previous = first
    for i, (start, end) in enumerate(zip(points, points[1:])):
        body = UsdGeom.Xform.Define(stage, path.AppendChild(f"Link{i:02}"))
        mid = (start + end)/2
        body.AddTranslateOp().Set(Gf.Vec3d(*mid))
        length = np.linalg.norm(end - start)
        rigid_body(body.GetPrim(), .008 * length)
        for k, positions in enumerate(strands):
            a, b = positions[i:i+2]
            delta = b-a
            shape = UsdGeom.Capsule.Define(stage, body.GetPath().AppendChild(f"Jacket{k}"))
            shape.CreateRadiusAttr(.0009)
            shape.CreateHeightAttr(np.linalg.norm(delta))
            shape.CreateAxisAttr("Z")
            shape.AddTranslateOp().Set(Gf.Vec3d(*((a+b)/2-mid)))
            rotation = Gf.Rotation(Gf.Vec3d.ZAxis(), Gf.Vec3d(*(delta/np.linalg.norm(delta))))
            shape.AddOrientOp().Set(Gf.Quatf(rotation.GetQuat()))
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        joint(stage, path.AppendChild(f"Joint{i:02}"), previous, body.GetPath(), Gf.Vec3d(*start))
        previous = body.GetPath()
    joint(stage, path.AppendChild("EndJoint"), previous, last, Gf.Vec3d(*points[-1]))


def contact_settings(stage):
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr((0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx(scene.GetPrim(), "PhysxSceneAPI", "physxScene", [
        ("timeStepsPerSecond", Sdf.ValueTypeNames.UInt, 240),
        ("enableCCD", Sdf.ValueTypeNames.Bool, True),
    ])
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            physx(prim, "PhysxCollisionAPI", "physxCollision", [
                ("contactOffset", Sdf.ValueTypeNames.Float, .00005),
                ("restOffset", Sdf.ValueTypeNames.Float, 0.0),
            ])
