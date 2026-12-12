"""Find where physics blows up: step a scene frame by frame (headless) and report the first bodies that jump.

    ~/isaac-sim-6.0.0/python.sh code/sim/cable_scene/isaac_blowup.py --scene <scene.usda> [--frames 120] [--jump-mm 20]
"""

import argparse
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--frames", type=int, default=120)
ap.add_argument("--jump-mm", type=float, default=20.0, help="report a body once it is this far from its start")
args = ap.parse_args()
args.scene = str(pathlib.Path(args.scene).resolve())   # relative paths break the scene's own relative references in Kit

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from omni.physx import get_physx_interface  # noqa: E402
from pxr import PhysxSchema, UsdGeom, UsdPhysics  # noqa: E402

import carb.settings  # noqa: E402

carb.settings.get_settings().set("/persistent/app/usd/muteUsdDiagnostics", False)   # show USD warnings
ctx = omni.usd.get_context()
ctx.open_stage(args.scene)
while ctx.get_stage_loading_status()[2] > 0 or ctx.get_stage() is None:
    app.update()
for _ in range(10):
    app.update()
stage = ctx.get_stage()

# what Isaac Sim composes for each articulation: meshes (instances included) and masses
from pxr import Usd  # noqa: E402

for p in stage.Traverse():
    if p.HasAPI(UsdPhysics.ArticulationRootAPI) or p.GetName() in ("Arm",):
        rng = list(Usd.PrimRange(p, Usd.TraverseInstanceProxies()))
        meshes = sum(1 for q in rng if q.IsA(UsdGeom.Mesh))
        colliders = sum(1 for q in rng if q.HasAPI(UsdPhysics.CollisionAPI))
        masses = {q.GetName(): q.GetAttribute("physics:mass").Get() for q in rng if q.HasAPI(UsdPhysics.RigidBodyAPI)}
        print(f"[blowup] {p.GetPath()}: {len(rng)} prims, {meshes} meshes, {colliders} colliders, body masses {masses}", flush=True)

# what the scene's physics looks like
for p in stage.Traverse():
    if p.IsA(UsdPhysics.Scene):
        ps = PhysxSchema.PhysxSceneAPI(p)
        print(f"[blowup] physics scene {p.GetPath()}: steps/s {ps.GetTimeStepsPerSecondAttr().Get()}, solver {ps.GetSolverTypeAttr().Get()}", flush=True)
roots = [p.GetPath().pathString for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
print(f"[blowup] articulation roots: {roots}", flush=True)

bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
xc = UsdGeom.XformCache()
start = {p.GetPath().pathString: np.array(xc.GetLocalToWorldTransform(p).ExtractTranslation()) for p in bodies}
physx = get_physx_interface()
timeline = omni.timeline.get_timeline_interface()
timeline.play()
reported = set()
for f in range(1, args.frames + 1):
    app.update()
    moved = []
    for path, s in start.items():
        t = physx.get_rigidbody_transformation(path)
        if t and t.get("ret_val", True):
            d = float(np.linalg.norm(np.array(t["position"]) - s) * 1000)
            if d > args.jump_mm and path not in reported:
                moved.append((round(d, 1), path))
    if moved:
        for d, path in sorted(moved, reverse=True):
            print(f"[blowup] frame {f}: {path} {d} mm from start", flush=True)
            reported.add(path)
    if len(reported) >= 12:
        break
if not reported:
    print(f"[blowup] nothing moved more than {args.jump_mm} mm in {args.frames} frames", flush=True)
timeline.stop()
app.close()
