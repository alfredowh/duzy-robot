"""Open the cable insertion scene in Isaac Sim (GUI), press Play, check the arm holds its pose, save screenshots.

    ~/isaac-sim-6.0.0/python.sh code/sim/cable_scene/isaac_view.py [--scene ...] [--seconds 3] [--close]

Screenshots go next to the scene: isaac_overview.png, isaac_board.png. Without --close the window stays open.
"""

import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default=str(REPO / "local-only/sim/cable-insertion/scene.usda"))
ap.add_argument("--seconds", type=float, default=3.0, help="physics time to run before the check")
ap.add_argument("--close", action="store_true", help="quit after the screenshots")
ap.add_argument("--no-play", action="store_true", help="show the scene as authored, without running physics")
ap.add_argument("--cam", action="append", default=[], metavar="NAME=PRIM",
                help="capture from this scene camera (repeatable); default: our scene's overview and board views")
args = ap.parse_args()
args.scene = str(pathlib.Path(args.scene).resolve())   # relative paths break the scene's own relative references in Kit

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": False, "width": 1600, "height": 1000})

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
from omni.physx import get_physx_interface  # noqa: E402
from pxr import Gf, Sdf, UsdGeom  # noqa: E402


def wait(frames: int) -> None:
    for _ in range(frames):
        app.update()


ctx = omni.usd.get_context()
ctx.open_stage(args.scene)
while ctx.get_stage_loading_status()[2] > 0 or ctx.get_stage() is None:
    app.update()
wait(30)
stage = ctx.get_stage()
print(f"[isaac_view] opened {args.scene}", flush=True)

# every rigid body's start position, to see what physics moves
from pxr import UsdPhysics  # noqa: E402

bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
xc = UsdGeom.XformCache()
authored = {p.GetPath().pathString: np.array(xc.GetLocalToWorldTransform(p).ExtractTranslation()) for p in bodies}
print(f"[isaac_view] {len(bodies)} rigid bodies", flush=True)


def view_camera(name, eye, target):
    """A camera in the session layer only (the scene file is not changed)."""
    with Sdf.ChangeBlock():
        pass
    stage.SetEditTarget(stage.GetSessionLayer())
    cam = UsdGeom.Camera.Define(stage, f"/World/ViewCams/{name}")
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)
    stage.SetEditTarget(stage.GetRootLayer())
    return cam.GetPath().pathString


if args.cam:
    cams = dict(c.split("=", 1) for c in args.cam)
else:
    cams = {
        "overview": view_camera("overview", (1.45, -1.15, 1.05), (0.28, 0.0, 0.25)),
        "board": view_camera("board", (0.80, -0.38, 0.36), (0.45, 0.0, 0.04)),
    }

timeline = omni.timeline.get_timeline_interface()
if not args.no_play:
    timeline.play()
    steps = int(args.seconds * 60)
    wait(steps)

    physx = get_physx_interface()
    drift = {}
    for path, start in authored.items():
        t = physx.get_rigidbody_transformation(path)
        if t and t.get("ret_val", True):
            drift[path] = float(np.linalg.norm(np.array(t["position"]) - start) * 1000)
    top = sorted(drift.items(), key=lambda kv: -kv[1])[:6]
    print("[isaac_view] most moved after %.1f s of physics (mm): %s" % (args.seconds, [(k.split("/")[-1], round(v, 2)) for k, v in top]), flush=True)
    arm = {k: v for k, v in drift.items() if "/UF850/" in k}
    if arm:
        w = max(arm.values())
        print(f"[isaac_view] arm worst {w:.2f} mm -> {'HOLDS its start pose' if w < 5 else 'MOVED: check drives / joint state'}", flush=True)

vp = get_active_viewport()
out = pathlib.Path(args.scene).parent
for name, path in cams.items():
    vp.camera_path = path
    wait(60)
    f = out / f"isaac_{name}.png"
    capture_viewport_to_file(vp, str(f))
    wait(20)
    print(f"[isaac_view] screenshot {f}", flush=True)
vp.camera_path = next(iter(cams.values()))
wait(10)

if args.close:
    app.close()
    sys.exit(0)
print(f"[isaac_view] window stays open ({'not playing' if args.no_play else 'simulation playing'}); close it to quit", flush=True)
while app.is_running():
    app.update()
app.close()
