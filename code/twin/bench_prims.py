"""Benchmark: how fast can the Isaac twin move N object prims every tick? (decides the object-sync method)

    ~/isaac-sim-6.0.0/python.sh code/twin/bench_prims.py [--seconds 30] [--counts 1,5,10,20]

Scene: the team's cell (read-only; all edits in the session layer), CPU dynamics as in isaac_twin.py. Targets: the two
plugs (ParkedSFP, ParkedSC; made kinematic, as isaac_twin.py does for synced bodies) plus kinematic 3 cm boxes
(with colliders) to reach N. Each tick every target gets a new world pose (small circle + yaw), then one physics step
(1/240 s, USD write-back on). No rendering in the loop (a render costs ~60-90 ms regardless of the method).

Methods:
  usd          per-prim xformOp:translate / xformOp:orient Set() (what isaac_twin.py "objects" does now)
  usd_block    same, inside one Sdf.ChangeBlock (one USD change notice per tick)
  tensors      omni.physics.tensors RigidBodyView.set_kinematic_targets: one batched call, physics-level
  usdrt        isaacsim.core.experimental.prims.XformPrim.set_world_poses with the usdrt backend (Fabric only:
               render-side, PhysX does not see it)
Results: printed and written to local-only/sim/twin/bench_prims.json
"""

import argparse
import json
import math
import pathlib
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scene", default=str(REPO / "local-only/sim/team-setup/cable-sim/cable_cell.usda"))
ap.add_argument("--seconds", type=float, default=30.0, help="wall time per (method, N)")
ap.add_argument("--counts", default="1,5,10,20")
ap.add_argument("--methods", default="usd,usd_block,tensors,usdrt")
ap.add_argument("--out", default=str(REPO / "local-only/sim/twin/bench_prims.json"))
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from omni.physx import get_physx_simulation_interface  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdUtils  # noqa: E402


def log(*a):
    print("[bench]", *a, flush=True)


ctx = omni.usd.get_context()
ctx.open_stage(str(pathlib.Path(args.scene).resolve()))
while ctx.get_stage_loading_status()[2] > 0:
    app.update()
stage = ctx.get_stage()
stage.SetEditTarget(stage.GetSessionLayer())
phys = stage.GetPrimAtPath("/World/Physics")
phys.GetAttribute("physxScene:enableGPUDynamics").Set(False)
phys.GetAttribute("physxScene:broadphaseType").Set("MBP")

counts = [int(c) for c in args.counts.split(",")]
PLUGS = ["/World/Station/Baseplate/ParkedSFP", "/World/Station/Baseplate/ParkedSC"]
targets = list(PLUGS)
UsdGeom.Xform.Define(stage, "/World/Bench")
for i in range(max(counts) - len(PLUGS)):
    c = UsdGeom.Cube.Define(stage, f"/World/Bench/Box{i:02d}")
    c.CreateSizeAttr(0.03)
    xf = UsdGeom.Xformable(c)
    xf.AddTranslateOp().Set(Gf.Vec3d(-0.6 + 0.07 * (i % 5), -0.4 + 0.08 * (i // 5), 0.12))
    xf.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(c.GetPrim())
    targets.append(c.GetPath().pathString)
for p in targets:
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(p)).CreateKinematicEnabledAttr(True)


def world_pose(path):
    m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
    q = m.RemoveScaleShear().ExtractRotationQuat()
    return np.array([*m.ExtractTranslation(), *q.GetImaginary(), q.GetReal()])  # x y z qx qy qz qw


home = {p: world_pose(p) for p in targets}
# every target's ops are world-space: the plugs have resetXformStack, the boxes' parent is the identity
for p in targets:
    assert UsdGeom.Xformable(stage.GetPrimAtPath(p)).GetResetXformStack() or p.startswith("/World/Bench"), p
ops = {}
for p in targets:
    o = {op.GetOpName(): op for op in UsdGeom.Xformable(stage.GetPrimAtPath(p)).GetOrderedXformOps()}
    ops[p] = (o["xformOp:translate"], o["xformOp:orient"])

sim = get_physx_simulation_interface()
stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
sim.attach_stage(stage_id)
clock = [0.0]


def step():
    sim.simulate(1 / 240, clock[0])
    sim.fetch_results()
    clock[0] += 1 / 240


for _ in range(10):
    step()
import omni.physics.tensors as tensors  # noqa: E402

view = tensors.create_simulation_view("numpy", stage_id)


def poses(paths, t):
    """New world poses: 1 cm circle in XY at 0.5 Hz plus a +-0.3 rad yaw, around each home pose."""
    out = np.empty((len(paths), 7))
    a = 2 * math.pi * 0.5 * t
    yaw = 0.3 * math.sin(a)
    qz = np.array([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)])
    for i, p in enumerate(paths):
        h = home[p]
        out[i, :3] = h[:3] + 0.01 * np.array([math.cos(a), math.sin(a), 0])
        x1, y1, z1, w1 = qz
        x2, y2, z2, w2 = h[3:]
        out[i, 3:] = [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]
    return out


def usd_write(paths, P):
    for p, v in zip(paths, P):
        t, o = ops[p]
        t.Set(Gf.Vec3d(*v[:3]))
        o.Set(Gf.Quatf(v[6], *v[3:6]))


def make_writer(method, paths):
    if method == "usd":
        return lambda P: usd_write(paths, P), lambda: np.array([world_pose(p) for p in paths])
    if method == "usd_block":
        def w(P):
            with Sdf.ChangeBlock():
                usd_write(paths, P)
        return w, lambda: np.array([world_pose(p) for p in paths])
    if method == "tensors":
        rb = view.create_rigid_body_view(paths)
        assert rb.count == len(paths), (rb.count, len(paths))
        order = [rb.prim_paths.index(p) for p in paths]
        idx = np.arange(len(paths), dtype=np.int32)

        def w(P):
            data = np.empty((len(paths), 7), dtype=np.float32)
            data[order] = P
            rb.set_kinematic_targets(data, idx)
        return w, lambda: rb.get_transforms()[order]
    if method == "usdrt":
        from isaacsim.core.experimental.prims import XformPrim
        from isaacsim.core.experimental.utils.backend import use_backend
        xp = XformPrim(paths)

        def w(P):
            with use_backend("usdrt"):
                xp.set_world_poses(positions=P[:, :3], orientations=P[:, [6, 3, 4, 5]])  # wxyz

        def r():
            with use_backend("usdrt"):
                pos, ori = xp.get_world_poses()
            pos, ori = pos.numpy(), ori.numpy()
            return np.concatenate([pos, ori[:, [1, 2, 3, 0]]], axis=1)
        return w, r
    raise ValueError(method)


results = []
for method in args.methods.split(","):
    for n in counts:
        paths = targets[:n]
        try:
            write, read = make_writer(method, paths)
        except Exception as e:
            log(f"{method} N={n}: cannot set up: {e!r}")
            results.append({"method": method, "n": n, "error": repr(e)})
            continue
        upd, phy = [], []
        t0 = time.perf_counter()
        P = None
        while time.perf_counter() - t0 < args.seconds:
            P = poses(paths, time.perf_counter() - t0)
            a = time.perf_counter()
            write(P)
            b = time.perf_counter()
            step()
            c = time.perf_counter()
            upd.append((b - a) * 1000)
            phy.append((c - b) * 1000)
        err = float(np.abs(read()[:, :3] - P[:, :3]).max() * 1000)  # did the last commanded pose land? (mm)
        r = {"method": method, "n": n, "ticks": len(upd), "update_ms_mean": round(float(np.mean(upd)), 4),
             "update_ms_p95": round(float(np.percentile(upd, 95)), 4),
             "update_ms_per_prim": round(float(np.mean(upd)) / n, 4),
             "physics_step_ms_mean": round(float(np.mean(phy)), 3),
             "total_tick_ms": round(float(np.mean(upd) + np.mean(phy)), 3), "last_pose_error_mm": round(err, 3)}
        results.append(r)
        log(json.dumps(r))
        for p in paths:  # reset for the next run
            usd_write([p], [home[p]])
        step()

pathlib.Path(args.out).write_text(json.dumps(results, indent=1))
log("wrote", args.out)
print("\n| method | N | update ms (mean) | update ms p95 | per prim ms | physics step ms | last pose err mm |")
print("|---|---|---|---|---|---|---|")
for r in results:
    if "error" in r:
        print(f"| {r['method']} | {r['n']} | error: {r['error'][:60]} | | | | |")
    else:
        print(f"| {r['method']} | {r['n']} | {r['update_ms_mean']} | {r['update_ms_p95']} | {r['update_ms_per_prim']} "
              f"| {r['physics_step_ms_mean']} | {r['last_pose_error_mm']} |")
sim.detach_stage()
app.close()
