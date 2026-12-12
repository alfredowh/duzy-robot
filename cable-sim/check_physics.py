"""Check the parked cable with the Isaac Sim PhysX solver."""
from pathlib import Path
from isaacsim import SimulationApp

root = Path(__file__).resolve().parent
app = SimulationApp({"headless": True})
try:
    import numpy as np
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdUtils

    stage = Usd.Stage.Open(str(root / "cable_station.usdc"))
    stage.SetEditTarget(stage.GetSessionLayer())
    sim = get_physx_simulation_interface()
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for body in bodies:
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0)
    pairs = set()

    def contacts(headers, data):
        for h in headers:
            if h.num_contact_data:
                pairs.add(tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(a))
                                       for a in (h.actor0, h.actor1))))

    def position(prim):
        return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation())

    plugs = [p for p in bodies if p.GetName().startswith("Parked")]
    initial = [position(p) for p in plugs]
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage).ToLongInt()
    sim.attach_stage(stage_id)
    sub = sim.subscribe_contact_report_events(contacts)
    dt = 1/240
    for i in range(480):
        sim.simulate(dt, i*dt)
        sim.fetch_results()
    for plug, start in zip(plugs, initial):
        displacement = np.linalg.norm(position(plug)-start)*1000
        holder = plug.GetName().removeprefix("Parked") + "Park/"
        on_holder = any(str(plug.GetPath()) in pair and any(holder in path for path in pair)
                        for pair in pairs)
        print(f"{plug.GetName()} displacement {displacement:.2f} mm, holder contact {on_holder}",flush=True)
        assert on_holder and displacement < 12
    table = "/World/Station/Table"
    assert any(table in pair and any("/Cable/Link" in path for path in pair) for pair in pairs)
    settled = [position(p) for p in plugs]
    for plug in plugs:
        actor = PhysicsSchemaTools.sdfPathToInt(str(plug.GetPath()))
        sim.wake_up(stage_id, actor)
        UsdPhysics.RigidBodyAPI(plug).GetVelocityAttr().Set(Gf.Vec3f(0, -0.8, 0.8))
    for i in range(24):
        sim.simulate(dt, (480+i)*dt)
        sim.fetch_results()
    travel = [np.linalg.norm(position(p)-start)*1000 for p, start in zip(plugs, settled)]
    for plug, distance in zip(plugs, travel):
        print(f"{plug.GetName()} moved {distance:.2f} mm after release.", flush=True)
    assert min(travel) > 5
    joints = [UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    errors = []
    for joint in joints:
        anchors = []
        for rel, anchor in [(joint.GetBody0Rel(), joint.GetLocalPos0Attr()),
                            (joint.GetBody1Rel(), joint.GetLocalPos1Attr())]:
            prim = stage.GetPrimAtPath(rel.GetTargets()[0])
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            anchors.append(np.array(matrix.Transform(Gf.Vec3d(anchor.Get()))))
        errors.append(np.linalg.norm(anchors[0]-anchors[1]))
    print(f"{len(bodies)} bodies, {len(joints)} joints. Cable touched table. "
          f"Maximum joint gap {max(errors)*1000:.3f} mm.", flush=True)
    assert max(errors) < .002
    sub = None
    sim.detach_stage()
    cache.Erase(stage)
except BaseException:
    import traceback
    traceback.print_exc()
    app.close(skip_cleanup=True, exit_code=1)
    raise
finally:
    app.close()
