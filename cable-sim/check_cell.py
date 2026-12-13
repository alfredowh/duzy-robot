"""Check the arm, slides, camera mount, and cable in the full cell."""
from pathlib import Path
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
try:
    import numpy as np
    from omni.physx import get_physx_simulation_interface
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

    stage = Usd.Stage.Open(str(Path(__file__).with_name("cable_cell.usda")))
    stage.SetEditTarget(stage.GetSessionLayer())
    robot = "/World/Cell/UF850/"
    def matrix(path):
        return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)

    def pos(path):
        return np.array(matrix(path).ExtractTranslation())

    def gap():
        return np.linalg.norm(pos(robot+"LeftJaw")-pos(robot+"RightJaw"))

    def check_midpoint():
        housing = matrix(robot+"WSG50").GetInverse()
        left, right = [(matrix(robot+name)*housing).ExtractTranslation()
                       for name in ("LeftJaw", "RightJaw")]
        tcp = (matrix(robot+"WSG50/GraspTCP")*housing).ExtractTranslation()
        centre = (left[0]+right[0])/2
        # The +X housing edge is on the left in the wrist image.
        from_left = .073-centre
        print(f"Jaw gap {1000*gap():.3f} mm, midpoint {1000*from_left:.3f} mm from left.", flush=True)
        assert abs(from_left-.078) < .0001 and abs(centre-tcp[0]) < .0001

    def step(count):
        for i in range(count):
            sim.simulate(1/240, i/240)
            sim.fetch_results()

    tool = robot+"WSG50"
    wrist = tool+"/WristCamera/RGB"
    initial = pos(tool)
    mount = np.array(matrix(wrist)*matrix(tool).GetInverse())
    plugs = ["/World/Station/Baseplate/Parked"+end for end in ("SFP","SC")]
    parked = [pos(p) for p in plugs]
    cache = UsdUtils.StageCache.Get()
    sim = get_physx_simulation_interface()
    stage_id = cache.Insert(stage).ToLongInt()
    sim.attach_stage(stage_id)
    step(240)
    check_midpoint()
    import omni.physics.tensors as tensors
    physics = tensors.create_simulation_view("numpy", stage_id)
    arm = physics.create_articulation_view(robot+"Arm/*")
    assert arm.count == 1
    sensor_index = list(arm.shared_metatype.link_names).index("WSG50")
    wrench = arm.get_link_incoming_joint_force()[0,sensor_index]
    print(f"WristFT reaction in the child joint frame [N, N m]: {wrench.round(3)}",flush=True)
    assert np.isfinite(wrench).all() and np.linalg.norm(wrench[:3]) > 1
    drift = np.linalg.norm(pos(tool)-initial)
    start = pos(tool)
    gap0 = gap()
    print(f"Tool drift {drift*1000:.2f} mm. Initial jaw gap {gap0*1000:.2f} mm.",flush=True)
    assert drift < .008 and abs(gap0-.044)<.002
    for name,target in [("LeftSlide",-.011),("RightSlide",.011),("Arm/joints/joint1",30.73)]:
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(robot+name),"angular" if name.endswith("joint1") else "linear")
        drive.GetTargetPositionAttr().Set(target)
    # Wait for the loaded catalog drive to reach the commanded angle.
    axis = list(arm.shared_metatype.dof_names).index("joint1")
    for seconds in range(1, 41):
        step(240)
        angle = np.rad2deg(arm.get_dof_positions()[0,axis])
        if abs(angle-30.73) < .25:
            break
    print(f"Joint 1 reached {angle:.2f} degrees after {seconds} simulated seconds.",flush=True)
    assert abs(angle-30.73) < .25
    travel = np.linalg.norm(pos(tool)-start)
    print(f"Tool travel {travel*1000:.2f} mm. Final gap {gap()*1000:.2f} mm.",flush=True)
    check_midpoint()
    assert .07 < travel < .13 and abs(gap()-.022)<.002
    assert np.allclose(mount,np.array(matrix(wrist)*matrix(tool).GetInverse()),atol=1e-5)
    movement = [np.linalg.norm(pos(p)-q)*1000 for p,q in zip(plugs,parked)]
    print(f"Parked plug motion in mm: SFP {movement[0]:.2f}, SC {movement[1]:.2f}.",flush=True)
    assert max(movement)<5
    sim.detach_stage()
    cache.Erase(stage)
except BaseException:
    import traceback
    traceback.print_exc()
    app.close(skip_cleanup=True, exit_code=1)
    raise
finally:
    app.close()
