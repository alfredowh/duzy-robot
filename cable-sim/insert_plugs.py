"""Use the simulated arm and CAD frames to pick and insert both plugs."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fit-only", action="store_true", help="Drop each aligned plug into its port without the cable or arm load.")
parser.add_argument("--gui", action="store_true", help="Show the simulation in Isaac Sim.")
parser.add_argument("--video", type=Path, help="Save a two-camera MP4 replay of the measured motion.")
args = parser.parse_args()
app = SimulationApp({"headless":not args.gui})
from omni.physx import get_physx_simulation_interface
import omni.usd
from pxr import Gf, UsdGeom, UsdPhysics, UsdUtils

ROOT = Path(__file__).resolve().parent
BASE = "/World/Station/Baseplate/"
ARM = "/World/Cell/UF850/"
TOOL = ARM+"WSG50"


def pose(rotation, xyz):
    m = np.eye(4)
    m[:3,:3] = rotation.as_matrix()
    m[:3,3] = xyz
    return m


def translation(xyz):
    return pose(R.identity(), xyz)


def rotation(q):
    return R.from_quat([*q.GetImaginary(),q.GetReal()])


def quat(matrix):
    x,y,z,w = R.from_matrix(matrix[:3,:3]).as_quat()
    return Gf.Quatf(w,x,y,z)


def frame(path):
    matrix = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
    return np.array(matrix.RemoveScaleShear()).T


def advance(ticks):
    global clock
    for _ in range(ticks):
        sim.simulate(1/240,clock/240)
        sim.fetch_results()
        clock += 1
        if replay and clock%20 == 0:
            replay.sample()
        if args.gui and clock%12 == 0:
            app.update()


def axis_frame(x,z):
    return R.from_matrix(np.array([x,np.cross(z,x),z]).T)


def geometry(label):
    body = BASE+"Parked"+label
    if label=="SFP":
        model = body+"/Geometry"
        mouth = BASE+"PortA_NIC/SFPSocketMouth"
        seated = axis_frame([0,1,0],[1,0,0])  # Local Y points out of the port.
        tool_axes = axis_frame([-1,0,0],[0,1,0])
    else:
        model = body+"/Geometry/SC_plug_connector"
        mouth = BASE+"PortB_SC/SCSocketMouth"
        seated = axis_frame([0,0,-1],[0,-1,0])
        tool_axes = axis_frame([0,0,1],[-1,0,0])
    rim = frame(mouth)
    tip = np.linalg.inv(frame(model))@frame(model+"/Tip")
    goal = rim@pose(seated,[0,0,0])@np.linalg.inv(tip)
    grasp = np.linalg.inv(frame(model))@frame(model+"/Grip")@pose(tool_axes,[0,0,0])
    return body, model, rim, goal, grasp


def fit_test():
    # Use the actual plug colliders and socket meshes. Only the starting pose is prescribed.
    for j in stage.Traverse():
        if j.IsA(UsdPhysics.SphericalJoint):
            j.SetActive(False)
    tests = []
    for label in ("SFP","SC"):
        body,model,rim,goal,_ = geometry(label)
        model_in_body = np.linalg.inv(frame(body))@frame(model)
        tests.append((label,body,model,rim,goal@np.linalg.inv(model_in_body)))
    # An offset drop must hit the rim or divider. An aligned drop must enter the socket.
    for offset, ticks in [(.00635,18),(0,180)]:
        for label,body,model,rim,start in tests:
            start = translation(rim[:3,2]*.001+rim[:3,0]*offset)@start
            prim = stage.GetPrimAtPath(body)
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*start[:3,3]))
            prim.GetAttribute("xformOp:orient").Set(quat(start))
            UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Set((0,0,0))
            UsdPhysics.RigidBodyAPI(prim).GetAngularVelocityAttr().Set((0,0,0))
        sim.attach_stage(stage_id)
        advance(ticks)
        for label,body,model,rim,start in tests:
            delta = (np.linalg.inv(rim)@frame(model+"/Tip"))[:3,3]*1000
            name = "Offset collision check" if offset else "Aligned gravity fit"
            print(f"{name} {label}: depth {-delta[2]:.2f} mm, lateral error {np.linalg.norm(delta[:2]):.2f} mm",flush=True)
            if offset:
                assert -delta[2] < 4, "The plug passed through the rim or divider."
            else:
                assert -delta[2] > (30 if label=="SFP" else 8) and np.linalg.norm(delta[:2]) < 2
        if offset:
            sim.detach_stage()


class Arm:
    def __init__(self):
        self.base = frame(ARM+"Arm/world")
        self.joints = [UsdPhysics.RevoluteJoint.Get(stage,ARM+f"Arm/joints/joint{i}") for i in range(1,7)]
        self.origins = [pose(rotation(j.GetLocalRot0Attr().Get()),j.GetLocalPos0Attr().Get()) for j in self.joints]
        self.limits = np.deg2rad([[j.GetLowerLimitAttr().Get() for j in self.joints],
                                  [j.GetUpperLimitAttr().Get() for j in self.joints]])
        self.q = np.deg2rad([j.GetPrim().GetAttribute("state:angular:physics:position").Get() for j in self.joints])
        self.tcp = translation([0,0,-.074])
        self.flange_tcp = np.linalg.inv(frame(ARM+"Arm/link6"))@frame(TOOL)@self.tcp
        for j in self.joints:
            drive = UsdPhysics.DriveAPI.Get(j.GetPrim(),"angular")
            drive.GetDampingAttr().Set(3)
            drive.GetStiffnessAttr().Set(180)
            j.GetPrim().GetAttribute("physxJoint:jointFriction").Set(.05)

    def fk(self,q):
        m = self.base.copy()
        for origin,angle in zip(self.origins,q):
            m = m@origin@pose(R.from_rotvec([0,0,angle]),[0,0,0])
        return m@self.flange_tcp

    @staticmethod
    def error(actual,goal):
        angle = R.from_matrix(goal[:3,:3]@actual[:3,:3].T).as_rotvec()
        return np.r_[goal[:3,3]-actual[:3,3],.15*angle]

    def move(self,goal):
        result = least_squares(lambda q:self.error(self.fk(q),goal), self.q, bounds=self.limits)
        if np.linalg.norm(result.fun) > .003:
            raise RuntimeError("The arm cannot reach this waypoint.")
        # Limit the change in each drive target while the contact solver runs.
        n = max(6,int(np.ceil(np.max(abs(result.x-self.q))/.04)))
        for q in np.linspace(self.q,result.x,n+1)[1:]:
            for joint,angle in zip(self.joints,np.rad2deg(q)):
                UsdPhysics.DriveAPI.Get(joint.GetPrim(),"angular").GetTargetPositionAttr().Set(angle)
            advance(6)
        self.q = result.x
        advance(36)
        return self.error(frame(TOOL)@self.tcp,goal)

    def jaws(self,gap):
        for name,sign in [("LeftSlide",-1),("RightSlide",1)]:
            j=stage.GetPrimAtPath(ARM+name)
            UsdPhysics.DriveAPI.Get(j,"linear").GetTargetPositionAttr().Set(sign*gap/2)
        advance(36)


def hold(body):
    # The temporary joint models a known grasp after the fingers close.
    j = UsdPhysics.FixedJoint.Define(stage,"/World/DemoGrasp")
    local = np.linalg.inv(frame(TOOL))@frame(body)
    j.CreateBody0Rel().SetTargets([TOOL])
    j.CreateBody1Rel().SetTargets([body])
    j.CreateLocalPos0Attr(Gf.Vec3f(*local[:3,3]))
    j.CreateLocalRot0Attr(quat(local))
    j.CreateExcludeFromArticulationAttr(True)


def attempt(arm,label):
    body,model,rim,goal,grasp = geometry(label)
    pick = frame(model)@grasp
    arm.jaws(.052)
    arm.move(pick@translation([0,0,.075]))
    error = arm.move(pick)
    if np.linalg.norm(error[:3]) > .006:
        raise RuntimeError(f"Grasp approach missed by {np.linalg.norm(error[:3])*1000:.1f} mm")
    arm.jaws(.012 if label=="SFP" else .008)
    hold(body)
    advance(12)
    start = frame(model+"/Tip")[:3,3]
    arm.move(pick@translation([0,0,.065]))
    pulled = np.dot(frame(model+"/Tip")[:3,3]-start,pick[:3,2])
    print(f"{label} extraction along holder axis: {1000*pulled:.1f} mm",flush=True)
    if pulled < .035:
        raise RuntimeError("Plug did not clear the holder.")
    # Use the measured grasp transform to compensate for the plug settling in the jaws.
    grip = np.linalg.inv(frame(model))@frame(TOOL)@arm.tcp
    lifted = frame(TOOL)@arm.tcp
    lifted[2,3] = max(lifted[2,3], rim[2,3]+.14)
    arm.move(lifted)
    arm.move(translation(rim[:3,2]*.07)@goal@grip)
    entry = translation(rim[:3,2]*.004)@goal
    arm.move(entry@grip)
    # Correct the small steady pose error using the measured plug pose.
    for _ in range(3):
        arm.move(entry@np.linalg.inv(frame(model))@arm.fk(arm.q))
    depth = .040 if label=="SFP" else .014
    for dz in np.arange(0,depth+.0005,.002):
        target = translation(-dz*rim[:3,2])@goal
        arm.move(target@np.linalg.inv(frame(model))@arm.fk(arm.q))
        error = (np.linalg.inv(rim)@frame(model+"/Tip"))[:3,3]
        if np.linalg.norm(error[:2])>.002 or error[2]+dz>.003:
            print(f"{label}: stopped at contact or alignment limit.",flush=True)
            break
    print(f"{label} before release: depth {-error[2]*1000:.2f} mm, lateral error {np.linalg.norm(error[:2])*1000:.2f} mm",flush=True)


try:
    context = omni.usd.get_context()
    if not context.open_stage(str(ROOT/"cable_cell.usda")):
        raise RuntimeError("Cannot open the cell.")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    sim = get_physx_simulation_interface()
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    clock = 0
    replay = None
    if args.video:
        from insertion_video import Replay
        replay = Replay(stage)
    if args.fit_only:
        fit_test()
    else:
        arm = Arm()
        sim.attach_stage(stage_id)
        advance(120)
        for label in ("SFP","SC"):
            try:
                attempt(arm,label)
            except RuntimeError as err:
                print(f"{label} skipped: {err}",flush=True)
            finally:
                # Unload the drive and open the jaws before removing the assisted grasp.
                for j in arm.joints:
                    measured = j.GetPrim().GetAttribute("state:angular:physics:position").Get()
                    UsdPhysics.DriveAPI.Get(j.GetPrim(),"angular").GetTargetPositionAttr().Set(measured)
                arm.jaws(.052)
                stage.RemovePrim("/World/DemoGrasp")
                advance(24)
            retreat = frame(TOOL)@arm.tcp
            arm.move(retreat@translation([0,0,.07]))
            advance(120)
            _,model,rim,_,_ = geometry(label)
            delta = (np.linalg.inv(rim)@frame(model+"/Tip"))[:3,3]
            print(f"{label} after release: depth {-delta[2]*1000:.2f} mm, lateral error {np.linalg.norm(delta[:2])*1000:.2f} mm",flush=True)
        for label in ("SFP","SC"):
            _,model,rim,goal,_ = geometry(label)
            delta = (np.linalg.inv(rim)@frame(model+"/Tip"))[:3,3]*1000
            tilt = np.rad2deg((R.from_matrix(goal[:3,:3]).inv()*R.from_matrix(frame(model)[:3,:3])).magnitude())
            lower,upper = (37,46) if label=="SFP" else (12,17)
            seated = lower <= -delta[2] <= upper and np.linalg.norm(delta[:2]) < 1 and tilt < 5
            print(f"{label} final: {'seated by pose' if seated else 'not seated'}, "
                  f"depth {-delta[2]:.2f} mm, lateral {np.linalg.norm(delta[:2]):.2f} mm, angle {tilt:.2f} deg",flush=True)
    sim.detach_stage()
    if replay:
        replay.save(args.video)
except BaseException:
    import traceback
    traceback.print_exc()
    app.close(skip_cleanup=True,exit_code=1)
    raise
finally:
    app.close()
