"""Use the simulated arm and CAD frames to pick and insert both plugs."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from isaacsim import SimulationApp

from gripper_frames import JAW_CENTER_X, housing_for_current_grasp, recorded_center
from grasp import grasp_axes, pull_axis

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fit-only", action="store_true", help="Drop each aligned plug into its port without the cable or arm load.")
parser.add_argument("--gui", action="store_true", help="Show the simulation in Isaac Sim.")
parser.add_argument("--video", type=Path, help="Save a two-camera MP4 replay of the measured motion.")
parser.add_argument("--with-cable", action="store_true", help="Enable the flexible cable and its joints.")
parser.add_argument("--vision", type=Path, metavar="DIR", help="Pick from RGB. Save the images, poses and replay data in DIR.")
parser.add_argument("--board", type=float, nargs=3, default=(0,0,0), metavar=("X_MM","Y_MM","YAW_DEG"),
                    help="Move the board and cable before a vision test.")
parser.add_argument("--servo", action="store_true", help="Use the trained wrist CNN with --vision.")
parser.add_argument("--sc-border-probe",type=Path, help="Diagnostic only: replace 24 left columns with a reference image strip")
parser.add_argument("--sc-grasp-from", type=Path, help="Simulation diagnostic: impose SC hand-to-body transform from motion.npz.")
parser.add_argument("--servo-device",choices=("cpu","cuda"),default="cpu",help="Device for wrist CNN inference.")
parser.add_argument("--servo-weights",type=Path,help="Directory with the two relative256 or jitter256 checkpoints.")
parser.add_argument("--approach-tilt", type=float, nargs=2, default=(0,0), metavar=("ROLL_DEG","PITCH_DEG"))
parser.add_argument("--approach-error", type=float, nargs=3, default=(0,0,0), metavar=("X_MM","Y_MM","YAW_DEG"))
args = parser.parse_args()
if args.sc_grasp_from and (not args.servo or args.with_cable):
    parser.error("--sc-grasp-from requires cable-off wrist servoing")
if args.servo_weights and not args.servo:
    parser.error("--servo-weights requires --servo")
if args.servo and not args.vision:
    parser.error("--servo requires --vision")
if (any(args.approach_error) or any(args.approach_tilt)) and not args.servo:
    parser.error("--approach-error requires --servo")
if args.vision and (args.fit_only or args.video):
    parser.error("Use --vision alone. Use vision_video.py for its replay.")
if any(args.board) and not args.vision:
    parser.error("--board needs --vision")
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
        if replay and clock % (10 if args.vision else 20) == 0:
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
    else:
        model = body+"/Geometry/SC_plug_connector"
        mouth = BASE+"PortB_SC/SCSocketMouth"
        seated = axis_frame([0,0,-1],[0,-1,0])
    rim = frame(mouth)
    tip = np.linalg.inv(frame(model))@frame(model+"/Tip")
    goal = rim@pose(seated,[0,0,0])@np.linalg.inv(tip)
    axes = R.from_matrix(grasp_axes(label))
    grasp = np.linalg.inv(frame(model))@frame(model+"/Grip")@pose(axes,[0,0,0])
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
        self.tcp = np.linalg.solve(frame(TOOL), frame(TOOL+"/GraspTCP"))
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

    def move(self,goal,continuous=False):
        result = least_squares(lambda q:self.error(self.fk(q),goal), self.q, bounds=self.limits)
        if np.linalg.norm(result.fun) > .003:
            raise RuntimeError("The arm cannot reach this waypoint.")
        # Limit the change in each drive target while the contact solver runs.
        n = max(1 if continuous else 6,int(np.ceil(np.max(abs(result.x-self.q))/.04)))
        for q in np.linspace(self.q,result.x,n+1)[1:]:
            for joint,angle in zip(self.joints,np.rad2deg(q)):
                UsdPhysics.DriveAPI.Get(joint.GetPrim(),"angular").GetTargetPositionAttr().Set(angle)
            advance(6)
        self.q = result.x
        if not continuous:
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
    if body == BASE+"ParkedSC" and args.sc_grasp_from:
        # Change only the fixed joint. The controller never receives this transform.
        with np.load(args.sc_grasp_from) as recording:
            paths = list(recording["paths"])
            index = next(int(i) for i,event in recording["events"]
                         if event in ("SC / Ground truth insertion","SC / Wrist alignment"))
            poses = recording["poses"][index].transpose(0,2,1)
            housing = housing_for_current_grasp(poses[paths.index(TOOL)], recorded_center(recording))
            local = np.linalg.solve(housing, poses[paths.index(body)])
        print(f"SC imposed grasp from {args.sc_grasp_from}",flush=True)
    j.CreateBody0Rel().SetTargets([TOOL])
    j.CreateBody1Rel().SetTargets([body])
    j.CreateLocalPos0Attr(Gf.Vec3f(*local[:3,3]))
    j.CreateLocalRot0Attr(quat(local))
    j.CreateExcludeFromArticulationAttr(True)


def phase(name):
    if args.vision:
        events.append((len(replay.frames), name))


def monitor_clearance(stage, pairs):
    """Report contacts with the cameras, post and sockets separately from seating."""
    from pxr import PhysicsSchemaTools, PhysxSchema

    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)

    def contacts(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            paths = [str(PhysicsSchemaTools.intToSdfPath(c)) for c in (h.collider0, h.collider1)]
            for robot, other in (paths, paths[::-1]):
                if not robot.startswith(ARM):
                    continue
                camera = robot.startswith((TOOL+"/WristCamera", TOOL+"/WristBracket"))
                fixture = other.startswith(("/World/Cell/CameraPost/", BASE+"PortA_", BASE+"PortB_"))
                if (camera or fixture) and (robot, other) not in pairs:
                    pairs.add((robot, other))
                    print(f"Contact at {clock/240:.3f} s: {robot} and {other}", flush=True)

    return sim.subscribe_contact_report_events(contacts)


def attempt(arm,label):
    phase(label+" / RGB approach")
    if vision:
        fit = vision.observe(label)
        pick, pull = fit.pick, fit.pull
        body = BASE+"Parked"+label
        model = body+"/Geometry"+("/SC_plug_connector" if label=="SC" else "")
        # Score the frozen targets. Do not feed the errors to the controller.
        score(label, fit, frame(BASE+label+"Park"), frame(model),
              frame(model)@vision.templates[label].grasp)
    else:
        body,model,rim,goal,grasp = geometry(label)
        pick = frame(model)@grasp
        pull = frame(model)[:3,:3] @ pull_axis(label)
    if label == "SC":
        # Move clear of the card before turning the fingers towards the SC plug.
        clear = frame(TOOL) @ arm.tcp
        clear[:3, 3] = [pick[0, 3], pick[1, 3], .25]
        arm.move(clear)
    arm.jaws(.052)
    arm.move(translation(.075*pull)@pick)
    error = arm.move(pick)
    if np.linalg.norm(error[:3]) > .006:
        raise RuntimeError(f"Grasp approach missed by {np.linalg.norm(error[:3])*1000:.1f} mm")
    if vision:
        # Correct the steady drive error from the tool pose alone.
        pick = pick @ np.linalg.inv(frame(TOOL)@arm.tcp) @ arm.fk(arm.q)
        arm.move(pick)
    arm.jaws(.012 if label=="SFP" else .008)
    if vision:
        # Reject a missed grasp before the temporary constraint can carry the plug.
        actual = frame(model) @ vision.templates[label].grasp
        miss, tilt = errors(actual,frame(TOOL)@arm.tcp)
        gap = 1000*np.linalg.norm(frame(ARM+"LeftJaw")[:3,3]-frame(ARM+"RightJaw")[:3,3])
        print(f"{label} grasp check: {miss:.2f} mm, {tilt:.2f} deg, jaw gap {gap:.2f} mm",flush=True)
        if miss > 3 or tilt > 7 or gap < (12.2 if label=="SFP" else 8.2):
            raise RuntimeError("The plug is outside the assisted grasp limits.")
    phase(label+" / RGB extraction")
    hold(body)
    advance(12)
    start = frame(model+"/Tip")[:3,3]
    if vision:
        # Use a smooth speed profile to limit cable load during extraction.
        for u in np.linspace(0,1,65)[1:]:
            step = .065 * u**3 * (10 - 15*u + 6*u**2)
            arm.move(translation(step*pull)@pick,continuous=True)
        advance(36)
    else:
        arm.move(translation(.065*pull)@pick)
    pulled = np.dot(frame(model+"/Tip")[:3,3]-start,pull)
    print(f"{label} extraction along holder axis: {1000*pulled:.1f} mm",flush=True)
    if pulled < .035:
        raise RuntimeError("Plug did not clear the holder.")
    if args.servo:
        return servo.insert(arm,label,fit.holder,lambda: frame(TOOL)@arm.tcp,phase,args.approach_error,args.approach_tilt)
    phase(label+" / Ground truth transfer")
    if vision:
        _,model,rim,goal,_ = geometry(label)
    # Use the measured grasp transform to compensate for the plug settling in the jaws.
    grip = np.linalg.inv(frame(model))@frame(TOOL)@arm.tcp
    lifted = frame(TOOL)@arm.tcp
    lifted[2,3] = max(lifted[2,3], rim[2,3]+.14)
    arm.move(lifted)
    arm.move(translation(rim[:3,2]*.07)@goal@grip)
    phase(label+" / Ground truth insertion")
    entry = translation(rim[:3,2]*.004)@goal
    arm.move(entry@grip)
    # Correct the small steady pose error using the measured plug pose.
    for _ in range(3):
        arm.move(entry@np.linalg.inv(frame(model))@arm.fk(arm.q))
    depth = .040 if label=="SFP" else .014
    reached = True
    for dz in np.arange(0,depth+.0005,.002):
        target = translation(-dz*rim[:3,2])@goal
        arm.move(target@np.linalg.inv(frame(model))@arm.fk(arm.q))
        error = (np.linalg.inv(rim)@frame(model+"/Tip"))[:3,3]
        if np.linalg.norm(error[:2])>.002 or error[2]+dz>.003:
            reached = False
            print(f"{label}: stopped at contact or alignment limit.",flush=True)
            break
    print(f"{label} before release: depth {-error[2]*1000:.2f} mm, lateral error {np.linalg.norm(error[:2])*1000:.2f} mm",flush=True)
    return reached


try:
    context = omni.usd.get_context()
    if not context.open_stage(str(ROOT/"cable_cell.usda")):
        raise RuntimeError("Cannot open the cell.")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    from camera_config import disable_cable, MAST_SIZE, WRIST_SIZE
    if not args.with_cable:
        disable_cable(stage)
    sim = get_physx_simulation_interface()
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    clock = 0
    replay = None
    events = []
    vision = None
    if args.vision:
        from vision_run import Vision, offset_board, score, errors
        print(f"Mast {MAST_SIZE}, wrist {WRIST_SIZE}, cable enabled {args.with_cable}", flush=True)
        offset_board(stage, args.board)
        vision = Vision(stage, args.vision)
        clearance_pairs = set()
        contact_subscription = monitor_clearance(stage, clearance_pairs)
        mode = "ground truth"
        if args.servo:
            from wrist_servo import WristServo
            servo = WristServo(vision,args.servo_weights,args.servo_device)
            if args.sc_border_probe:
                from sim_camera import cv2
                donor = cv2.imread(str(args.sc_border_probe))
                if donor is None or donor.shape != (256,256,3):
                    raise ValueError("Expected a 256x256 diagnostic crop")
                servo.sc_border = donor[:,:24].copy()
                print(f"SC diagnostic left 24 columns from {args.sc_border_probe}",flush=True)
            mode = "wrist CNN"
        print(f"Isaac Sim / RGB picks / assisted grasps / {mode} insertion / board {args.board}",flush=True)
    if args.video or args.vision:
        from insertion_video import Replay
        replay = Replay(stage)
    if args.fit_only:
        fit_test()
    else:
        success = True
        arm = Arm()
        sim.attach_stage(stage_id)
        advance(120)
        for label in ("SFP","SC"):
            inserted = False
            try:
                inserted = attempt(arm,label)
            except RuntimeError as err:
                success = False
                print(f"{label} skipped: {err}",flush=True)
            finally:
                phase(label+" / Release")
                # Keep the drive compensation during release so the fingers stay
                # above the socket. Unload the arm if it stopped against a fixture.
                if not inserted:
                    for j in arm.joints:
                        measured = j.GetPrim().GetAttribute("state:angular:physics:position").Get()
                        UsdPhysics.DriveAPI.Get(j.GetPrim(),"angular").GetTargetPositionAttr().Set(measured)
                # A wider SFP release can push the right jaw against the card clamp.
                arm.jaws(.026 if label == "SFP" else .052)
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
            success &= bool(seated)
            print(f"{label} final: {'seated by pose' if seated else 'not seated'}, "
                  f"depth {-delta[2]:.2f} mm, lateral {np.linalg.norm(delta[:2]):.2f} mm, angle {tilt:.2f} deg",flush=True)
    sim.detach_stage()
    if args.vision:
        print(f"Camera, post or arm-to-socket contact pairs: {len(clearance_pairs)}", flush=True)
        np.savez_compressed(args.vision/"motion.npz", poses=np.array(replay.frames), jaw_center_x_m=JAW_CENTER_X,
                            paths=[str(b.GetPath()) for b in replay.bodies],
                            events=events, board=args.board, success=success, fps=24,
                            cable=args.with_cable, mast_size=MAST_SIZE, wrist_size=WRIST_SIZE)
        if not success:
            raise RuntimeError("The vision run failed.")
    elif replay:
        replay.save(args.video)
except BaseException:
    import traceback
    traceback.print_exc()
    app.close(skip_cleanup=True,exit_code=1)
    raise
finally:
    app.close()
