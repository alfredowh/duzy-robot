"""Build the full cable cell. The board top view defines the X and Y axes."""
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from camera_config import MAST_CALIBRATION, load_calibration
from gripper_frames import GRASP_POINT, JAW_CENTER_X
from gripper_tips import add_tip_variants


HERE = Path(__file__).resolve().parent
ARM_ASSET = "./assets/nvidia/uf850/uf850.usd"
CELL = "/World/Cell"
ROBOT = CELL + "/UF850"
GRIPPER = "./assets/gripper/wsg50_meshes.usdc"
stage = Usd.Stage.CreateNew(str(HERE / "cable_cell.usda"))
stage.GetRootLayer().subLayerPaths = ["cable_station.usdc"]
stage.SetStartTimeCode(0)
stage.SetEndTimeCode(600)
stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
UsdGeom.SetStageMetersPerUnit(stage, 1)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
looks = {}


def material(name, color, metallic=0, rough=.55):
    path = CELL + "/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    looks[name] = mat


def quat(rotation):
    x, y, z, w = rotation.as_quat()
    return Gf.Quatf(w, x, y, z)


def pose(item, xyz, rotation=None):
    item.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    if rotation is not None:
        item.AddOrientOp().Set(quat(rotation))
    return item


def mount(path, xyz, rotation=None):
    return pose(UsdGeom.Xform.Define(stage, path), xyz, rotation)


def finish(shape, color, collide):
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(looks[color])
    if collide:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())


def box(path, xyz, size, color, collide=True, rotation=None):
    shape = pose(UsdGeom.Cube.Define(stage, path), xyz, rotation)
    shape.CreateSizeAttr(1)
    shape.AddScaleOp().Set(size)
    finish(shape, color, collide)
    return shape


def cylinder(path, xyz, radius, length, color, axis="Z", collide=True):
    shape = pose(UsdGeom.Cylinder.Define(stage, path), xyz)
    shape.CreateAxisAttr(axis)
    shape.CreateRadiusAttr(radius)
    shape.CreateHeightAttr(length)
    finish(shape, color, collide)
    return shape


def aim(eye, target):
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0,0,1))
    return Rotation.from_matrix(np.array(matrix.GetInverse())[:3,:3].T.copy())


def camera(path, xyz, rotation, focal, aperture=22):
    cam = pose(UsdGeom.Camera.Define(stage, path), xyz, rotation)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateVerticalApertureAttr(aperture*.75)
    cam.CreateClippingRangeAttr((.012, 20))
    return cam


for args in [
        ("Shell", (.83,.85,.85), .13,.24), ("Alloy", (.52,.56,.58), .65,.30),
        ("Dark", (.025,.025,.028), .12,.40), ("Rubber", (.014,.015,.017), 0,.72),
        ("Wood", (.55,.32,.15), 0,.55), ("Floor", (.32,.31,.30), 0,.82),
        ("Lens", (.015,.041,.045), .50,.12), ("Blue", (.04,.15,.25), .2,.38)]:
    material(*args)

# Board +X points to the measured short edge. Board +Y points away from the robot bench.
profile_size = .030
foot_length = .290
board_half_width = .10625
board_half_length = .125
far_edge = board_half_length + .170
short_edge = board_half_width + .295
base_position = np.array([short_edge - .405, far_edge - .820, .030])
table_length, table_width = 1.43, .70
table_center = np.array([short_edge - table_length/2, far_edge - table_width/2, 0])
quarter_turn = Rotation.from_euler("z", -90, degrees=True)
base_rotation = quarter_turn * Rotation.from_euler("z",180,degrees=True)
top = stage.GetPrimAtPath("/World/Station/Table")
top.GetAttribute("xformOp:translate").Set((*list(1000*table_center[:2]), -12.5))
top.GetAttribute("xformOp:scale").Set((1000*table_length,1000*table_width,25))
# Place the table frames and bench accessories in their original assembly frames.
mount(CELL+"/Worktable", table_center-quarter_turn.apply([0,-.16,0]), quarter_turn)
bench_origin = base_position-quarter_turn.apply([.50,.11,.015])
mount(CELL+"/RobotBench", bench_origin, quarter_turn)
box(CELL+"/Floor", (0,0,-.78), (12,12,.06), "Floor")
for name, x, y, w, d in [("Worktable",0,-.16,table_width,table_length),("RobotBench",.73,.02,.69,1.2)]:
    path = CELL + "/" + name
    if name == "RobotBench":
        box(path+"/Top", (x,y,-.0225),(w,d,.045),"Wood")
    for i, side in enumerate([-1,1]):
        xx = x+side*(w/2-.055)
        box(path+f"/Apron{i}",(xx,y,-.057),(.032,d-.09,.06),"Alloy")
        for j, end in enumerate([-1,1]):
            yy = y+end*(d/2-.08)
            box(path+f"/Leg{i}{j}",(xx,yy,-.37),(.045,.045,.67),"Alloy")
            cylinder(path+f"/Foot{i}{j}",(xx,yy,-.723),.026,.046,"Rubber","X")
        box(path+f"/EndRail{i}",(x,y+side*(d/2-.08),-.055),(w-.08,.035,.055),"Alloy")

bench = CELL+"/RobotBench"
box(bench+"/Breadboard",(.73,.02,.0075),(.67,1.02,.015),"Alloy")
# Use dark circular recess marks on the visible surface of the mounting plate.
holes = UsdGeom.PointInstancer.Define(stage,bench+"/MountingHoles")
prototype = cylinder(str(holes.GetPath())+"/Mark",(0,0,0),.0028,.0003,"Dark",collide=False)
holes.CreatePrototypesRel().SetTargets([prototype.GetPath()])
points = [(x,y,.01515) for x in np.arange(.42,1.05,.025) for y in np.arange(-.46,.52,.025)]
holes.CreatePositionsAttr(points)
holes.CreateProtoIndicesAttr([0]*len(points))

# USD cameras look along -Z with +Y up. OpenCV uses +Z and +Y down.
opencv_from_usd = Rotation.from_euler("x", 180, degrees=True)
base_from_camera = MAST_CALIBRATION["base_from_camera"]
mast_eye = base_position + base_rotation.apply(base_from_camera["translation"])
mast_aim = base_rotation * Rotation.from_quat(base_from_camera["quaternion_xyzw"]) * opencv_from_usd

post = CELL+"/CameraPost"
mast_x = short_edge - profile_size/2
foot_y = far_edge - .160 - foot_length/2
case_back = mast_eye + mast_aim.apply([0, 0, .068])
mast_y, mount_height = case_back[1:]
column_top = 1.05
column_center = (profile_size + column_top)/2
column_height = column_top - profile_size
box(post+"/Foot",(mast_x,foot_y,.015),(profile_size,foot_length,profile_size),"Alloy")
box(post+"/Column",(mast_x,mast_y,column_center),(.030,.030,column_height),"Alloy")
for sign in [-1,1]:
    box(post+f"/ColumnSlotX{int(sign>0)}",(mast_x+sign*.0151,mast_y,column_center),(.0004,.006,column_height),"Dark",False)
    box(post+f"/ColumnSlotY{int(sign>0)}",(mast_x,mast_y+sign*.0151,column_center),(.006,.0004,column_height),"Dark",False)
    box(post+f"/FootSlot{int(sign>0)}",(mast_x+sign*.0151,foot_y,.015),(.0004,foot_length,.006),"Dark",False)
box(post+"/FootTopSlot",(mast_x,foot_y,.0301),(.006,foot_length,.0004),"Dark",False)
for i,y in enumerate([mast_y-.031,mast_y+.031]):
    box(post+f"/Bracket{i}",(mast_x,y,.045),(.026,.032,.030),"Dark")
    cylinder(post+f"/Bolt{i}",(mast_x,y,.061),.005,.004,"Alloy")
box(post+"/Clamp",(mast_x,mast_y,mount_height),(.044,.045,.065),"Dark")
box(post+"/Arm",((case_back[0]+mast_x)/2,mast_y,mount_height),
    (abs(mast_x-case_back[0]),.030,.030),"Alloy")


def lead(path, points, width, color="Rubber"):
    wire = UsdGeom.BasisCurves.Define(stage, path)
    wire.CreateTypeAttr("cubic")
    wire.CreateBasisAttr("catmullRom")
    wire.CreateCurveVertexCountsAttr([len(points)+2])
    wire.CreatePointsAttr([points[0], *points, points[-1]])
    wire.CreateWidthsAttr([width])
    wire.SetWidthsInterpolation("constant")
    finish(wire, color, False)
    # Cover the installed lead with capsules fixed to its supporting part.
    for i, (start, end) in enumerate(zip(points, points[1:])):
        start, end = np.array(start), np.array(end)
        delta = end-start
        length = np.linalg.norm(delta)
        shape = UsdGeom.Capsule.Define(stage,path+f"Collision{i}")
        shape.CreateRadiusAttr(width/2)
        shape.CreateHeightAttr(length)
        shape.AddTranslateOp().Set(Gf.Vec3d(*((start+end)/2)))
        shape.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d.ZAxis(),Gf.Vec3d(*(delta/length))).GetQuat()))
        shape.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())


lead(post+"/SignalCable",[(mast_x+.018,mast_y+.020,-.54),(mast_x+.018,mast_y+.020,-.02),
     (mast_x+.018,mast_y+.020,mount_height+.10),(mast_x,mast_y,mount_height+.12),
     (case_back[0],mast_y,mount_height+.055),tuple(case_back)],.006)
box(bench+"/Controller",(.80,.31,-.59),(.29,.32,.20),"Alloy")
box(bench+"/ControllerFace",(.80,.473,-.59),(.28,.008,.18),"Dark")
for i in range(8):
    box(bench+f"/Vent{i}",(.725+i*.02,.478,-.56),(.009,.002,.033),"Rubber",False)
for j, dx in enumerate([0,.021]):
    lead(bench+f"/Umbilical{j}",[(.55+dx,.16,.07),(.61+dx,.25,.024),
        (.78+dx,.39,.021),(.92+dx,.48,.023),(.99+dx,.51,-.04),(.99+dx,.48,-.38),
        (.91+dx,.49,-.64),(.79+dx,.48,-.62)],.008)
box(bench+"/ControllerShelf",(.80,.31,-.699),(.36,.39,.016),"Dark")
for i, dx in enumerate([-.080,.080]):
    for j, dy in enumerate([-.080,.080]):
        cylinder(bench+f"/BaseBolt{i}{j}",(.50+dx,.11+dy,.019),.005,.008,"Dark")
for idx, yy in enumerate([-.76,.44]):
    box(CELL+f"/Worktable/CasterBeam{idx}",(0,yy,-.665),(table_width-.08,.05,.034),"Alloy")

def camera_head(path, point, direction, width, focal):
    mount(path, point, direction)
    box(path+"/Case",(0,0,width*.78),(width,width*.82,width*.88),"Shell")
    cylinder(path+"/Barrel",(0,0,width*.19),width*.38,width*.37,"Dark")
    cylinder(path+"/Glass",(0,0,.001),width*.29,.0018,"Lens",collide=True)
    return camera(path+"/RGB",(0,0,-.002),None,focal)


def set_camera_aperture(cam, calibration):
    width, height = calibration["image_size"]
    (fx, _, cx), (_, fy, cy), _ = calibration["intrinsics"]["K"]
    focal = cam.GetFocalLengthAttr().Get()
    cam.CreateHorizontalApertureAttr(focal * width / fx)
    cam.CreateVerticalApertureAttr(focal * height / fy)
    cam.CreateHorizontalApertureOffsetAttr(focal * ((width-1)/2 - cx) / fx)
    cam.CreateVerticalApertureOffsetAttr(focal * (cy - (height-1)/2) / fy)


mast_camera = camera_head(post+"/Camera", mast_eye-mast_aim.apply([0,0,-.002]), mast_aim, .056, 26)
set_camera_aperture(mast_camera, MAST_CALIBRATION)
mast_intrinsics = MAST_CALIBRATION["intrinsics"]
distortion = mast_intrinsics["D"]
if any(distortion):
    mast_prim = mast_camera.GetPrim()
    mast_prim.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")
    mast_prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token,
                              custom=False).Set("opencvPinhole")
    lens = "omni:lensdistortion:opencvPinhole:"
    mast_prim.CreateAttribute(lens+"imageSize", Sdf.ValueTypeNames.Int2,
                              custom=False).Set(Gf.Vec2i(*MAST_CALIBRATION["image_size"]))
    (fx, _, cx), (_, fy, cy), _ = mast_intrinsics["K"]
    coefficients = distortion + [0.0] * (8 - len(distortion))
    for name, value in zip(("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"),
                           (fx, fy, cx, cy, *coefficients)):
        mast_prim.CreateAttribute(lens+name, Sdf.ValueTypeNames.Float, custom=False).Set(value)


def body(path, point, rot, mass):
    xform = mount(path, point, rot)
    UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(xform.GetPrim())
    mass_api.CreateMassAttr(mass)
    return mass_api


def joint_frames(joint, parent, child, offset, rot):
    joint.CreateBody0Rel().SetTargets([parent])
    joint.CreateBody1Rel().SetTargets([child])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*offset))
    joint.CreateLocalRot0Attr(quat(rot))
    joint.CreateLocalPos1Attr((0,0,0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))


def drive(joint, kind, target, stiffness, damping, force):
    api = UsdPhysics.DriveAPI.Apply(joint.GetPrim(),kind)
    api.CreateTargetPositionAttr(target)
    api.CreateStiffnessAttr(stiffness)
    api.CreateDampingAttr(damping)
    api.CreateMaxForceAttr(force)


# Place NVIDIA's complete robot. Set the photographed pose on its native joints.
arm_path = ROBOT+"/Arm"
arm = UsdGeom.Xform.Define(stage,arm_path)
arm.GetPrim().GetReferences().AddReference(ARM_ASSET)
arm.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*base_position))
arm.GetPrim().GetAttribute("xformOp:orient").Set(Gf.Quatd(quat(base_rotation)))

point = np.zeros(3)
rot = Rotation.identity()
for i, angle in enumerate([20.73,-28.93,-73.19,180,44.27,.73],1):
    joint = UsdPhysics.RevoluteJoint.Get(stage,arm_path+f"/joints/joint{i}")
    # Show the same joint positions before and after the solver starts.
    point = point+rot.apply(joint.GetLocalPos0Attr().Get())
    frame = joint.GetLocalRot0Attr().Get()
    rot = rot*Rotation.from_quat([*frame.GetImaginary(),frame.GetReal()])*Rotation.from_euler("z",angle,degrees=True)
    parent = str(joint.GetBody1Rel().GetTargets()[0])
    link = stage.GetPrimAtPath(parent)
    link.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*point))
    link.GetAttribute("xformOp:orient").Set(Gf.Quatd(quat(rot)))
    joint.GetPrim().GetAttribute("state:angular:physics:position").Set(angle)
    UsdPhysics.DriveAPI.Get(joint.GetPrim(),"angular").GetTargetPositionAttr().Set(angle)

point = base_position+base_rotation.apply(point)
rot = base_rotation*rot

# The WSG asset's fingers point down its local -Z. The robot flange points along +Z.
housing = ROBOT+"/WSG50"
adapter_length = .024
tool_frame = Rotation.from_euler("x",180,degrees=True)
housing_offset = (0,0,adapter_length+.0725)
housing_point = point+rot.apply(housing_offset)
housing_rot = rot*tool_frame
body(housing,housing_point,housing_rot,1.25)
mount(housing+"/GraspTCP", GRASP_POINT)
geo = UsdGeom.Xform.Define(stage,housing+"/Geometry")
geo.GetPrim().GetReferences().AddReference(GRIPPER,"/Geometry/Housing")
UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(looks["Alloy"], UsdShade.Tokens.strongerThanDescendants)
box(housing+"/CaseCollider",(0,0,.036),(.145,.049,.072),"Dark").CreateVisibilityAttr("invisible")
cylinder(housing+"/ForceTorqueAdapter",(0,0,.0845),.036,adapter_length,"Alloy")
ft = UsdPhysics.FixedJoint.Define(stage,ROBOT+"/WristFT")
joint_frames(ft,parent,housing,housing_offset,tool_frame)
for label,sign in [("Left",-1),("Right",1)]:
    jaw = ROBOT+"/"+label+"Jaw"
    half_gap = .022
    body(jaw,housing_point+housing_rot.apply([JAW_CENTER_X + sign*half_gap,0,0]),housing_rot,.09)
    geo = mount(jaw+"/Geometry",(0,0,0),Rotation.from_euler("z",180 if sign==1 else 0,degrees=True))
    geo.GetPrim().GetReferences().AddReference("./assets/gripper/cell_jaw.usda")
    for prim in Usd.PrimRange(geo.GetPrim()):
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    joint = UsdPhysics.PrismaticJoint.Define(stage,ROBOT+"/"+label+"Slide")
    joint_frames(joint,housing,jaw,(JAW_CENTER_X,0,0),Rotation.identity())
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(-.055 if sign<0 else 0)
    joint.CreateUpperLimitAttr(0 if sign<0 else .055)
    drive(joint,"linear",sign*half_gap,35000,120,80)
    joint.GetPrim().AddAppliedSchema("PhysicsJointStateAPI:linear")
    joint.GetPrim().CreateAttribute("state:linear:physics:position",Sdf.ValueTypeNames.Float).Set(sign*half_gap)

add_tip_variants(stage, ROBOT, ("LeftJaw", "RightJaw"), "./assets/gripper/tips.usdc", physics=True)

calibration = load_calibration("wrist_camera_calibration.json")
intrinsics = calibration["intrinsics"]
width, height = calibration["image_size"]
fx, fy = intrinsics["K"][0][0], intrinsics["K"][1][1]
cx, cy = intrinsics["K"][0][2], intrinsics["K"][1][2]

# The cell TCP has the flange axes and is 172 mm along flange +Z.
tool_from_camera = calibration["tool_from_camera"]
wrist_rotation = (tool_frame.inv()
                  * Rotation.from_quat(tool_from_camera["quaternion_xyzw"])
                  * opencv_from_usd)
wrist_eye = tool_frame.inv().apply(
    np.array(tool_from_camera["translation"]) + [0, 0, .172] - housing_offset)
wrist_head = wrist_eye - wrist_rotation.apply([0, 0, -.002])
wrist = camera_head(housing+"/WristCamera", wrist_head, wrist_rotation, .032, 11)
wrist.GetClippingRangeAttr().Set(Gf.Vec2f(.01, 20))
set_camera_aperture(wrist, calibration)

# Author the Isaac Sim lens schema with standard OpenUSD.
wrist_prim = wrist.GetPrim()
wrist_prim.AddAppliedSchema("OmniLensDistortionOpenCvFisheyeAPI")
lens = "omni:lensdistortion"
wrist_prim.CreateAttribute(lens+":model", Sdf.ValueTypeNames.Token, custom=False).Set("opencvFisheye")
lens += ":opencvFisheye:"
wrist_prim.CreateAttribute(lens+"imageSize", Sdf.ValueTypeNames.Int2, custom=False).Set(Gf.Vec2i(width, height))
for name, value in zip(("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"),
                       (fx, fy, cx, cy, *intrinsics["D"])):
    wrist_prim.CreateAttribute(lens+name, Sdf.ValueTypeNames.Float, custom=False).Set(value)

bracket_start = np.array([wrist_head[0], -.023, .036])
bracket_end = wrist_head + wrist_rotation.apply([0, 0, .025])
bracket_axis = bracket_end - bracket_start
bracket_direction = bracket_axis / np.linalg.norm(bracket_axis)
bracket_cross = np.cross([0, 1, 0], bracket_direction)
bracket_rotation = Rotation.from_rotvec(
    bracket_cross / np.linalg.norm(bracket_cross) * np.arccos(bracket_direction[1]))
box(housing+"/WristBracket", (bracket_start+bracket_end)/2,
    (.024, np.linalg.norm(bracket_axis), .009), "Dark", rotation=bracket_rotation)
# Route the visible harness on individual links so each section follows its link.
for link,points in [
    ("Base",[(.54,.15,.04),(.55,.14,.16),(.54,.13,.21)]),
    ("Link1",[(.54,.13,.21),(.55,.13,.29),(.56,.14,.36),(.55,.14,.40)]),
    ("Link2",[(.55,.14,.40),(.52,.13,.46),(.45,.11,.58),(.37,.08,.70),(.34,.08,.735)]),
    ("Link3",[(.34,.08,.735),(.31,.085,.745),(.28,.07,.735),(.23,.05,.70)]),
    ("Link4",[(.23,.05,.70),(.18,.022,.67),(.095,-.004,.62),(.02,-.038,.57),(-.035,-.054,.54)]),
    ("Link5",[(-.035,-.054,.54),(-.047,-.053,.52),(-.053,-.048,.48),(-.045,-.052,.45)]),
    ("Link6",[(-.045,-.052,.45),(-.04,-.048,.435),(-.045,-.05,.426)]),
]:
    path = arm_path+"/"+("world" if link=="Base" else link.lower())
    local = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0).GetInverse()
    lead(path+"/Harness",[local.Transform(Gf.Vec3d(*(bench_origin+quarter_turn.apply(p)))) for p in points],.0045)
lead(housing+"/CameraLead",[(.010,-.028,.093),(.024,-.056,.091), bracket_end],.0035)
# Inspect the contact faces from the side of the open jaws.
jaw_eye = housing_point + housing_rot.apply([.064,-.18,-.116])
jaw_target = housing_point + housing_rot.apply([0,0,-.041])
camera(CELL+"/JawView", jaw_eye, aim(jaw_eye, jaw_target), 29)
eye = (1.65,.85,1.56)
target = (-.07,-.18,.16)
camera(CELL+"/CellView",eye,aim(eye,target),25)
stage.GetRootLayer().customLayerData = {"cameraSettings":{
    "Perspective":{"position":Gf.Vec3d(*eye),"target":Gf.Vec3d(*target)},
    "boundCamera":CELL+"/CellView"}}
# Set explicit contact distances for the gripper, mounts, and robot as well.
from cable_physics import physx
for prim in stage.Traverse():
    # Each removable tip carries its contact distances inside its variant.
    if prim.GetName() == "InstalledTip":
        continue
    if prim.HasAPI(UsdPhysics.CollisionAPI) and str(prim.GetPath()).startswith(CELL+"/"):
        physx(prim, "PhysxCollisionAPI", "physxCollision", [
            ("contactOffset", Sdf.ValueTypeNames.Float, .00005),
            ("restOffset", Sdf.ValueTypeNames.Float, 0.0),
        ])
stage.GetRootLayer().Save()
