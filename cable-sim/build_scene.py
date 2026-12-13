"""Build the parked cable station. All part dimensions below are in millimetres."""
import math
import numpy as np
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from cad_mesh import glb, mesh, stl
from cable_physics import contact_settings, moving_plug, strand

ROOT = Path(__file__).resolve().parent
stage = Usd.Stage.CreateNew(str(ROOT / "cable_station.usdc"))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1)
world = UsdGeom.Xform.Define(stage, "/World")
stage.SetDefaultPrim(world.GetPrim())
station = UsdGeom.Xform.Define(stage, "/World/Station")
station.AddScaleOp().Set((.001, .001, .001))
materials = {}


def material(name, color, metallic=0, roughness=.55):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    for key, typ, val in [("diffuseColor", Sdf.ValueTypeNames.Color3f, color),
                          ("metallic", Sdf.ValueTypeNames.Float, metallic),
                          ("roughness", Sdf.ValueTypeNames.Float, roughness)]:
        shader.CreateInput(key, typ).Set(val)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    materials[name] = (mat, color)


material("Plate", (.019, .018, .020), roughness=.42)
material("Table", (.76, .74, .69), roughness=.37)
material("Grey", (.145, .15, .175), roughness=.68)
material("Ivory", (.86, .73, .48))
material("Red", (.50, .009, .008))
material("Black", (.014, .014, .015))
material("Fibre", (.89, .115, .018), roughness=.33)


def group(name, pos=(0, 0, 0)):
    part = UsdGeom.Xform.Define(stage, "/World/Station/" + name)
    part.AddTranslateOp().Set(pos)
    return part.GetPath()


def finish(shape, pos, mat, collision):
    shape.AddTranslateOp().Set(pos)
    surface, color = materials[mat]
    shape.CreateDisplayColorAttr([color])
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(surface)
    if collision:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def box(parent, name, pos, size, mat, collision=True):
    shape = UsdGeom.Cube.Define(stage, parent.AppendChild(name.replace("-","_")))
    shape.CreateSizeAttr(1)
    finish(shape, pos, mat, collision).AddScaleOp().Set(size)


sources = {p.stem: p for p in (ROOT / "Challenge_2_Cable_insertion").rglob("*.stl")}
board = group("Baseplate",(-106.25,-125,0))
box(station.GetPath(),"Table",(0,0,-14),(1100,1100,28),"Table")


def part(parent, name, pos, angles=(0,0,0)):
    item = UsdGeom.Xform.Define(stage,parent.AppendChild(name.replace("-","_")))
    item.AddTranslateOp().Set(pos)
    item.AddRotateXYZOp().Set(angles)
    return item.GetPath()


def fixture(parent, model, pos=(0,0,0), angles=(0,0,0), color="Grey"):
    shape = stl(stage,part(parent,model,pos,angles).AppendChild("Mesh"),sources[model],materials[color][0])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def component(parent, model, pos, angles, moving=False):
    mount = part(parent,model,pos,angles)
    glb(stage,mount,sources[model].with_suffix(".glb"))
    for child in stage.GetPrimAtPath(mount).GetChildren():
        UsdPhysics.CollisionAPI.Apply(child)
        if moving:
            UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr("convexHull")


plate = fixture(board,"taskboard_3-rail_version",color="Plate")
# A patch from the board photo controls the spread of reflections on the black plate.
points = np.asarray(plate.GetPointsAttr().Get())
uv = UsdGeom.PrimvarsAPI(plate).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(points[:, :2] / [48,72], dtype="f4")))
plate_path = materials["Plate"][0].GetPath()
reader = UsdShade.Shader.Define(stage, plate_path.AppendChild("UV"))
reader.CreateIdAttr("UsdPrimvarReader_float2")
reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
finish_map = UsdShade.Shader.Define(stage, plate_path.AppendChild("Finish"))
finish_map.CreateIdAttr("UsdUVTexture")
finish_map.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("textures/plate_finish.png")
finish_map.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
finish_map.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
finish_map.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
finish_map.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),"result")
finish_map.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((.44,.44,.44,1))
finish_map.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((.18,.18,.18,0))
surface = UsdShade.Shader.Get(stage, plate_path.AppendChild("Surface"))
surface.GetInput("roughness").ConnectToSource(finish_map.ConnectableAPI(),"r")
# Reinforced tape crosses the plate edge and lies flat on the table.
material("TapeFibre", (.49, .47, .43), roughness=.39)
for index, (x, edge, run, tail) in enumerate([(25,0,38,33), (110,0,28,40),
                                              (103,250,42,36), (185,250,24,28)]):
    inward = 1 if edge == 0 else -1
    vertices, faces = [], []
    for fibre in range(15):
        offset = x + fibre * .92
        base = len(vertices)
        for along, height in [(run,12.12), (.2,12.12), (-.8,.4), (-tail,.15)]:
            center = offset + .024*along
            vertices.extend([(center+dx,edge+inward*along,height) for dx in (-.13,.13)])
        for k in (0,2,4):
            faces.extend([(base+k,base+k+1,base+k+3),(base+k,base+k+3,base+k+2)])
    ribbon = mesh(stage,board.AppendChild(f"Tape{index}"),np.array(vertices),
                  np.array(faces)[:, ::-1] if inward == 1 else np.array(faces),
                  materials["TapeFibre"][0])
    ribbon.CreateDoubleSidedAttr(True)
card = part(board,"PortA_NIC",(60,185,0))
fixture(card,"card_holder_part1_base",(0,0,4))
fixture(card,"card_holder_part2_card_clamp",(0,0,16))
# The metal bracket is at the negative Y end of the source model.
component(card,"NIC_card",(1,0,104),(-90,0,-90))

port = part(board,"PortB_SC",(150,250-70,12))
# The active GLB scene includes the two clamps and four fasteners.
component(port,"SC_port",(0,0,4.5),(90,0,0))

# Use fixed guide walls in the blue adapter. The teeth in the visual CAD flex in service.
stage.GetPrimAtPath(port.AppendPath("SC_port/Part11_0")).RemoveAPI(UsdPhysics.CollisionAPI)
def sc_guide(name, center, size):
    wall = UsdGeom.Cube.Define(stage,port.AppendChild(name))
    wall.CreateSizeAttr(1)
    wall.AddTranslateOp().Set(center)
    wall.AddScaleOp().Set(size)
    wall.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())


# Two 9.4 by 7.7 mm openings on 12.7 mm centres. Keep the centre divider solid.
for side in [-1,1]:
    sc_guide(f"EndWall{int(side>0)}",(side*14.15,0,10.22),(6.2,9.25,16))
    sc_guide(f"SideWall{int(side>0)}",(0,side*4.24,10.22),(22.1,.78,16))
sc_guide("Divider",(0,0,10.22),(3.3,7.7,16))
sc_guide("Seat",(0,0,2.1),(34.5,9.25,1.0))
# Keep a bore through each alignment sleeve. Both moving ferrules have a 1.25 mm radius.
for idx, x in enumerate([-6.35,6.35]):
    for n in range(16):
        angle = n*2*math.pi/16
        shape_name = f"Sleeve{idx}Facet{n}"
        sc_guide(shape_name,(x+1.91*math.cos(angle),1.91*math.sin(angle),7.2),(.66,.79,8.8))
        shape = UsdGeom.Xformable(stage.GetPrimAtPath(port.AppendChild(shape_name)))
        ops = shape.GetOrderedXformOps()
        turn = shape.AddRotateZOp()
        turn.Set(math.degrees(angle))
        shape.SetXformOpOrder([ops[0],turn,ops[1]])

for label,x,y,yaw,offset in [
        ("SFP",62,72.5, -90,16.5),("SC",172,27.5,-90,14)]:
    park = part(board,label+"Park",(x,y,12))
    fixture(park,"cable_end_holder_part1_base",(0,-17.5,0),(0,0,90))
    fixture(park,f"cable_end_holder_part2_{label}_end_clamp",
            (0,offset if yaw==-90 else -offset,5),(0,0,yaw))

# The opening in each parking clamp is at 45 degrees.
sfp = part(board,"ParkedSFP",(62,56,48),(45,0,180))
sfp_geo = moving_plug(stage, sfp, .018)
glb(stage, part(sfp_geo,"SFP_module_connector",(0,0,0)), sources["SFP_module_connector"].with_suffix(".glb"))
# Keep the latch outside the narrow body that slides into the SFP socket.
for name, center, size in [
        ("Shell", (0,-2,0), (13.3,43,7.85)),
        ("Latch", (0,26,0), (14.7,13,11.8))]:
    proxy = UsdGeom.Cube.Define(stage, sfp_geo.AppendChild(name+"Collision"))
    proxy.CreateSizeAttr(1)
    proxy.AddTranslateOp().Set(center)
    proxy.AddScaleOp().Set(size)
    proxy.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(proxy.GetPrim())

sc = part(board,"ParkedSC",(172,22,35))
# Local +X points into the clamp. Local Y is across the two ferrules.
sc_geo = moving_plug(stage, sc, .009)
component(sc_geo,"SC_plug_connector",(0,0,0),(90,45,90), moving=True)

# The two flexible boots have different colours on the real cable.
sc_model = sc_geo.AppendChild("SC_plug_connector")
# The ferrules enter the adapter sleeves. Each SC nose surrounds one sleeve.
for index in range(7,13):
    mesh = stage.GetPrimAtPath(sc_model.AppendChild(f"Part{index}_0"))
    mesh.RemoveAPI(UsdPhysics.CollisionAPI)
    mesh.RemoveAPI(UsdPhysics.MeshCollisionAPI)
for k, y in enumerate([-6.35,6.35]):
    for side in (-1,1):
        for wall, center, size in [
                ("Side",(2.55,y+side*4.12,0),(13.7,.65,7.15)),
                ("Face",(2.55,y,side*3.30),(13.7,7.60,.55))]:
            path = sc_model.AppendChild(f"Nose{k}{wall}{int(side>0)}")
            proxy = UsdGeom.Cube.Define(stage,path)
            proxy.CreateSizeAttr(1)
            proxy.AddTranslateOp().Set(center)
            proxy.AddScaleOp().Set(size)
            proxy.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(proxy.GetPrim())

# These frames come from the CAD cross sections. Z points out of each socket.
part(card,"SFPSocketMouth",(6.8,-12.95,181.2),(0,.774,0))
part(port,"SCSocketMouth",(0,0,18.22))
part(sfp_geo,"Tip",(0,-23.5,0))
part(sfp_geo,"Grip",(0,25,0))
part(sc_model,"Tip",(11.65,0,0))
part(sc_model,"Grip",(-12,0,0))

for index, color in [(1,"Black"),(4,"Red")]:
    boot_prim = stage.GetPrimAtPath(sc_model.AppendChild(f"Part{index}_0"))
    UsdShade.MaterialBindingAPI(boot_prim).Bind(materials[color][0])


def tip(path,local):
    matrix = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
    return tuple(1000*v for v in matrix.Transform(Gf.Vec3d(*local)))


cables = group("Cable")
strand_paths = []
for i,sign in enumerate([-1,1]):
    end = tip(sc_geo.AppendChild("SC_plug_connector"),(-45.5,sign*6.2,0))
    # Add the LC boots that protrude from the supplied SFP module.
    boot = UsdGeom.Cylinder.Define(stage,sfp_geo.AppendChild(f"Boot{i}"))
    boot.CreateAxisAttr("Y")
    boot.CreateRadiusAttr(2.4)
    boot.CreateHeightAttr(19)
    finish(boot,(sign*3.1,41.5,0),"Ivory",True)
    start = tip(sfp_geo,(sign*3.1,51,0))
    strand_paths.append([start,(start[0],start[1]-16,start[2]-4),
        (-53-sign*2,-167,10),(-61-sign*1.1,-194,2),
        (-75-sign*1.1,-248,2),
        (-71-sign*1.1,-324,2),(-23,-359-sign*1.1,2),
        (48+sign*1.1,-333,2),(60+sign*1.1,-263,2),
        (42+sign*1.1,-212,2),(32+sign*1.1,-183,8),(end[0],end[1]-15,end[2]-5),end])
strand(stage, cables, strand_paths, sfp, sc, materials["Fibre"][0])

stage.SetStartTimeCode(0)
stage.SetEndTimeCode(600)
contact_settings(stage)
sky = UsdLux.DomeLight.Define(stage,"/World/Fill")
sky.CreateTextureFileAttr("textures/photo_studio_01_1k.hdr")
sky.CreateTextureFormatAttr("latlong")
sky.AddRotateZOp().Set(62)
sky.CreateIntensityAttr(400)
sky.CreateColorAttr((.88, .93, 1.0))
# Large ceiling panels make broad highlights on the metal parts.
for name, xyz, size, angle, intensity, color in [
        ("Key", (-.38,-.32,.90), (.85,.38), (19,-20,8), 5800, (1,.94,.85)),
        ("CeilingFill", (.55,.32,1.15), (.95,.45), (-12,20,-10), 3200, (.94,.97,1))]:
    panel = UsdLux.RectLight.Define(stage, "/World/" + name)
    panel.AddTranslateOp().Set(xyz)
    panel.AddRotateXYZOp().Set(angle)
    panel.CreateWidthAttr(size[0])
    panel.CreateHeightAttr(size[1])
    panel.CreateColorAttr(color)
    panel.CreateIntensityAttr(intensity)
for name,eye,aim in [("Overview",(.29,-.58,.65),(0,-.015,.065)),
                     ("BoardDetail",(.46,-.05,.48),(0,-.005,.053)),
                     ("Overhead",(0,.01,.79),(0,.0101,0))]:
    cam = UsdGeom.Camera.Define(stage,"/World/"+name)
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0,1,0) if name=="Overhead" else Gf.Vec3d(0,0,1))
    cam.AddTransformOp().Set(matrix.GetInverse())
    cam.CreateFocalLengthAttr(32)
    cam.CreateClippingRangeAttr((.005,10))
stage.GetRootLayer().customLayerData = {"cameraSettings": {
    "Perspective": {"position": Gf.Vec3d(.29,-.58,.65), "target": Gf.Vec3d(0,-.015,.065)},
    "boundCamera": "/World/Overview"}}
stage.GetRootLayer().Save()
