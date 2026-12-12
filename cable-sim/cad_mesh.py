"""Read the STL fixtures and the active scene of each supplied GLB file."""
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade, Vt
from scipy.spatial.transform import Rotation


def mesh(stage, path, vertices, faces, material):
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreateSubdivisionSchemeAttr("none")
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype="f4")))
    faces = np.ascontiguousarray(faces.reshape(-1), dtype="i4")
    shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces))
    shape.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces)//3, 3, dtype="i4")))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    return shape


def stl(stage, path, source, material):
    triangles = np.frombuffer(source.read_bytes(), offset=84,
                              dtype=[("normal","<f4",3),("vertices","<f4",(3,3)),("attribute","<u2")])
    vertices, faces = np.unique(triangles["vertices"].reshape(-1,3), axis=0, return_inverse=True)
    return mesh(stage, path, vertices, faces, material)


def glb(stage, parent, source):
    data = source.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20+length])
    binary = memoryview(data)[28+length:]
    folder = Path(stage.GetRootLayer().realPath).parent

    def buffer(index):
        view = doc["bufferViews"][index]
        start = view.get("byteOffset", 0)
        return binary[start:start+view["byteLength"]]

    def array(index):
        acc = doc["accessors"][index]
        width = {"SCALAR":1, "VEC2":2, "VEC3":3}[acc["type"]]
        dtype = {5121:"u1", 5123:"<u2", 5125:"<u4", 5126:"<f4"}[acc["componentType"]]
        return np.frombuffer(buffer(acc["bufferView"]), dtype, count=acc["count"]*width,
                             offset=acc.get("byteOffset",0)).reshape(-1,width)

    materials = {}
    def get_material(index):
        if index in materials:
            return materials[index]
        pbr = doc["materials"][index].get("pbrMetallicRoughness", {})
        path = f"/World/Looks/{source.stem}_{index}"
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path+"/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        factor = pbr.get("baseColorFactor", [1,1,1,1])
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        diffuse.Set(tuple(factor[:3]))
        if "baseColorTexture" in pbr:
            texture = doc["textures"][pbr["baseColorTexture"]["index"]]
            im = doc["images"][texture["source"]]
            image_file = Path("textures") / f"{source.stem}_{texture['source']}.jpg"
            (folder/image_file).parent.mkdir(exist_ok=True)
            image = Image.open(io.BytesIO(buffer(im["bufferView"]))).convert("RGB")
            image.thumbnail((2048,2048))
            image.save(folder/image_file, quality=94)
            uv = UsdShade.Shader.Define(stage,path+"/UV")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname",Sdf.ValueTypeNames.String).Set("st")
            tex = UsdShade.Shader.Define(stage,path+"/Color")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(str(image_file))
            tex.CreateInput("sourceColorSpace",Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),"result")
            diffuse.ConnectToSource(tex.ConnectableAPI(),"rgb")
        shader.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(pbr.get("roughnessFactor",.52))
        shader.CreateInput("metallic",Sdf.ValueTypeNames.Float).Set(pbr.get("metallicFactor",.18))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
        materials[index] = mat
        return mat

    for idx in doc["scenes"][doc.get("scene",0)]["nodes"]:
        node = doc["nodes"][idx]
        rotation = Rotation.from_quat(node.get("rotation",[0,0,0,1]))
        for j, prim in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
            attrs = prim["attributes"]
            vertices = rotation.apply(array(attrs["POSITION"])*node.get("scale",1))
            vertices = 1000*(vertices+node.get("translation",0))
            shape = mesh(stage,parent.AppendChild(f"Part{idx}_{j}"),vertices,
                         array(prim["indices"]),get_material(prim["material"]))
            normals = rotation.apply(array(attrs["NORMAL"])/node.get("scale",1))
            normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f4")))
            shape.SetNormalsInterpolation("vertex")
            if "TEXCOORD_0" in attrs:
                uv = array(attrs["TEXCOORD_0"]).copy()
                uv[:,1] = 1-uv[:,1]
                channel = UsdGeom.PrimvarsAPI(shape).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,"vertex")
                channel.Set(Vt.Vec2fArray.FromNumpy(uv))
