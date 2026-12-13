"""Export recorded cam1 observations and local CAD meshes for MegaPose RGB."""
from pathlib import Path
import argparse
import json
import sys

import cv2
import numpy as np
from pxr import Usd, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
sys.path.insert(0, str(SIM))
from grasp import grasp_axes

BASE = "/World/Station/Baseplate/"
RUNS = {"base": "insertion_clearance", "offset": "servo_offset_final"}
MODELS = {"SFP": "ParkedSFP/Geometry", "SC": "ParkedSC/Geometry/SC_plug_connector"}
# Hand annotations in the original cam1 images, xyxy, plug then holder.
BOXES = {
    ("base", "SFP"): [(1389, 274, 1465, 499), (1347, 447, 1455, 598)],
    ("base", "SC"): [(1040, 218, 1095, 415), (1014, 360, 1114, 478)],
    ("offset", "SFP"): [(1315, 214, 1382, 448), (1284, 385, 1387, 535)],
    ("offset", "SC"): [(970, 199, 1019, 392), (945, 332, 1045, 461)],
}
X, Y, W, H = 800, 80, 800, 600


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def world(prim, rigid=True):
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    return np.array(xf.RemoveScaleShear() if rigid else xf).T


def boot(prim):
    """Triangulate the two Y-axis SFP boot cylinders."""
    cylinder = UsdGeom.Cylinder(prim)
    assert cylinder.GetAxisAttr().Get() == "Y"
    radius = cylinder.GetRadiusAttr().Get()
    h = cylinder.GetHeightAttr().Get()/2
    i = np.arange(24)
    j = (i+1) % 24
    angle = 2*np.pi*i/24
    ring = np.c_[radius*np.cos(angle), np.full(24, h), -radius*np.sin(angle)]
    points = np.vstack([ring, ring*[1, -1, 1], [0, h, 0], [0, -h, 0]])
    faces = np.vstack([np.c_[i, i+24, j], np.c_[j, i+24, j+24],
                       np.c_[i*0+48, i, j], np.c_[i*0+49, j+24, i+24]])
    return points, faces


def colours(prim, count):
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPrim()
    tex = mat.GetChild("Color")
    if tex:
        image = cv2.imread(str(SIM / tex.GetAttribute("inputs:file").Get().path))
        uv = np.array(prim.GetAttribute("primvars:st").Get())
        ij = np.rint(np.clip(uv, 0, 1)*(np.array(image.shape[1::-1])-1)).astype(int)
        return image[-1-ij[:, 1], ij[:, 0], ::-1]
    rgb = np.sqrt(mat.GetChild("Surface").GetAttribute("inputs:diffuseColor").Get())*255
    return np.tile(rgb.astype(np.uint8), (count, 1))


def export_mesh(root, file):
    """Use one binary PLY in mm, with the origin at its bounding box centre."""
    points, triangles, rgb = [], [], []
    local = np.linalg.inv(world(root))
    n = 0
    for p in Usd.PrimRange(root):
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            v = np.array(m.GetPointsAttr().Get())
            assert np.all(np.array(m.GetFaceVertexCountsAttr().Get()) == 3)
            f = np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        elif p.IsA(UsdGeom.Cylinder):
            v, f = boot(p)
        else:
            continue
        if UsdGeom.Imageable(p).ComputeVisibility() == "invisible":
            continue
        xf = local @ world(p, rigid=False)
        points.append(v @ xf[:3, :3].T + xf[:3, 3])
        triangles.append(f+n)
        rgb.append(colours(p, len(v)))
        n += len(v)
    xyz = np.vstack(points)
    centre = (xyz.min(0) + xyz.max(0))/2
    xyz -= centre
    vertices = np.empty(n, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    vertices["xyz"], vertices["rgb"] = xyz*1000, np.vstack(rgb)
    indices = np.vstack(triangles)
    assert 0 <= indices.min() and indices.max() < n
    faces = np.empty(len(indices), dtype=[("n", "u1"), ("idx", "<i4", 3)])
    faces["n"], faces["idx"] = 3, indices
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("wb") as stream:
        stream.write(f"""ply
format binary_little_endian 1.0
element vertex {n}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
element face {len(faces)}
property list uchar int vertex_indices
end_header
""".encode())
        vertices.tofile(stream)
        faces.tofile(stream)
    model_from_mesh = np.eye(4)
    model_from_mesh[:3, 3] = centre
    return model_from_mesh, xyz


def projection(run, label):
    # Recover the exact intrinsics and extrinsics used when the PNG was saved.
    P = np.array(json.loads((run/f"{label}.json").read_text())["projection"])
    K, R, c = cv2.decomposeProjectionMatrix(P)[:3]
    K /= K[2, 2]
    camera = np.eye(4)
    camera[:3, :3] = R
    camera[:3, 3] = -R @ (c[:3, 0]/c[3, 0])
    np.testing.assert_allclose(K @ camera[:3], P, atol=1e-5)
    K[:2, 2] -= (X, Y)
    return K, camera


def reference(motion, label, model, holder):
    """Read the pre-approach sample for evaluation only."""
    index = next(int(i)-1 for i, phase in motion["events"] if phase == label+" / RGB approach")
    assert index >= 0
    body = model.GetStage().GetPrimAtPath(BASE+"Parked"+label)
    assert UsdGeom.Xformable(body).GetResetXformStack()
    slot = list(motion["paths"]).index(str(body.GetPath()))
    measured = motion["poses"][index, slot].T
    plug = measured @ np.linalg.inv(world(body)) @ world(model)
    dx, dy, yaw = motion["board"]
    board = np.eye(4)
    board[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    board[:2, 3] = np.array([dx, dy])/1000
    return index, (plug, board @ world(holder))


def prepare(out, blur):
    stage = Usd.Stage.Open(str(SIM/"cable_station.usdc"))
    summary, tiles = {}, []
    for case, folder in RUNS.items():
        run = SIM/"checks"/folder
        with np.load(run/"motion.npz") as motion:
            for label, path in MODELS.items():
                model = stage.GetPrimAtPath(BASE+path)
                holder = stage.GetPrimAtPath(BASE+label+"Park")
                K, camera = projection(run, label)
                image = cv2.imread(str(run/f"{label}.png"))
                assert image.shape == (1200, 1920, 3)
                crop = image[Y:Y+H, X:X+W].copy()
                if blur:
                    crop = cv2.GaussianBlur(crop, (0, 0), blur)
                tile = crop.copy()
                index, truth = reference(motion, label, model, holder)
                grip = np.linalg.inv(world(model)) @ world(model.GetChild("Grip"))
                grip[:3, :3] = grasp_axes(label)
                for i, (kind, prim) in enumerate(zip(("plug", "holder"), (model, holder))):
                    name = f"{case}-{label.lower()}-{kind}"
                    obj = label.lower()+"-"+kind
                    example = out/"examples"/name
                    box = np.array(BOXES[case, label][i]) - [X, Y, X, Y]
                    centre, points = export_mesh(prim, example/"meshes"/obj/"model.ply")
                    save(example/"camera_data.json", {"K": K.tolist(), "resolution": [H, W]})
                    save(example/"inputs/object_data.json", [{"label": obj, "bbox_modal": box.tolist()}])
                    if not cv2.imwrite(str(example/"image_rgb.png"), crop):
                        raise OSError(example)
                    # Reference geometry is separate from all MegaPose inputs.
                    T = camera @ truth[i] @ centre
                    uvz = (points @ T[:3, :3].T + T[:3, 3]) @ K.T
                    uv = uvz[:, :2]/uvz[:, 2:]
                    assert uvz[:, 2].min() > 0 and np.all(uv >= 0) and np.all(uv < [W, H])
                    mesh_box = np.r_[uv.min(0), uv.max(0)]
                    summary[name] = dict(label=obj, frame=index, run=folder, blur_sigma=blur,
                        world_from_camera=np.linalg.inv(camera).tolist(),
                        model_from_mesh=centre.tolist(), world_from_model=truth[i].tolist(),
                        model_from_grip=grip.tolist() if i == 0 else None,
                        size_mm=(1000*np.ptp(points, axis=0)).round(2).tolist())
                    print(name, "manual", box, "projected", np.rint(mesh_box).astype(int))
                    cv2.rectangle(tile, box[:2], box[2:], (255, 170, 55) if i else (60, 230, 80), 2)
                cv2.putText(tile, f"{case} / {label}", (15, 34), cv2.FONT_HERSHEY_SIMPLEX,
                            .8, (35, 40, 50), 2, cv2.LINE_AA)
                tiles.append(tile)
    save(out/"reference.json", summary)
    preview = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    if not cv2.imwrite(str(out/"boxes.jpg"), preview):
        raise OSError(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"data")
    parser.add_argument("--blur", type=float, default=0.)
    args = parser.parse_args()
    prepare(args.out, args.blur)
