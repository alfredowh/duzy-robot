"""Export the SFP plug mesh of Michal's cable_station.usdc in the plug's own frame (metres, the frame of his `Geometry` prim) as an OBJ for M3T,
plus the Grip frame (his grasp frame) in that frame. Needs pxr (usd-core). The plug CAD is Michal's/the organisers'; nothing is copied into git.
    python export_plug_mesh.py <cable_station.usdc> <out dir> [SFP|SC]
Writes <out>/<name>.obj and <out>/<name>_frames.json {"T_holder_model" (the plug in its clamp, Michal's CAD), "T_model_grip", "T_model_tip": 4x4, "bbox_mm"}."""
import json
import pathlib
import sys

import numpy as np
from pxr import Usd, UsdGeom

usd, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
part = sys.argv[3] if len(sys.argv) > 3 else "SFP"
base = "/World/Station/Baseplate/"
body = base + "Parked" + part
model = body + "/Geometry" + ("/SC_plug_connector" if part == "SC" else "")
st = Usd.Stage.Open(str(usd))


def world(path, scale=False):
    x = UsdGeom.Xformable(st.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
    return np.array(x if scale else x.RemoveScaleShear()).T


M = world(model)
Mi = np.linalg.inv(M)
verts, faces, off = [], [], 0
for p in Usd.PrimRange(st.GetPrimAtPath(model)):
    if p.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(p)
        pts = np.array(m.GetPointsAttr().Get(), float)
        w = (world(str(p.GetPath()), scale=True) @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
        loc = (Mi @ np.c_[w, np.ones(len(w))].T).T[:, :3]
        cnt = np.array(m.GetFaceVertexCountsAttr().Get())
        idx = np.array(m.GetFaceVertexIndicesAttr().Get())
        k = 0
        for c in cnt:
            f = idx[k:k + c]
            for j in range(1, c - 1):
                faces.append([f[0] + off, f[j] + off, f[j + 1] + off])
            k += c
        verts.append(loc)
        off += len(loc)
V = np.vstack(verts)
out.mkdir(parents=True, exist_ok=True)
name = f"{part.lower()}_plug"
with open(out / f"{name}.obj", "w") as fh:
    for v in V:
        fh.write("v %.7f %.7f %.7f\n" % tuple(v))
    for f in faces:
        fh.write("f %d %d %d\n" % (f[0] + 1, f[1] + 1, f[2] + 1))
holder = base + part + "Park"
frames = {"T_holder_model": (np.linalg.inv(world(holder)) @ M).tolist(), "holder_height_m": float(world(holder)[2, 3]),
          "T_model_grip": (Mi @ world(model + "/Grip")).tolist(), "T_model_tip": (Mi @ world(model + "/Tip")).tolist() if st.GetPrimAtPath(model + "/Tip") else None,
          "bbox_mm": [(V.min(0) * 1000).round(2).tolist(), (V.max(0) * 1000).round(2).tolist()], "n_vertices": len(V), "n_faces": len(faces)}
(out / f"{name}_frames.json").write_text(json.dumps(frames, indent=1))
print(name, "vertices", len(V), "faces", len(faces), "bbox mm", frames["bbox_mm"])
print("T_model_grip translation mm", (np.array(frames["T_model_grip"])[:3, 3] * 1000).round(2))
