"""Convert binary STL fixtures (mm) to USD meshes in metres for DOPER distractors."""
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, Vt


def convert(source: Path, target: Path) -> None:
    tri = np.frombuffer(source.read_bytes(), offset=84,
                        dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    vertices, faces = np.unique(tri["v"].reshape(-1, 3), axis=0, return_inverse=True)
    stage = Usd.Stage.CreateNew(str(target))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/" + source.stem.replace("-", "_"))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((vertices * 1e-3).astype("f4")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype("i4")))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri), 3, "i4")))
    stage.SetDefaultPrim(mesh.GetPrim())
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        src = Path(name)
        convert(src, out / (src.stem + ".usda"))
