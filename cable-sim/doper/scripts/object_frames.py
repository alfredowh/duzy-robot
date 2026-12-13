"""Find and check the transform from each DOPER object frame to its USD model frame.

The DOPER object frame is the AABB-centred frame of the Blender glTF import.
The USD model frame is the frame that grasp.py and parked_pose.py use:
  SFP: /World/Station/Baseplate/ParkedSFP/Geometry
  SC:  /World/Station/Baseplate/ParkedSC/Geometry/SC_plug_connector
The script tests the candidate axis conversions, keeps the one with the smallest
chamfer residual, and writes work/objects/<label>/usd_frame.json. It also writes
the Grip and Tip frames in the DOPER object frame.
"""
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DOPER = Path(__file__).resolve().parents[1]
SIM = DOPER.parent
BASE = "/World/Station/Baseplate/"
MODELS = {"sfp": BASE + "ParkedSFP/Geometry",
          "sc": BASE + "ParkedSC/Geometry/SC_plug_connector"}
MESH_ROOTS = {"sfp": BASE + "ParkedSFP/Geometry/SFP_module_connector",
              "sc": BASE + "ParkedSC/Geometry/SC_plug_connector"}


def world(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T


def rigid(T):
    """Remove the stage scale (mm to m) and keep a rigid transform in metres."""
    out = np.eye(4)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    out[:3, :3] = U @ Vt
    out[:3, 3] = T[:3, 3]
    return out


def usd_points(stage, label):
    M = rigid(world(stage.GetPrimAtPath(MODELS[label])))
    Minv = np.linalg.inv(M)
    pts = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(MESH_ROOTS[label])):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
            continue
        p = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
        W = world(prim)
        pw = p @ W[:3, :3].T + W[:3, 3]
        pts.append(pw @ Minv[:3, :3].T + Minv[:3, 3])
    frames = {}
    holder = rigid(world(stage.GetPrimAtPath(BASE + label.upper() + "Park")))
    frames["mount"] = np.linalg.inv(holder) @ M
    for name in ("Grip", "Tip"):
        prim = stage.GetPrimAtPath(MODELS[label] + "/" + name)
        frames[name] = Minv @ rigid(world(prim))
    return np.vstack(pts), frames


def stl_points(path):
    tri = np.frombuffer(Path(path).read_bytes(), offset=84,
                        dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.unique(tri["v"].reshape(-1, 3).astype(float), axis=0)


def candidates():
    # All 24 axis-aligned rotations.
    seen = []
    for R in Rotation.create_group("O").as_matrix():
        seen.append(np.rint(R))
    return seen


def main():
    stage = Usd.Stage.Open(str(SIM / "cable_station.usdc"))
    for label in ("sfp", "sc"):
        obj = DOPER / "work/objects" / label
        P_usd, frames = usd_points(stage, label)
        P_doper = stl_points(obj / "centered.stl")
        tree = cKDTree(P_usd)
        best = None
        for R in candidates():
            q = P_doper @ R.T
            # Fit the translation from the AABB centres, then refine with ICP-style means.
            t = (P_usd.min(0) + P_usd.max(0)) / 2 - (q.min(0) + q.max(0)) / 2
            for _ in range(5):
                d, i = tree.query(q + t)
                t += np.median(P_usd[i] - (q + t), axis=0)
            d, _ = tree.query(q + t)
            score = float(np.sqrt(np.mean(d ** 2)))
            if best is None or score < best[0]:
                best = (score, R, t)
        score, R, t = best
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        Tinv = np.linalg.inv(T)
        result = {
            "label": label,
            "usd_model_prim": MODELS[label],
            "usd_model_from_doper": T.tolist(),
            "doper_from_usd_model": Tinv.tolist(),
            "chamfer_rms_m": score,
            "grip_in_usd_model": frames["Grip"].tolist(),
            "tip_in_usd_model": frames["Tip"].tolist(),
            "holder_from_usd_model": frames["mount"].tolist(),
            "usd_holder_prim": BASE + label.upper() + "Park",
            "grip_in_doper": (Tinv @ frames["Grip"]).tolist(),
            "tip_in_doper": (Tinv @ frames["Tip"]).tolist(),
            "points_usd": len(P_usd), "points_doper": len(P_doper),
        }
        (obj / "usd_frame.json").write_text(json.dumps(result, indent=2))
        print(f"{label}: chamfer RMS {score*1e3:.3f} mm, R=\n{R}\n t={t*1e3} mm")
        if score > 2e-4:
            sys.exit(f"{label}: frame residual too large")


if __name__ == "__main__":
    main()
