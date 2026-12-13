#!/usr/bin/env python3
"""Write a USD layer that puts our real cell 04 into Michal's scene and animates the reference program.

The new layer SUBLAYERS Michal's cable_cell.usda (his files stay untouched; /World/... paths stay the same) and:
  - moves the UF850 base (/World/Cell/UF850/Arm) to OUR fitted base pose in the board frame (cell04_world.yaml),
  - sets the joint drive targets and joint states to OUR real home (reference program key pose 'home'),
  - animates the reference joint trajectory (trajectories/pullplace_ref.json) with time samples on the link
    xforms (Hydra does not animate joint state attributes), the WSG50 housing and both jaws (recorded width),
  - adds markers: key-pose TCPs and the anchor frames (port A/B, holders) under /World/SimWorld.
Time samples are for kinematic playback (scrub the timeline, do not press Play: physics would take over).

    ~/venvs/sim/bin/python code/sim/world/write_usd_layer.py \
        --cell-usda <TASK-realization>/local-only/team-repo/cable-sim/cable_cell.usda \
        [--out code/sim/world/trajectories/pullplace_ref.usda]

The sublayer path is written relative to --out, so the layer works when the cable-sim checkout sits at the same
relative place (TASK-realization/local-only/team-repo/cable-sim); pass --abs-sublayer to write it absolute.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world import World, fk_flange, inv  # noqa: E402

HERE = Path(__file__).resolve().parent
ARM = "/World/Cell/UF850/Arm"
HOUSING = "/World/Cell/UF850/WSG50"
HOUSING_OFFSET = (0.0, 0.0, 0.024 + 0.0725)  # build_cell.py: adapter_length + 0.0725 along the flange z
TOOL_FRAME = R.from_euler("x", 180, degrees=True)


def quatd(rot: R) -> Gf.Quatd:
    x, y, z, w = rot.as_quat()
    return Gf.Quatd(float(w), float(x), float(y), float(z))


def quatf(rot: R) -> Gf.Quatf:
    x, y, z, w = rot.as_quat()
    return Gf.Quatf(float(w), float(x), float(y), float(z))


def joint_chain(stage):
    """[(link path, localPos0, localRot0)] of joint1..6 from the composed stage."""
    out = []
    for i in range(1, 7):
        j = UsdPhysics.RevoluteJoint.Get(stage, f"{ARM}/joints/joint{i}")
        p0 = np.array(j.GetLocalPos0Attr().Get(), float)
        r0 = j.GetLocalRot0Attr().Get()
        im = r0.GetImaginary()
        if np.linalg.norm(np.array(j.GetLocalPos1Attr().Get())) > 1e-9:
            raise SystemExit(f"joint{i}: localPos1 is not zero; the chain walk below assumes it")
        out.append((str(j.GetBody1Rel().GetTargets()[0]), p0, R.from_quat([im[0], im[1], im[2], r0.GetReal()]),
                    str(j.GetAxisAttr().Get())))
    return out


def link_poses(chain, q_rad):
    """Link poses in the Arm prim frame, as build_cell.py does it (angles about each joint's local Z)."""
    point, rot = np.zeros(3), R.identity()
    poses = []
    for (link, p0, r0, axis), qi in zip(chain, q_rad):
        point = point + rot.apply(p0)
        rot = rot * r0 * R.from_euler(axis.lower(), qi)
        poses.append((link, point.copy(), rot))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-usda", required=True, help="Michal's cable_cell.usda (read only)")
    ap.add_argument("--traj", default=str(HERE / "trajectories/pullplace_ref.json"))
    ap.add_argument("--out", default=str(HERE / "trajectories/pullplace_ref.usda"))
    ap.add_argument("--abs-sublayer", action="store_true")
    ap.add_argument("--no-anim", action="store_true", help="only base pose, home and markers")
    a = ap.parse_args()

    w = World.load()
    traj = json.load(open(a.traj))
    cell = Path(a.cell_usda).resolve()
    out = Path(a.out).resolve()
    if a.abs_sublayer:
        sub = str(cell)
    elif "local-only/team-repo/cable-sim" in str(cell) and out.parent == (HERE / "trajectories"):
        # same layout in every checkout of TASK-realization (worktree, main checkout, Brev copy)
        sub = "../../../../local-only/team-repo/cable-sim/" + str(cell).split("local-only/team-repo/cable-sim/")[1]
    else:
        sub = os.path.relpath(cell, out.parent)

    # read the source scene (composed) for the joint frames and the parent transforms
    src = Usd.Stage.Open(str(cell))
    chain = joint_chain(src)
    parent_of_housing = np.array(UsdGeom.Xformable(src.GetPrimAtPath(HOUSING)).ComputeParentToWorldTransform(0)).T
    if not np.allclose(parent_of_housing, np.eye(4), atol=1e-9):
        raise SystemExit("WSG50's parent is not at the world origin; the housing pose below assumes it")

    # check: the USD chain must reproduce the URDF flange pose (zeros and signs of the joints)
    errs = []
    for s in traj["trajectory"]["samples"][:: max(1, len(traj["trajectory"]["samples"]) // 200)]:
        _, p6, r6 = link_poses(chain, s["joints_rad"])[-1]
        Tu = np.eye(4)
        Tu[:3, :3] = r6.as_matrix()
        Tu[:3, 3] = p6
        Tf = fk_flange(s["joints_rad"])
        errs.append((np.linalg.norm(Tu[:3, 3] - Tf[:3, 3]), np.degrees((R.from_matrix(Tu[:3, :3]).inv() * R.from_matrix(Tf[:3, :3])).magnitude())))
    errs = np.array(errs)
    print(f"USD chain vs URDF FK over {len(errs)} samples: pos max {errs[:, 0].max() * 1000:.3f} mm, rot max {errs[:, 1].max():.3f} deg")
    if errs[:, 0].max() > 1e-3 or errs[:, 1].max() > 0.1:
        raise SystemExit("the NVIDIA asset's joint zeros/signs differ from the URDF: fix before animating")

    sb = w.data["robot"].get("sim_base_in_board")
    if sb:  # fitted on nominal FK, so the animated gripper lands on the holder and the port
        from world import make_T
        T_board_base = make_T(sb["xyz"], sb["quat_xyzw"])
    else:
        T_board_base = w.T("board", "base")  # scene /World = board frame
    base_rot = R.from_matrix(T_board_base[:3, :3])

    layer = Sdf.Layer.CreateNew(str(out))
    layer.subLayerPaths.append(sub)
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(layer)
    samples = traj["trajectory"]["samples"]
    fps = traj["trajectory"]["rate_hz"]
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(0 if a.no_anim else len(samples) - 1)
    layer.customLayerData = {"cell04": {"generated_by": "code/sim/world/write_usd_layer.py", "world": "code/sim/world/cell04_world.yaml",
                                        "trajectory": os.path.relpath(Path(a.traj).resolve(), out.parent),
                                        "note": "kinematic playback of the reference program; base pose and home are ours (fit_world.py)"}}

    arm = stage.OverridePrim(ARM)
    arm.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*T_board_base[:3, 3]))
    arm.GetAttribute("xformOp:orient").Set(quatd(base_rot))

    home = w.home_joints
    T_world_arm = T_board_base

    def set_pose(q, width, time=Usd.TimeCode.Default()):
        lp = link_poses(chain, q)
        for link, p, r in lp:
            prim = stage.OverridePrim(link)
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p), time)
            prim.GetAttribute("xformOp:orient").Set(quatd(r), time)
        _, p6, r6 = lp[-1]
        # WSG50 housing and jaws are separate rigid bodies at world poses (build_cell.py)
        p6w = T_world_arm[:3, :3] @ p6 + T_world_arm[:3, 3]
        r6w = base_rot * r6
        hp = p6w + r6w.apply(HOUSING_OFFSET)
        hr = r6w * TOOL_FRAME
        h = stage.OverridePrim(HOUSING)
        h.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*hp), time)
        h.GetAttribute("xformOp:orient").Set(quatf(hr), time)
        half = max(0.0, min(0.055, width / 2))
        for label, sign in (("Left", -1), ("Right", 1)):
            jaw = stage.OverridePrim(f"/World/Cell/UF850/{label}Jaw")
            jaw.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(hp + hr.apply([sign * half, 0, 0]))), time)
            jaw.GetAttribute("xformOp:orient").Set(quatf(hr), time)

    # defaults = our home (shown when no time sample applies; also the physics start state)
    home_width = max(0.0, float(traj["key_poses"][-1].get("gripper_width_m") or 0.0))
    set_pose(home, home_width)
    for i, qi in enumerate(home, 1):
        jp = stage.OverridePrim(f"{ARM}/joints/joint{i}")
        jp.GetAttribute("state:angular:physics:position").Set(float(np.degrees(qi)))
        jp.GetAttribute("drive:angular:physics:targetPosition").Set(float(np.degrees(qi)))
    for label, sign in (("Left", -1), ("Right", 1)):
        sl = stage.OverridePrim(f"/World/Cell/UF850/{label}Slide")
        sl.GetAttribute("drive:linear:physics:targetPosition").Set(float(sign * home_width / 2))
        sl.GetAttribute("state:linear:physics:position").Set(float(sign * home_width / 2))

    if not a.no_anim:
        for k, s in enumerate(samples):
            set_pose(s["joints_rad"], s["gripper_width_m"], Usd.TimeCode(k))

    # markers: anchor frames and key-pose TCPs, in the board (= /World) frame
    root = UsdGeom.Xform.Define(stage, "/World/SimWorld")
    root.GetPrim().SetCustomDataByKey("note", "markers from code/sim/world (not physical, no collision)")
    for name in ("port_a", "port_b", "holder_sfp", "holder_sc", "sfp_grip_parked", "cam1"):
        T = w.T("board", name)
        x = UsdGeom.Xform.Define(stage, f"/World/SimWorld/Anchors/{name}")
        x.AddTranslateOp().Set(Gf.Vec3d(*T[:3, 3]))
        x.AddOrientOp().Set(quatf(R.from_matrix(T[:3, :3])))
        for ax, col in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
            c = UsdGeom.Cylinder.Define(stage, f"/World/SimWorld/Anchors/{name}/{ax}")
            c.CreateAxisAttr(ax)
            c.CreateRadiusAttr(0.0015)
            c.CreateHeightAttr(0.03)
            c.AddTranslateOp().Set(Gf.Vec3d(*[0.015 if ax == k else 0 for k in "XYZ"]))
            c.CreateDisplayColorAttr([col])
        x.GetPrim().SetCustomDataByKey("source", str(w.frames[name].get("source")))
    for kpose in traj["key_poses"]:
        if kpose["kind"] != "pose":
            continue
        T = T_board_base @ np.array(_pose7_T(kpose["tcp_base"]))
        sp = UsdGeom.Sphere.Define(stage, f"/World/SimWorld/KeyPoses/{kpose['name']}")
        sp.CreateRadiusAttr(0.004)
        sp.AddTranslateOp().Set(Gf.Vec3d(*T[:3, 3]))
        sp.CreateDisplayColorAttr([(1.0, 0.1, 0.6)])
        sp.GetPrim().SetCustomDataByKey("anchor", kpose["anchor"])
    layer.Save()
    print(f"wrote {out} (sublayer {sub}); {0 if a.no_anim else len(samples)} time samples at {fps} Hz; "
          f"base in board {T_board_base[:3, 3].round(4).tolist()}")


def _pose7_T(p):
    T = np.eye(4)
    T[:3, :3] = R.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


if __name__ == "__main__":
    main()
