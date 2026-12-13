#!/usr/bin/env python3
"""Synthetic training data for cell 04 (Challenge C02) from Isaac Sim 5.x Replicator (KIT-ADR-008 amendment 2).

Run on an NVIDIA Brev GPU instance inside the Isaac Sim container:

    ./python.sh replicator_cell04.py --config scene_config.yaml --frames 1000 --out /out/synth-v1 [--seed 1] [--resume]

Without Isaac Sim (a laptop, ~/venvs/sim): `python3 replicator_cell04.py --dry-run --config scene_config.yaml` prints the plan and imports no omni.

What it does
  - opens Michal's cable_cell.usda (the cell scene: board, NIC, SC adapter, holders, plugs, UF850, WSG50) as the scene base, moves the SFP
    holder and the parked plug to the REAL positions of cell04_world.yaml, and hides what is wrong in the real cell (his static cable);
  - per frame: board shift, plug in holder or in the gripper, light / table / tape / distractor / cable randomisation, the arm and the
    gripper follow the sampled TCP, cam1 (fixed) and cam2 (hand-eye, calibrated rational lens model) are posed;
  - writes per frame: cam1 and cam2 RGB (png), instance segmentation (uint16 png), frames/NNNNNN.json with 2D tight boxes, 2D keypoints,
    the camera poses, the joint config and the C1 offset label (sign convention of code/vision/c1/geometry.py), plus meta.json.
  - to_coco.py turns that folder into COCO detection/keypoints json and into the C1 dataset format.

Approximations (also in README.md): cam2 uses the renderer's OpenCV pinhole lens model with the calibrated 14-term rational coefficients
(not a true fisheye). That model folds at a half-angle of 75 deg (radius 529 px at 1024x768), so the image corners are NOT valid;
labels outside `valid_radius_px` are flagged `outside_valid_lens`. The arm is placed rigidly so link6 meets the exact flange; the upper arm
uses the joints of the look pose (`meta.joints_look_pose_nominal`, not a label). Light intensities are matched to the real cam1 frames (README, "Light, measured").

API calls that could not be verified here are listed in API_UNVERIFIED and printed at the start of a real run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import synth_core as sc  # noqa: E402

API_UNVERIFIED = [
    "omni.usd get_context().open_stage / get_stage_loading_status (5.x signature not checked)",
    "from isaacsim import SimulationApp (5.x import path from memory)",
    "applying the schema: prim.AddAppliedSchema('OmniLensDistortionOpenCvPinholeAPI') (attribute names omni:lensdistortion:opencvPinhole:* are from the docs table, the way to apply the schema is not)",
    "annotator 'bounding_box_2d_tight' output: structured array fields semanticId,x_min,y_min,x_max,y_max,occlusionRatio and info.idToLabels (from memory)",
    "annotator 'instance_segmentation' info.idToLabels value type (prim path string or dict) - both are parsed",
    "rep.functional.modify.semantics(prim, {'class': name}, mode='add') (documented in the 5.1 snippets; fallback isaacsim.core.utils.semantics.add_labels)",
    "do the renderer's annotators see the opencvPinhole distortion? (bounding_box/instance masks must match the distorted RGB; checked only by looking at overlays)",
    "UsdLux light intensity units: matched empirically to the real cam1 frames (README, Light measured), not derived from photometric units",
]
USD_ROOT = "/World/Synth"


# =====================================================================================================================
# dry run (no omni)
# =====================================================================================================================
def dry_run(cfg: dict, n: int, seed: int, n_poses: int = 5, bench: bool = False) -> int:
    rig = sc.Rig(cfg)
    cs = sc.find_cable_sim(cfg)
    print("== cell04 synthetic data: DRY RUN (no Isaac Sim imported) ==")
    print(f"config      : {cfg['_path']}")
    print(f"world model : {sc.resolve(cfg, 'world')}")
    print(f"calibration : {sc.resolve(cfg, 'calibration')} (solved {rig.calib.get('solved')})")
    print(f"cable-sim   : {cs if cs else 'NOT FOUND (set CABLE_SIM_DIR); needed on Brev: ' + cfg['paths']['scene_usd']}")
    print("\n-- objects (dims in mm; GUESSED = an assumption, not a measurement)")
    for o in cfg["objects"]:
        prims = o.get("prims") or [o.get("prim") or o.get("frame")]
        cad = o["cad"].split(" + ")[0].split("{")[0]
        cad_state = "n/a"
        if cs and cad.endswith(".stl"):
            cad_state = "present" if (cs / "Challenge_2_Cable_insertion" / cad).is_file() else "missing"
        gk = o.get("guessed_keypoints") or []
        print(f"  {o['name']:11s} cat={o['category']:11s} dims={o['dims_mm']} {'GUESSED' if o.get('guessed') else 'CAD'}  bbox={o['bbox_source']:10s} "
              f"keypoints={list((o.get('keypoints') or {}).keys())} guessed_kp={gk} cad={cad_state}  prim={prims[0]}")
    print("\n-- cameras (intrinsics scaled to the render size; aspect ratio asserted)")
    for cam in ("cam1", "cam2"):
        m = rig.cam[cam]
        rs = cfg["render"][cam]
        assert abs(rs["source_size"][0] / rs["source_size"][1] - rs["size"][0] / rs["size"][1]) < 1e-3
        K = m["K"]
        print(f"  {cam}: source {rs['source_size'][0]}x{rs['source_size'][1]} -> render {rs['size'][0]}x{rs['size'][1]} "
              f"(aspect {rs['size'][0] / rs['size'][1]:.4f} = {rs['source_size'][0] / rs['source_size'][1]:.4f}, ok)  model={m['model']}")
        print(f"     fx={K[0, 0]:.3f} fy={K[1, 1]:.3f} cx={K[0, 2]:.3f} cy={K[1, 2]:.3f}   D[:8]={np.round(m['D'][:8], 5).tolist()}")
    ref = rig.world.K("cam2")
    print(f"     cam2 vs the 1024x768 set in cell04_world.yaml: max abs diff {np.abs(rig.cam['cam2']['K'] - ref).max():.4f} px")
    fd = sc.distortion_field(rig.cam["cam2"]["K"], rig.cam["cam2"]["D"], rig.cam["cam2"]["size"])
    print(f"     cam2 rational model: folds at half-angle {fd['fold_half_angle_deg']:.1f} deg; valid radius {fd['valid_radius_px']:.0f} px "
          f"(image corner at {math.hypot(*[v / 2 for v in rig.cam['cam2']['size']]):.0f} px) -> corners covered: {fd['covers_corners']}; "
          f"horizontal edge half-angle {fd['edge_half_angle_deg']:.1f} deg")
    print(f"\n-- plan: {n} frames, seed {seed}; first {n_poses} cam2 poses (board frame, mm) and distance to the board")
    plan = (sc.make_bench_plan(cfg, n, seed)[:n_poses] if bench else sc.make_plan(cfg, n_poses, seed))
    for spec in plan:
        g = sc.frame_geometry(rig, spec)
        p = g["T_board_cam2"][:3, 3] * 1000
        o = spec["offset"]
        bs = spec["board_shift"]
        print(f"  #{spec['i']} {spec['look_pose']:12s} {spec['stage']:10s} plug={spec['plug_state']:7s} "
              f"cam2 xyz=({p[0]:+7.1f},{p[1]:+7.1f},{p[2]:+7.1f})  dist_to_board_centre={g['dist_cam2_board_centre_m'] * 1000:6.1f}  height_above_table={g['cam2_height_above_table_m'] * 1000:6.1f}")
        print(f"       offset dxyz=({o['dx_mm']:+.1f},{o['dy_mm']:+.1f},{o['dz_mm']:+.1f}) mm yaw {o['dyaw_deg']:+.1f} roll {o['roll_deg']:+.1f} pitch {o['pitch_deg']:+.1f} deg"
              f"  | C1 label (dx,dy,dz,dyaw)=({g['label']['dx_mm']:+.1f},{g['label']['dy_mm']:+.1f},{g['label']['dz_mm']:+.1f},{g['label']['dyaw_deg']:+.1f}) tilt {g['tilt_deg']:.2f}"
              f"  | board shift ({bs['dx_mm']:+.0f},{bs['dy_mm']:+.0f}) mm {bs['dyaw_deg']:+.1f} deg  distractors={len(spec['distractors'])} tape={len(spec['tape'])}")
    full = sc.make_bench_plan(cfg, n, seed) if bench else sc.make_plan(cfg, n, seed)
    from collections import Counter
    print(f"\n-- plan mix over {n} frames: look poses {dict(Counter(s['look_pose'] for s in full))}, plug state {dict(Counter(s['plug_state'] for s in full))}, "
          f"board shifted {sum(1 for s in full if s['board_shift']['dx_mm'] or s['board_shift']['dyaw_deg'])}, tilted {sum(1 for s in full if s['offset']['roll_deg'])}")
    print("\n-- API calls NOT verified without Isaac Sim:")
    for a in API_UNVERIFIED:
        print("   *", a)
    return 0


# =====================================================================================================================
# Isaac Sim part (everything below imports omni / pxr lazily)
# =====================================================================================================================
def _gf(T):
    from pxr import Gf
    return Gf.Matrix4d(np.asarray(T, float).T.tolist())


def _np(m):
    return np.array(m, float).T


class Scene:
    def __init__(self, cfg, rig, cable_sim, args, simulation_app=None, stage=None):
        """stage=None: open the scene in the running Isaac Sim. stage=<pxr Usd.Stage>: offline mode (tests with usd-core): no omni, no labels."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt  # noqa: F401
        self.offline = stage is not None
        self.cfg, self.rig, self.args, self.app = cfg, rig, args, simulation_app
        self.Gf, self.Sdf, self.Usd, self.UsdGeom, self.UsdLux, self.UsdShade, self.Vt = Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
        usd = str(cable_sim / cfg["paths"]["scene_usd"])
        if self.offline:
            self.stage = stage
        else:
            import omni.usd
            ctx = omni.usd.get_context()
            ctx.open_stage(usd)  # UNVERIFIED signature
            for _ in range(600):
                simulation_app.update()
                if ctx.get_stage_loading_status()[2] == 0:
                    break
            self.stage = ctx.get_stage()
        if self.stage is None or not self.stage.GetPrimAtPath("/World/Station/Baseplate"):
            raise SystemExit(f"stage {usd} did not load (no /World/Station/Baseplate)")
        sys.path.insert(0, str(sc.ROOT / "code" / "sim" / "world"))
        import write_usd_layer as wul  # needs pxr: only importable here
        self.wul = wul
        self.chain = wul.joint_chain(self.stage)
        S = self.stage
        for p in cfg["hidden_prims"]:
            pr = S.GetPrimAtPath(p)
            if pr:
                UsdGeom.Imageable(pr).MakeInvisible()
        UsdGeom.Scope.Define(S, USD_ROOT)
        # board group: everything that moves with the board when it is shifted
        self.groups = ["/World/Station/Baseplate", "/World/Station/Baseplate/ParkedSFP", "/World/Station/Baseplate/ParkedSC"]
        self._fix_sfp_to_real()
        self.T_orig = {g: self.world_T(g) for g in self.groups}  # after the holder / plug fix
        self.T_tcp_plug = self._plug_in_gripper()
        self._label_objects()
        self._make_lights()
        self._make_plate_material()
        self._make_pools()
        self._make_cameras()
        self.light_key_rot0 = self._key_rot()

    # -- xform helpers -----------------------------------------------------------------------------------------
    def world_T(self, path_or_prim, cache=None):
        pr = self.stage.GetPrimAtPath(path_or_prim) if isinstance(path_or_prim, str) else path_or_prim
        c = cache or self.UsdGeom.XformCache(0)
        return _np(c.GetLocalToWorldTransform(pr))

    def set_world_T(self, path, T_world):
        """set the world pose of a prim (translate, orient, scale ops are rebuilt; the parent's transform is divided out)"""
        Gf, UsdGeom = self.Gf, self.UsdGeom
        pr = self.stage.GetPrimAtPath(path)
        xf = UsdGeom.Xformable(pr)
        reset = xf.GetResetXformStack()
        Tp = np.eye(4) if reset else _np(UsdGeom.XformCache(0).GetLocalToWorldTransform(pr.GetParent()))
        Tl = np.linalg.inv(Tp) @ np.asarray(T_world, float)
        A = Tl[:3, :3]
        scale = np.linalg.norm(A, axis=0)
        Rm = A / scale
        from scipy.spatial.transform import Rotation as Rot
        qx, qy, qz, qw = Rot.from_matrix(Rm).as_quat()
        def is_f(name):  # keep the precision an attribute already has (quatf / float3 / double3 ...)
            at = pr.GetAttribute(name)
            return bool(at) and str(at.GetTypeName()) in ("float3", "quatf")

        ft, fo, fs = is_f("xformOp:translate"), is_f("xformOp:orient"), is_f("xformOp:scale")
        P = UsdGeom.XformOp
        xf.ClearXformOpOrder()
        xf.AddTranslateOp(P.PrecisionFloat if ft else P.PrecisionDouble).Set((Gf.Vec3f if ft else Gf.Vec3d)(*[float(v) for v in Tl[:3, 3]]))
        xf.AddOrientOp(P.PrecisionFloat if fo else P.PrecisionDouble).Set((Gf.Quatf if fo else Gf.Quatd)(float(qw), float(qx), float(qy), float(qz)))
        if np.abs(scale - 1).max() > 1e-9:
            xf.AddScaleOp(P.PrecisionFloat if fs else P.PrecisionDouble).Set((Gf.Vec3f if fs else Gf.Vec3d)(*[float(v) for v in scale]))
        xf.SetResetXformStack(reset)

    # -- fixes of Michal's scene -----------------------------------------------------------------------------------
    def _fix_sfp_to_real(self):
        """SFP holder -> real holder_sfp; parked plug -> grip at sfp_grip_parked (cell04_world.yaml; README of code/sim/world)."""
        w = self.rig.world
        holder = "/World/Station/Baseplate/SFPPark"
        plug = "/World/Station/Baseplate/ParkedSFP"
        grip = plug + "/Geometry/Grip"
        T_h = self.world_T(holder)
        delta_h = w.point("holder_sfp", "board") - T_h[:3, 3]
        T_h2 = T_h.copy()
        T_h2[:3, 3] += delta_h
        self.set_world_T(holder, T_h2)
        T_p = self.world_T(plug)
        grip_now = self.world_T(grip)[:3, 3] + delta_h
        slide = w.point("sfp_grip_parked", "board") - grip_now
        T_p2 = T_p.copy()
        T_p2[:3, 3] += delta_h + slide
        self.set_world_T(plug, T_p2)
        print(f"[scene] SFP holder moved by {np.round(delta_h * 1000, 1).tolist()} mm, plug slid by {np.round(slide * 1000, 1).tolist()} mm more")

    def _plug_in_gripper(self):
        gk = self.cfg["randomization"]["plug_in_gripper"]["grasp_key_pose"]
        T_board_tcp_g = self.rig.T_board_base @ sc.T_from_pose7(self.rig.taught(gk))
        return sc.plug_in_tcp(self.T_orig["/World/Station/Baseplate/ParkedSFP"], T_board_tcp_g)

    # -- labels ----------------------------------------------------------------------------------------------------
    def _label(self, pr, cls):
        if self.offline:
            return
        try:
            import omni.replicator.core as rep
            rep.functional.modify.semantics(pr, {"class": cls}, mode="add")
        except Exception as e:  # documented fallback
            from isaacsim.core.utils.semantics import add_labels
            add_labels(pr, labels=[cls], instance_name="class")
            if not getattr(self, "_warned_sem", False):
                print(f"[warn] rep.functional.modify.semantics failed ({e!r}); using isaacsim.core.utils.semantics.add_labels")
                self._warned_sem = True

    def _label_objects(self):
        self.owner = {}  # prim path prefix -> category
        for o in self.cfg["objects"]:
            if o["bbox_source"] != "replicator":
                continue
            for p in (o.get("prims") or [o["prim"]]):
                pr = self.stage.GetPrimAtPath(p)
                if not pr:
                    raise SystemExit(f"object {o['name']}: prim {p} is not in the scene")
                self._label(pr, o["category"])
                self.owner[p] = o["category"]
        arm = self.stage.GetPrimAtPath("/World/Cell/UF850")
        if arm:
            self._label(arm, "robot")
            self.owner["/World/Cell/UF850"] = "robot"

    # -- lights, materials, pools ------------------------------------------------------------------------------------
    def _key_rot(self):
        pr = self.stage.GetPrimAtPath("/World/Key")
        op = [o for o in self.UsdGeom.Xformable(pr).GetOrderedXformOps() if "rotateXYZ" in o.GetOpName()][0]
        return op, np.array(op.Get(), float)

    def _make_lights(self):
        UsdLux, Gf = self.UsdLux, self.Gf
        top = UsdLux.RectLight.Define(self.stage, USD_ROOT + "/TopLight")
        top.CreateWidthAttr(0.4)
        top.CreateHeightAttr(0.4)
        xf = self.UsdGeom.Xformable(top.GetPrim())
        self.top_op = xf.AddTranslateOp()
        self.top_op.Set(Gf.Vec3d(0, 0, 1.0))
        self.top = top

    def _make_plate_material(self):
        """Own material for the black board plate. Michal's /World/Looks/Plate is a UsdPreviewSurface whose specular reflection cannot be
        lowered through its inputs (ior, specularColor, roughness all measured: no effect), and it reflects the top light and the key light
        so strongly that a 0.05 albedo plate rendered at pixel value 128..170 instead of the real 57..67. A specular-workflow material
        with specularColor = a small grey (randomised, scene_config board_plate.specular) renders it at about 67."""
        UsdShade, Sdf, Gf = self.UsdShade, self.Sdf, self.Gf
        mp = USD_ROOT + "/PlateMat"
        mat = UsdShade.Material.Define(self.stage, mp)
        sh = UsdShade.Shader.Define(self.stage, mp + "/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.05, 0.05, 0.05))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.05, 0.05, 0.05))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        mesh = self.stage.GetPrimAtPath("/World/Station/Baseplate/taskboard_3_rail_version/Mesh")
        if mesh:
            UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)
        self.plate_shader = sh

    def _make_pools(self):
        UsdGeom, Gf = self.UsdGeom, self.Gf
        self.pool = {"box": [], "cylinder": [], "tape": []}
        for kind, n in (("box", 4), ("cylinder", 4), ("tape", 6)):
            for k in range(n):
                path = f"{USD_ROOT}/{kind}{k}"
                g = UsdGeom.Cylinder.Define(self.stage, path) if kind == "cylinder" else UsdGeom.Cube.Define(self.stage, path)
                if kind == "cylinder":
                    g.CreateHeightAttr(1.0)
                    g.CreateRadiusAttr(0.5)
                else:
                    g.CreateSizeAttr(1.0)
                g.CreateDisplayColorAttr([Gf.Vec3f(0.5, 0.5, 0.5)])
                UsdGeom.Imageable(g.GetPrim()).MakeInvisible()
                self.pool[kind].append(path)
        c = UsdGeom.BasisCurves.Define(self.stage, USD_ROOT + "/Cable")
        c.CreateTypeAttr("linear")
        n = 18
        c.CreateCurveVertexCountsAttr([n])
        c.CreatePointsAttr([Gf.Vec3f(0, 0, 0)] * n)
        c.CreateWidthsAttr([0.003] * n)
        c.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.45, 0.08)])
        self.cable_path = USD_ROOT + "/Cable"
        self._make_table_extension()

    def _make_table_extension(self):
        """Michal's table top (1430 x 700 mm) ends inside the field of view of cam1: beyond y = +155 mm there is nothing and the sensor
        sees black. The real table runs on under the whole frame, so a second slab, flush with the top and bound to the same material,
        covers the view (scene_config.yaml `table_extension_mm`). It is below the distractor / tape / cable height (they sit on z = 0)."""
        ext = self.cfg["randomization"].get("table_extension_mm")
        if not ext:
            return
        UsdGeom, Gf = self.UsdGeom, self.Gf
        g = UsdGeom.Cube.Define(self.stage, USD_ROOT + "/TableExtension")
        g.CreateSizeAttr(1.0)
        (cx, sx), (cy, sy) = [((a + b) / 2000.0, (b - a) / 1000.0) for a, b in (ext["x"], ext["y"])]
        thick = 0.02
        xf = UsdGeom.Xformable(g.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, -0.0005 - thick / 2))  # top 0.5 mm below Michal's top: no z-fighting
        xf.AddScaleOp().Set(Gf.Vec3d(sx, sy, thick))
        mat = self.UsdShade.Material.Get(self.stage, "/World/Looks/Table")
        if mat:
            self.UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)

    def _shader(self, mat):
        for ch in self.stage.GetPrimAtPath(mat).GetChildren():
            if ch.GetName() == "Surface":
                return self.UsdShade.Shader(ch)
        return None

    # -- cameras ---------------------------------------------------------------------------------------------------
    def _make_cameras(self):
        UsdGeom, Gf, Sdf = self.UsdGeom, self.Gf, self.Sdf
        self.cam_path, self.lens_native = {}, {}
        for cam in ("cam1", "cam2"):
            m = self.rig.cam[cam]
            W, H = m["size"]
            K = m["K"]
            path = f"{USD_ROOT}/{cam}"
            c = UsdGeom.Camera.Define(self.stage, path)
            hap = 20.955  # only the ratio focal / aperture matters
            focal = K[0, 0] * hap / W
            c.CreateFocalLengthAttr(focal)
            c.CreateHorizontalApertureAttr(hap)
            c.CreateVerticalApertureAttr(focal * H / K[1, 1])
            c.CreateClippingRangeAttr(Gf.Vec2f(0.01, 5.0))
            native = (cam == "cam2" and self.cfg["render"]["cam2_lens"] == "opencv_pinhole")
            if native:
                try:
                    pr = c.GetPrim()
                    pr.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")  # UNVERIFIED way to apply
                    base = "omni:lensdistortion:"
                    pr.CreateAttribute(base + "model", Sdf.ValueTypeNames.Token).Set("opencvPinhole")
                    names = ["fx", "fy", "cx", "cy"]
                    for n_, v in zip(names, (K[0, 0], K[1, 1], K[0, 2], K[1, 2])):
                        pr.CreateAttribute(base + f"opencvPinhole:{n_}", Sdf.ValueTypeNames.Float).Set(float(v))
                    pr.CreateAttribute(base + "opencvPinhole:imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(int(W), int(H)))
                    D = m["D"]
                    for n_, v in zip(["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"], D[:8]):
                        pr.CreateAttribute(base + f"opencvPinhole:{n_}", Sdf.ValueTypeNames.Float).Set(float(v))
                except Exception as e:
                    if not self.args.allow_pinhole_fallback:
                        raise SystemExit(f"cam2 lens schema failed ({e!r}); rerun with --allow-pinhole-fallback to render an undistorted cam2")
                    print(f"[warn] lens schema failed ({e!r}): cam2 rendered as pinhole, labels use D=0")
                    native = False
            self.lens_native[cam] = native
            self.cam_path[cam] = path

    # -- per frame -------------------------------------------------------------------------------------------------
    def apply(self, spec, geom):
        UsdGeom, Gf = self.UsdGeom, self.Gf
        lt = spec["lighting"]
        bc = self.cfg["randomization"].get("board_correction") or {}
        S = sc.board_shift_T(**spec["board_shift"]) @ sc.board_shift_T(bc.get("dx_mm", 0.0), bc.get("dy_mm", 0.0), bc.get("dyaw_deg", 0.0))
        self.S = S  # board placement actually rendered = random shift @ constant correction
        slide = np.eye(4)
        slide[1, 3] = spec.get("plug_slide_mm", 0.0) / 1000.0  # along the plug's own axis (local y)
        empty = spec["plug_state"] == "empty"  # benchmark frames: the holder is empty, the plug lies on the table or is absent
        table_plug = empty and spec.get("empty_variant") == "table"
        for g in self.groups:
            if g.endswith("ParkedSFP"):
                if table_plug:
                    tp = spec["empty_plug_table"]
                    Tz = np.eye(4)
                    Tz[:3, :3] = sc.R.from_euler("z", tp["yaw_deg"], degrees=True).as_matrix()
                    Tz[:3, 3] = [tp["xy_mm"][0] / 1000.0, tp["xy_mm"][1] / 1000.0, 0.0]
                    T0 = S @ self.T_orig[g]
                    Tplug = Tz @ T0
                    Tplug[:3, 3] = [tp["xy_mm"][0] / 1000.0, tp["xy_mm"][1] / 1000.0, 0.007]  # lying flat on the table (CAD frame about mid-thickness, 12.2 mm)
                    self.set_world_T(g, Tplug)
                elif empty:
                    self.set_world_T(g, S @ self.T_orig[g])
                else:
                    self.set_world_T(g, (geom["T_board_tcp"] @ self.T_tcp_plug if spec["plug_state"] == "gripper" else S @ self.T_orig[g]) @ slide)
                im = UsdGeom.Imageable(self.stage.GetPrimAtPath(g))
                (im.MakeInvisible if (empty and not table_plug) else im.MakeVisible)()
            else:
                self.set_world_T(g, S @ self.T_orig[g])
        # materials
        sh = self._shader("/World/Looks/Table")
        if sh:
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(*spec["table"]["diffuse_rgb"]))
            sh.GetInput("roughness").Set(float(spec["table"]["roughness"]))
        sh = getattr(self, "plate_shader", None) or self._shader("/World/Looks/Plate")
        if sh:
            sh.GetInput("diffuseColor").Set(Gf.Vec3f(*spec["board_plate"]["diffuse_rgb"]))
            sh.GetInput("roughness").Set(float(spec["board_plate"]["roughness"]))
            if sh.GetInput("specularColor"):
                s = float(spec["board_plate"]["specular"])
                sh.GetInput("specularColor").Set(Gf.Vec3f(s, s, s))
        # lights
        dome = self.UsdLux.DomeLight(self.stage.GetPrimAtPath("/World/Fill"))
        dome.CreateIntensityAttr().Set(lt["dome_intensity"])
        dome.CreateColorAttr().Set(Gf.Vec3f(*lt["dome_rgb"]))
        key = self.UsdLux.DistantLight(self.stage.GetPrimAtPath("/World/Key"))
        key.CreateIntensityAttr().Set(lt["key_intensity"])
        key.CreateColorAttr().Set(Gf.Vec3f(*lt["key_rgb"]))
        op, r0 = self.light_key_rot0
        op.Set(type(op.Get())(*(r0 + np.array([lt["key_dir_jitter_deg"][0], lt["key_dir_jitter_deg"][1], 0.0]))))
        self.top.CreateIntensityAttr().Set(lt["top_intensity"])
        self.top.CreateColorAttr().Set(Gf.Vec3f(*lt["top_rgb"]))
        self.top_op.Set(Gf.Vec3d(0.0, 0.0, lt["top_height_m"]))
        # pools: hide all, show the used
        for lst in self.pool.values():
            for p in lst:
                UsdGeom.Imageable(self.stage.GetPrimAtPath(p)).MakeInvisible()
        used = {"box": 0, "cylinder": 0}
        for d in spec["distractors"]:
            kind = "cylinder" if d["shape"] == "cylinder" else "box"
            if used[kind] >= len(self.pool[kind]):
                continue
            p = self.pool[kind][used[kind]]
            used[kind] += 1
            sx, sy, sz = (v / 1000.0 for v in d["size_mm"])
            T = np.eye(4)  # unit cube (side 1) and unit cylinder (diameter 1, height 1) both scale to (sx, sy, sz)
            T[:3, :3] = sc.R.from_euler("z", d["yaw_deg"], degrees=True).as_matrix() @ np.diag([sx, sy, sz])
            T[:3, 3] = [d["xy_mm"][0] / 1000.0, d["xy_mm"][1] / 1000.0, sz / 2.0]
            self.set_world_T(p, T)
            pr = self.stage.GetPrimAtPath(p)
            UsdGeom.Gprim(pr).GetDisplayColorAttr().Set([Gf.Vec3f(*d["color"])])
            UsdGeom.Imageable(pr).MakeVisible()
        for k, t in enumerate(spec["tape"][: len(self.pool["tape"])]):
            p = self.pool["tape"][k]
            Tl = np.eye(4)
            Tl[:3, :3] = sc.R.from_euler("z", t["yaw_deg"], degrees=True).as_matrix() @ np.diag([t["l_mm"] / 1000.0, t["w_mm"] / 1000.0, 0.0003])
            Tl[:3, 3] = [t["xy_mm"][0] / 1000.0, t["xy_mm"][1] / 1000.0, 0.01215]
            self.set_world_T(p, S @ Tl)
            pr = self.stage.GetPrimAtPath(p)
            UsdGeom.Gprim(pr).GetDisplayColorAttr().Set([Gf.Vec3f(0.85, 0.87, 0.9)])
            UsdGeom.Gprim(pr).CreateDisplayOpacityAttr([float(t["opacity"])])
            UsdGeom.Imageable(pr).MakeVisible()
        # cable from the plug's rear end
        cb = spec["cable"]
        T_plug = self.world_T("/World/Station/Baseplate/ParkedSFP")
        rear = (T_plug @ np.array([0.0, 0.051, 0.0, 1.0]))[:3]  # Michal's strand start: plug-local (0, 51, 0) mm, plug frame is in metres
        axis = (T_plug[:3, :3] @ np.array([0.0, 1.0, 0.0]))[:2]
        if np.linalg.norm(axis) < 1e-3:
            axis = np.array([math.cos(math.radians(cb["dir_deg"])), math.sin(math.radians(cb["dir_deg"]))])
        rng = np.random.default_rng(cb["seed"])
        pts = sc.cable_points(rng, rear, axis, cb["length_mm"] / 1000.0, cb["radius_mm"] / 1000.0)
        c = UsdGeom.BasisCurves(self.stage.GetPrimAtPath(self.cable_path))
        (UsdGeom.Imageable(c.GetPrim()).MakeInvisible if (empty and not table_plug) else UsdGeom.Imageable(c.GetPrim()).MakeVisible)()
        c.GetPointsAttr().Set([Gf.Vec3f(*p) for p in pts])
        c.GetWidthsAttr().Set([2 * cb["radius_mm"] / 1000.0] * len(pts))
        c.GetDisplayColorAttr().Set([Gf.Vec3f(*cb["color"])])
        # robot: link6 meets the exact flange; joints of the look pose
        if self.cfg["robot"]["show_arm"]:
            self._place_robot(geom)
            self._hide_arm_links_near_cam1(geom)
        # cameras
        self.set_world_T(self.cam_path["cam1"], geom["T_board_cam1"] @ sc.USD_FROM_CV)
        self.set_world_T(self.cam_path["cam2"], geom["T_board_cam2"] @ sc.USD_FROM_CV)

    def _hide_arm_links_near_cam1(self, geom):
        """Root cause of the black cam1: the upper arm uses the joints of the look pose without IK, so link4 / link5 pass THROUGH the
        cam1 lens (their bounding boxes contain its position; 82 % of the pixels were arm surface 2 cm from the lens). A real arm cannot be
        there. Links 1..5 (not link6, flange and gripper: those are exact) whose bounding box is closer than robot.cam1_clearance_m to the
        cam1 centre are hidden for this frame, with their harness. Visibility is reset for all of them first."""
        clr = float(self.cfg["robot"].get("cam1_clearance_m", 0.0))
        if clr <= 0:
            return
        UsdGeom = self.UsdGeom
        cam = np.asarray(geom["T_board_cam1"], float)[:3, 3]
        bc = UsdGeom.BBoxCache(0, ["default", "render"])
        self.arm_hidden = []
        for k in range(1, 6):
            parts = [self.stage.GetPrimAtPath(f"{self.wul.ARM}/link{k}/{n}") for n in ("visuals", "Harness")]
            parts = [p for p in parts if p]
            near = False
            for p in parts:
                r = bc.ComputeWorldBound(p).ComputeAlignedRange()
                mn, mx = np.array(r.GetMin()), np.array(r.GetMax())
                if np.all(np.abs(mn) < 1e30) and np.linalg.norm(np.maximum(0.0, np.maximum(mn - cam, cam - mx))) < clr:
                    near = True
            for p in parts:
                att = UsdGeom.Imageable(p).GetVisibilityAttr()
                att.Set("invisible" if near else "inherited")
            if near:
                self.arm_hidden.append(k)

    def _place_robot(self, geom):
        wul, Gf = self.wul, self.Gf
        from scipy.spatial.transform import Rotation as Rot
        lp = wul.link_poses(self.chain, geom["joints_look_pose_nominal"])
        _, p6, r6 = lp[-1]
        T6 = np.eye(4)
        T6[:3, :3], T6[:3, 3] = r6.as_matrix(), p6
        T_flange = geom["T_board_flange"]
        T_arm = T_flange @ np.linalg.inv(T6)
        arm = self.stage.GetPrimAtPath(wul.ARM)
        arm.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*T_arm[:3, 3]))
        arm.GetAttribute("xformOp:orient").Set(wul.quatd(Rot.from_matrix(T_arm[:3, :3])))
        for link, p, r in lp:
            pr = self.stage.GetPrimAtPath(link)
            pr.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p))
            pr.GetAttribute("xformOp:orient").Set(wul.quatd(r))
        rw = Rot.from_matrix(T_flange[:3, :3])
        hp = T_flange[:3, 3] + rw.apply(wul.HOUSING_OFFSET)
        hr = rw * wul.TOOL_FRAME
        h = self.stage.GetPrimAtPath(wul.HOUSING)
        h.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*hp))
        h.GetAttribute("xformOp:orient").Set(wul.quatf(hr))
        half = max(0.0, min(0.055, geom["gripper_width_m"] / 2))
        for label, sign in (("Left", -1), ("Right", 1)):
            jaw = self.stage.GetPrimAtPath(f"/World/Cell/UF850/{label}Jaw")
            jaw.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(hp + hr.apply([sign * half, 0, 0]))))
            jaw.GetAttribute("xformOp:orient").Set(wul.quatf(hr))

    # -- keypoints and boxes in the world ------------------------------------------------------------------------------
    def object_points(self, o, spec):
        """-> (keypoints {name: xyz world}, analytic box corners (8,3) or None); positions after apply()"""
        cache = self.UsdGeom.XformCache(0)
        kps, box = {}, None
        if o["name"] == "board":
            S = self.S
            for k, p in o["keypoints"].items():
                kps[k] = S[:3, :3] @ (np.array(p) / 1000.0) + S[:3, 3]
            box = np.array([S[:3, :3] @ (c / 1000.0) + S[:3, 3] for c in sc.box_corners_local(o)])
            return kps, box
        frame = o.get("frame") or (o.get("prims") or [o.get("prim")])[0]
        T = self.world_T(frame, cache)
        for k, p in (o.get("keypoints") or {}).items():
            kps[k] = (T @ np.array([*p, 1.0]))[:3]  # local mm -> m through the .001 scale of the Station / Geometry prims
        if o["bbox_source"] == "analytic":
            box = np.array([(T @ np.array([*c, 1.0]))[:3] for c in sc.box_corners_local(o)])
        return kps, box


# =====================================================================================================================
# per-camera labels from the annotators
# =====================================================================================================================
def _id_owner(info, owner):
    """instance id -> category (or 'robot') from the annotator info; accepts prim-path strings and {'class': name} dicts"""
    out = {}
    raw = (info or {}).get("idToLabels") or {}
    for k, v in raw.items():
        try:
            i = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, str):
            best = None
            for pref, cat in owner.items():
                if v.startswith(pref) and (best is None or len(pref) > len(best[0])):
                    best = (pref, cat)
            out[i] = best[1] if best else None
        elif isinstance(v, dict):
            out[i] = v.get("class")
    return out


def build_annotations(scene, cfg, cam, spec, geom, bbox_data, inst, inst_info, size, K, D, T_cam):
    import numpy as np  # noqa: F811
    W, H = size
    owner_by_id = _id_owner(inst_info, scene.owner)
    valid_r = sc.distortion_field(K, D, size)["valid_radius_px"] if np.any(D) else float("inf")
    cx, cy = K[0, 2], K[1, 2]
    rows = []
    boxes = {}
    if bbox_data is not None:
        arr = bbox_data["data"]
        names = arr.dtype.names or ()
        lab = {int(k): v.get("class") if isinstance(v, dict) else v for k, v in (bbox_data.get("info", {}).get("idToLabels", {}) or {}).items()}
        for r in arr:
            cls = lab.get(int(r["semanticId"]))
            boxes.setdefault(cls, []).append({"xyxy": [float(r["x_min"]), float(r["y_min"]), float(r["x_max"]), float(r["y_max"])],
                                              "occlusion": float(r["occlusionRatio"]) if "occlusionRatio" in names else None})
    fg_cats = {"sfp_plug", "sc_plug", "plug_holder", "robot"}
    insts = {}
    for o in cfg["objects"]:
        kps, box3 = scene.object_points(o, spec)
        names = list((o.get("keypoints") or {}).keys())
        uv, front = sc.project_world(K, D, T_cam, np.array([kps[n] for n in names])) if names else (np.zeros((0, 2)), np.zeros(0, bool))
        kp_out = []
        for n, p, f in zip(names, uv, front):
            inside = f and 0 <= p[0] < W and 0 <= p[1] < H
            v = 0
            if inside:
                x, y = int(p[0]), int(p[1])
                patch = inst[max(0, y - 1): y + 2, max(0, x - 1): x + 2]
                cats = {owner_by_id.get(int(i)) for i in np.unique(patch)}
                v = 1 if (cats & fg_cats) - {o["category"]} else 2
            kp_out.append({"name": n, "x": float(p[0]), "y": float(p[1]), "v": v})
        entries = []
        if o["bbox_source"] == "replicator":
            for b in boxes.get(o["category"], []):
                entries.append((b["xyxy"], b["occlusion"], "replicator"))
        elif box3 is not None:
            uvb, fb = sc.project_world(K, D, T_cam, box3)
            if fb.all():
                bb = sc.bbox_from_points(uvb, size)
                if bb:
                    entries.append((bb, None, "analytic"))
        for xyxy, occ, src in entries:
            w_, h_ = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
            if w_ * h_ < cfg["render"]["min_visible_px"]:
                continue
            ctr = ((xyxy[0] + xyxy[2]) / 2 - cx, (xyxy[1] + xyxy[3]) / 2 - cy)
            rows.append({"category": o["category"], "bbox_xyxy": xyxy, "bbox_source": src, "occlusion": occ,
                         "keypoints": kp_out if len(entries) == 1 else [], "outside_valid_lens": bool(math.hypot(*ctr) > valid_r)})
    return rows


# =====================================================================================================================
# main
# =====================================================================================================================
def _png_zlib(path: Path, arr: np.ndarray, compress=3):
    """dependency-free PNG writer (8-bit RGB or 16-bit gray): the last fallback when neither cv2 nor PIL is in Isaac Sim's python"""
    import struct
    import zlib

    a = np.ascontiguousarray(arr)
    h, w = a.shape[:2]
    if a.ndim == 3:
        ctype, depth, raw = 2, 8, a.astype(np.uint8)
    else:
        ctype, depth, raw = 0, 16, a.astype(">u2")
    rows = b"".join(b"\x00" + raw[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows, compress)) + chunk(b"IEND", b""))


def write_png(path: Path, rgb: np.ndarray, compress=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2
        cv2.imwrite(str(path), rgb[:, :, ::-1] if rgb.ndim == 3 else rgb, [cv2.IMWRITE_PNG_COMPRESSION, compress])
    except ImportError:
        try:
            from PIL import Image
            Image.fromarray(rgb).save(path)
        except ImportError:
            _png_zlib(path, rgb, compress)


def write_u16(path: Path, arr: np.ndarray):
    try:
        import cv2
        cv2.imwrite(str(path), arr)
    except ImportError:
        _png_zlib(path, arr)


def run(cfg, args):
    from isaacsim import SimulationApp  # UNVERIFIED import path (5.x)
    app = SimulationApp({"headless": True, "renderer": cfg["render"]["renderer"], "width": 640, "height": 480})
    import omni.replicator.core as rep

    print("[api] calls not verified without Isaac Sim:")
    for a in API_UNVERIFIED:
        print("   *", a)
    rig = sc.Rig(cfg)
    cs = sc.find_cable_sim(cfg)
    if not cs:
        raise SystemExit("cable-sim checkout not found: set CABLE_SIM_DIR to the folder that holds cable_cell.usda")
    scene = Scene(cfg, rig, cs, args, app)
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(5):
        app.update()
    rps, ann = {}, {}
    for cam in ("cam1", "cam2"):
        rps[cam] = rep.create.render_product(scene.cam_path[cam], tuple(rig.cam[cam]["size"]))
        a = {"rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
             "bbox": rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight", init_params={"semanticTypes": ["class"]}),
             "inst": rep.AnnotatorRegistry.get_annotator("instance_segmentation", init_params={"colorize": False})}
        for x in a.values():
            x.attach([rps[cam]])
        ann[cam] = a
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    meta = {"schema": "cell04-synth-out/1", "config": cfg["_path"], "seed": args.seed, "frames_requested": args.frames, "start": args.start,
            "categories": [{"name": c, "keypoints": sc.kp_names(cfg)[c]} for c in cfg["categories"]],
            "cameras": {c: {"size": list(rig.cam[c]["size"]), "K": rig.cam[c]["K"].tolist(), "D": rig.cam[c]["D"].tolist(),
                            "lens_rendered": ("opencv_pinhole_rational" if scene.lens_native[c] else "pinhole"),
                            "valid_radius_px": sc.distortion_field(rig.cam[c]["K"], rig.cam[c]["D"], rig.cam[c]["size"])["valid_radius_px"] if np.any(rig.cam[c]["D"]) else None}
                        for c in ("cam1", "cam2")},
            "offsets": cfg["cameras"]["cam2"]["offsets"], "look_poses": [p["name"] + ":" + p["stage"] for p in cfg["cameras"]["cam2"]["look_poses"]],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "api_unverified": API_UNVERIFIED,
            "bench_pullout": cfg.get("bench_pullout") if args.bench_pullout else None, "cam1_pose_source": rig.cam1_pose_source}
    (out / "meta.json").write_text(json.dumps(sc.to_jsonable(meta), indent=1) + "\n")
    first = (sc.make_bench_plan(cfg, args.frames, args.seed, args.start) if args.bench_pullout else sc.make_plan(cfg, 1, args.seed, args.start))[0]
    scene.apply(first, sc.frame_geometry(rig, first))
    rep.orchestrator.step(rt_subframes=max(16, cfg["render"]["rt_subframes"]), delta_time=0.0)  # warm-up: shaders, first annotator buffers
    t0 = time.time()
    done = 0
    plan = sc.make_bench_plan(cfg, args.frames, args.seed, args.start) if args.bench_pullout else sc.make_plan(cfg, args.frames, args.seed, args.start)
    for spec in plan:
        i = spec["i"]
        fj = out / "frames" / f"{i:06d}.json"
        if args.resume and fj.is_file():
            continue
        geom = sc.frame_geometry(rig, spec)
        scene.apply(spec, geom)
        rep.orchestrator.step(rt_subframes=cfg["render"]["rt_subframes"], delta_time=0.0)
        rec = {"frame": i, "spec": spec, "look_pose": spec["look_pose"], "stage": spec["stage"], "plug_state": spec["plug_state"],
               "meta": {k: geom[k] for k in ("tcp_pose", "taught_nominal_tcp", "taught_retargeted_tcp", "offset_cmd", "tilt_cmd_deg", "label", "tilt_deg",
                                              "label_vs_nominal_taught", "joints_look_pose_nominal", "gripper_width_m", "T_board_cam1", "T_board_cam2", "T_board_tcp",
                                              "dist_cam2_board_centre_m", "cam2_height_above_table_m")},
               "cameras": {}}
        rec["meta"]["board_shift"] = spec["board_shift"]
        if args.bench_pullout:
            rec["meta"]["bench"] = {"kind": spec["bench_kind"], "empty_variant": spec.get("empty_variant"), "plug_state": spec["plug_state"]}
        for cam in ("cam1", "cam2"):
            m = rig.cam[cam]
            rgba = ann[cam]["rgb"].get_data()
            rgb = np.asarray(rgba)[:, :, :3].astype(np.uint8)
            if cam == "cam1":
                g = np.array(spec["lighting"]["cam1_wb_gain"])
                vg = cfg["randomization"]["lighting"].get("cam1_vignette")
                f = rgb.astype(np.float32) * g
                if vg:
                    f = f * sc.vignette_gain(f.shape[0], f.shape[1], vg["r0"], vg["strength"])
                rgb = np.clip(f, 0, 255).astype(np.uint8)
            idata = ann[cam]["inst"].get_data()
            inst = np.asarray(idata["data"]).astype(np.uint32)
            rel = f"{cam}/{i:06d}.png"
            write_png(out / rel, rgb, cfg["output"]["png_compress"])
            rel_i = None
            if cfg["output"]["save_instance_png"]:
                rel_i = f"{cam}_inst/{i:06d}.png"
                (out / rel_i).parent.mkdir(parents=True, exist_ok=True)
                write_u16(out / rel_i, np.clip(inst, 0, 65535).astype(np.uint16))
            D_eff = m["D"] if scene.lens_native[cam] else np.zeros(14)
            T_cam = geom["T_board_cam2"] if cam == "cam2" else geom["T_board_cam1"]
            anns = build_annotations(scene, cfg, cam, spec, geom, ann[cam]["bbox"].get_data(), inst, idata.get("info"), m["size"], m["K"], D_eff, T_cam)
            rec["cameras"][cam] = {"image": rel, "instance_png": rel_i, "size": list(m["size"]), "annotations": anns,
                                   "lens_rendered": "opencv_pinhole_rational" if scene.lens_native[cam] else "pinhole",
                                   "wb_gain": spec["lighting"]["cam1_wb_gain"] if cam == "cam1" else None}
        fj.write_text(json.dumps(sc.to_jsonable(rec)) + "\n")
        done += 1
        if done % 10 == 0 or done == 1:
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] frame {i} ({done}/{args.frames}) {done / el:.2f} frames/s", flush=True)
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["frames_written"] = done
    meta["seconds"] = time.time() - t0
    (out / "meta.json").write_text(json.dumps(sc.to_jsonable(meta), indent=1) + "\n")
    print(f"DONE-synth frames={done} out={out}")
    app.close()
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(sc.DEFAULT_CONFIG))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--out", default="synth-out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", type=int, default=0, help="first frame index (the frame is reproducible from seed + index)")
    ap.add_argument("--resume", action="store_true", help="skip frames whose json already exists")
    ap.add_argument("--bench-pullout", action="store_true", help="the pull-out benchmark set (config bench_pullout): approach1, offset grid + random, EMPTY holders, cam1 at the real size; --frames = the total")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, import nothing from omni")
    ap.add_argument("--allow-pinhole-fallback", action="store_true", help="if the lens schema cannot be applied, render cam2 as a pinhole")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = sc.load_config(args.config)
    if args.bench_pullout:
        cfg["render"]["cam1"]["size"] = list(cfg["bench_pullout"]["cam1_size"])
    if args.dry_run:
        return dry_run(cfg, args.frames, args.seed, bench=args.bench_pullout)
    return run(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
