#!/usr/bin/env python3
"""Build the cell 04 viewer assets: compact GLB meshes in assets/ and scene.json.

    ~/venvs/cad/bin/python build_viewer.py [--target-tris 12000]

Runs in the cad venv (trimesh, numpy). Reading the world model (yaml) and the WSG50 USD meshes needs the sim venv
(pyyaml, pxr, scipy): this script calls itself with `--dump` under ~/venvs/sim/bin/python and reads JSON back.
Moves nothing and talks to nothing. World frame of the viewer = robot base (the cell_api tcp_pose frame), z up, metres.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2]                       # .../TASK-realization
WORLD_DIR = TASK / "code/sim/world"
CABLE = TASK / "local-only/team-repo/cable-sim"
CHAL = CABLE / "Challenge_2_Cable_insertion"
URDF_MESH = Path("/tmp/claude-1000/s/849361994598/scratchpad/dec/ros2_ws/src/cell_description/meshes/uf850")
SIM_PY = Path.home() / "venvs/sim/bin/python"
ASSETS = HERE / "assets"


# ------------------------------------------------------------------ sim-venv side: world + WSG meshes
def dump() -> None:
    import numpy as np
    sys.path.insert(0, str(WORLD_DIR))
    from world import World, UF850_CHAIN
    from pxr import Usd, UsdGeom

    w = World.load()
    out = {"frames": {}, "cameras": w.cameras, "robot": w.data["robot"], "chain": UF850_CHAIN}
    for name in w.frames:
        out["frames"][name] = {"T": w.T("base", name).tolist() if name != "flange_mount" else np.eye(4).tolist(),
                               "confidence": w.frames[name].get("confidence", ""),
                               "source": w.frames[name].get("source", "")}
    out["T_base_cam2_in_flange"] = w.T("flange_mount", "cam2").tolist()
    out["tcp_offset"] = w.tcp_offset.tolist()
    # WSG50 meshes (metres, stage frame of wsg50_meshes.usdc)
    st = Usd.Stage.Open(str(CABLE / "assets/gripper/wsg50_meshes.usdc"))
    wsg = {}
    cache = UsdGeom.XformCache()
    for part in ("Housing", "Jaw"):
        root = st.GetPrimAtPath(f"/Geometry/{part}")
        rootm = np.array(cache.GetLocalToWorldTransform(root)).T
        V, F = [], []
        n = 0
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            m = UsdGeom.Mesh(prim)
            pts = np.array(m.GetPointsAttr().Get(), float)
            cnt = np.array(m.GetFaceVertexCountsAttr().Get())
            idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            M = np.array(cache.GetLocalToWorldTransform(prim)).T
            pts = (np.c_[pts, np.ones(len(pts))] @ M.T)[:, :3]
            tris, k = [], 0
            for c in cnt:
                for j in range(1, c - 1):
                    tris.append((idx[k], idx[k + j], idx[k + j + 1]))
                k += c
            V.append(pts)
            F.append(np.array(tris) + n)
            n += len(pts)
        wsg[part] = {"v": np.vstack(V).tolist(), "f": np.vstack(F).tolist()}
    out["wsg"] = wsg
    json.dump(out, sys.stdout)


# ------------------------------------------------------------------ cad-venv side
def cluster_decimate(v, f, target):
    """Vertex clustering to about `target` triangles (numpy only). Returns (v, f, keep-index of vertices)."""
    import numpy as np
    if len(f) <= target:
        return v, f, np.arange(len(v))
    lo, hi = v.min(0), v.max(0)
    ext = float(np.max(hi - lo))
    a, b = ext / 2000.0, ext / 4.0
    best = None
    for _ in range(18):
        cell = (a + b) / 2
        key = np.floor((v - lo) / cell).astype(np.int64)
        _, first, inv = np.unique(key[:, 0] * 4_000_003 * 4_000_003 + key[:, 1] * 4_000_003 + key[:, 2],
                                  return_inverse=True, return_index=True)
        nf = inv[f]
        ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        n = int(ok.sum())
        best = (inv, first, nf[ok])
        if n > target:
            a = cell
        else:
            b = cell
    inv, first, nf = best
    cnt = np.bincount(inv).astype(float)
    nv = np.zeros((len(first), 3))
    for k in range(3):
        nv[:, k] = np.bincount(inv, weights=v[:, k]) / cnt
    return nv, nf, first


def write_glb(parts, path):
    """parts: list of (vertices Nx3 m, faces, rgba or None). One GLB with one mesh per part."""
    import numpy as np
    import trimesh
    scene = trimesh.Scene()
    for i, (v, f, rgba) in enumerate(parts):
        m = trimesh.Trimesh(vertices=v, faces=f, process=False)
        if rgba is not None:
            m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile(np.array(rgba, np.uint8), (len(v), 1)))
        scene.add_geometry(m, node_name=f"p{i}", geom_name=f"p{i}")
    path.write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=False))
    return path.stat().st_size


def load_stl(path, scale, target, tf=None):
    import numpy as np
    import trimesh
    m = trimesh.load(str(path), force="mesh", process=True)
    v = np.asarray(m.vertices, float) * scale
    f = np.asarray(m.faces)
    if tf is not None:
        v = (np.c_[v, np.ones(len(v))] @ tf.T)[:, :3]
    v, f, _ = cluster_decimate(v, f, target)
    return v, f


def load_glb(path, target):
    """Returns parts [(v, f, rgba)] in metres with node transforms applied; the textures are reduced to one colour."""
    import numpy as np
    import trimesh
    sc = trimesh.load(str(path), force="scene")
    parts = []
    geoms = []
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname]
        geoms.append((g, T))
    total = sum(len(g.faces) for g, _ in geoms)
    for g, T in geoms:
        v = (np.c_[g.vertices, np.ones(len(g.vertices))] @ T.T)[:, :3]
        f = np.asarray(g.faces)
        rgba = [180, 180, 185, 255]
        try:
            mat = g.visual.material
            c = None
            if getattr(mat, "baseColorTexture", None) is not None:
                im = np.asarray(mat.baseColorTexture.convert("RGB").resize((8, 8)), float).reshape(-1, 3).mean(0)
                fac = np.array(mat.baseColorFactor[:3], float) / 255.0 if mat.baseColorFactor is not None else 1
                c = im * fac
            elif getattr(mat, "baseColorFactor", None) is not None:
                c = np.array(mat.baseColorFactor[:3], float)
            if c is not None:
                rgba = [int(x) for x in np.clip(c, 0, 255)] + [255]
        except Exception:
            pass
        share = max(200, int(target * len(f) / max(total, 1)))
        v, f, _ = cluster_decimate(v, f, share)
        if len(f):
            parts.append((v, f, rgba))
    return parts


def rotm(axis, deg):
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    return R.from_euler(axis, deg, degrees=True).as_matrix()


def P(pos_mm=(0, 0, 0), euler_xyz_deg=(0, 0, 0)):
    """Michal's part(): translate (mm -> m) and RotateXYZ."""
    import numpy as np
    from scipy.spatial.transform import Rotation as R
    T = np.eye(4)
    T[:3, :3] = R.from_euler("xyz", euler_xyz_deg, degrees=True).as_matrix()
    T[:3, 3] = np.array(pos_mm, float) * 1e-3
    return T


def T_from(xyz, rot=None):
    import numpy as np
    T = np.eye(4)
    if rot is not None:
        T[:3, :3] = rot
    T[:3, 3] = xyz
    return T


def main() -> int:
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tris", type=int, default=12000, help="triangle budget per connector or card part")
    a = ap.parse_args()
    ASSETS.mkdir(exist_ok=True)

    r = subprocess.run([str(SIM_PY), str(Path(__file__).resolve()), "--dump"], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr)
        return 1
    wd = json.loads(r.stdout)
    Tbb = np.array(wd["frames"]["board"]["T"])            # base <- board
    Tbp = Tbb @ P((-106.25, -125, 0))                      # base <- Baseplate (Michal's mm group)
    sizes = {}
    objects = []

    def add(name, fname, T, color, group, note="", confidence="medium", vcolors=False):
        objects.append({"name": name, "file": f"assets/{fname}", "T": np.round(T, 6).tolist(), "color": color,
                        "group": group, "note": note, "confidence": confidence, "vertexColors": vcolors})

    # ---- UF850 links (metres, link frames; posed by FK in the viewer)
    for i, nm in enumerate(["link_base", "link1", "link2", "link3", "link4", "link5", "link6"]):
        v, f = load_stl(URDF_MESH / "visual" / f"{nm}.stl", 1.0, 9000)
        sizes[f"{nm}.glb"] = write_glb([(v, f, None)], ASSETS / f"{nm}.glb")
        objects.append({"name": nm, "file": f"assets/{nm}.glb", "T": np.eye(4).tolist(), "color": "#e9ebee",
                        "group": "robot", "link": i - 1, "note": "UF850 visual STL (nominal URDF kinematics)",
                        "confidence": "geometry exact, pose = FK of the joints", "vertexColors": False})

    # ---- WSG50 (housing + one jaw mesh, placed by the viewer)
    for part in ("Housing", "Jaw"):
        v = np.array(wd["wsg"][part]["v"])
        f = np.array(wd["wsg"][part]["f"])
        v, f, _ = cluster_decimate(v, f, 8000)
        sizes[f"wsg_{part.lower()}.glb"] = write_glb([(v, f, None)], ASSETS / f"wsg_{part.lower()}.glb")

    # ---- board, holders, table furniture meshes (STL, mm)
    def stl_obj(name, rel, local_T, color, group, note, conf="medium", target=6000):
        v, f = load_stl(CHAL / rel, 1e-3, target)
        fname = Path(rel).stem + ".glb"
        if not (ASSETS / fname).exists():
            sizes[fname] = write_glb([(v, f, None)], ASSETS / fname)
        add(name, fname, local_T, color, group, note, conf)

    stl_obj("board", "01_Taskboard/taskboard_3-rail_version.stl", Tbp, "#3b3d42", "board",
            "task board 212.5 x 250 x 12 mm, 3-rail version", "medium (xy, yaw), low (z)", 9000)
    d_sfp = np.array(wd["frames"]["holder_sfp"]["T"])[:3, 3] - (Tbb @ P((62 - 106.25 + 106.25, 72.5 - 125 + 125, 12)))[:3, 3]
    # shift of the real SFP holder against Michal's model, expressed in the board frame
    mich = np.array([(62 - 106.25) * 1e-3, (72.5 - 125) * 1e-3, 0.012])
    real_board = np.linalg.inv(Tbb) @ np.append(np.array(wd["frames"]["holder_sfp"]["T"])[:3, 3], 1)
    shift = real_board[:3] - mich
    shift[2] = 0.0
    Tshift = T_from(shift)
    for label, pos, yaw_off, S in (("sfp", (62, 72.5, 12), 16.5, Tshift), ("sc", (172, 27.5, 12), 14, np.eye(4))):
        park = Tbb @ S @ P((-106.25, -125, 0)) @ P(pos)
        stl_obj(f"holder_{label}_base", "02_Board_attachments/cable_end_holder_part1_base.stl",
                park @ P((0, -17.5, 0), (0, 0, 90)), "#5d6670", "holders",
                "cable end holder " + ("(real position from cam1)" if label == "sfp" else "(Michal's position, confirmed 1.8 mm)"))
        stl_obj(f"holder_{label}_clamp", f"02_Board_attachments/cable_end_holder_part2_{label.upper()}_end_clamp.stl",
                park @ P((0, yaw_off, 5), (0, 0, -90)), "#6c7580", "holders", "holder clamp")
    card = Tbp @ P((60, 185, 0))
    stl_obj("nic_holder_base", "02_Board_attachments/card_holder_part1_base.stl", card @ P((0, 0, 4)), "#5d6670", "holders", "NIC holder base")
    stl_obj("nic_holder_clamp", "02_Board_attachments/card_holder_part2_card_clamp.stl", card @ P((0, 0, 16)), "#6c7580", "holders", "NIC holder clamp")

    # ---- GLB models (NIC, SC adapter, plugs), geometry decimated, textures reduced to one colour per part
    def glb_obj(name, rel, T, group, note, conf="medium"):
        parts = load_glb(CHAL / rel, a.target_tris)
        fname = Path(rel).stem + ".glb"
        sizes[fname] = write_glb(parts, ASSETS / fname)
        add(name, fname, T, "#bbbbbb", group, note, conf, vcolors=True)

    glb_obj("nic_card", "03_Card_and_connectors/NIC_card/NIC_card.glb", card @ P((1, 0, 104), (-90, 0, -90)), "ports",
            "NIC card, port A = SFP cage", "medium")
    glb_obj("sc_adapter", "03_Card_and_connectors/SC_port/SC_port.glb", Tbp @ P((150, 180, 12)) @ P((0, 0, 4.5), (90, 0, 0)), "ports",
            "blue SC adapter, port B", "medium")
    glb_obj("sfp_plug", "03_Card_and_connectors/SFP_module_connector/SFP_module_connector.glb",
            Tbb @ Tshift @ P((-106.25, -125, 0)) @ P((62, 56, 48), (45, 0, 180)), "plugs",
            "SFP plug, parked in its holder (grasp1 grip point on the real holder)", "medium")
    glb_obj("sc_plug", "03_Card_and_connectors/SC_plug_connector/SC_plug_connector.glb",
            Tbp @ P((172, 22, 35)) @ P((0, 0, 0), (90, 45, 90)), "plugs",
            "SC plug, parked (not taught yet)", "low")

    # ---- table, bench, camera post (boxes, Michal's layout in the board frame; bench from our fitted base)
    board_left, board_top = -0.10625, 0.125
    far_edge = board_top + 0.030
    short_edge = board_left + 0.290 + 0.275
    tc = np.array([short_edge - 0.715, far_edge - 0.35, 0.0])
    boxes = []

    def box(name, T, size, color, group, note, conf):
        boxes.append({"name": name, "T": np.round(T, 6).tolist(), "size": size, "color": color, "group": group,
                      "note": note, "confidence": conf})
    box("table_top", Tbb @ T_from((tc[0], tc[1], -0.0125)), [1.43, 0.70, 0.025], "#d8d3c4", "table",
        "tabletop, 1430 x 700 mm estimated by Michal", "low")
    # bench: robot base sits at (0.5, 0.11, 0.015) with yaw 180 deg in the bench frame (build_cell.py)
    T_bench_base = T_from((0.5, 0.11, 0.015), rotm("z", 180))
    Tbench = np.array(wd["frames"]["base"]["T"]) @ np.linalg.inv(T_bench_base)
    box("bench_top", Tbench @ T_from((0.73, 0.02, -0.0225)), [0.69, 1.2, 0.045], "#8c5a2f", "table",
        "robot bench, placed from the fitted base (Michal's bench layout)", "low")
    box("breadboard", Tbench @ T_from((0.73, 0.02, 0.0075)), [0.67, 1.02, 0.015], "#7e858a", "table",
        "perforated mounting plate", "low")
    mast_y = board_top + 0.015
    box("post_foot", Tbb @ T_from((board_left + 0.145, mast_y, 0.015)), [0.29, 0.03, 0.03], "#9aa3a8", "post",
        "camera post foot, aluminium profile", "medium")
    box("post_column", Tbb @ T_from((0.09, mast_y, 0.54)), [0.03, 0.03, 1.02], "#9aa3a8", "post",
        "camera post column (870 mm optical centre in Michal's model)", "medium")
    box("post_arm", Tbb @ T_from((0.09, mast_y - 0.056, 0.913)), [0.03, 0.115, 0.03], "#9aa3a8", "post", "camera arm", "low")

    # ---- reference trajectory
    tj = json.loads((WORLD_DIR / "trajectories/pullplace_ref.json").read_text())
    samples = tj["trajectory"]["samples"]
    t_play = np.array([s["t_play_s"] for s in samples])
    t_orig = np.array([s["t_orig_s"] for s in samples])

    def to_play(t_o):
        return float(np.interp(t_o, t_orig, t_play))
    keys = []
    for k in tj["key_poses"]:
        if k["kind"] == "pose":
            keys.append({"name": k["name"], "t_play_s": round(to_play(k["t_s"]), 2), "joints": [round(x, 5) for x in k["joints_rad"]],
                         "tcp": [round(x, 5) for x in k["tcp_base"]], "width": k.get("gripper_width_m"),
                         "anchor": k.get("anchor")})
    grips = [k for k in tj["key_poses"] if k["kind"] == "gripper"]
    t_ins = next(k["t_s"] for k in tj["key_poses"] if k.get("name") == "lin_insert_deep")
    t_grab = next(g["t_s"] for g in grips if g.get("grip_detected"))
    t_rel = next(g["t_s"] for g in grips if g["t_s"] > t_ins and g.get("asked_width_m", 0) > 0.01)
    traj = {"rate_hz": tj["trajectory"]["rate_hz"],
            "t": [round(float(x), 2) for x in t_play],
            "q": [[round(x, 5) for x in s["joints_rad"]] for s in samples],
            "w": [round(float(s["gripper_width_m"]), 5) for s in samples],
            "tcp_xyz": [[round(x, 4) for x in s["tcp_base_fk"][:3]] for s in samples],
            "stage": [s["stage_to"] for s in samples],
            "plug_attach": {"t0": round(to_play(t_grab), 2), "t1": round(to_play(t_rel), 2)}}

    # ---- cameras (fixed cam1 and flange cam2) and frames
    cams = {}
    for nm, c in wd["cameras"].items():
        i = c["intrinsics"]
        fov_v = 2 * np.degrees(np.arctan(c["size"][1] / 2 / i["fy"]))
        cams[nm] = {"T": wd["frames"][nm]["T"] if nm == "cam1" else wd["T_base_cam2_in_flange"],
                    "mount": c["mount"], "size": c["size"], "fov_v_deg": round(float(fov_v), 1),
                    "model": c.get("model", ""), "confidence": i.get("confidence", "")}
    frames = {k: {"T": np.round(np.array(v["T"]), 6).tolist(), "confidence": v["confidence"]}
              for k, v in wd["frames"].items() if k not in ("flange_mount", "scene_world", "table", "cam1", "cam2")}

    scene = {"schema": "cell04-viewer/1", "world_frame": "base (cell_api tcp_pose frame), metres, z up",
             "objects": objects, "boxes": boxes, "frames": frames, "cameras": cams,
             "robot": {"chain": wd["chain"], "tcp_offset": wd["tcp_offset"], "home_joints": wd["robot"]["home"]["joints_rad"],
                       "live_state_not_home": wd["robot"]["home"].get("live_state_not_home", {}),
                       "tcp_offset_note": wd["robot"]["tcp_offset"].get("confidence")},
             "wsg": {"housing_file": "assets/wsg_housing.glb", "jaw_file": "assets/wsg_jaw.glb",
                     "housing_in_flange": T_from((0, 0, 0.024 + 0.0725), rotm("x", 180)).tolist(),
                     "stroke": 0.11},
             "key_poses": keys, "trajectory": traj}
    (HERE / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    total = sum(sizes.values()) + (HERE / "scene.json").stat().st_size
    for k, v in sorted(sizes.items()):
        print(f"{k:42s} {v / 1024:8.0f} kB")
    print(f"scene.json {(HERE / 'scene.json').stat().st_size / 1024:.0f} kB; total {total / 1e6:.2f} MB; "
          f"plug attach {traj['plug_attach']}; objects {len(objects)} boxes {len(boxes)}")
    return 0


if __name__ == "__main__":
    if "--dump" in sys.argv:
        dump()
    else:
        sys.exit(main())
