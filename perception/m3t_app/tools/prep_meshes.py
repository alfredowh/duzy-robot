#!/usr/bin/env python3
"""
prep_meshes.py - turn CAD exports (.glb / .stl) into tracker-ready meshes for M3T.

What it does, per body:
  1. loads .glb (keeps node names and node transforms) and/or .stl
  2. converts to metres and to a Z-up CAD frame (glTF is Y-up by spec)
  3. groups parts into bodies (by node-name patterns from a YAML map, or 1 node = 1 body)
  4. cleans the mesh (merge vertices, drop degenerate/duplicate faces, fix normals)
  5. decimates to a target face count (quadric decimation)
  6. re-expresses the mesh in its own body frame:
       origin "centroid"  : body centroid, axes parallel to the CAD frame (default)
       origin "top_face"  : centre of the bounding-box top face, z pointing down (into a port)
       origin "cad"       : keep the CAD origin
       or an explicit 4x4 T_cad_body in the YAML map
  7. writes <body>.obj (metres), an M3T-style <body>.yaml metafile,
     bodies.yaml (all T_cad_body + sanity numbers) and preview.glb (all bodies back in CAD frame)

Usage examples
  python prep_meshes.py board.glb --out meshes
  python prep_meshes.py board.glb --map bodies_map.yaml --target-faces 10000 --out meshes
  python prep_meshes.py adapter.stl sfp.stl --stl-unit mm --out meshes
  python prep_meshes.py board.glb --list            # just print node names and sizes
  python prep_meshes.py a.glb b.glb --one-body-per-file --out meshes   # each file = one body

Map file (bodies_map.yaml) example
  bodies:
    portB_assembly:
      match: ["adapter", "sc_holder"]     # case-insensitive substrings or regexes of node names
      origin: top_face                    # port frame: z points into the port
    card_assembly:
      match: ["card", "sfp", "bracket"]
      origin: top_face
    board:
      match: ["board", "base"]
      origin: centroid
  defaults:
    target_faces: 10000

Check before trusting the output:
  * open preview.glb in any viewer (Blender, https://gltf-viewer.donmccurdy.com) and confirm
    parts sit where they belong;
  * compare the printed extents (mm) with 2-3 caliper measurements of the real parts;
  * if a .glb was exported already Z-up, run with --no-yup-to-zup.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml

# glTF is Y-up; CAD/robotics frames are usually Z-up.
# (x, y, z)_gltf -> (x, -z, y)_zup  (same convention as Blender's glTF importer)
R_YUP_TO_ZUP = np.array([[1, 0, 0, 0],
                         [0, 0, -1, 0],
                         [0, 1, 0, 0],
                         [0, 0, 0, 1]], dtype=float)

UNIT_TO_M = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "in": 0.0254}


# ----------------------------------------------------------------------------- loading
def load_glb_parts(path, yup_to_zup=True):
    """Return list of (node_name, Trimesh in metres, Z-up CAD frame)."""
    scene = trimesh.load(path, force="scene")
    parts = []
    for node in scene.graph.nodes_geometry:
        T, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh):
            continue  # skip point clouds / paths
        m = geom.copy()
        m.apply_transform(T)                 # node transform -> glTF world (metres by spec)
        if yup_to_zup:
            m.apply_transform(R_YUP_TO_ZUP)
        parts.append((str(node), m))
    return parts


def load_stl_parts(path, unit="mm", split=False):
    """STL has no units and no names: scale explicitly; name = file stem."""
    m = trimesh.load(path, force="mesh")
    m.apply_scale(UNIT_TO_M[unit])
    if not split:
        return [(Path(path).stem, m)]
    comps = m.split(only_watertight=False)
    return [(f"{Path(path).stem}_{i}", c) for i, c in enumerate(comps)]


# ----------------------------------------------------------------------------- processing
def clean(mesh):
    mesh = mesh.copy()
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)          # consistent counter-clockwise winding, outward normals
    return mesh


def decimate(mesh, target_faces):
    if target_faces is None or len(mesh.faces) <= target_faces:
        return mesh
    try:
        out = mesh.simplify_quadric_decimation(face_count=int(target_faces))
    except TypeError:  # older trimesh signature
        out = mesh.simplify_quadric_decimation(int(target_faces))
    trimesh.repair.fix_normals(out)
    return out


def body_frame(mesh, origin):
    """Return T_cad_body (4x4) for the requested origin convention."""
    T = np.eye(4)
    if isinstance(origin, (list, np.ndarray)):
        T = np.asarray(origin, dtype=float).reshape(4, 4)
    elif origin == "cad":
        pass
    elif origin == "centroid":
        T[:3, 3] = mesh.centroid if mesh.is_watertight else mesh.bounds.mean(axis=0)
    elif origin == "top_face":
        lo, hi = mesh.bounds
        T[:3, 3] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]]
        # z axis pointing down (into the port), x kept along CAD x, right-handed
        T[:3, :3] = np.array([[1, 0, 0],
                              [0, -1, 0],
                              [0, 0, -1]], dtype=float)
    else:
        raise ValueError(f"unknown origin '{origin}'")
    return T


def matches(name, patterns):
    return any(re.search(p, name, flags=re.IGNORECASE) for p in patterns)


# ----------------------------------------------------------------------------- output
def m3t_metafile(obj_name):
    """M3T-style body metafile (cv::FileStorage YAML). Key names as in the M3T examples -
    verify against M3T/include/m3t/body.h if loading fails."""
    I = " ".join(["1.", "0.", "0.", "0.", "0.", "1.", "0.", "0.",
                  "0.", "0.", "1.", "0.", "0.", "0.", "0.", "1."]).replace(" ", ", ")
    return (
        "%YAML:1.2\n"
        f'geometry_path: "{obj_name}"\n'
        "geometry_unit_in_meter: 1.0\n"
        "geometry_counterclockwise: 1\n"
        "geometry_enable_culling: 1\n"
        "geometry2body_pose: !!opencv-matrix\n"
        "  rows: 4\n  cols: 4\n  dt: d\n"
        f"  data: [ {I} ]\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help=".glb/.gltf/.stl files")
    ap.add_argument("--map", help="YAML file grouping node names into bodies")
    ap.add_argument("--out", default="meshes", help="output directory")
    ap.add_argument("--target-faces", type=int, default=10000)
    ap.add_argument("--stl-unit", default="mm", choices=list(UNIT_TO_M))
    ap.add_argument("--split-stl", action="store_true", help="split each STL into connected components")
    ap.add_argument("--no-yup-to-zup", action="store_true", help="GLB is already Z-up")
    ap.add_argument("--default-origin", default="centroid", choices=["centroid", "top_face", "cad"])
    ap.add_argument("--list", action="store_true", help="only list parts and exit")
    ap.add_argument("--only-mapped", action="store_true",
                    help="drop parts that match no body in --map (instead of making them bodies)")
    ap.add_argument("--one-body-per-file", action="store_true",
                    help="merge all parts of each input file into one body named after the file")
    args = ap.parse_args()

    # 1. load everything into one list of named parts in the CAD frame (metres, Z-up)
    parts = []
    for p in args.inputs:
        ext = Path(p).suffix.lower()
        if ext in (".glb", ".gltf"):
            new = load_glb_parts(p, yup_to_zup=not args.no_yup_to_zup)
        elif ext == ".stl":
            new = load_stl_parts(p, args.stl_unit, args.split_stl)
        else:
            sys.exit(f"unsupported file type: {p}")
        if args.one_body_per_file and new:
            new = [(Path(p).stem, trimesh.util.concatenate([m for _, m in new]))]
        parts += new

    print(f"{'part':40s} {'faces':>8s}  extents [mm]")
    for name, m in parts:
        ext_mm = np.round(m.extents * 1e3, 2)
        print(f"{name[:40]:40s} {len(m.faces):8d}  {ext_mm}")
    if args.list:
        return

    # 2. group parts into bodies
    cfg = yaml.safe_load(open(args.map)) if args.map else {}
    body_cfg = (cfg or {}).get("bodies", {})
    target_default = (cfg or {}).get("defaults", {}).get("target_faces", args.target_faces)

    groups, used = {}, set()
    for bname, bc in body_cfg.items():
        sel = [(n, m) for n, m in parts if matches(n, bc.get("match", [bname]))]
        if not sel:
            print(f"WARNING: body '{bname}' matched no parts")
            continue
        groups[bname] = (sel, bc)
        used.update(n for n, _ in sel)
    for n, m in parts:                         # unmatched parts become their own bodies
        if n not in used and not (args.only_mapped and body_cfg):
            safe = re.sub(r"[^A-Za-z0-9_]+", "_", n).strip("_") or "part"
            groups.setdefault(safe, ([], {}))[0].append((n, m))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, preview = {}, trimesh.Scene()

    # 3. process each body
    for bname, (sel, bc) in groups.items():
        mesh = trimesh.util.concatenate([m for _, m in sel])
        mesh = clean(mesh)
        n_in = len(mesh.faces)
        mesh = decimate(mesh, bc.get("target_faces", target_default))
        T_cad_body = body_frame(mesh, bc.get("origin", args.default_origin))
        local = mesh.copy()
        local.apply_transform(np.linalg.inv(T_cad_body))   # vertices now in body frame

        obj_name = f"{bname}.obj"
        local.export(out / obj_name)
        (out / f"{bname}.yaml").write_text(m3t_metafile(obj_name))

        back = local.copy()
        back.apply_transform(T_cad_body)
        back.visual.face_colors = trimesh.visual.random_color()
        preview.add_geometry(back, node_name=bname)

        summary[bname] = {
            "parts": [n for n, _ in sel],
            "faces_in": int(n_in),
            "faces_out": int(len(local.faces)),
            "watertight": bool(local.is_watertight),
            "extents_mm": [round(float(v), 2) for v in mesh.extents * 1e3],
            "T_cad_body": np.round(T_cad_body, 6).tolist(),
        }
        flag = "" if local.is_watertight else "   <-- not watertight (OK for silhouettes, check visually)"
        print(f"body {bname:28s} {n_in:7d} -> {len(local.faces):6d} faces{flag}")

    yaml.safe_dump({"units": "metres", "frame": "CAD, Z-up", "bodies": summary},
                   open(out / "bodies.yaml", "w"), sort_keys=False)
    # glTF viewers treat +Y as up: rotate the Z-up CAD frame back so the preview stands upright
    preview.apply_transform(np.linalg.inv(R_YUP_TO_ZUP))
    preview.export(out / "preview.glb")
    print(f"\nwrote {len(groups)} bodies to {out}/  (open preview.glb to check placement)")


if __name__ == "__main__":
    main()
