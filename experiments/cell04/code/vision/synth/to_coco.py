#!/usr/bin/env python3
"""Convert the output of replicator_cell04.py into training formats. Pure python (numpy, cv2 only for the C1 jpeg copies).

  python3 to_coco.py coco  --src OUT --dst DIR [--camera cam2] [--val-fraction 0.1] [--keep-outside-valid] [--no-keypoints]
      -> DIR/<camera>_train.json, DIR/<camera>_val.json : COCO detection + keypoints (file_name relative to OUT)
  python3 to_coco.py c1    --src OUT --dst DIR [--max-tilt 0.1] [--jpeg-quality 95]
      -> DIR/c1-<pose>-synth/{images/NNNN_cam2.jpg, images/NNNN_cam1.jpg, labels.jsonl, meta.json}: the dataset format of
         code/vision/c1/collect_c1.py (train_c1.py pools such folders with real ones)
  python3 to_coco.py bench --src OUT [--dst DIR] [--quality 90]
      -> the pull-out benchmark set (replicator_cell04.py --bench-pullout): OUT/bench_labels.jsonl + OUT/bench_meta.json + OUT/coco/{cam1,cam2}_{train,val}.json;
         with --dst also DIR/{cam1,cam2}/<id>.jpg (quality 90), frames/ (json with .jpg image paths: DIR is a source of dataset.from_synth_run), the same
         bench_labels.jsonl / bench_meta.json and DIR/coco/ (file_name .jpg)
  python3 to_coco.py merge A.json B.json [...] --out M.json
      -> one COCO file (ids renumbered); used to mix synthetic with real labelled frames. Image paths stay relative to each source's
         root: pass --prefix A=real/ --prefix B=synth/ to rewrite file_name.

Categories and keypoint names come from OUT/meta.json (written by the generator), so the export follows the config.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth_core as sc  # noqa: E402  (also puts code/vision/c1 on the path)
import geometry as geo  # noqa: E402

KEYS = geo.KEYS


def load_run(src):
    src = Path(src)
    meta = json.loads((src / "meta.json").read_text())
    frames = [json.loads(p.read_text()) for p in sorted((src / "frames").glob("*.json"))]
    return meta, frames


def coco_categories(meta, keypoints=True):
    cats = []
    for k, c in enumerate(meta["categories"], 1):
        d = {"id": k, "name": c["name"], "supercategory": "cell04"}
        if keypoints:
            d["keypoints"] = list(c["keypoints"])
            d["skeleton"] = []
        cats.append(d)
    return cats


def to_coco(meta, frames, camera="cam2", val_fraction=0.1, keep_outside_valid=False, keypoints=True):
    """-> (train, val) COCO dicts. A frame is validation when frame_index % round(1/val_fraction) == 0 (deterministic)."""
    cats = coco_categories(meta, keypoints)
    cid = {c["name"]: c["id"] for c in cats}
    kpn = {c["name"]: c["keypoints"] for c in meta["categories"]}
    mod = max(2, round(1.0 / val_fraction)) if val_fraction > 0 else 0
    out = {"train": {"images": [], "annotations": []}, "val": {"images": [], "annotations": []}}
    ids = {"train": [0, 0], "val": [0, 0]}
    for fr in frames:
        cam = fr["cameras"].get(camera)
        if cam is None:
            continue
        split = "val" if mod and fr["frame"] % mod == 0 else "train"
        ids[split][0] += 1
        img_id = ids[split][0]
        W, H = cam["size"]
        out[split]["images"].append({"id": img_id, "file_name": cam["image"], "width": W, "height": H, "frame": fr["frame"], "synthetic": True,
                                     "look_pose": fr["look_pose"], "plug_state": fr["plug_state"], "lens": cam.get("lens_rendered")})
        for a in cam["annotations"]:
            if a.get("outside_valid_lens") and not keep_outside_valid:
                continue
            x0, y0, x1, y1 = a["bbox_xyxy"]
            ids[split][1] += 1
            ann = {"id": ids[split][1], "image_id": img_id, "category_id": cid[a["category"]], "bbox": [x0, y0, x1 - x0, y1 - y0],
                   "area": (x1 - x0) * (y1 - y0), "iscrowd": 0, "synthetic": True, "bbox_source": a["bbox_source"], "occlusion": a.get("occlusion")}
            if keypoints:
                by = {k["name"]: k for k in a.get("keypoints", [])}
                flat, nvis = [], 0
                for n in kpn[a["category"]]:
                    k = by.get(n)
                    if k and k["v"] > 0:
                        flat += [round(k["x"], 2), round(k["y"], 2), int(k["v"])]
                        nvis += 1
                    else:
                        flat += [0, 0, 0]
                ann["keypoints"], ann["num_keypoints"] = flat, nvis
            out[split]["annotations"].append(ann)
    res = []
    for split in ("train", "val"):
        res.append({"info": {"description": "cell04 synthetic (Isaac Sim Replicator)", "camera": camera, "split": split, "seed": meta.get("seed"),
                             "image_root": "the --src folder of the export"},
                    "licenses": [], "categories": cats, **out[split]})
    return res[0], res[1]


def merge_coco(files, prefixes=None):
    """merge COCO dicts with equal category lists; ids renumbered. prefixes: list of strings prepended to file_name (or None)."""
    prefixes = prefixes or [""] * len(files)
    base = files[0]
    merged = {"info": {"description": "merged", "sources": len(files)}, "licenses": [], "categories": base["categories"], "images": [], "annotations": []}
    img_n = ann_n = 0
    for d, pre in zip(files, prefixes):
        if [(c["name"], c.get("keypoints")) for c in d["categories"]] != [(c["name"], c.get("keypoints")) for c in base["categories"]]:
            raise SystemExit("merge: category / keypoint lists differ between the files")
        remap = {}
        for im in d["images"]:
            img_n += 1
            remap[im["id"]] = img_n
            merged["images"].append({**im, "id": img_n, "file_name": pre + im["file_name"]})
        for a in d["annotations"]:
            ann_n += 1
            merged["annotations"].append({**a, "id": ann_n, "image_id": remap[a["image_id"]]})
    return merged


# ---------------------------------------------------------------- C1
STAGE_PLUG_STATE = {"grasp": "holder", "pre_insert": "gripper"}  # what the real C1 data always shows


def c1_rows(meta, frames, max_tilt=0.1, all_plug_states=False):
    """-> {pose: [frames]} of the C1 look poses whose tilt is below max_tilt (the model predicts yaw only). By default only the physically
    possible plug state of the stage is kept (grasp: plug in the holder, pre_insert: plug in the gripper), as in the real collection."""
    by = {}
    for fr in frames:
        m = fr["meta"]
        if m["tilt_deg"] > max_tilt or "cam2" not in fr["cameras"]:
            continue
        if not all_plug_states and STAGE_PLUG_STATE.get(fr["stage"]) not in (None, fr["plug_state"]):
            continue
        by.setdefault(fr["look_pose"], []).append(fr)
    return by


def write_c1(src, dst, meta, frames, max_tilt=0.1, jpeg_quality=95, all_plug_states=False):
    src, dst = Path(src), Path(dst)
    try:
        import cv2
    except ImportError:
        cv2 = None
    off = meta.get("offsets") or {"xyz_mm": 10.0, "yaw_deg": 8.0}
    bounds = {"xy_mm": off["xyz_mm"], "z_mm": off["xyz_mm"], "yaw_deg": off["yaw_deg"]}
    stage_of = {}
    for lp in meta.get("look_poses", []):
        n, st = lp.split(":")
        stage_of[n] = st
    made = []
    for pose, frs in c1_rows(meta, frames, max_tilt, all_plug_states).items():
        d = dst / f"c1-{pose}-synth"
        (d / "images").mkdir(parents=True, exist_ok=True)
        lines = []
        for k, fr in enumerate(sorted(frs, key=lambda f: f["frame"])):
            m = fr["meta"]
            names = {}
            for cam in ("cam2", "cam1"):
                c = fr["cameras"].get(cam)
                if c is None:
                    continue
                rel = f"images/{k:04d}_{cam}.jpg"
                names[cam] = rel
                if cv2 is not None:
                    img = cv2.imread(str(src / c["image"]))
                    cv2.imwrite(str(d / rel), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                else:
                    shutil.copy(src / c["image"], d / rel)
            lab = {k_: m["label"][k_] for k_ in KEYS}
            lines.append(json.dumps({"i": k, "t": meta.get("started"), "pose": pose, "stage": fr["stage"], "cam2": names["cam2"], "cam1": names.get("cam1"),
                                     "offset_cmd": m["offset_cmd"], "target_tcp": m["tcp_pose"], "label": lab, "label_from_cmd": lab,
                                     "tilt_deg": m["tilt_deg"], "synthetic": True, "plug_state": fr["plug_state"], "board_shift": m["board_shift"],
                                     "source_frame": fr["frame"]}))
        (d / "labels.jsonl").write_text("\n".join(lines) + "\n")
        taught = frs[0]["meta"]["taught_nominal_tcp"]
        (d / "meta.json").write_text(json.dumps({
            "kind": "c1-offset", "version": 1, "synthetic": True, "pose": pose, "stage": stage_of.get(pose, frs[0]["stage"]), "taught_tcp": taught,
            "bounds": bounds, "label": "tool-frame move (dx_mm, dy_mm, dz_mm, dyaw_deg) that brings the arm back to the (board-relative) taught pose",
            "seed": meta.get("seed"), "samples_done": len(lines), "cam2_mask_bottom_frac": 0.5,
            "note": "rendered, not grabbed: the gripper plate in the lower half of cam2 is the sim model, not the real one; cam1 images are at the render size of the "
                    "generator (default 960x600, real cam1 frames are 1920x1200)", "plug_states_kept": "all" if all_plug_states else "stage-consistent"}, indent=1) + "\n")
        made.append(str(d))
    return made


# ---------------------------------------------------------------- pull-out benchmark export (plan pose-pullout-benchmark P.T4)
BENCH_STATE = {"holder": "FULL", "empty": "EMPTY"}


def bench_rows(meta, frames, ext, name):
    """one row per frame for the benchmark loader: id, source, look_pose, the C1 label (dx_mm dy_mm dz_mm dyaw_deg = the correction, sign convention of
    code/vision/c1/geometry.py), state FULL|EMPTY, cam1 / cam2 file names (relative to the folder), and the commanded offset and design info"""
    rows = []
    for fr in sorted(frames, key=lambda f: f["frame"]):
        m = fr["meta"]
        b = m.get("bench") or {}
        row = {"id": f"{name}-{fr['frame']:06d}", "source": "synth", "look_pose": fr["look_pose"]}
        row.update({k: round(float(m["label"][k]), 4) + 0.0 for k in KEYS})
        row.update({"state": BENCH_STATE[fr["plug_state"]], "cam1": f"cam1/{fr['frame']:06d}.{ext}", "cam2": f"cam2/{fr['frame']:06d}.{ext}",
                    "offset_cmd": {k: round(float(m["offset_cmd"][k]), 4) + 0.0 for k in KEYS}, "tilt_deg": m["tilt_deg"], "frame": fr["frame"],
                    "design": b.get("kind"), "empty_variant": b.get("empty_variant"), "cam1_provisional": True})
        rows.append(row)
    return rows


def write_bench(src, dst=None, quality=90, name=None):
    src = Path(src)
    meta, frames = load_run(src)
    name = name or src.name
    bm = {"kind": "pullout-bench-synth", "name": name, "look_pose": frames[0]["look_pose"], "n_frames": len(frames), "seed": meta.get("seed"),
          "label": "dx_mm dy_mm dz_mm dyaw_deg = the correction that brings the gripper back to the taught pose (tool frame, code/vision/c1/geometry.py); "
                   "offset_cmd = what was commanded (the displacement from the taught pose)",
          "state": "FULL = plug 1 in its holder; EMPTY = holder empty (plug absent, or lying on the table: empty_variant)",
          "cam1_provisional": True,
          "cam1_note": "cam1 pose is a provisional refit from 4 hand-picked board corners of a real frame (README 'cam1 scale'): the calibrated pose is stale (cam1 was moved). "
                       "Treat every cam1 result on this set as provisional; cam2 labels do not depend on it.",
          "cam1_pose_source": meta.get("cam1_pose_source"), "cameras": meta.get("cameras"), "bench": meta.get("bench_pullout"),
          "label_vs_world": "labels are exact for the rendered scene; the world model itself is 1-2 cm off the real cell (README 'Check against real frames')"}
    out = []
    for d, ext in ((src, "png"), (Path(dst) if dst else None, "jpg")):
        if d is None:
            continue
        d.mkdir(parents=True, exist_ok=True)
        (d / "bench_labels.jsonl").write_text("\n".join(json.dumps(r) for r in bench_rows(meta, frames, ext, name)) + "\n")
        (d / "bench_meta.json").write_text(json.dumps(bm, indent=1) + "\n")
        out.append(str(d / "bench_labels.jsonl"))
    for cam in ("cam1", "cam2"):
        tr, va = to_coco(meta, frames, cam, 0.1, False, True)
        for sub, jpg in ((src / "coco", False),) + (((Path(dst) / "coco", True),) if dst else ()):
            sub.mkdir(parents=True, exist_ok=True)
            for nm, dd in (("train", tr), ("val", va)):
                dd = json.loads(json.dumps(dd))
                if jpg:
                    for im in dd["images"]:
                        im["file_name"] = im["file_name"].replace(".png", ".jpg")
                (sub / f"{cam}_{nm}.json").write_text(json.dumps(dd))
    if dst:
        import cv2
        dst = Path(dst)
        shutil.copy(src / "meta.json", dst / "meta.json")
        (dst / "frames").mkdir(exist_ok=True)
        for fr in frames:
            n = fr["frame"]
            for cam, c in fr["cameras"].items():
                (dst / cam).mkdir(exist_ok=True)
                img = cv2.imread(str(src / c["image"]))
                cv2.imwrite(str(dst / cam / f"{n:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
                c["image"] = f"{cam}/{n:06d}.jpg"
                c["instance_png"] = None
            (dst / "frames" / f"{n:06d}.json").write_text(json.dumps(fr) + "\n")
    return out


# ---------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("coco")
    a.add_argument("--src", required=True)
    a.add_argument("--dst", required=True)
    a.add_argument("--camera", default="cam2", choices=["cam1", "cam2"])
    a.add_argument("--val-fraction", type=float, default=0.1)
    a.add_argument("--keep-outside-valid", action="store_true")
    a.add_argument("--no-keypoints", action="store_true")
    b = sub.add_parser("c1")
    b.add_argument("--src", required=True)
    b.add_argument("--dst", required=True)
    b.add_argument("--max-tilt", type=float, default=0.1)
    b.add_argument("--jpeg-quality", type=int, default=95)
    b.add_argument("--all-plug-states", action="store_true", help="also keep frames whose plug state does not match the stage (held plug at grasp, ...)")
    e = sub.add_parser("bench")
    e.add_argument("--src", required=True)
    e.add_argument("--dst", default=None)
    e.add_argument("--quality", type=int, default=90)
    e.add_argument("--name", default=None)
    c = sub.add_parser("merge")
    c.add_argument("files", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--prefix", action="append", default=[], help="NAME=PREFIX, one per input file in order (NAME is ignored, order counts)")
    args = ap.parse_args(argv)
    if args.cmd == "coco":
        meta, frames = load_run(args.src)
        tr, va = to_coco(meta, frames, args.camera, args.val_fraction, args.keep_outside_valid, not args.no_keypoints)
        dst = Path(args.dst)
        dst.mkdir(parents=True, exist_ok=True)
        for name, d in (("train", tr), ("val", va)):
            (dst / f"{args.camera}_{name}.json").write_text(json.dumps(d))
            print(f"{dst / f'{args.camera}_{name}.json'}: {len(d['images'])} images, {len(d['annotations'])} annotations")
    elif args.cmd == "bench":
        for f in write_bench(args.src, args.dst, args.quality, args.name):
            print("wrote", f)
    elif args.cmd == "c1":
        meta, frames = load_run(args.src)
        for d in write_c1(args.src, args.dst, meta, frames, args.max_tilt, args.jpeg_quality, args.all_plug_states):
            print("wrote", d)
    else:
        files = [json.loads(Path(f).read_text()) for f in args.files]
        pre = [p.split("=", 1)[1] for p in args.prefix] or None
        Path(args.out).write_text(json.dumps(merge_coco(files, pre)))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
