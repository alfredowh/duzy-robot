#!/usr/bin/env python3
"""Merge COCO json sets (the synth to_coco output + hand labels) into the YOLOX dataset layout of exp_c02.py.

    python merge_coco.py --synth <coco dir or json> [--synth ...] [--hand <coco json>]... --out c2_data [--val-frac 0.1] [--seed 0] [--copy] [--dry-run]

A COCO input is a json file (images[].file_name relative to the json's folder or to its `images/` sibling) or a folder holding
`annotations.json` / `instances*.json`. Category NAMES are matched to classes.txt (the 6 classes); a name outside the list is an error
(fail closed, so a typo in a label tool cannot silently drop a class). Hand labels: label any real cam1 / cam2 frame (stage 11 output) in
CVAT / Label Studio / labelme-to-coco, export COCO json, pass it with --hand. The val split takes only real (--hand) images when there are
at least 5 of them, else a seeded random fraction of all images. Images are symlinked (--copy copies). Output: <out>/annotations/instances_{train,val}.json,
<out>/{train,val}/, <out>/summary.json. stdlib only. Exit 2 with MISSING when an input is absent.
"""
import argparse
import json
import pathlib
import random
import shutil
import sys

CLASSES = [c.strip() for c in (pathlib.Path(__file__).with_name("classes.txt")).read_text().split() if c.strip()]


def find_json(p: pathlib.Path):
    if p.is_file():
        return p
    for name in ("annotations.json", "instances.json"):
        if (p / name).is_file():
            return p / name
    c = sorted(p.glob("**/instances*.json")) if p.is_dir() else []
    return c[0] if c else None


def load(path: pathlib.Path, source: str):
    d = json.loads(path.read_text())
    names = {c["id"]: c["name"] for c in d.get("categories", [])}
    bad = sorted({n for n in names.values() if n not in CLASSES})
    if bad:
        raise SystemExit(f"{path}: category names not in classes.txt: {bad} (allowed: {CLASSES})")
    root = path.parent
    imgs = []
    by_img = {}
    for a in d.get("annotations", []):
        by_img.setdefault(a["image_id"], []).append(a)
    for im in d.get("images", []):
        f = None
        for base in (root, root / "images", root.parent / "images"):
            if (base / im["file_name"]).is_file():
                f = base / im["file_name"]
                break
        if f is None:
            raise SystemExit(f"{path}: image file not found: {im['file_name']}")
        anns = [{"cls": names[a["category_id"]], "bbox": a["bbox"], "area": a.get("area", a["bbox"][2] * a["bbox"][3]), "iscrowd": a.get("iscrowd", 0)}
                for a in by_img.get(im["id"], []) if a["category_id"] in names]
        imgs.append({"file": f, "w": im["width"], "h": im["height"], "anns": anns, "source": source})
    return imgs


def write_split(items, out: pathlib.Path, split: str, copy: bool):
    (out / split).mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for i, it in enumerate(items, 1):
        name = f"{split}_{i:06d}{it['file'].suffix}"
        dst = out / split / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy:
            shutil.copy2(it["file"], dst)
        else:
            dst.symlink_to(it["file"].resolve())
        images.append({"id": i, "file_name": name, "width": it["w"], "height": it["h"]})
        for a in it["anns"]:
            annotations.append({"id": len(annotations) + 1, "image_id": i, "category_id": CLASSES.index(a["cls"]) + 1, "bbox": a["bbox"],
                                "area": a["area"], "iscrowd": a["iscrowd"]})
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "annotations" / f"instances_{split}.json").write_text(json.dumps(
        {"images": images, "annotations": annotations, "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}))
    return len(images), len(annotations)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synth", action="append", default=[])
    ap.add_argument("--hand", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    refuse = 0 if a.dry_run else 2
    if not a.synth and not a.hand:
        print("MISSING: any COCO input - do pass --synth <coco dir from stage 30> and/or --hand <hand-label coco json>", file=sys.stderr)
        return refuse
    synth, hand = [], []
    for kind, lst, dst in (("synth", a.synth, synth), ("hand", a.hand, hand)):
        for p in lst:
            j = find_json(pathlib.Path(p))
            if j is None:
                print(f"MISSING: COCO json at {p} - do run stage 30_synth_on_brev.sh (synth) or export your labels as COCO json (hand)", file=sys.stderr)
                return refuse
            dst.extend(load(j, kind))
    rnd = random.Random(a.seed)
    if len(hand) >= 5:
        hv = hand[:]
        rnd.shuffle(hv)
        n_val = max(1, int(len(hv) * 0.5))  # half of the real frames validate, the rest trains (real frames are few and the target domain)
        val, train = hv[:n_val], synth + hv[n_val:]
    else:
        al = synth + hand
        rnd.shuffle(al)
        n_val = max(1, int(len(al) * a.val_frac)) if len(al) > 1 else 0
        val, train = al[:n_val], al[n_val:]
    print(f"[merge_coco] synth {len(synth)} hand {len(hand)} -> train {len(train)} val {len(val)} classes {CLASSES}")
    if a.dry_run:
        print("[merge_coco] dry-run: nothing written")
        return 0
    out = pathlib.Path(a.out)
    s = {"train": write_split(train, out, "train", a.copy), "val": write_split(val, out, "val", a.copy), "classes": CLASSES}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(f"[merge_coco] wrote {out}: {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
