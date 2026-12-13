"""Join the chunk annotation files of one split into annotations.json.

Usage: python merge_coco.py <split_dir>
Reads <split_dir>/annotations_*.json (written by generate.py --prefix), gives every image
and annotation a new unique id, and checks that each image and mask file exists.
"""
import json
import sys
from pathlib import Path

split = Path(sys.argv[1])
parts = sorted(split.glob("annotations_*.json"))
if not parts:
    sys.exit(f"No annotations_*.json in {split}")
images, anns, info, cats = [], [], None, None
chunks = []
for part in parts:
    coco = json.loads(part.read_text())
    info = info or coco["info"]
    cats = cats or coco["categories"]
    if coco["categories"] != cats:
        sys.exit(f"{part}: other categories")
    remap = {}
    for im in coco["images"]:
        if not (split / "images" / im["file_name"]).is_file():
            sys.exit(f"{part}: missing image {im['file_name']}")
        remap[im["id"]] = len(images)
        images.append({**im, "id": len(images)})
    for a in coco["annotations"]:
        if not (split / a["mask_file"]).is_file():
            sys.exit(f"{part}: missing mask {a['mask_file']}")
        anns.append({**a, "id": len(anns), "image_id": remap[a["image_id"]]})
    chunks.append(dict(file=part.name, images=len(coco["images"]), generator=coco["info"].get("generator")))
info = {**info, "num_samples": len(images), "chunks": chunks}
info["description"] = info["description"].split(",")[0] + f", {len(images)} images"
(split / "annotations.json").write_text(json.dumps(dict(info=info, categories=cats, images=images,
                                                        annotations=anns)))
print(f"{split}: {len(images)} images from {len(parts)} chunks")
