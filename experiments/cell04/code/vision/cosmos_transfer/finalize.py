"""Copy the label files of the source dataset unchanged next to the transferred images and write a provenance file.

Labels stay valid because every transferred image has the file name, size and geometry of its source frame
(see geom_check.py). Images that were not transferred are listed in cosmos_meta.json, not copied from the source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

LABELS = ["bench_labels.jsonl", "bench_meta.json", "meta.json", "coco", "frames"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True, help="JSON with model, prompts, timing, geometry results")
    args = ap.parse_args()
    for name in LABELS:
        src, dst = args.dataset / name, args.out / name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif src.exists():
            shutil.copy2(src, dst)
    meta = json.loads(args.meta.read_text())
    for cam in ("cam1", "cam2"):
        have = {p.name for p in (args.out / cam).glob("*.jpg")}
        want = {p.name for p in (args.dataset / cam).glob("*.jpg")}
        meta.setdefault("images", {})[cam] = {"transferred": len(have & want), "source": len(want),
                                             "not_transferred": sorted(want - have)[:50]}
    meta["labels_copied_unchanged"] = {n: hashlib.sha256((args.dataset / n).read_bytes()).hexdigest()
                                       for n in LABELS if (args.dataset / n).is_file()}
    (args.out / "cosmos_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["images"]))


if __name__ == "__main__":
    main()
