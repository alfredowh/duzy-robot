"""Mark a keypoint visible (2) only if its pixel is inside the object mask.

Usage: python fix_visibility.py <split_dir> [<split_dir> ...]
DOPER's dataset check takes the floor pixel of each visible keypoint and requires the
mask there, with no tolerance. Keypoints on the outline that pass the depth test can
fall one pixel outside. These become labelled but not visible (1). Rewrites
annotations.json in place (keeps a copy as annotations.before_fix.json).
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

for split in map(Path, sys.argv[1:]):
    path = split / "annotations.json"
    backup = split / "annotations.before_fix.json"
    if not backup.exists():
        shutil.copyfile(path, backup)
    coco = json.loads(backup.read_text())
    changed = total = 0
    for a in coco["annotations"]:
        m = cv2.imread(str(split / a["mask_file"]), 0)
        kp = np.asarray(a["keypoints"], float).reshape(-1, 3)
        for k in np.where(kp[:, 2] == 2)[0]:
            total += 1
            u, v = int(np.floor(kp[k, 0])), int(np.floor(kp[k, 1]))
            inside = 0 <= v < m.shape[0] and 0 <= u < m.shape[1] and m[v, u] > 127
            if not inside:
                kp[k, 2] = 1
                changed += 1
        a["keypoints"] = [round(float(x), 2) for x in kp.reshape(-1)]
    path.write_text(json.dumps(coco))
    print(f"{split}: {changed}/{total} visible keypoints moved to 1 ({100*changed/max(total,1):.1f}%)")
