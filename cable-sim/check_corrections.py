"""Check the label ranges, group splits and all wrist crops."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def check(root, groups):
    config = root/"settings.json"
    settings = json.loads(config.read_text()) if config.exists() else {}
    groups = groups or settings.get("groups",500)
    randomized = settings.get("randomize",False)
    with (root/"labels.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == groups*40
    counts, seen, hashes = Counter(), set(), set()
    preview = []
    domains = []
    for row in rows:
        plug, split, g = row["plug"],row["split"],int(row["group"])
        assert plug in ("SFP","SC") and 0 <= g < groups
        assert split == {0:"test",1:"val"}.get(g%10,"train")
        counts[plug,g] += 1
        rel = Path(row["image"])
        assert rel.parent == Path(plug)/f"{g:05}" and rel not in seen
        seen.add(rel)
        data = (root/rel).read_bytes()
        assert data.endswith(b"\xff\xd9"), rel
        hashes.add(hashlib.sha256(data).digest())
        img = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        assert img.shape == (256,256,3) and img.max()-img.min()>30, rel
        x,y,yaw,h,tx,ty,tz = [float(row[k]) for k in ("dx_mm","dy_mm","dyaw_deg","height_mm",
                                                       "tool_dx_mm","tool_dy_mm","tool_dz_mm")]
        assert max(abs(x),abs(y)) <= 7 and abs(yaw)<=4 and 5<=h<=25
        assert abs(x*x+y*y-tx*tx-ty*ty-tz*tz)<1e-5
        if randomized and counts[plug,g]==1:
            meta = json.loads((root/rel.parent/"domain.json").read_text())
            board = meta["board_mm_deg"]
            assert np.all(np.abs(board) <= [25,36,12]) and board[1]<=0
            assert np.all(np.abs(meta["grasp_mm_deg"]) <= [.2,.9,1.2,1.6,.8,1.2])
            assert np.all(np.abs(meta["tilt_deg"]) <= .65)
            k = np.array(meta["K"])
            assert np.all(np.abs(k[:2,:2].diagonal()/[426.982766,427.232991]-1) <= .012)
            assert np.all(np.abs(k[:2,2]-[512.210502,383.351921])<=3)
            domains.append(board)
        show = (g < 4 and counts[plug,g]==1) if groups>=4 else (g==0 and counts[plug,g]<=4)
        if show:
            cv2.putText(img,f"{plug} {x:+.2f} {y:+.2f} mm",(6,22),
                        cv2.FONT_HERSHEY_SIMPLEX,.55,(0,210,255),2)
            preview.append(img)
    if randomized:
        assert len(set(map(tuple,domains))) == groups*2
        print("Board X, Y, yaw min/max",np.round([np.min(domains,axis=0),np.max(domains,axis=0)],2))
    assert len(hashes)==len(rows) and set(counts.values())=={20}
    assert cv2.imwrite(str(root/"preview.jpg"),np.vstack([np.hstack(preview[:4]),np.hstack(preview[4:])]))
    print(len(rows),"unique samples checked")
    print(Counter((r["plug"],r["split"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--groups",type=int)
    args = parser.parse_args()
    check(args.root,args.groups)
