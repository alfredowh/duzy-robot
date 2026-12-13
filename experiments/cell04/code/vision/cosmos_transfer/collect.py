"""Take one frame of each generated clip, undo the letterbox and write it under the source file name.

<gen>/<name>/vision.mp4 (or vision.jpg for 1-frame requests) -> <out>/<cam>/<stem>.jpg at the source resolution. Missing clips are listed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from common import Letterbox, read_jsonl, read_video_frame


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frame-index", type=int, default=-1)
    args = ap.parse_args()
    done, missing = 0, []
    for m in read_jsonl(args.work / "manifest.jsonl"):
        clips = sorted(args.gen.glob(f"**/{m['name']}/vision.mp4")) + sorted(args.gen.glob(f"**/{m['name']}/vision.jpg"))
        if not clips:
            missing.append(m["name"])
            continue
        lb = Letterbox(**m["letterbox"])
        clip = clips[-1]
        frame = cv2.imread(str(clip)) if clip.suffix == ".jpg" else read_video_frame(clip, args.frame_index)
        img = lb.invert(frame)
        dst = args.out / m["cam"] / f"{m['stem']}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        done += 1
    print(json.dumps({"collected": done, "missing": len(missing), "missing_names": missing[:20]}))


if __name__ == "__main__":
    main()
