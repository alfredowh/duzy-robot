"""Side-by-side images for the README: synthetic | transferred | real (real frames chosen by the caller)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def tile(img: np.ndarray, w: int, h: int, label: str) -> np.ndarray:
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(img, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--transferred", type=Path, required=True)
    ap.add_argument("--cam", default="cam2")
    ap.add_argument("--stems", required=True, help="comma list")
    ap.add_argument("--real", nargs="+", type=Path, required=True, help="one real frame per row (cycled)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=400)
    args = ap.parse_args()
    stems = args.stems.split(",")
    rows = []
    for i, stem in enumerate(stems):
        s = cv2.imread(str(args.dataset / args.cam / f"{stem}.jpg"))
        t = cv2.imread(str(args.transferred / args.cam / f"{stem}.jpg"))
        r = cv2.imread(str(args.real[i % len(args.real)]))
        h = int(round(args.width * s.shape[0] / s.shape[1]))
        rows.append(np.hstack([tile(s, args.width, h, f"Isaac Sim {stem}"), tile(t, args.width, h, "Cosmos3 Sim-Transfer"),
                               tile(r, args.width, h, f"real {args.real[i % len(args.real)].parent.parent.name}")]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
