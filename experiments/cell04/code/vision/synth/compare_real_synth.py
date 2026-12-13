#!/usr/bin/env python3
"""Compare real and synthetic frames of one camera on matching regions of interest; print the numbers, save a side-by-side image.

  python3 compare_real_synth.py --cam cam1 --real real1.jpg [real2.jpg ...] --synth out/cam1/000000.png [...] \
      [--frames-dir out/frames] [--out side_by_side.png]

Needs numpy and Pillow only (the Isaac Sim container has both: /isaac-sim/python.sh compare_real_synth.py ...).

ROIs (fractions of the image, so 1920x1200 real and 960x600 synthetic frames use the same boxes):
  table  - empty table top, upper left of the cam1 frame (cam1 only; a distractor or the arm there spoils the number).
  board  - inside the black task board. Real: the board of the real cell in the frame (fixed box, shrunk by 25 %). Synthetic: the analytic
           `board` bbox of the frame json (--frames-dir), shrunk by 25 %; without json the real box is used.
  frame  - the whole image.
Printed per ROI: mean R G B, luminance Y (Rec.601, 0..255), median Y, colour cast R/B and (R-B)/(R+B), and for the board the p99-median
spread of Y (the grey holders and plugs standing out of the black plate: 0 means the board is a flat black blob).
The pass criterion of the cam1 light task: table Y of the synthetic median within 15 % of the real, warm cast (R/B > 1.3), board visible
(board Y median small but board p99 - median clearly above 0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REAL_BOARD_FRAC = (0.477, 0.308, 0.797, 0.925)  # board of the real cell in cam1 frames (x0, y0, x1, y1), measured on repeat-pull-2239
TABLE_FRAC = {"cam1": (0.05, 0.05, 0.38, 0.40), "cam2": (0.05, 0.05, 0.30, 0.30)}


def shrink(box, f=0.25):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * f / 2, (y1 - y0) * f / 2
    return (x0 + dx, y0 + dy, x1 - dx, y1 - dy)


def crop(a, frac):
    h, w = a.shape[:2]
    x0, y0, x1, y1 = frac
    return a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def stats(a):
    px = a.reshape(-1, 3).astype(np.float64)
    m = px.mean(0)
    y = lum(px)
    return {"R": m[0], "G": m[1], "B": m[2], "Y": float(y.mean()), "Ymed": float(np.median(y)), "Yp25": float(np.percentile(y, 25)), "Yp99": float(np.percentile(y, 99)),
            "R/B": float(m[0] / max(m[2], 1e-6)), "cast": float((m[0] - m[2]) / max(m[0] + m[2], 1e-6)), "clip": float((px.max(1) >= 250).mean())}


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def synth_board_frac(synth_path, frames_dir, cam):
    """analytic board bbox of the synthetic frame as fractions, or None"""
    if not frames_dir:
        return None
    fj = Path(frames_dir) / (Path(synth_path).stem + ".json")
    if not fj.is_file():
        return None
    rec = json.loads(fj.read_text())
    cm = rec["cameras"][cam]
    w, h = cm["size"]
    for an in cm["annotations"]:
        if an["category"] == "board":
            x0, y0, x1, y1 = an["bbox_xyxy"]
            return (max(0, x0) / w, max(0, y0) / h, min(w, x1) / w, min(h, y1) / h)
    return None


def collect(paths, cam, frames_dir=None, synthetic=False):
    rows = []
    for p in paths:
        a = load(p)
        bf = (synth_board_frac(p, frames_dir, cam) if synthetic else None) or REAL_BOARD_FRAC
        row = {"file": str(p), "frame": stats(a)}
        if cam == "cam1":
            row["table"] = stats(crop(a, TABLE_FRAC[cam]))
            row["board"] = stats(crop(a, shrink(bf)))
        rows.append((row, a, bf))
    return rows


def agg(rows, roi, key):
    return float(np.median([r[roi][key] for r, _, _ in rows]))


def side_by_side(real_rows, synth_rows, cam, out, n=2, height=600):
    def panel(row, a, bf, label):
        im = Image.fromarray(a).resize((int(a.shape[1] * height / a.shape[0]), height))
        d = ImageDraw.Draw(im)
        w, h = im.size
        if cam == "cam1":
            for frac, col in ((TABLE_FRAC[cam], (0, 160, 255)), (shrink(bf), (255, 0, 255))):
                d.rectangle([frac[0] * w, frac[1] * h, frac[2] * w, frac[3] * h], outline=col, width=2)
        d.rectangle([0, 0, w, 22], fill=(0, 0, 0))
        d.text((6, 5), f"{label}  Y={row['frame']['Y']:.0f}  R/B={row['frame']['R/B']:.2f}", fill=(255, 255, 255))
        return im

    pairs = []
    for k in range(min(n, len(real_rows), len(synth_rows))):
        pr = panel(*real_rows[k], "real " + Path(real_rows[k][0]["file"]).name)
        ps = panel(*synth_rows[k], "synthetic " + Path(synth_rows[k][0]["file"]).name)
        row = Image.new("RGB", (pr.width + ps.width + 6, height), (40, 40, 40))
        row.paste(pr, (0, 0))
        row.paste(ps, (pr.width + 6, 0))
        pairs.append(row)
    sheet = Image.new("RGB", (max(p.width for p in pairs), sum(p.height for p in pairs) + 6 * (len(pairs) - 1)), (40, 40, 40))
    y = 0
    for p in pairs:
        sheet.paste(p, (0, y))
        y += p.height + 6
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cam", choices=["cam1", "cam2"], default="cam1")
    ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--synth", nargs="+", required=True)
    ap.add_argument("--frames-dir", help="folder with the frame jsons of the synthetic run (for the board bbox)")
    ap.add_argument("--out", help="side-by-side image to write (first pairs of real | synthetic)")
    ap.add_argument("--pairs", type=int, default=2, help="number of real | synthetic rows in the image")
    ap.add_argument("--tol", type=float, default=0.15, help="allowed relative deviation of the table luminance")
    args = ap.parse_args(argv)
    real = collect(args.real, args.cam)
    syn = collect(args.synth, args.cam, args.frames_dir, synthetic=True)
    print(f"{args.cam}: {len(real)} real frame(s), {len(syn)} synthetic frame(s); medians over frames")
    rois = ["frame"] + (["table", "board"] if args.cam == "cam1" else [])
    print(f"{'roi':6s} {'src':5s} {'R':>6s} {'G':>6s} {'B':>6s} {'Y':>6s} {'Ymed':>6s} {'Yp99':>6s} {'R/B':>6s} {'cast':>6s} {'clip%':>6s}")
    for roi in rois:
        for name, rows in (("real", real), ("synth", syn)):
            v = {k: agg(rows, roi, k) for k in ("R", "G", "B", "Y", "Ymed", "Yp99", "R/B", "cast", "clip")}
            print(f"{roi:6s} {name:5s} {v['R']:6.1f} {v['G']:6.1f} {v['B']:6.1f} {v['Y']:6.1f} {v['Ymed']:6.1f} {v['Yp99']:6.1f} {v['R/B']:6.2f} {v['cast']:6.2f} {100 * v['clip']:6.1f}")
    ok = True
    if args.cam == "cam1":
        yr, ys = agg(real, "table", "Y"), agg(syn, "table", "Y")
        dev = ys / yr - 1.0
        print(f"table luminance synthetic/real - 1 = {100 * dev:+.1f} % (tolerance +-{100 * args.tol:.0f} %): {'OK' if abs(dev) <= args.tol else 'OUT'}")
        ok &= abs(dev) <= args.tol
        spread_r = agg(real, "board", "Yp99") - agg(real, "board", "Ymed")
        spread_s = agg(syn, "board", "Yp99") - agg(syn, "board", "Ymed")
        print(f"board plate level (Y p25, the median is lifted by tape, paper and plugs): real {agg(real, 'board', 'Yp25'):.1f}, synthetic {agg(syn, 'board', 'Yp25'):.1f}")
        print(f"board: real median Y {agg(real, 'board', 'Ymed'):.1f}, synthetic {agg(syn, 'board', 'Ymed'):.1f}; "
              f"structure (p99 - median) real {spread_r:.1f}, synthetic {spread_s:.1f}")
        print(f"cast R/B: real {agg(real, 'table', 'R/B'):.2f}, synthetic {agg(syn, 'table', 'R/B'):.2f}")
    if args.out:
        side_by_side(real, syn, args.cam, args.out, args.pairs)
        print("wrote", args.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
