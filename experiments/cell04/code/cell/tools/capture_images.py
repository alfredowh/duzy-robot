#!/usr/bin/env python3
"""Grab camera frames from the cell through cell_api (moves nothing).

    set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
    ~/venvs/cell/bin/python capture_images.py --camera cam1 --count 50 --interval 0.5 --label crate

Frames go to TASK-realization/local-only/images/<YYYYmmdd-HHMMSS>-<label>/ (not synced: images are big) as
<camera>-<NNNN>.jpg plus index.csv (file, camera, wall time, bytes). Use --out to choose another folder.
The token is read from the environment only.
"""
import argparse, csv, datetime, os, pathlib, sys, time

from cell_api import PORT, Cell, CellError

ROOT = pathlib.Path(__file__).resolve().parents[3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", action="append", help="camera name, repeatable (default cam1)")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--interval", type=float, default=0.5, help="seconds between frames")
    ap.add_argument("--label", default="capture")
    ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        print("set CELL_HOST and CELL_TOKEN first"); return 2
    cams = a.camera or ["cam1"]
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(a.out) if a.out else ROOT / "local-only" / "images" / f"{ts}-{a.label}"
    out.mkdir(parents=True, exist_ok=True)
    cell = Cell(host, token, port=a.port)
    rows, t0 = [], time.time()
    for i in range(a.count):
        for c in cams:
            try:
                jpg = cell.image(c)
            except CellError as e:
                print(f"{c}: refused: {e}"); continue
            name = f"{c}-{i:04d}.jpg"
            (out / name).write_bytes(jpg)
            rows.append([name, c, datetime.datetime.now().isoformat(timespec="milliseconds"), len(jpg)])
        if i + 1 < a.count:
            time.sleep(max(0.0, a.interval))
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "camera", "time", "bytes"]); w.writerows(rows)
    print(f"{len(rows)} frames in {time.time() - t0:.1f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
