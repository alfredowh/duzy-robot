#!/usr/bin/env python3
"""Live view of cam1 and cam2 with the detected ChArUco corners (moves nothing, KIT-ADR-011).

    set -a; . $CELL_ENV_FILE; set +a
    ~/venvs/cell/bin/python live.py [--every 2.0] [--out local-only/calibration/live]

Writes <out>/cam1.jpg, <out>/cam2.jpg (overlaid, half size) and <out>/index.html (reloads every second).
"""
import argparse, os, pathlib, sys, time

import cv2
import numpy as np
from cell_api import Cell, CellError

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import board as B  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
HTML = """<!doctype html><html><head><meta charset="utf-8"><title>cell 04 calibration live</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif}div{display:flex}img{width:50%;height:auto}</style>
</head><body><p id="t">cell 04 calibration live</p><div><img id="a" src="cam1.jpg"><img id="b" src="cam2.jpg"></div>
<script>setInterval(function(){var t=Date.now();document.getElementById('a').src='cam1.jpg?'+t;
document.getElementById('b').src='cam2.jpg?'+t;document.getElementById('t').textContent='cell 04 calibration live '+
new Date().toLocaleTimeString();},1000);</script></body></html>"""


def show(out, cam, img, label, rotate180=False, raw=False):
    cc, cids, mc, mids = B.detect(img)
    ov = img.copy() if raw else B.overlay(img, cc, cids, mc, mids, "")
    if rotate180:   # display only: cam2 is mounted upside down (BB, 2026-12-13); the detection above used the raw frame
        ov = cv2.rotate(ov, cv2.ROTATE_180)
    n = 0 if cc is None else len(cc)
    if not raw:
        cv2.putText(ov, f"{cam} {label} corners {n}/24{' (rotated 180)' if rotate180 else ''}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
    ov = cv2.resize(ov, (ov.shape[1] // 2, ov.shape[0] // 2))
    tmp = out / f"{cam}.tmp.jpg"
    cv2.imwrite(str(tmp), ov, [cv2.IMWRITE_JPEG_QUALITY, 80])
    os.replace(tmp, out / f"{cam}.jpg")
    return 0 if cc is None else len(cc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--no-rotate-cam2", action="store_true", help="show cam2 as it comes (default: rotated 180 deg for viewing)")
    ap.add_argument("--out", default=str(ROOT / "local-only" / "calibration" / "live"))
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(HTML)
    cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], timeout_s=15.0)
    print(f"live -> {out}/index.html; Ctrl-C stops", flush=True)
    while True:
        t0 = time.time()
        for cam in ("cam1", "cam2"):
            try:
                img = cv2.imdecode(np.frombuffer(cell.image(cam), np.uint8), cv2.IMREAD_COLOR)
                rf = out / "ROTATE_CAM2"   # 0 or 180, read every frame: the view turns without a restart
                rot = (rf.read_text().strip() == "180") if rf.exists() else not a.no_rotate_cam2
                if cam == "cam1":   # ROTATE_CAM1 (0/180) and RAW_CAM1 (exists = no overlay), read every frame
                    rf1 = out / "ROTATE_CAM1"; rot = rf1.exists() and rf1.read_text().strip() == "180"
                n = show(out, cam, img, time.strftime("%H:%M:%S"), rotate180=rot, raw=(cam == "cam1" and (out / "RAW_CAM1").exists()))
                print(f"{time.strftime('%H:%M:%S')} {cam} corners {n}", flush=True)
            except CellError as e:
                print(cam, "error:", e, flush=True)
        time.sleep(max(0.0, a.every - (time.time() - t0)))


if __name__ == "__main__":
    main()
