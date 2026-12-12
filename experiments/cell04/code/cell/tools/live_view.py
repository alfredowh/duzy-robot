#!/usr/bin/env python3
"""Live view of the cell camera into a folder (moves nothing).

    set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
    ~/venvs/cell/bin/python live_view.py [--camera cam1] [--every 1.0] [--keep 20]

Writes <out>/latest.jpg (replaced atomically each tick), a rolling set <out>/frames/<camera>-<HHMMSS>.jpg (last --keep),
and <out>/index.html that reloads latest.jpg every second (open it in a browser). Default out: local-only/live/.
"""
import argparse, datetime, os, pathlib, sys, time

from cell_api import PORT, Cell, CellError

ROOT = pathlib.Path(__file__).resolve().parents[3]
HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Cell 04 live</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif}img{width:100%;height:auto;display:block}
p{margin:6px 10px}</style></head><body><p id="t">cell 04 - cam: CAM - live</p><img id="i" src="latest.jpg">
<script>setInterval(function(){var i=document.getElementById('i');i.src='latest.jpg?'+Date.now();
document.getElementById('t').textContent='cell 04 - CAM - '+new Date().toLocaleTimeString();},1000);</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="cam1")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--keep", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "local-only" / "live"))
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        print("set CELL_HOST and CELL_TOKEN first"); return 2
    out = pathlib.Path(a.out); frames = out / "frames"; frames.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(HTML.replace("CAM", a.camera))
    cell = Cell(host, token, port=a.port)
    print(f"live {a.camera} -> {out}/latest.jpg (open {out}/index.html); Ctrl-C stops")
    n = 0
    try:
        while True:
            t0 = time.time()
            try:
                jpg = cell.image(a.camera)
                tmp = out / "latest.jpg.tmp"; tmp.write_bytes(jpg); os.replace(tmp, out / "latest.jpg")
                (frames / f"{a.camera}-{datetime.datetime.now():%H%M%S}.jpg").write_bytes(jpg)
                old = sorted(frames.glob("*.jpg"))[:-a.keep]
                for f in old:
                    f.unlink(missing_ok=True)
                n += 1
                if n % 30 == 0:
                    print(f"{datetime.datetime.now():%H:%M:%S} {n} frames")
            except CellError as e:
                print("camera:", e)
            time.sleep(max(0.0, a.every - (time.time() - t0)))
    except KeyboardInterrupt:
        print(f"stopped after {n} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
