#!/usr/bin/env python3
"""Is the work area under the arm free of people / foreign objects? cam1, fresh frame from the stream (stream_fresh).
Measured 2026-12-13 on 26 real frames: clean frames diff <= 5.2 and skin pixels <= 5.2k; the frames with a hand on the board
diff 27.3 and skin 41k. Thresholds: diff > 12 or skin > 15000 -> NOT CLEAR. Exit 0 clear, 2 not clear, 3 no fresh frame or no reference.
Reference per backend (KIT-ADR-015 am.1): refs/cam1_clear_<backend>.jpg (cell falls back to refs/cam1_clear.jpg; env WORKSPACE_REF overrides).
Usage: workspace_clear.py [--image FILE] [--save FILE] [--backend cell|sim] [--write-ref]
--write-ref (sim only): save a fresh cam1 frame of an EMPTY work area as refs/cam1_clear_sim.jpg (the cell reference is measured, never
written by this script)."""
import argparse, pathlib, sys
import cv2, numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent))  # code/vision, appended (no shadowing)
import backend  # noqa: E402  (KIT-ADR-015 am.1: per-backend reference refs/cam1_clear_<backend>.jpg; cell falls back to cam1_clear.jpg)

REF = backend.ref_image("cam1_clear")
ROI = (300, 570, 430, 820)          # y0, y1, x0, x1 at 960x600: board below the holders (the arm is above them)
SKIN_ROI = (150, 590, 300, 900)
DIFF_MAX, SKIN_MAX = 12.0, 15000


def params():
    """ROIs and thresholds of the selected backend (backend.cam1_params): cell = the constants above, unchanged; sim = refs/sim/roi_sim.json
    "workspace_clear" (the sim arm casts a hard shadow over the left board half at approach1: its ROI is the right board half)"""
    return backend.cam1_params("workspace_clear", {"ROI": ROI, "SKIN_ROI": SKIN_ROI, "DIFF_MAX": DIFF_MAX, "SKIN_MAX": SKIN_MAX})


def measure(img):
    P = params()
    im = cv2.resize(img, (960, 600)); ref = cv2.resize(cv2.imread(str(REF)), (960, 600))
    y0, y1, x0, x1 = P["ROI"]
    g = lambda a: cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(int)
    d = float(np.abs(g(im) - g(ref)).mean())
    y0, y1, x0, x1 = P["SKIN_ROI"]
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[y0:y1, x0:x1]
    skin = int(((h[..., 0] < 25) & (h[..., 1] > 60) & (h[..., 1] < 200) & (h[..., 2] > 70)).sum())
    return {"diff": round(d, 1), "skin": skin, "clear": d <= P["DIFF_MAX"] and skin <= P["SKIN_MAX"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image"); ap.add_argument("--save")
    ap.add_argument("--write-ref", action="store_true", help="sim only: a fresh cam1 frame becomes refs/cam1_clear_sim.jpg")
    backend.add_cli(ap)
    a = ap.parse_args()
    global REF
    backend.apply_cli(a)
    REF = backend.ref_image("cam1_clear")
    if a.write_ref:
        if not backend.is_sim():
            print("REFUSED: --write-ref is for the sim backend (the cell reference is measured)"); return 2
        import stream_fresh
        data, meta = stream_fresh.fresh_jpeg("cam1")
        REF.parent.mkdir(parents=True, exist_ok=True); REF.write_bytes(data)
        print(f"wrote {REF} ({meta})"); return 0
    if not REF.is_file():  # fail closed: no reference of this backend, no clear verdict
        print(f"NO REFERENCE for backend {backend.name()}: {REF}"); return 3
    if a.image:
        img = cv2.imread(a.image); meta = {}
    else:
        import stream_fresh
        try:
            data, meta = stream_fresh.fresh_jpeg("cam1")
        except Exception as e:  # noqa: BLE001
            print(f"NO FRESH FRAME: {e}"); return 3
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if a.save:
            pathlib.Path(a.save).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.save).write_bytes(data)
    m = measure(img); m.update(meta); m["backend"] = backend.name()
    print(("CLEAR " if m["clear"] else "NOT CLEAR: person or object in the work area ") + str(m))
    return 0 if m["clear"] else 2


if __name__ == "__main__":
    sys.exit(main())
