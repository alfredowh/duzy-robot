"""Live view of a cell camera through the cell API. Reads only; moves nothing.

    cd $TOOLS
    set -a; . ~/.config/forgis/cell.env; set +a
    uv run --project $CELLAPI python view_cell_camera.py --camera cam1

Keys:  q / Esc quit   s save the current frame (raw, as sent)   u undistorted on/off
       c centre cross and grid on/off   + / - zoom   arrows-free panning: drag with the left mouse button
The title bar and the overlay show the frame size, the call time and the rate you actually get.
"""
import argparse
import pathlib
import time

import cv2
import numpy as np

import cell_cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="cam1")
    ap.add_argument("--intrinsics", help="default: tools/<camera>_intrinsics.json")
    ap.add_argument("--save-dir", default="cell_frames")
    ap.add_argument("--max-width", type=int, default=1400, help="window width in screen pixels")
    a = ap.parse_args()

    cell = cell_cam.connect()
    try:
        intr = cell_cam.Intrinsics(cell_cam.intrinsics_path(a.camera, a.intrinsics))
        print(f"intrinsics {intr.path} ({'fisheye' if intr.fisheye else 'pinhole'}, {intr.width}x{intr.height})")
    except SystemExit as e:
        print(e, "- viewing without undistortion")
        intr = None
    undist, cross, zoom = False, True, 1.0
    centre = None  # image point at the window centre when zoomed
    drag = {"p": None}
    rate_t, rate_n, rate = time.perf_counter(), 0, 0.0
    save_dir = pathlib.Path(a.save_dir)
    win = f"{a.camera} (q quit, s save, u undistort, c cross, +/- zoom, drag to pan)"
    cv2.namedWindow(win, cell_cam.WINDOW_FLAGS)
    view = {"s": 1.0, "x0": 0.0, "y0": 0.0}

    def on_mouse(ev, x, y, flags, _):
        nonlocal centre
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag["p"] = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and drag["p"] is not None and centre is not None:
            dx, dy = x - drag["p"][0], y - drag["p"][1]
            centre = (centre[0] - dx / view["s"], centre[1] - dy / view["s"])
            drag["p"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            drag["p"] = None

    cv2.setMouseCallback(win, on_mouse)
    last_size = None
    while True:
        img, meta, jpeg = cell_cam.grab(cell, a.camera)
        if img is None:
            print("no image:", meta)
            continue
        h, w = img.shape[:2]
        if (w, h) != last_size:
            print(f"frame size {w}x{h}" + ("" if intr is None or (w, h) == (intr.width, intr.height)
                                           else f"  (intrinsics are for {intr.width}x{intr.height}!)"))
            last_size = (w, h)
        shown = img
        if undist and intr is not None and (w, h) == (intr.width, intr.height):
            shown = intr.undistort(img)
        rate_n += 1
        now = time.perf_counter()
        if now - rate_t > 1.0:
            rate, rate_t, rate_n = rate_n / (now - rate_t), now, 0

        # view: fit to max width, then zoom about centre
        fit = min(1.0, a.max_width / w)
        s = fit * zoom
        if centre is None:
            centre = (w / 2, h / 2)
        vw, vh = int(w * fit), int(h * fit)
        x0 = np.clip(centre[0] - vw / (2 * s), 0, max(0, w - vw / s))
        y0 = np.clip(centre[1] - vh / (2 * s), 0, max(0, h - vh / s))
        view.update(s=s, x0=x0, y0=y0)
        M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], dtype=np.float32)
        disp = cv2.warpAffine(shown, M, (vw, vh), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
        if cross:
            cx = (w / 2 - x0) * s
            cy = (h / 2 - y0) * s
            for k in range(1, 4):
                cv2.line(disp, (int(k * vw / 4), 0), (int(k * vw / 4), vh), (80, 80, 80), 1)
                cv2.line(disp, (0, int(k * vh / 4)), (vw, int(k * vh / 4)), (80, 80, 80), 1)
            cv2.drawMarker(disp, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_CROSS, 30, 1)
        txt = (f"{w}x{h}  call {meta['call_ms']:.0f} ms  {rate:.1f} fps  zoom {zoom:.1f}x"
               f"  {'UNDISTORTED' if undist else 'raw'}")
        cv2.putText(disp, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(disp, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imshow(win, disp)
        k = cell_cam.wait_key(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("s"):
            save_dir.mkdir(parents=True, exist_ok=True)
            p = save_dir / f"{a.camera}_{time.strftime('%Y%m%d-%H%M%S')}.jpg"
            p.write_bytes(jpeg)
            print("saved", p, meta)
        elif k == ord("u"):
            undist = not undist
        elif k == ord("c"):
            cross = not cross
        elif k in (ord("+"), ord("=")):
            zoom = min(zoom * 1.5, 16)
        elif k == ord("-"):
            zoom = max(zoom / 1.5, 1.0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
