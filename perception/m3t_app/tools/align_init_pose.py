"""Set M3T's initial pose by hand: click the object's two ends, then nudge the overlay until it sits on the object.

M3T's StaticDetector needs a start pose within roughly 10 mm / 10 deg. This tool makes one from a single image.

    # on a recorded sequence (record_cell_sequence.py): uses images/frame_0.png, writes <body>_detector.yaml there
    python align_init_pose.py --seq $WS/cell_seq1

    # on a live frame from the cell (for the live tracker): grabs, undistorts, saves align_frame.png
    uv run --project $CELLAPI python align_init_pose.py --live --out $WS/cell_live \
        --body-dir $WS/meshes_sfp --body SFP_module_connector

1. Click the object's END A, then END B. End A is the +end of the body's longest axis
   (for SFP_module_connector: the LC/connector end, +Z). Depth comes from the clicked length.
2. The green outline is the CAD silhouette at the current pose. Nudge it until it matches:
     drag (left mouse)   move in the image plane        w a s d   up / left / down / right
     r / f               closer / farther               e         swap ends (180 deg about the view axis)
     i / k               turn about the body's x axis (red arrow)
     u / o               turn about the body's y axis (green arrow)
     j / l               turn about the body's z axis (blue arrow)
     x                   flip 180 deg about the long axis   c   turn 90 deg about the long axis
     [ / ]               smaller / larger steps         SHIFT     5x step (W A S D R F J L ...)
     z                   zoom on the object / full view  n         click the ends again
     Enter or Space      save and quit                  q / Esc   quit without saving
   Turns are about the drawn arrows, through the point they start from (the bounding-box centre), and follow the
   body as it turns. i, o, l turn counter-clockwise seen from the arrow's tip (right-hand rule); k, u, j clockwise.
Writes <body>_detector.yaml (T_cam_body, metres) and sets model_sphere_radius in config.yaml to the distance.
The mesh is read from config.yaml's mesh_directory (--seq) or --body-dir (--live); it is not copied.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import re

import cv2
import numpy as np

import cell_cam


def rot(axis, deg):
    v = np.asarray(axis, float) * math.radians(deg)
    return cv2.Rodrigues(v)[0]


class Body:
    def __init__(self, obj_path):
        self.V, self.F = cell_cam.read_obj(obj_path)
        lo, hi = self.V.min(0), self.V.max(0)
        self.centre = 0.5 * (lo + hi)
        self.ext = hi - lo
        self.long = int(np.argmax(self.ext))
        self.up = int(np.argmin(self.ext))
        self.L = float(self.ext[self.long])


def pose_from_clicks(pA, pB, K, body: Body) -> np.ndarray:
    """Pose with the body's long axis along A<-B in the image plane, its thinnest axis facing the camera,
    at the depth where the clicked length equals the CAD length."""
    pA, pB = np.asarray(pA, float), np.asarray(pB, float)
    ell = float(np.linalg.norm(pA - pB))
    if ell < 3:
        raise ValueError("the two clicks are too close")
    f = 0.5 * (K[0, 0] + K[1, 1])
    z = f * body.L / ell
    m = 0.5 * (pA + pB)
    c_cam = z * np.linalg.solve(K, np.array([m[0], m[1], 1.0]))
    d = np.array([*(pA - pB) / ell, 0.0])          # image direction B->A, in the camera frame (z = 0)
    toward_cam = np.array([0.0, 0.0, -1.0])
    a_b = np.eye(3)[body.long]
    u_b = np.eye(3)[body.up]
    B_body = np.column_stack([a_b, u_b, np.cross(a_b, u_b)])
    B_cam = np.column_stack([d, toward_cam, np.cross(d, toward_cam)])
    R = B_cam @ B_body.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = c_cam - R @ body.centre
    return T


class View:
    """Image -> display mapping: display = (image - (x0, y0)) * s."""

    def __init__(self, w, h, max_w):
        self.w, self.h, self.max_w = w, h, max_w
        self.full()

    def full(self):
        self.s = min(1.0, self.max_w / self.w)
        self.x0 = self.y0 = 0.0
        self.dw, self.dh = int(self.w * self.s), int(self.h * self.s)
        self.zoomed = False

    def zoom_on(self, centre_px, size_px):
        size = max(size_px, 160.0)
        self.dw = self.dh = min(self.max_w, 900)
        self.s = self.dw / size
        self.x0, self.y0 = centre_px[0] - size / 2, centre_px[1] - size / 2
        self.zoomed = True

    def to_disp(self, p):
        return (np.asarray(p, float) - [self.x0, self.y0]) * self.s

    def to_img(self, q):
        return np.asarray(q, float) / self.s + [self.x0, self.y0]

    def render_bg(self, img):
        M = np.array([[self.s, 0, -self.x0 * self.s], [0, self.s, -self.y0 * self.s]], np.float32)
        interp = cv2.INTER_AREA if self.s < 1 else cv2.INTER_NEAREST
        return cv2.warpAffine(img, M, (self.dw, self.dh), flags=interp, borderValue=(40, 40, 40))


def project(T, K, X):
    Xc = X @ T[:3, :3].T + T[:3, 3]
    uv = Xc[:, :2] / Xc[:, 2:3]
    uv = uv * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, Xc[:, 2]


def draw_pose(disp, T, K, body: Body, view: View):
    uv, z = project(T, K, body.V)
    tri_ok = (z[body.F] > 1e-3).all(1)
    tris = view.to_disp(uv)[body.F[tri_ok]]
    mask = np.zeros(disp.shape[:2], np.uint8)
    cv2.fillPoly(mask, np.round(tris * 16).astype(np.int32), 255, lineType=cv2.LINE_8, shift=4)
    tint = disp.copy()
    tint[mask > 0] = (0.6 * tint[mask > 0] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
    disp[:] = tint
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(disp, contours, -1, (0, 255, 0), 1, cv2.LINE_AA)
    # body axes from the bounding-box centre: x red, y green, z blue (OpenCV colours are BGR)
    c = body.centre
    pts = np.array([c, c + [0.4 * body.L, 0, 0], c + [0, 0.4 * body.L, 0], c + [0, 0, 0.4 * body.L]])
    p, _ = project(T, K, pts)
    p = view.to_disp(p)
    for k, (col, label) in enumerate(zip([(0, 0, 255), (0, 255, 0), (255, 0, 0)], ["x i/k", "y u/o", "z j/l"])):
        cv2.arrowedLine(disp, tuple(np.int32(p[0])), tuple(np.int32(p[k + 1])), col, 2, cv2.LINE_AA, tipLength=0.15)
        tip = tuple(np.int32(p[k + 1] + 6))
        cv2.putText(disp, label, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(disp, label, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return uv, z


def text(disp, lines, y=22):
    for s in lines:
        cv2.putText(disp, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(disp, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22


def body_from_config(seq: pathlib.Path) -> str:
    m = re.search(r'bodies:\s*\[\s*"([^"]+)"', (seq / "config.yaml").read_text())
    if not m:
        raise SystemExit(f"no bodies: [...] in {seq / 'config.yaml'}")
    return m.group(1)


def read_K_from_camera_yaml(path) -> np.ndarray:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    n = fs.getNode("intrinsics")
    K = np.array([[n.getNode("f_u").real(), 0, n.getNode("pp_x").real()],
                  [0, n.getNode("f_v").real(), n.getNode("pp_y").real()], [0, 0, 1]])
    fs.release()
    return K


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", help="a recorded sequence folder (record_cell_sequence.py)")
    ap.add_argument("--live", action="store_true", help="grab a frame from the cell instead")
    ap.add_argument("--out", help="with --live: the folder for the detector file and align_frame.png")
    ap.add_argument("--body-dir")
    ap.add_argument("--body")
    ap.add_argument("--camera", default="cam1")
    ap.add_argument("--intrinsics", help="default: tools/<camera>_intrinsics.json")
    ap.add_argument("--bridge-port", type=int, default=8090, help="with --live: cell_mjpeg_bridge.py's port")
    ap.add_argument("--frame", type=int, default=0, help="with --seq: which frame to align on")
    ap.add_argument("--max-width", type=int, default=1400)
    ap.add_argument("--clicks", help="x1,y1,x2,y2 in image pixels: skip the clicking (scripts/tests)")
    ap.add_argument("--no-gui", action="store_true", help="with --clicks: save the click pose without a window")
    a = ap.parse_args()

    if a.seq:
        folder = pathlib.Path(a.seq)
        body_name = a.body or body_from_config(folder)
        mesh_dir = cell_cam.config_mesh_directory(folder)
        img = cv2.imread(str(folder / "images" / f"frame_{a.frame}.png"))
        if img is None:
            raise SystemExit(f"no {folder}/images/frame_{a.frame}.png")
        K = read_K_from_camera_yaml(folder / "camera.yaml")
    elif a.live:
        if not (a.out and a.body_dir and a.body):
            raise SystemExit("--live needs --out, --body-dir and --body")
        folder = pathlib.Path(a.out)
        folder.mkdir(parents=True, exist_ok=True)
        body_name = a.body
        mesh_dir = cell_cam.mesh_directory(a.body_dir, body_name)
        intr = cell_cam.Intrinsics(cell_cam.intrinsics_path(a.camera, a.intrinsics))
        raw, meta, _ = cell_cam.grab(cell_cam.connect(), a.camera)
        img = intr.undistort(raw)
        cv2.imwrite(str(folder / "align_frame.png"), img)
        K = intr.K
        write_live_config(folder, body_name, intr, a.camera, a.bridge_port, mesh_dir)
    else:
        raise SystemExit("give --seq <folder> or --live")

    obj = mesh_dir / f"{body_name}.obj"
    if not obj.exists():
        raise SystemExit(f"{obj} not found (mesh_directory in config.yaml, or --body-dir)")
    body = Body(obj)
    det_path = folder / f"{body_name}_detector.yaml"
    print(f"body {body_name}: extents {np.round(body.ext * 1e3, 2)} mm, long axis "
          f"{'xyz'[body.long]} (end A = +{'xyz'[body.long]}), faces toward camera: {'xyz'[body.up]}")

    T = cell_cam.read_detector(det_path)
    clicks = []
    if a.clicks:
        x1, y1, x2, y2 = (float(v) for v in a.clicks.split(","))
        T = pose_from_clicks((x1, y1), (x2, y2), K, body)
    if a.no_gui:
        if T is None:
            raise SystemExit("--no-gui needs --clicks or an existing detector file")
        save(T, body, det_path, folder)
        return

    h, w = img.shape[:2]
    view = View(w, h, a.max_width)
    state = {"T": T, "drag": None, "dirty": True, "help": True}
    step = {"mm": 1.0, "deg": 1.0}
    win = f"align {body_name}  (Enter save, q quit, h help)"
    cv2.namedWindow(win, cell_cam.WINDOW_FLAGS)

    def centre_cam(T):
        return T[:3, :3] @ body.centre + T[:3, 3]

    def zoom_to_object():
        T = state["T"]
        uv, _ = project(T, K, body.V)
        lo, hi = uv.min(0), uv.max(0)
        view.zoom_on(0.5 * (lo + hi), 2.5 * float(np.max(hi - lo)))

    def on_mouse(ev, x, y, flags, _):
        if state["T"] is None:
            if ev == cv2.EVENT_LBUTTONDOWN:
                clicks.append(view.to_img((x, y)))
                state["dirty"] = True
                if len(clicks) == 2:
                    try:
                        state["T"] = pose_from_clicks(clicks[0], clicks[1], K, body)
                        zoom_to_object()
                    except ValueError as e:
                        print(e)
                    clicks.clear()
            return
        if ev == cv2.EVENT_LBUTTONDOWN:
            state["drag"] = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and state["drag"] is not None:
            T = state["T"]
            z = centre_cam(T)[2]
            du = (x - state["drag"][0]) / view.s
            dv = (y - state["drag"][1]) / view.s
            T[0, 3] += z * du / K[0, 0]
            T[1, 3] += z * dv / K[1, 1]
            state["drag"] = (x, y)
            state["dirty"] = True
        elif ev == cv2.EVENT_LBUTTONUP:
            state["drag"] = None

    cv2.setMouseCallback(win, on_mouse)
    if state["T"] is not None:
        zoom_to_object()

    while True:
        if state["dirty"]:
            disp = view.render_bg(img)
            T = state["T"]
            if T is None:
                for p in clicks:
                    cv2.drawMarker(disp, tuple(np.int32(view.to_disp(p))), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                text(disp, [f"click END A of {body_name} (+{'xyz'[body.long]} end), then END B",
                            "q quit"])
            else:
                draw_pose(disp, T, K, body, view)
                c = centre_cam(T)
                info = [f"distance {np.linalg.norm(c) * 1e3:.0f} mm  (x {c[0] * 1e3:.0f}, y {c[1] * 1e3:.0f},"
                        f" z {c[2] * 1e3:.0f} mm)   step {step['mm']:.2f} mm / {step['deg']:.2f} deg"]
                if state["help"]:
                    info += ["drag / wasd move   r f closer/farther   turn about the arrows: i k (x) u o (y) j l (z)",
                             "x flip   c 90deg   e swap ends   [ ] step   SHIFT 5x   z zoom   n reclick",
                             "Enter save   q quit   h hide help"]
                text(disp, info)
            cv2.imshow(win, disp)
            state["dirty"] = False

        k = cell_cam.wait_key(30)
        if k < 0:
            continue
        k &= 0xFF
        ch = chr(k) if k < 128 else ""
        if k in (27,) or ch == "q":
            print("quit without saving")
            break
        if k in (13, 10, 32) and state["T"] is not None:
            save(state["T"], body, det_path, folder)
            break
        if ch == "h":
            state["help"] = not state["help"]
        elif ch == "n":
            state["T"] = None
            clicks.clear()
            view.full()
        elif ch == "z" and state["T"] is not None:
            view.full() if view.zoomed else zoom_to_object()
        elif ch == "[":
            step["mm"] /= 2
            step["deg"] /= 2
        elif ch == "]":
            step["mm"] *= 2
            step["deg"] *= 2
        elif state["T"] is not None and ch:
            T = state["T"]
            mult = 5.0 if ch.isupper() else 1.0
            c = ch.lower()
            dm, dd = step["mm"] * 1e-3 * mult, step["deg"] * mult
            moves = {"a": [-dm, 0, 0], "d": [dm, 0, 0], "w": [0, -dm, 0], "s": [0, dm, 0],
                     "r": [0, 0, -dm], "f": [0, 0, dm]}
            # about the drawn body axes (right-multiplied: the axis turns with the body), or the camera's view axis
            ex, ey, ez = np.eye(3)
            body_rot = {"i": (ex, dd), "k": (ex, -dd), "o": (ey, dd), "u": (ey, -dd), "l": (ez, dd), "j": (ez, -dd),
                        "x": (np.eye(3)[body.long], 180.0), "c": (np.eye(3)[body.long], 90.0)}
            cam_rot = {"e": (ez, 180.0)}
            if c in moves:
                T[:3, 3] += moves[c]
            elif c in body_rot or c in cam_rot:
                cc = centre_cam(T)  # the pivot: the bounding-box centre, where the arrows start
                if c in body_rot:
                    T[:3, :3] = T[:3, :3] @ rot(*body_rot[c])
                else:
                    T[:3, :3] = rot(*cam_rot[c]) @ T[:3, :3]
                T[:3, 3] = cc - T[:3, :3] @ body.centre
            else:
                continue
        state["dirty"] = True
    cv2.destroyAllWindows()


def write_live_config(folder, body_name, intr, camera, port, mesh_dir):
    """config.yaml for m3t_port_tracker's opencv mode, reading cell_mjpeg_bridge.py's stream (raw frames: the
    tracker undistorts them with the same K and D as here)."""
    cfg = folder / "config.yaml"
    if cfg.exists():
        return
    D = ", ".join(f"{v:.9f}" for v in intr.D)
    cfg.write_text(
        "%YAML:1.0\n"
        'camera_mode: "opencv"\n'
        "opencv_camera:\n"
        f'  source: "http://127.0.0.1:{port}/{camera}.mjpg"\n'
        f"  fu: {intr.K[0, 0]:.6f}\n  fv: {intr.K[1, 1]:.6f}\n"
        f"  ppu: {intr.K[0, 2]:.6f}\n  ppv: {intr.K[1, 2]:.6f}\n"
        f"  width: {intr.width}\n  height: {intr.height}\n"
        "  distortion: !!opencv-matrix\n"
        f"    rows: 1\n    cols: {len(intr.D)}\n    dt: d\n    data: [ {D} ]\n"
        f"  fisheye: {int(intr.fisheye)}\n"
        'data_directory: "."\n'
        f'mesh_directory: "{mesh_dir}"\n'
        'output_directory: "out"\n'
        f'bodies: [ "{body_name}" ]\n'
        "model_sphere_radius: 0.8\n"
        "n_corr_iterations: 5\n"
        "save_overlays: 0\n"
        "display: 1                       # live overlay window; q in it stops\n"
        "max_frames: -1\n"
    )
    print(f"wrote {cfg} (live tracking from the bridge)")


def save(T, body, det_path, folder):
    cell_cam.write_detector(det_path, T)
    dist = float(np.linalg.norm(T[:3, :3] @ body.centre + T[:3, 3]))
    cell_cam.set_config_value(folder / "config.yaml", "model_sphere_radius", f"{dist:.3f}")
    print(f"saved {det_path}  (object centre {dist * 1e3:.0f} mm from the camera;"
          f" model_sphere_radius set to {dist:.3f} if {folder / 'config.yaml'} exists)")


if __name__ == "__main__":
    main()
