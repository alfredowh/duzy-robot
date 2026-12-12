"""Shared helpers for the cell's cameras (through the ForgisX cell API) and for M3T bodies.

Connection: CELL_HOST and CELL_TOKEN from the environment (never in a file in the repo).
Intrinsics: a small JSON file (cam1_intrinsics.json next to this file by default):
    {"width": 1920, "height": 1200, "K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "D": [k1,k2,p1,p2,k3], "source": "..."}
"""
from __future__ import annotations

import json
import os
import pathlib
import time

# Qt (bundled with opencv-python) warns about non-C locales at every window: harmless, silenced here
os.environ["LC_ALL"] = "C"
os.environ.setdefault("QT_LOGGING_RULES", "*.warning=false")

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_INTRINSICS = HERE / "cam1_intrinsics.json"


# ---------------------------------------------------------------- cell connection
def connect():
    from cell_api import Cell  # the submodule's package (uv run --project <cell api folder>)

    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        raise SystemExit(
            "set CELL_HOST and CELL_TOKEN first:  set -a; . ~/.config/forgis/cell.env; set +a"
        )
    return Cell(host, token, port=int(os.environ.get("CELL_PORT", 5560)))


def grab(cell, camera: str = "cam1"):
    """Latest frame as BGR plus the gateway's metadata {camera,width,height,stamp} and the call time (ms).

    Cell.image() drops the metadata frame; _exchange keeps it (stamp = the Jetson's clock, the same clock as
    state()["stamp"]).
    """
    t0 = time.perf_counter()
    frames = cell._exchange("image", camera=camera)
    from cell_api.protocol import parse_reply

    meta = parse_reply(frames[0]) or {}
    jpeg = frames[1]
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    meta["call_ms"] = (time.perf_counter() - t0) * 1e3
    return img, meta, jpeg


# ---------------------------------------------------------------- intrinsics
def intrinsics_path(camera: str, given: str | None = None) -> pathlib.Path:
    """--intrinsics if given, else tools/<camera>_intrinsics.json (cam1's ships with the tools)."""
    if given:
        return pathlib.Path(given)
    return HERE / f"{camera}_intrinsics.json"


class Intrinsics:
    """Reads either this tools' JSON ({width, height, K, D[, model]}) or the team's calibration JSON
    ({image_size, intrinsics: {model: fisheye|pinhole, K, D, width, height}, tool_from_camera, ...}).
    Undistorts to a pinhole camera with the SAME K (main.cpp's opencv mode does the same), so pixels near the
    centre keep their resolution; with a wide fisheye the far corners fall outside the pinhole image."""

    def __init__(self, path: str | os.PathLike = DEFAULT_INTRINSICS):
        p = pathlib.Path(path)
        if not p.exists():
            raise SystemExit(f"no intrinsics file {p} (give --intrinsics <file>)")
        d = json.loads(p.read_text())
        self.path = str(p)
        self.extra = d
        if "intrinsics" in d:  # the team's calibration format
            d = {**d["intrinsics"], "source": d.get("derived_from", d.get("note", str(p)))}
        self.width, self.height = int(d["width"]), int(d["height"])
        self.K = np.array(d["K"], dtype=np.float64)
        self.D = np.array(d.get("D", [0, 0, 0, 0, 0]), dtype=np.float64)
        self.fisheye = str(d.get("model", "pinhole")).lower() == "fisheye"
        self.source = d.get("source", str(p))
        size = (self.width, self.height)
        if self.fisheye:
            self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(
                self.K, self.D.reshape(4, 1), np.eye(3), self.K, size, cv2.CV_16SC2)
        else:
            self.map1, self.map2 = cv2.initUndistortRectifyMap(self.K, self.D, None, self.K, size, cv2.CV_16SC2)

    def matrix(self, key: str):
        """A 4x4 from the team's calibration JSON (e.g. 'tool_from_camera', 'base_from_board'), else None."""
        m = self.extra.get(key, {}).get("matrix") if isinstance(self.extra.get(key), dict) else None
        return None if m is None else np.array(m, dtype=np.float64)

    def check(self, img) -> None:
        h, w = img.shape[:2]
        if (w, h) != (self.width, self.height):
            raise SystemExit(
                f"frame is {w}x{h} but the intrinsics ({self.path}) are for {self.width}x{self.height}. "
                "The cell's cameras switch to a smaller 'dataset' size once anyone records an episode; "
                "use intrinsics for that size."
            )

    def undistort(self, img):
        self.check(img)
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)

    @property
    def f(self) -> float:
        return 0.5 * (self.K[0, 0] + self.K[1, 1])


# ---------------------------------------------------------------- M3T files
def read_obj(path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (N,3) and triangles (M,3) of a Wavefront OBJ (polygons fanned into triangles)."""
    v, f = [], []
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(v) + i for i in idx]
            for k in range(1, len(idx) - 1):
                f.append([idx[0], idx[k], idx[k + 1]])
    return np.array(v, dtype=np.float64), np.array(f, dtype=np.int64)


def opencv_matrix(M, dt="d") -> str:
    M = np.asarray(M, dtype=np.float64)
    data = ", ".join(f"{x:.9f}" for x in M.ravel())
    return f"!!opencv-matrix\n  rows: {M.shape[0]}\n  cols: {M.shape[1]}\n  dt: {dt}\n  data: [ {data} ]\n"


def write_detector(path, T_cam_body) -> None:
    pathlib.Path(path).write_text("%YAML:1.2\nlink2world_pose: " + opencv_matrix(T_cam_body))


def read_detector(path) -> np.ndarray | None:
    p = pathlib.Path(path)
    if not p.exists():
        return None
    fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_READ)
    M = fs.getNode("link2world_pose").mat()
    fs.release()
    return M


def write_loader_camera(path, K, width, height, load_directory="images") -> None:
    pathlib.Path(path).write_text(
        "%YAML:1.2\n"
        f'load_directory: "{load_directory}"\n'
        "intrinsics:\n"
        f"  f_u: {K[0, 0]:.6f}\n  f_v: {K[1, 1]:.6f}\n  pp_x: {K[0, 2]:.6f}\n  pp_y: {K[1, 2]:.6f}\n"
        f"  width: {width}\n  height: {height}\n"
        "camera2world_pose: " + opencv_matrix(np.eye(4), "f") +
        'image_name_pre: "frame_"\nload_index: 0\nn_leading_zeros: 0\n'
        'image_name_post: ""\nload_image_type: "png"\n'
    )


def mesh_directory(body_dir, body: str) -> pathlib.Path:
    """The absolute folder with <body>.obj and <body>.yaml (prep_meshes.py output), checked.

    Runs point at this folder (config mesh_directory) instead of copying the mesh: M3T reuses a stored region model
    only for the very same mesh file, so one copy of each mesh means one model per body and radius, for all runs."""
    src = pathlib.Path(body_dir).expanduser().resolve()
    for ext in (".obj", ".yaml"):
        if not (src / (body + ext)).exists():
            raise SystemExit(f"{src / (body + ext)} not found (run prep_meshes.py first; --body-dir is its output folder)")
    return src


def config_mesh_directory(folder) -> pathlib.Path:
    """mesh_directory of folder/config.yaml (relative to the folder), else data_directory, as the tracker reads it."""
    folder = pathlib.Path(folder)
    fs = cv2.FileStorage(str(folder / "config.yaml"), cv2.FILE_STORAGE_READ)
    node = fs.getNode("mesh_directory")
    if node.empty():
        node = fs.getNode("data_directory")
    d = node.string() if not node.empty() else "."
    fs.release()
    return folder / d  # an absolute d replaces folder


def set_config_value(path, key: str, value) -> None:
    """Replace 'key: ...' in an M3T config.yaml (keeps the rest and its comments)."""
    p = pathlib.Path(path)
    if not p.exists():
        return
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.split(":", 1)[0].strip() == key:
            comment = ("   #" + line.split("#", 1)[1]) if "#" in line else ""
            lines[i] = f"{key}: {value}{comment}"
    p.write_text("\n".join(lines) + "\n")


def wait_key(ms: int) -> int:
    """cv2.waitKey that survives Qt's own window actions (its save dialog raises from waitKey)."""
    try:
        return cv2.waitKey(ms)
    except cv2.error as e:
        print("window action ignored:", str(e).splitlines()[-1][:120])
        return -1


# a plain window: no Qt toolbar (its 'save view' button crashes on a name without extension)
WINDOW_FLAGS = cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL
