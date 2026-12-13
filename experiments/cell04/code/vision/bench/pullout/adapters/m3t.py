"""Kosma's M3T (DLR-RM 3DObjectTracking) as a benchmark method (plan 2026-12-12-pose-pullout-benchmark, task P.T3).

M3T is a model-based 6D tracker: region-based (colour histograms along the CAD silhouette), needs the CAD mesh of the object, the camera
intrinsics and an INITIAL pose, and refines the pose on the image. Kosma's headless app (team repo, branch perception/m3t_pose_estimation,
perception/m3t_app) wraps it: it reads an image sequence + camera.yaml + body .obj/.yaml + <body>_detector.yaml (the initial pose in the camera
frame) and writes the pose per frame to out/poses.csv. It is built by third_party/build_m3t.sh (docker image, CPU rendering through Xvfb) and
runs where the image is: locally, or over ssh on the Brev host (option ssh=<alias>).

This adapter, per sample (cam2 at approach1):
  1. undistorts the cam2 frame (rational model of configs/calibration/cell04_cameras.yaml, K scaled to the frame size) to a pinhole image;
  2. makes the initial pose of the SFP plug in the cam2 frame: taught grasp1 TCP (key_poses.json, approach1 has the same tcp_pose) + hand-eye
     T_tcp_cam (calibration yaml) + the plug in the clamp as Michal's CAD has it (mesh and T_holder_model exported by
     third_party/m3t/export_plug_mesh.py; the clamp at the world file's holder_sfp);
  3. runs the tracker on the frame (repeated `repeat` times so the tracker converges: its first frame only detects and refines once);
  4. converts the refined plug pose to the plug pose in the TCP frame and answers the tool-frame correction of code/vision/c1/geometry.py
     (the TCP must move by the rigid displacement of the plug from the initial pose; `sample.tcp_pose` is the current TCP if the harness gives it).

Options (--opt m3t.<key>=<value>): ssh=<alias> (run the image on this host, default env M3T_SSH, else docker here), image=<tag>, bin=<path of a native
m3t_port_tracker> (no docker), mesh=<dir of export_plug_mesh.py>, repeat=<frames, default 6>, n_corr=<default 5>, radius=<model sphere radius m,
default 0.2>, init_shift_mm=<x,y,z in the camera frame: diagnostic shift of the initial pose>, init_tilts=<comma list of deg, extra initial tilts about the camera x axis: the best of all starts by tracker uncertainty wins>,
cache=<dir> (region-model cache, default ~/.cache/vision-bench/m3t_models, private 0700, sha256-keyed), keep=<dir> (keep every run folder: frames, overlays, csv).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[4]
sys.path.insert(0, str(HERE.parent))
from method import Method  # noqa: E402

CALIB_YAML = TASK / "configs" / "calibration" / "cell04_cameras.yaml"
KEY_POSES = TASK / "programs" / "pullplace-reference" / "key_poses.json"
WORLD_YAML = TASK / "code" / "sim" / "world" / "cell04_world.yaml"
DEFAULT_MESH = TASK / "local-only" / "m3t-data" / "mesh"
DEFAULT_CACHE = pathlib.Path.home() / ".cache" / "vision-bench" / "m3t_models"
IMAGE = "m3t-port-tracker:f02106186a1e"
BODY = "sfp_plug"


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def pose7_to_T(p):
    from scipy.spatial.transform import Rotation as R
    T = np.eye(4)
    T[:3, :3] = R.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def T_to_pose7(T):
    from scipy.spatial.transform import Rotation as R
    return [float(v) for v in (*T[:3, 3], *R.from_matrix(T[:3, :3]).as_quat())]


def cv_matrix(T, dt="d"):
    vals = ", ".join(f"{v:.9f}" for v in np.asarray(T, float).ravel())
    return f"!!opencv-matrix\n  rows: 4\n  cols: 4\n  dt: {dt}\n  data: [ {vals} ]\n"


# --------------------------------------------------------------------------------------------------------- M3T file formats (Kosma's app)
def write_body(d, mesh_dir):
    d = pathlib.Path(d)
    shutil.copy(pathlib.Path(mesh_dir) / f"{BODY}.obj", d / f"{BODY}.obj")
    (d / f"{BODY}.yaml").write_text(
        "%YAML:1.2\n" f'geometry_path: "{BODY}.obj"\n' "geometry_unit_in_meter: 1.0\n" "geometry_counterclockwise: 1\n" "geometry_enable_culling: 1\n"
        "geometry2body_pose: " + cv_matrix(np.eye(4)))


def write_sequence(d, frames_bgr, K, T_cam_body, radius, n_corr):
    """camera.yaml + images/frame_i.png + <body>_detector.yaml + config.yaml in d (cv2 imported here)"""
    import cv2
    d = pathlib.Path(d)
    (d / "images").mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    for i, f in enumerate(frames_bgr):
        cv2.imwrite(str(d / "images" / f"frame_{i}.png"), f)
    (d / "camera.yaml").write_text(
        "%YAML:1.2\n" 'load_directory: "images"\n' "intrinsics:\n"
        f"  f_u: {K[0, 0]}\n  f_v: {K[1, 1]}\n  pp_x: {K[0, 2]}\n  pp_y: {K[1, 2]}\n  width: {w}\n  height: {h}\n"
        "camera2world_pose: " + cv_matrix(np.eye(4), "f") +
        'image_name_pre: "frame_"\nload_index: 0\nn_leading_zeros: 0\nimage_name_post: ""\nload_image_type: "png"\n')
    (d / f"{BODY}_detector.yaml").write_text("%YAML:1.2\nlink2world_pose: " + cv_matrix(T_cam_body))
    (d / "config.yaml").write_text(
        "%YAML:1.0\n" 'camera_mode: "loader"\n' 'camera_metafile: "camera.yaml"\n' 'data_directory: "."\n' 'output_directory: "out"\n'
        f'bodies: [ "{BODY}" ]\n' f"model_sphere_radius: {radius}\n" f"n_corr_iterations: {n_corr}\n" "save_overlays: 1\n" "max_frames: -1\n")


def read_poses(csv_text):
    """-> list of dicts (frame, T 4x4 camera<-body, sig_t_mm, sig_r_deg) from out/poses.csv"""
    from scipy.spatial.transform import Rotation as R
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    out = []
    for r in rows:
        T = np.eye(4)
        T[:3, :3] = R.from_quat([float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"])]).as_matrix()
        T[:3, 3] = [float(r["tx_m"]), float(r["ty_m"]), float(r["tz_m"])]
        st = [float(v) for k, v in r.items() if k.startswith("sig_t")]
        sr = [float(v) for k, v in r.items() if k.startswith("sig_r")]
        out.append({"frame": int(r["frame"]), "T": T, "sig_t_mm": st, "sig_r_deg": sr, "time_ms": float(r.get("time_ms", "nan") or "nan")})
    return out


# --------------------------------------------------------------------------------------------------------- running the tracker
def _sha256_file(f):
    return hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()


def cache_key(folder, radius):
    """sha256 of everything the region model depends on: the mesh, the body metafile and the model sphere radius (and the app image tag)"""
    folder = pathlib.Path(folder)
    h = hashlib.sha256()
    for n in (f"{BODY}.obj", f"{BODY}.yaml"):
        h.update((folder / n).read_bytes())
    h.update(f"radius={radius};image={IMAGE}".encode())
    return h.hexdigest()


class Runner:
    """runs m3t_port_tracker on a prepared folder: native binary, docker here, or docker over ssh. Region-model cache (out/models) is kept between runs."""

    def __init__(self, ssh=None, image=IMAGE, binary=None, cache=None):
        self.ssh, self.image, self.binary = ssh, image, binary
        self.cache_root = pathlib.Path(cache) if cache else DEFAULT_CACHE

    # ---- region-model cache: private per-user dir, owner checked, files keyed and verified by sha256 (never a shared /tmp location)
    def _cache_dir(self, key):
        root = self.cache_root
        root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        d = root / key
        d.mkdir(exist_ok=True, mode=0o700)
        for x in (root, d):
            st = x.lstat()
            if x.is_symlink() or st.st_uid != os.getuid() or (st.st_mode & 0o022):
                raise PermissionError(f"model cache {x} is not a private directory of this user (owner/mode/symlink check failed)")
        return d

    def cache_load(self, key, dest):
        """copy the cached region model(s) of this key into dest when the stored sha256 matches; returns the number of files used"""
        d = self._cache_dir(key)
        man = d / "manifest.json"
        if not man.exists():
            return 0
        try:
            m = json.loads(man.read_text())
        except ValueError:
            return 0
        n = 0
        for name, digest in m.get("files", {}).items():
            f = d / name
            if m.get("key") == key and f.is_file() and not f.is_symlink() and f.stat().st_uid == os.getuid() and _sha256_file(f) == digest:
                shutil.copy(f, pathlib.Path(dest) / name)
                n += 1
        return n

    def cache_store(self, key, src):
        d = self._cache_dir(key)
        files = {}
        for f in pathlib.Path(src).glob("*.bin"):
            shutil.copy(f, d / f.name)
            files[f.name] = _sha256_file(d / f.name)
        (d / "manifest.json").write_text(json.dumps({"key": key, "files": files}))

    def run(self, d, timeout=300, key=None):
        """returns (poses.csv text, log text); the overlay images stay in d/out/overlays (copied back). key: cache key (cache_key()); None = no cache"""
        d = pathlib.Path(d)
        models = d / "out" / "models"
        models.mkdir(parents=True, exist_ok=True)
        if key:
            self.cache_load(key, models)
        if self.binary:
            p = subprocess.run(["xvfb-run", "-a", self.binary, "config.yaml"], cwd=d, capture_output=True, text=True, timeout=timeout)
            log = p.stdout + p.stderr
        elif self.ssh:
            rd = f"m3t-runs/{d.name}"
            tar_up = subprocess.Popen(["tar", "-C", str(d), "-cf", "-", "."], stdout=subprocess.PIPE)
            cmd = (f"rm -rf ~/{rd} && mkdir -p ~/{rd} && tar -C ~/{rd} -xf - && docker run --rm --memory 4g --cpus 2 -v ~/{rd}:/work "
                   f"{self.image} config.yaml > ~/{rd}/run.log 2>&1; tar -C ~/{rd} -cf - out run.log")
            p = subprocess.run(["ssh", "-o", "BatchMode=yes", self.ssh, cmd], stdin=tar_up.stdout, capture_output=True, timeout=timeout)
            tar_up.wait()
            subprocess.run(["tar", "-C", str(d), "-xf", "-"], input=p.stdout, check=False)
            subprocess.run(["ssh", "-o", "BatchMode=yes", self.ssh, f"sudo rm -rf ~/{rd}"], capture_output=True, timeout=60)   # container wrote root-owned overlays
            log = (d / "run.log").read_text() if (d / "run.log").exists() else p.stderr.decode(errors="replace")
        else:
            p = subprocess.run(["docker", "run", "--rm", "--memory", "4g", "--cpus", "2", "-v", f"{d}:/work", self.image, "config.yaml"],
                               capture_output=True, text=True, timeout=timeout)
            log = p.stdout + p.stderr
        csv_f = d / "out" / "poses.csv"
        if not csv_f.exists():
            raise RuntimeError("m3t_port_tracker produced no poses.csv; log tail: " + log[-600:])
        if key:
            self.cache_store(key, models)
        return csv_f.read_text(), log


# --------------------------------------------------------------------------------------------------------- the method
class M3T(Method):
    name = "m3t"
    needs = {"cam2", "intrinsics"}
    description = "Kosma's M3T region-based 6D tracker on cam2 at approach1, initial pose from the taught pose + hand-eye, plug pose -> gripper offset"

    def __init__(self):
        self.last = None

    def setup(self, ctx):
        import yaml
        opt = getattr(ctx, "options", {}) or {}
        self.geo = _load("_pullout_c1_geometry", TASK / "code" / "vision" / "c1" / "geometry.py")
        wm = _load("_pullout_world", TASK / "code" / "sim" / "world" / "world.py")
        self.world = wm.World.load(WORLD_YAML)
        self.cal = yaml.safe_load(CALIB_YAML.read_text())["cam2"]
        he = self.cal["hand_eye"]["T_tcp_cam"]
        self.T_tcp_cam = pose7_to_T(list(he["xyz"]) + list(he["quat_xyzw"]))
        kp = {i["name"]: i for i in json.loads(KEY_POSES.read_text())["items"] if i["kind"] == "pose"}
        self.taught = kp["grasp1"]["tcp_pose"]
        mesh = pathlib.Path(opt.get("mesh") or DEFAULT_MESH)
        if not (mesh / f"{BODY}.obj").exists():
            raise FileNotFoundError(f"plug mesh not found in {mesh}: run third_party/m3t/export_plug_mesh.py (README in third_party)")
        self.mesh = mesh
        fr = json.loads((mesh / f"{BODY}_frames.json").read_text())
        h = self.world.frames["holder_sfp"]["xyz"]
        H_nom = np.eye(4)
        H_nom[:3, 3] = [h[0], h[1], fr["holder_height_m"]]
        self.T_board_plug = H_nom @ np.array(fr["T_holder_model"])          # plug in its clamp (Michal's CAD), board frame
        self.T_base_board = self.world.T_root("board")
        self.repeat = int(opt.get("repeat", 6))
        self.n_corr = int(opt.get("n_corr", 5))
        self.radius = float(opt.get("radius", 0.2))
        self.tilts = [float(v) for v in str(opt.get("init_tilts", "0")).split(",")]
        self.keep = opt.get("keep")
        self.init_shift = np.array([float(v) for v in str(opt.get("init_shift_mm", "0,0,0")).split(",")]) * 1e-3   # diagnostic: shift of the initial pose, camera axes
        self.runner = Runner(ssh=opt.get("ssh") or os.environ.get("M3T_SSH"), image=opt.get("image", IMAGE), binary=opt.get("bin"),
                             cache=opt.get("cache"))
        ctx.notes.append(f"m3t: runner={'bin' if self.runner.binary else ('ssh ' + self.runner.ssh if self.runner.ssh else 'docker')}, image {self.runner.image}; "
                         f"init = taught grasp1 TCP + hand-eye + Michal's CAD plug in the clamp at holder_sfp; starts (tilt deg) {self.tilts}; "
                         f"{self.repeat} frames per sample, n_corr {self.n_corr}")

    # ---------------------------------------------------------------------------------------------------- geometry
    def intrinsics_for(self, frame, intr=None):
        """K (pixel-centre convention as in the calibration) scaled to the frame, distortion list; `intr` = the dataset's {"K","D","size"} if given"""
        h, w = frame.shape[:2]
        K = np.array(intr["K"] if intr else self.cal["K"], float)
        D = np.array(intr["D"] if intr and intr.get("D") is not None else self.cal["D"], float)
        size = intr.get("size") if intr and intr.get("size") else self.cal["size"]
        s = w / float(size[0])
        K1 = K.copy()
        K1[:2] *= s
        K1[0, 2] = (K[0, 2] + .5) * s - .5
        K1[1, 2] = (K[1, 2] + .5) * s - .5
        return K1, D

    def init_T_cam_plug(self, tcp_pose=None):
        """initial plug pose in the cam2 frame. cam2 pose = TCP @ T_tcp_cam; the plug is where the CAD puts it in the clamp"""
        cur = self.taught if tcp_pose is None else tcp_pose
        T_base_cam = pose7_to_T(cur) @ self.T_tcp_cam
        return np.linalg.inv(T_base_cam) @ self.T_base_board @ self.T_board_plug

    def correction_from_plug(self, T_cam_plug_est, tcp_pose=None):
        """the TCP has to move by the rigid displacement of the plug (as seen in the TCP frame) from where the CAD puts it"""
        cur = self.taught if tcp_pose is None else list(tcp_pose)
        T_tcp_plug_est = self.T_tcp_cam @ T_cam_plug_est
        T_tcp_plug_nom = self.T_tcp_cam @ self.init_T_cam_plug(cur)
        D = T_tcp_plug_est @ np.linalg.inv(T_tcp_plug_nom)
        return self.geo.correction(cur, T_to_pose7(pose7_to_T(cur) @ D))

    # ---------------------------------------------------------------------------------------------------- the plug-in
    def estimate(self, sample):
        import cv2
        from scipy.spatial.transform import Rotation as R
        t0 = time.perf_counter()
        img = sample.cam2
        tcp = getattr(sample, "tcp_pose", None)
        intr = (getattr(sample, "intrinsics", None) or {}).get("cam2")
        K, D = self.intrinsics_for(img, intr)
        und = cv2.undistort(img, K, D, None, K)
        T0 = self.init_T_cam_plug(tcp)
        T0[:3, 3] += self.init_shift
        best = None
        for tilt in self.tilts:
            Ti = T0.copy()
            if tilt:   # extra start: rotate the plug about the camera x axis through its own centre
                Rx = R.from_euler("x", tilt, degrees=True).as_matrix()
                Ti[:3, :3] = Rx @ T0[:3, :3]
            d = pathlib.Path(tempfile.mkdtemp(prefix="m3t_", dir=self.keep)) if self.keep else pathlib.Path(tempfile.mkdtemp(prefix="m3t_"))
            try:
                write_body(d, self.mesh)
                write_sequence(d, [und] * self.repeat, K, Ti, self.radius, self.n_corr)
                text, log = self.runner.run(d, key=cache_key(d, self.radius))
                poses = read_poses(text)
                last = poses[-1]
                score = float(np.sum(last["sig_t_mm"]) + np.sum(last["sig_r_deg"]))
                if best is None or score < best[0]:
                    best = (score, last, tilt, Ti)
            finally:
                if not self.keep:
                    shutil.rmtree(d, ignore_errors=True)
        _, last, tilt, Ti = best
        c = self.correction_from_plug(last["T"], tcp)
        moved = np.linalg.inv(Ti) @ last["T"]
        self.last = {"T_cam_plug": last["T"], "init": Ti, "moved_mm": float(np.linalg.norm(moved[:3, 3]) * 1000),
                     "moved_deg": float(np.degrees(R.from_matrix(moved[:3, :3]).magnitude())), "sig_t_mm": last["sig_t_mm"],
                     "sig_r_deg": last["sig_r_deg"], "tilt": tilt, "seconds": time.perf_counter() - t0}
        conf = float(1.0 / (1.0 + np.sum(last["sig_t_mm"])))
        return {"dx_mm": c["dx_mm"], "dy_mm": c["dy_mm"], "dz_mm": c["dz_mm"], "dyaw_deg": c["dyaw_deg"], "state": "holder", "conf": conf}


METHOD = M3T
