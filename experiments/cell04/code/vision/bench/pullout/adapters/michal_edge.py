"""Michal's cam1 edge-template estimator as a benchmark method (plan 2026-12-12-pose-pullout-benchmark, task P.T2).

Source: team repo (read only), branch feature/cable-insertion-sim, cable-sim/parked_pose.py. It fits CAD edge templates of the parked-plug clamp
(holder) and the plug to the Canny edges of ONE overhead RGB image (cam1): a coarse search over the whole image (+-20 deg yaw) for the clamp,
then a robust least-squares refinement of the holder (x, y, yaw) and of the plug inside the clamp (6 DOF, small bounds). It assumes the board
top is level at a known height. It needs the calibrated projection matrix of cam1 in the board frame; we build it from
configs/calibration/cell04_cameras.yaml (cam1 T_base_cam, nominal intrinsics) and code/sim/world/cell04_world.yaml (board frame = Michal's /World).

What this adapter adds (nothing of Michal's code is changed or copied):
  * cam1 projection of OUR calibrated cam1 in Michal's board frame (his is the simulated mast camera);
  * the CAD templates are made by his cad_templates() from cable_station.usdc and cached (needs pxr + PyOpenGL + software EGL once, see
    third_party/README.md; the estimation itself needs only numpy, scipy, cv2);
  * the conversion plug pose on the board -> grasp offset of the gripper: the taught grasp1 TCP (key_poses.json; approach1 and grasp1 are the same
    tcp_pose) is moved by the rigid board-frame displacement of the plug from its reference place, and the answer is the tool-frame
    correction(cur, moved taught pose) of code/vision/c1/geometry.py. `cur` is the sample's TCP pose when the harness gives one
    (`sample.tcp_pose`, 7-vector in base), otherwise the taught pose (gripper assumed on the taught pose: cam1 sees the plug on the board, not the
    gripper, so the benchmark gt is only reachable when the robot pose is known).

Defaults = the configuration reported on the real stills: mode=window, gate_mm=40, min_holder=min_plug=0.3.
Options (--opt michal_edge.<key>=<value>): mode=full|window|fixed (full: Michal's whole-image clamp search; window: the same search limited to a window of window_mm around the world file's holder_sfp; fixed: the clamp is taken from the
world file's holder_sfp position, yaw 0, and only the plug is refined), ref=nominal|calib (reference place of the plug: nominal = the plug in
its clamp at the world file's holder_sfp; calib = median of the plug fits over ctx.calibration), part=SFP|SC, gate_mm (clamp must be within this of the world file's holder, default 40), min_holder / min_plug (edge-support acceptance; default 0.3 / 0.3, chosen on the 9 real stills because his 0.75 / 0.75 accept 0 of them; his values: min_holder=0.75, min_plug=0.75), src=<cable-sim dir>, cache=<dir>.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import pathlib
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[4]  # TASK-realization
sys.path.insert(0, str(HERE.parent))
from method import Method  # noqa: E402

DEFAULT_SRC = TASK / "local-only" / "team-export" / "cable-sim"
CALIB_YAML = TASK / "configs" / "calibration" / "cell04_cameras.yaml"
WORLD_YAML = TASK / "code" / "sim" / "world" / "cell04_world.yaml"
KEY_POSES = TASK / "programs" / "pullplace-reference" / "key_poses.json"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _geometry():
    return _load("_pullout_c1_geometry", TASK / "code" / "vision" / "c1" / "geometry.py")


def _world_mod():
    return _load("_pullout_world", TASK / "code" / "sim" / "world" / "world.py")


def pose7_to_T(p):
    from scipy.spatial.transform import Rotation as R
    T = np.eye(4)
    T[:3, :3] = R.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def T_to_pose7(T):
    from scipy.spatial.transform import Rotation as R
    return [float(v) for v in (*T[:3, 3], *R.from_matrix(T[:3, :3]).as_quat())]


def cam1_projection(world=None):
    """3x4 projection of cam1 into the BOARD frame (Michal's /World): P = K [R | t] of inv(T_board_cam1).
    cam1 pose and intrinsics are the calibrated ones (cell04_world.yaml frame cam1 = configs/calibration T_base_cam, nominal K, no distortion).
    Returns (P, size (w, h), T_base_board)."""
    wm = _world_mod()
    w = world or wm.World.load(WORLD_YAML)
    T_board_cam = w.T("board", "cam1")  # cam1 axes in the world file are OpenCV (x right, y down, z forward)
    K = w.K("cam1")
    P = K @ wm.inv(T_board_cam)[:3]
    size = tuple(w.cameras["cam1"]["size"])
    return P, size, w.T_root("board")


def _michal(src):
    src = pathlib.Path(src)
    if not (src / "parked_pose.py").exists():
        raise FileNotFoundError(f"Michal's code not found in {src}: run third_party/fetch_team_code.sh (or --opt michal_edge.src=<cable-sim dir>)")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return _load("_michal_parked_pose", src / "parked_pose.py")


def _templates(mp, src, P, size, cache_dir, part):
    """Michal's cad_templates() (pxr + EGL, a few seconds) cached by projection and source file; the cache holds object-local point samples."""
    key = hashlib.sha1(P.round(6).tobytes() + str(size).encode() + str(os.path.getmtime(pathlib.Path(src) / "cable_station.usdc")).encode()).hexdigest()[:12]
    f = pathlib.Path(cache_dir) / f"michal_templates_{key}.pkl"
    if f.exists():
        data = pickle.loads(f.read_bytes())
    else:
        try:
            data = mp.cad_templates(P, size)
        except ImportError as e:
            raise RuntimeError(f"template cache {f} missing and the build needs pxr + PyOpenGL ({e}); run third_party/build_michal_templates.py in the "
                               "environment of third_party/README.md first") from e
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(data))
    return data[part], f


class MichalEdge(Method):
    name = "michal_edge"
    needs = {"cam1"}
    description = "Michal's cam1 CAD-edge template fit (clamp search + plug refinement), plug pose -> gripper offset at approach1"

    def __init__(self):
        self.mode = "window"
        self.part = "SFP"
        self.ref_mode = "nominal"
        self.window_mm = 60.0
        self.gate_mm = 40.0
        self.min_holder = 0.3
        self.min_plug = 0.3
        self.last = None
        self.mp = None

    # ------------------------------------------------------------------ setup
    def setup(self, ctx):
        opt = getattr(ctx, "options", {}) or {}
        self.mode = opt.get("mode", "window")
        self.part = opt.get("part", "SFP")
        self.ref_mode = opt.get("ref", "nominal")
        self.window_mm = float(opt.get("window_mm", 60))
        self.gate_mm = float(opt.get("gate_mm", 40))   # the fitted clamp must lie within this distance of the world file's holder (0 = off)
        self.min_holder = float(opt.get("min_holder", 0.3))
        self.min_plug = float(opt.get("min_plug", 0.3))
        src = opt.get("src") or os.environ.get("CABLE_SIM_DIR") or DEFAULT_SRC
        cache = opt.get("cache") or getattr(ctx, "workdir", None) or (TASK / "local-only" / "cache")
        self.mp = _michal(src)
        self.geo = _geometry()
        wm = _world_mod()
        self.world = wm.World.load(WORLD_YAML)
        self.P, self.size, self.T_base_board = cam1_projection(self.world)
        self.cad, self.cache_file = _templates(self.mp, src, self.P, self.size, cache, self.part)
        import json
        kp = {i["name"]: i for i in json.loads(KEY_POSES.read_text())["items"] if i["kind"] == "pose"}
        self.taught = kp["grasp1"]["tcp_pose"]  # == approach1 tcp_pose
        h = self.world.frames["holder_sfp" if self.part == "SFP" else "holder_sc"]["xyz"]
        self.holder_nom = self.mp.holder_frame(h[0] * 1000, h[1] * 1000, 0.0, self.cad.height)
        self.holder_height = self.cad.height
        self.M_ref = self.holder_nom @ self.cad.mount
        if self.ref_mode == "calib":
            Ms = []
            for s in getattr(ctx, "calibration", []) or []:
                try:
                    Ms.append(self.fit(self._bgr(s.view({"cam1"}).cam1)).plug)
                except Exception:  # noqa: BLE001
                    pass
            if Ms:
                self.M_ref = self._median_pose(Ms)
                ctx.log(f"michal_edge: reference plug pose = median of {len(Ms)} calibration fits")
            else:
                ctx.log("michal_edge: ref=calib but no usable calibration fit, nominal reference used")
        ctx.notes.append(f"michal_edge: mode={self.mode}, part={self.part}, ref={self.ref_mode}; cam1 P from the calibrated T_base_cam1 + nominal intrinsics "
                         f"(no distortion); board plane assumed level at the holder height {self.cad.height * 1000:.1f} mm")

    # ------------------------------------------------------------------ pieces
    @staticmethod
    def _bgr(img):
        return np.ascontiguousarray(img[:, :, ::-1])

    @staticmethod
    def _median_pose(Ms):
        from scipy.spatial.transform import Rotation as R
        t = np.median([m[:3, 3] for m in Ms], axis=0)
        r = R.from_matrix([m[:3, :3] for m in Ms]).mean().as_matrix()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = r, t
        return T

    def fit(self, rgb):
        """Michal's estimate() on one RGB image (the image must have the size the projection was made for)"""
        h, w = rgb.shape[:2]
        if (w, h) != tuple(self.size):
            raise ValueError(f"cam1 frame is {w}x{h}, the calibration is for {self.size[0]}x{self.size[1]}")
        fixed = self.holder_nom if self.mode == "fixed" else None
        return self._estimate(rgb, fixed)

    def _estimate(self, rgb, fixed_holder):
        """Michal's parked_pose.estimate() step for step (same helpers, same residuals, bounds and regularisation), except that the final
        acceptance thresholds are options (min_holder, min_plug; his are 0.75 / 0.75, 0.40 / 0.75 with a fixed holder) and the supports are
        kept in the result. strict=1 with his thresholds raises RuntimeError like the original."""
        from scipy.ndimage import map_coordinates
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation as R
        mp, P, cad = self.mp, self.P, self.cad
        distance = mp.cv2.distanceTransform(255 - mp.edges(rgb), mp.cv2.DIST_L2, 5)

        def residual(T, points):
            uv = mp.project(P, mp.transform(T, points))
            return map_coordinates(distance, uv.T[::-1], order=1, cval=50, output=float)

        def fixture(q):
            return mp.holder_frame(*q, cad.height)

        if fixed_holder is None:
            if self.mode == "window":
                # our prior on his search: the whole-image correlation only sees a window around the world file's holder_sfp
                # (distance set to "no edge" outside), so a decoy elsewhere on the board (tape, the other clamp) cannot win
                uv = mp.project(P, np.array([[self.holder_nom[0, 3], self.holder_nom[1, 3], cad.height]]))[0]
                half = int(self.window_mm * 1e-3 * float(np.linalg.norm(P[0, :3])) / 0.45 + 140)    # window radius in px (f / ~0.45 m working distance) + template extent
                keep = np.zeros(distance.shape, bool)
                keep[max(0, int(uv[1]) - half):int(uv[1]) + half, max(0, int(uv[0]) - half):int(uv[0]) + half] = True
                guess = mp.locate(P, np.where(keep, distance, 50.0).astype(distance.dtype), cad)
            else:
                guess = mp.locate(P, distance, cad)
            result = least_squares(lambda q: residual(fixture(q), cad.holder), guess, loss="soft_l1", f_scale=2, max_nfev=40)
            H = fixture(result.x)
        else:
            H = fixed_holder

        def plug(q):
            local = cad.mount.copy()
            local[:3, 3] += q[:3] * .001
            local[:3, :3] = R.from_rotvec(q[3:], degrees=True).as_matrix() @ local[:3, :3]
            return H @ local

        def cost(q):
            return np.r_[residual(plug(q), cad.plug), 5 * q / [.6, 1., .7, 4., 2., 2.]]

        limit = np.array([2., 3., 2., 8., 5., 5.])
        q = least_squares(cost, np.zeros(6), bounds=(-limit, limit), loss="soft_l1", f_scale=2, max_nfev=45).x
        M = plug(q)
        scores = tuple(float(np.mean(residual(T, pts) < 2.5)) for T, pts in [(H, cad.holder), (M, cad.plug)])
        d = float(np.hypot(*(H[:2, 3] - self.holder_nom[:2, 3]))) * 1000
        if self.gate_mm and d > self.gate_mm:
            raise RuntimeError(f"Clamp fitted {d:.0f} mm from the expected holder place (gate {self.gate_mm:.0f} mm): a decoy, not used.")
        need = (self.min_holder if fixed_holder is None else min(self.min_holder, .40), self.min_plug)
        if scores[0] < need[0] or scores[1] < need[1]:
            raise RuntimeError(f"Insufficient RGB edge support. Holder {scores[0]:.0%}, plug {scores[1]:.0%}.")
        return SimpleNamespace(holder=H, plug=M, pick=M @ cad.grasp, scores=scores)

    def offset_from_plug(self, M_plug, tcp_pose=None):
        """rigid board-frame displacement of the plug from its reference place, applied to the taught grasp1 TCP -> tool-frame correction
        of `tcp_pose` (default: the taught pose) in the sign convention of geometry.correction"""
        D = M_plug @ np.linalg.inv(self.M_ref)                       # board frame
        T_b = np.linalg.inv(self.T_base_board)
        T_grasp_board = T_b @ pose7_to_T(self.taught)
        target = self.T_base_board @ D @ T_grasp_board               # base frame: where the gripper must be to grasp the displaced plug
        cur = self.taught if tcp_pose is None else list(tcp_pose)
        c = self.geo.correction(cur, T_to_pose7(target))
        return c

    # ------------------------------------------------------------------ the plug-in
    def estimate(self, sample):
        t0 = time.perf_counter()
        fit = self.fit(self._bgr(sample.cam1))
        c = self.offset_from_plug(fit.plug, getattr(sample, "tcp_pose", None))
        dt = time.perf_counter() - t0
        self.last = {"holder": fit.holder, "plug": fit.plug, "scores": fit.scores, "seconds": dt}
        return {"dx_mm": c["dx_mm"], "dy_mm": c["dy_mm"], "dz_mm": c["dz_mm"], "dyaw_deg": c["dyaw_deg"], "state": "holder",
                "conf": float(min(fit.scores))}


METHOD = MichalEdge
