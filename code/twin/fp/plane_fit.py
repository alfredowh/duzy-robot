"""Board pose with the table as a constraint (KIT-ADR-006 Amendment 1, Level 1): the board lies flat on the table, so
z, roll and pitch are known; only x, y, yaw are fitted. No depth needed. Laptop side, CPU, no robot motion.

A (snap): FoundationPose's cam1 pose, moved along cam1's line of sight until the board sits on the table plane.
B (edges): x, y, yaw so that the board's projected outline lies on the image's edges (truncated chamfer), per camera.
Usage: plane_fit.py <stamp>   (local-only/fp/<stamp>/ from prep_frames.py, fp_board.py)
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

REPO = Path(__file__).resolve().parents[3]
TABLE_Z_BASE = -0.024  # white table top in the base frame (ruler 2026-12-13); the board's origin is its bottom face
TRUNC_PX = 12.0
sys.path.insert(0, str(Path(__file__).parent))
from prep_frames import GRIPPER_CAM2  # noqa: E402


def board_T(x, y, yaw_deg):
    T = np.eye(4); T[:3, :3] = R.from_euler("z", yaw_deg, degrees=True).as_matrix(); T[:3, 3] = (x, y, TABLE_Z_BASE); return T


def xyyaw(T):
    return T[0, 3], T[1, 3], R.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)[2]


def proj(K, T_cam_obj, P):
    Q = (T_cam_obj[:3, :3] @ P.T).T + T_cam_obj[:3, 3]
    z = Q[:, 2]; uv = (K @ (Q / np.maximum(z, 1e-6)[:, None]).T).T[:, :2]
    return uv, z


def outline_points(K, T_cam_obj, P, h, w):
    """Model points that land on the projected silhouette's outline (recomputed per outer iteration)."""
    uv, z = proj(K, T_cam_obj, P); ok = (z > 0.05)
    sil = np.zeros((h, w), np.uint8); ui = uv[ok].round().astype(int)
    inb = (ui[:, 0] >= 0) & (ui[:, 0] < w) & (ui[:, 1] >= 0) & (ui[:, 1] < h)
    sil[ui[inb, 1], ui[inb, 0]] = 255
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = np.zeros_like(sil); cv2.drawContours(edge, cnts, -1, 255, 1)
    idx = np.where(ok)[0][inb]; on = edge[ui[inb, 1], ui[inb, 0]] > 0
    return P[idx[on]]


def fit(name, c, rgb, P, start, out):
    K = np.array(c["K"]); T_base_cam = np.array(c["T_base_cam"]); h, w = rgb.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    if name == "cam2":
        g = np.zeros((1536, 2048), np.uint8)
        for poly in GRIPPER_CAM2: cv2.fillPoly(g, [np.array(poly, np.int32)], 255)
        g = cv2.dilate(cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))
        edges[g > 0] = 0
    dt = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    inv = np.linalg.inv(T_base_cam)

    def cost(p, E):
        uv, z = proj(K, inv @ board_T(*p), E)
        ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        if ok.sum() < 50: return TRUNC_PX
        d = dt[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        return float(np.mean(np.minimum(d, TRUNC_PX)))

    best = None
    for dx in (-0.02, 0, 0.02):          # a few starts around the start pose (the cost has local minima)
        for dy in (-0.02, 0, 0.02):
            p = np.array(start) + (dx, dy, 0)
            for _ in range(3):           # outer: recompute which model points form the outline
                E = outline_points(K, inv @ board_T(*p), P, h, w)
                r = minimize(cost, p, args=(E,), method="Nelder-Mead",
                             options={"xatol": 2e-4, "fatol": 1e-3, "initial_simplex": [p, p + (0.01, 0, 0), p + (0, 0.01, 0), p + (0, 0, 2.0)]})
                p = r.x
            if best is None or r.fun < best[1]: best = (p, r.fun, len(E))
    p, f, n = best
    vis = rgb.copy(); vis[edges > 0] = (255, 255, 0)
    for T, col in ((inv @ board_T(*start), (0, 0, 255)), (inv @ board_T(*p), (0, 255, 0))):
        E = outline_points(K, T, P, h, w); uv, _ = proj(K, T, E)
        for u, v in uv.round().astype(int):
            if 0 <= u < w and 0 <= v < h: cv2.circle(vis, (int(u), int(v)), 1, col, -1)
    cv2.imwrite(str(out / f"{name}_planefit.jpg"), vis)
    return p, f, n


def main(stamp):
    d = REPO / "local-only/fp" / stamp; meta = json.load(open(d / "meta.json"))
    P = trimesh.load(d / "board_assembly.obj", force="mesh").sample(40000)
    prior = np.array(meta["T_base_board_prior"]); res = {}
    # A: snap FoundationPose (cam1) along cam1's ray to the table plane
    fp = np.array(meta["fp"]["cam1"]["T_base_board"]); cam = np.array(meta["cams"]["cam1"]["T_base_cam"])[:3, 3]
    o = fp[:3, 3]; s = (TABLE_Z_BASE - cam[2]) / (o[2] - cam[2]); o2 = cam + s * (o - cam)
    A = (o2[0], o2[1], xyyaw(fp)[2]); res["A_snap_cam1"] = A
    # B: edge fit per camera, starting from the scene prior (cam2) and from A (cam1)
    for name, start in (("cam1", A), ("cam2", xyyaw(prior)[:2] + (xyyaw(prior)[2],))):
        rgb = cv2.imread(str(d / f"{name}_rgb.png"))
        p, f, n = fit(name, meta["cams"][name], rgb, P, start, d)
        res[f"B_edges_{name}"] = tuple(p); res[f"B_edges_{name}_cost_px"] = f; res[f"B_edges_{name}_outline_pts"] = n
    px, py, pyaw = xyyaw(prior)
    print(f"{'':18s}{'x mm':>9s}{'y mm':>9s}{'yaw deg':>9s}   vs prior (dx, dy mm, dyaw deg)")
    print(f"{'scene prior':18s}{px*1e3:9.1f}{py*1e3:9.1f}{pyaw:9.2f}")
    for k in ("A_snap_cam1", "B_edges_cam1", "B_edges_cam2"):
        x, y, yaw = res[k]; extra = f"  edge cost {res[k+'_cost_px']:.2f} px, {res[k+'_outline_pts']} pts" if k.startswith("B") else ""
        print(f"{k:18s}{x*1e3:9.1f}{y*1e3:9.1f}{yaw:9.2f}   ({(x-px)*1e3:+.1f}, {(y-py)*1e3:+.1f}, {yaw-pyaw:+.2f}){extra}")
    b1, b2 = np.array(res["B_edges_cam1"]), np.array(res["B_edges_cam2"])
    print(f"cam1 vs cam2 (B): {np.hypot(*(b1[:2]-b2[:2]))*1e3:.1f} mm, {b1[2]-b2[2]:+.2f} deg")
    meta["plane_fit"] = {k: list(v) if isinstance(v, tuple) else v for k, v in res.items()} | {"table_z_base": TABLE_Z_BASE}
    json.dump(meta, open(d / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
