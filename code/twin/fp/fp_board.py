"""FoundationPose on the board, one still frame per camera (runs in the `foundationpose` container on duzy-gpu).
Input dir: meta.json, camN_rgb.png, camN_mask.png, camN_depth.npy, board_assembly.obj (board frame = the team scene's
Baseplate, metres). Output: camN_fp.jpg (green = FoundationPose, red = scene prior), results in meta.json["fp"].
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/fp/FoundationPose")
import cv2, numpy as np, torch, trimesh
from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor, dr, set_seed
from scipy.spatial.transform import Rotation as R


def project(K, T, pts):
    P = (T[:3, :3] @ pts.T).T + T[:3, 3]; P = P[P[:, 2] > 0.02]
    return (K @ (P / P[:, 2:3]).T).T[:, :2].round().astype(int)


def main(d: Path) -> None:
    set_seed(0)
    meta = json.load(open(d / "meta.json")); mesh = trimesh.load(d / "board_assembly.obj", force="mesh")
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=ScorePredictor(),
                         refiner=PoseRefinePredictor(), debug_dir="/tmp/fpdbg", debug=0, glctx=dr.RasterizeCudaContext())
    prior = np.array(meta["T_base_board_prior"]); pts = mesh.sample(6000); meta["fp"] = {}
    for name, c in meta["cams"].items():
        K = np.array(c["K"]); T_base_cam = np.array(c["T_base_cam"])
        rgb = cv2.cvtColor(cv2.imread(str(d / f"{name}_rgb.png")), cv2.COLOR_BGR2RGB)
        depth = np.load(d / f"{name}_depth.npy"); mask = cv2.imread(str(d / f"{name}_mask.png"), 0) > 0
        torch.cuda.synchronize(); t = time.time()
        T_cam_board = est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
        torch.cuda.synchronize(); dt = time.time() - t
        T_base_est = T_base_cam @ T_cam_board
        D = np.linalg.inv(prior) @ T_base_est
        dpos = (T_base_est[:3, 3] - prior[:3, 3]) * 1e3; drot = np.degrees(R.from_matrix(D[:3, :3]).magnitude())
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR); h, w = vis.shape[:2]
        for T, col in ((np.linalg.inv(T_base_cam) @ prior, (0, 0, 255)), (T_cam_board, (0, 255, 0))):
            uv = project(K, T, pts); ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            for u, v in uv[ok][::2]: cv2.circle(vis, (int(u), int(v)), 1, col, -1)
        cv2.putText(vis, f"{name}: green FoundationPose, red scene prior; d = {np.linalg.norm(dpos):.0f} mm, {drot:.1f} deg",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3); cv2.putText(vis, f"{name}: green FoundationPose, red scene prior; d = {np.linalg.norm(dpos):.0f} mm, {drot:.1f} deg", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imwrite(str(d / f"{name}_fp.jpg"), vis)
        meta["fp"][name] = {"T_base_board": T_base_est.tolist(), "register_s": dt, "vs_prior_mm": dpos.tolist(),
                            "vs_prior_deg": float(drot)}
        print(f"{name}: register {dt:.2f} s; vs scene prior: dx dy dz = {np.round(dpos, 1)} mm (|d| {np.linalg.norm(dpos):.1f}), rot {drot:.1f} deg")
    if len(meta["fp"]) == 2:
        a, b = (np.array(meta["fp"][k]["T_base_board"]) for k in ("cam1", "cam2"))
        D = np.linalg.inv(a) @ b
        print(f"cam1 vs cam2: {np.linalg.norm((a[:3, 3] - b[:3, 3]) * 1e3):.1f} mm, {np.degrees(R.from_matrix(D[:3, :3]).magnitude()):.1f} deg")
    json.dump(meta, open(d / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
