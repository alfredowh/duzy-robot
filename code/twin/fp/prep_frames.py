"""Prepare cell frames for FoundationPose (KIT-ADR-006 Amendment 1, Level 1 board check). Laptop side, no robot motion.

For each camera: undistort to a pinhole image (same K), downscale, camera pose in the robot base frame (cam1: its
calibration; cam2: tcp_pose x BB's T_tcp_cam), the board prior from the team scene projected as a mask, intersected
with non-white pixels (drops the white table and the white arm).
Usage: prep_frames.py <stamp> (frames local-only/fp/<stamp>-cam{1,2}.jpg + <stamp>-state.json) -> local-only/fp/<stamp>/
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, trimesh, yaml
from scipy.spatial.transform import Rotation as R

REPO = Path(__file__).resolve().parents[3]
FP = REPO / "local-only/fp"
SCALE = 0.5  # FoundationPose input: half size
DARK_V = {"cam1": 140, "cam2": 110}  # HSV value below which a pixel can be board (cam2 runs overexposed)
GRIPPER_CAM2 = [  # full-size cam2 pixels (2048x1536), from the 2026-12-13 07:04 frame
    [(0, 1536), (230, 1536), (330, 1000), (420, 950), (1340, 960), (1400, 1100), (1500, 1536), (2048, 1536), (2048, 1536)],
    [(230, 1536), (1500, 1536), (1400, 1100), (1340, 960), (420, 950), (330, 1000)],
    [(520, 690), (760, 680), (820, 965), (500, 965)],
    [(1290, 660), (1420, 660), (1560, 965), (1320, 965)],
]


def T_of(xyz, q):
    T = np.eye(4); T[:3, :3] = R.from_quat(q).as_matrix(); T[:3, 3] = xyz; return T


def main(stamp: str) -> None:
    cal = yaml.safe_load(open(REPO / "configs/calibration/cell04_cameras.yaml"))
    st = json.load(open(FP / f"{stamp}-state.json"))["state_after"]
    tcp = st["tcp_pose"]
    T_base_tcp = T_of(tcp[:3], tcp[3:])
    he = cal["cam2"]["hand_eye"]["T_tcp_cam"]
    cams = {
        "cam1": (cal["cam1"], T_of(cal["cam1"]["T_base_cam"]["xyz"], cal["cam1"]["T_base_cam"]["quat_xyzw"])),
        "cam2": (cal["cam2"], T_base_tcp @ T_of(he["xyz"], he["quat_xyzw"])),
    }
    # board prior from the team scene (local-only/fp/board_frame.json + the UF850 base pose in the same scene)
    T_w_bp = np.array(json.load(open(FP / "board_frame.json"))["T_world_baseplate"])
    T_w_base = np.array([[0, -1, 0, -0.00375], [1, 0, 0, -0.525], [0, 0, 1, 0.03], [0, 0, 0, 1.0]])
    T_base_board = np.linalg.inv(T_w_base) @ T_w_bp
    mesh = trimesh.load(FP / "board_assembly.obj", force="mesh")
    pts = mesh.sample(20000)
    out = FP / stamp; out.mkdir(exist_ok=True)
    meta = {"stamp": stamp, "T_base_board_prior": T_base_board.tolist(), "tcp_pose": tcp, "cams": {}}
    for name, (c, T_base_cam) in cams.items():
        img = cv2.imread(str(FP / f"{stamp}-{name}.jpg"))
        K = np.array(c["K"], float); D = np.array(c["D"], float)
        assert (img.shape[1], img.shape[0]) == tuple(c["size"]), (name, img.shape, c["size"])  # frame size = calibration size
        und = cv2.undistort(img, K, D)
        und = cv2.resize(und, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        Ks = K.copy(); Ks[:2] *= SCALE; Ks[0, 2] = (K[0, 2] + 0.5) * SCALE - 0.5; Ks[1, 2] = (K[1, 2] + 0.5) * SCALE - 0.5
        # prior silhouette: board points into the camera
        T_cam_board = np.linalg.inv(T_base_cam) @ T_base_board
        P = (T_cam_board[:3, :3] @ pts.T).T + T_cam_board[:3, 3]
        P = P[P[:, 2] > 0.05]
        uv = (Ks @ (P / P[:, 2:3]).T).T[:, :2].round().astype(int)
        h, w = und.shape[:2]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        sil = np.zeros((h, w), np.uint8); sil[uv[ok, 1], uv[ok, 0]] = 255
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        roi = cv2.dilate(sil, np.ones((41, 41), np.uint8))  # prior +-20 px (half-size image)
        hsv = cv2.cvtColor(und, cv2.COLOR_BGR2HSV)
        # the board is black, its parts grey / green (NIC) / blue (SC adapter); the table and the arm are white or cream
        part = (hsv[..., 2] < DARK_V[name]) | (hsv[..., 1] > 110)
        if name == "cam2":  # the WSG housing and jaws, fixed in the wrist camera (full-size pixels, this jaw opening)
            grip = np.zeros(img.shape[:2], np.uint8)
            for poly in GRIPPER_CAM2:
                cv2.fillPoly(grip, [np.array(poly, np.int32)], 255)
            part &= cv2.resize(grip, (und.shape[1], und.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
        mask = ((roi > 0) & part).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n > 1:
            keep = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]); mask = (lab == keep).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(mask); cv2.drawContours(mask, cnts, -1, 255, -1)  # fill holes (tape on the board)
        if name == "cam2":  # tape strips break the colour mask up close: the prior outline minus the gripper instead
            g = cv2.resize(grip, (und.shape[1], und.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask = (cv2.dilate(sil, np.ones((11, 11), np.uint8)) > 0) & (g == 0)
            mask = mask.astype(np.uint8) * 255
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.imwrite(str(out / f"{name}_rgb.png"), und)
        cv2.imwrite(str(out / f"{name}_mask.png"), mask)
        vis = und.copy(); vis[sil > 0] = (0.5 * vis[sil > 0] + (0, 0, 127)).astype(np.uint8)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"{name}_prior_mask.jpg"), vis)
        meta["cams"][name] = {"K": Ks.tolist(), "T_base_cam": T_base_cam.tolist(), "size": [w, h],
                              "prior_px_in_view": int(ok.sum()), "mask_px": int((mask > 0).sum()),
                              "prior_dist_m": float(np.linalg.norm(T_cam_board[:3, 3]))}
        print(name, meta["cams"][name]["size"], "prior pts in view", int(ok.sum()), "mask px", int((mask > 0).sum()),
              "board origin at %.3f m" % np.linalg.norm(T_cam_board[:3, 3]))
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    mesh.export(out / "board_assembly.obj")


if __name__ == "__main__":
    main(sys.argv[1])
