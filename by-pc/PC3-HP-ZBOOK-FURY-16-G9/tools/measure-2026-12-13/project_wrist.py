"""Project the scene's SC plug + holder into the real wrist-camera frames, for both z sources, and overlay.

Run from code/twin (its venv):  .venv/bin/python <this> OUTDIR
"""
import sys

sys.path.insert(0, "/home/eeschner/duzy-robot/code/twin")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import pick_plan as pp  # noqa: E402


def quat_xyzw_to_R(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
from trajectory import tcp_pose

OUT = sys.argv[1]
IMG = "/home/eeschner/.claude/jobs/5a522b00/tmp/img"
CAL = yaml.safe_load(open("/home/eeschner/duzy-robot/configs/calibration/cell04_cameras.yaml"))["cam2"]
K = np.array(CAL["K"], float)
D = np.array(CAL["D"][:8], float)  # rational model: k1 k2 p1 p2 k3 k4 k5 k6
he = CAL["hand_eye"]["T_tcp_cam"]
T_tcp_cam = np.eye(4)
T_tcp_cam[:3, :3] = quat_xyzw_to_R(he["quat_xyzw"])
T_tcp_cam[:3, 3] = he["xyz"]

FRAMES = {  # wrist frame -> real joints at that moment (rad)
    "pregrasp_023230": ("023230-cam2.jpg", [-0.0369, -0.6645, -0.5143, -3.174, -0.9355, 1.5639]),
    "half_023352": ("023352-half-cam2.jpg", [-0.0343, -0.7598, -0.6022, -3.1716, -0.9429, 1.5641]),
    "half_023657": ("023657-cam2.jpg", [-0.0343, -0.7598, -0.6022, -3.1716, -0.9429, 1.5641]),
}


def points_base(z_source):
    pp.set_z_source(z_source)
    s = pp.scene()
    f, o = s["frames"], s["obstacles"]
    model_b = pp.to_base(f["sc.model"])
    plug = (model_b[:3, :3] @ o["sc.plug_local"].T).T + model_b[:3, 3]
    hold_w = o["sc.holder"]
    Tb = np.linalg.inv(s["frames"]["base"])
    holder = (Tb[:3, :3] @ hold_w.T).T + Tb[:3, 3]
    grip = pp.to_base(f["sc.grip"])[:3, 3]
    tip = pp.to_base(f["sc.tip"])[:3, 3]
    return plug, holder, grip, tip


def project(pts_base, q):
    T_base_cam = tcp_pose(q) @ T_tcp_cam
    T_cam_base = np.linalg.inv(T_base_cam)
    pc = (T_cam_base[:3, :3] @ pts_base.T).T + T_cam_base[:3, 3]
    ok = pc[:, 2] > 0.01
    px, _ = cv2.projectPoints(pc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return px.reshape(-1, 2), pc[ok]


if __name__ == "__main__":
    hyp = {z: points_base(z) for z in ("calib", "scene")}
    for z, (plug, holder, grip, tip) in hyp.items():
        print(f"{z}: SC grip point base {np.round(grip, 4).tolist()}, tip {np.round(tip, 4).tolist()}")
    for name, (fn, q) in FRAMES.items():
        img = cv2.imread(f"{IMG}/{fn}")
        assert img.shape[1] == 2048, img.shape
        cam_b = (tcp_pose(q) @ T_tcp_cam)[:3, 3]
        print(f"\n{name}: camera at base {np.round(cam_b, 4).tolist()}")
        for z, col_p, col_h in (("calib", (0, 0, 255), (255, 0, 0)), ("scene", (0, 255, 0), (255, 255, 0))):
            plug, holder, grip, tip = hyp[z]
            for pts, col, step in ((holder, col_h, 1), (plug, col_p, 6)):
                px, _ = project(pts[::step], q)
                for u, v in px.astype(int):
                    if 0 <= u < 2048 and 0 <= v < 1536:
                        img[v, u] = col
            g, gc = project(np.array([grip, tip]), q)
            print(f"  {z}: grip point -> px {np.round(g[0], 1).tolist()} (depth {gc[0, 2] * 1000:.0f} mm), "
                  f"tip -> px {np.round(g[1], 1).tolist()}")
            cv2.circle(img, tuple(g[0].astype(int)), 10, col_p, 2)
        cv2.imwrite(f"{OUT}/{name}_overlay.jpg", img)
        cv2.imwrite(f"{OUT}/{name}_overlay_small.jpg", cv2.resize(img, (1024, 768)))


def crops(out, x0=900, y0=430, x1=1130, y1=720, zoom=3):
    hyp = {z: points_base(z) for z in ("calib", "scene")}
    for name, (fn, q) in FRAMES.items():
        raw = cv2.imread(f"{IMG}/{fn}")
        panels = []
        for z in ("none", "calib", "scene"):
            img = raw.copy()
            if z != "none":
                plug, holder, grip, tip = hyp[z]
                for pts, col, step in ((holder, (255, 0, 0), 1), (plug, (0, 0, 255), 4)):
                    px, _ = project(pts[::step], q)
                    for u, v in px.astype(int):
                        if x0 <= u < x1 and y0 <= v < y1:
                            img[v, u] = col
            c = cv2.resize(img[y0:y1, x0:x1], ((x1 - x0) * zoom, (y1 - y0) * zoom), interpolation=cv2.INTER_NEAREST)
            cv2.putText(c, z, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
            panels.append(c)
        cv2.imwrite(f"{out}/{name}_crops.jpg", np.hstack(panels))
