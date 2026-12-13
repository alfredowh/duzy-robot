"""Single-image metric depth for the board check (no robot motion), scaled to the table plane (KIT-ADR-006 Amendment 1).
Depth Anything V2 metric (indoor), training-free; then one scale per image so the white table around the board lands on
the table plane known in the robot base frame (TABLE_Z_BASE, ruler 2026-12-13). Coarse: a stand-in for stereo depth.
Usage: mono_depth.py <dir with meta.json, camN_rgb.png, camN_mask.png>  -> camN_depth.npy (m), camN_depth.jpg
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from transformers import pipeline

TABLE_Z_BASE = -0.024  # white table top in the robot base frame (mounting face 24 mm over it, ruler 2026-12-13)
MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"


def plane_depth(K, T_base_cam, h, w, z):
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)  # z=1 in camera
    R, t = T_base_cam[:3, :3], T_base_cam[:3, 3]
    rz = rays @ R[2]  # base-frame z component of each ray
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (z - t[2]) / rz  # camera depth (z) where the ray meets the plane
    d[(d <= 0) | ~np.isfinite(d)] = np.nan
    return d


def main(d: Path) -> None:
    meta = json.load(open(d / "meta.json"))
    pipe = pipeline("depth-estimation", model=MODEL, device=0 if torch.cuda.is_available() else -1)
    for name, c in meta["cams"].items():
        rgb = Image.open(d / f"{name}_rgb.png").convert("RGB"); w, h = rgb.size
        mono = np.array(pipe(rgb)["predicted_depth"].squeeze().cpu().numpy(), np.float32)
        mono = cv2.resize(mono, (w, h), interpolation=cv2.INTER_LINEAR)
        K = np.array(c["K"]); T = np.array(c["T_base_cam"])
        dp = plane_depth(K, T, h, w, TABLE_Z_BASE)
        mask = cv2.imread(str(d / f"{name}_mask.png"), 0) > 0
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
        ring &= ~cv2.dilate(mask.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
        hsv = cv2.cvtColor(cv2.imread(str(d / f"{name}_rgb.png")), cv2.COLOR_BGR2HSV)
        table = ring & (hsv[..., 2] > 150) & np.isfinite(dp)
        ratio = dp[table] / mono[table]
        hist, edges = np.histogram(ratio, bins=200, range=(0.2, 3.0))
        k = np.argmax(hist); s = 0.5 * (edges[k] + edges[k + 1])  # the mode: the arm (closer, white) is not the peak
        near = np.abs(ratio - s) < 0.05 * s
        s = float(np.median(ratio[near]))
        depth = (mono * s).astype(np.float32)
        np.save(d / f"{name}_depth.npy", depth)
        res = np.abs(depth[table][near] - dp[table][near])
        vis = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / max(1e-3, np.nanpercentile(depth, 99))), cv2.COLORMAP_TURBO)
        cv2.imwrite(str(d / f"{name}_depth.jpg"), vis)
        c.update(depth_scale=s, depth_table_px=int(table.sum()), depth_table_inliers=int(near.sum()),
                 depth_table_resid_mm_p50=float(np.median(res) * 1e3), depth_board_m_p50=float(np.median(depth[mask])))
        print(name, "scale %.3f" % s, "table px", int(table.sum()), "inliers", int(near.sum()),
              "table resid p50 %.1f mm" % (np.median(res) * 1e3), "board depth p50 %.3f m" % np.median(depth[mask]))
    json.dump(meta, open(d / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
