"""Geometry check: do the COCO labels of the synthetic frame still sit on the objects in the transferred frame?

For every annotation of the checked frames (COCO <cam>_train.json + <cam>_val.json of the dataset):
- shift_px: edge-chamfer alignment: the integer offset (|dx|,|dy| <= --search px) that minimises the mean distance of the
  transferred crop's Canny edges to the synthetic crop's Canny edges (bbox expanded by --margin px, source resolution);
  reported as its length. 0 = the object did not move. Robust to colour and contrast changes, which the model makes.
- phase_px: phase correlation of the grey crops (kept for reference; it breaks when the model inverts contrast, e.g.
  a dark holder on a light board, and then reports spurious shifts).
- edge_f1: Canny (medium) edges of both crops, F1 with a --tol px tolerance (distance transform).
- baseline_f1: the same F1 of the synthetic crop against its own letterbox round trip (down to the canvas and
  back), i.e. the ceiling set by the 480p resolution alone.
Keypoint patches (--kp-patch px square around each visible keypoint) get their own phase-correlation shift.
Pass rule, fixed before the first run: median bbox shift <= 2.0 px and p90 bbox shift <= 4.0 px over the
small objects (sfp_plug, sc_plug, plug_holder, port_a, port_b), and median keypoint shift <= 2.0 px.
Writes <report>/geom_check.json and overlays <report>/overlay/<stem>.jpg (labels drawn on the transferred image).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import CANVASES, DEFAULT_ASPECT, Letterbox

SMALL = {"sfp_plug", "sc_plug", "plug_holder", "port_a", "port_b"}
COLORS = {"sfp_plug": (0, 165, 255), "sc_plug": (0, 0, 255), "plug_holder": (0, 255, 0),
          "port_a": (255, 0, 255), "port_b": (255, 255, 0), "board": (255, 255, 255)}


def crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def phase_shift(a: np.ndarray, b: np.ndarray) -> float:
    if min(a.shape) < 8:
        return float("nan")
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a32, b32, win)
    return float(np.hypot(dx, dy))


def chamfer_shift(a: np.ndarray, b: np.ndarray, search: int) -> float:
    ea, eb = cv2.Canny(a, 100, 200) > 0, cv2.Canny(b, 100, 200) > 0
    if ea.sum() < 10 or eb.sum() < 10:
        return float("nan")
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(eb)
    h, w = da.shape
    best, best_d = (0, 0), np.inf
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            y2, x2 = ys + dy, xs + dx
            ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
            if ok.sum() < 0.5 * len(ys):
                continue
            d = float(np.minimum(da[y2[ok], x2[ok]], 10.0).mean())
            if d < best_d - 1e-9 or (abs(d - best_d) <= 1e-9 and dx * dx + dy * dy < best[0] ** 2 + best[1] ** 2):
                best, best_d = (dx, dy), d
    return float(np.hypot(*best))


def edge_f1(a: np.ndarray, b: np.ndarray, tol: float) -> float:
    ea, eb = cv2.Canny(a, 100, 200) > 0, cv2.Canny(b, 100, 200) > 0
    if ea.sum() == 0 or eb.sum() == 0:
        return float("nan")
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 3)
    precision = float((da[eb] <= tol).mean())
    recall = float((db[ea] <= tol).mean())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def stats(vals: list[float]) -> dict:
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3),
            "max": round(float(v.max()), 3), "mean": round(float(v.mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--transferred", type=Path, required=True)
    ap.add_argument("--cam", default="cam2")
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--margin", type=int, default=8)
    ap.add_argument("--tol", type=float, default=3.0)
    ap.add_argument("--kp-patch", type=int, default=48)
    ap.add_argument("--search", type=int, default=12)
    ap.add_argument("--overlays", type=int, default=16)
    args = ap.parse_args()

    cats, anns_by_file = {}, defaultdict(list)
    for split in ("train", "val"):
        p = args.dataset / "coco" / f"{args.cam}_{split}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        cats.update({c["id"]: c for c in d["categories"]})
        files = {im["id"]: im["file_name"] for im in d["images"]}
        for a in d["annotations"]:
            anns_by_file[files[a["image_id"]]].append(a)

    cw, ch = CANVASES[DEFAULT_ASPECT[args.cam]]
    shifts, f1s, base, kp_shifts = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    phases, base_shift = defaultdict(list), defaultdict(list)
    per_frame = []
    overlay_dir = args.report / "overlay"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    done = sorted((args.transferred / args.cam).glob("*.jpg"))
    for i, tp in enumerate(done):
        rel = f"{args.cam}/{tp.name}"
        s = cv2.imread(str(args.dataset / rel), cv2.IMREAD_COLOR)
        t = cv2.imread(str(tp), cv2.IMREAD_COLOR)
        if s is None or t is None or s.shape != t.shape:
            per_frame.append({"file": rel, "error": "missing or size mismatch"})
            continue
        H, W = s.shape[:2]
        lb = Letterbox.fit(W, H, cw, ch)
        rt = lb.invert(lb.apply(s))
        sg, tg, rg = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (s, t, rt))
        frame_rows = []
        for a in anns_by_file.get(rel, []):
            name = cats[a["category_id"]]["name"]
            x, y, w, h = a["bbox"]
            box = (max(0, int(x) - args.margin), max(0, int(y) - args.margin),
                   min(W, int(x + w) + args.margin), min(H, int(y + h) + args.margin))
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            sh = chamfer_shift(crop(sg, box), crop(tg, box), args.search)
            ph = phase_shift(crop(sg, box), crop(tg, box))
            bs = chamfer_shift(crop(sg, box), crop(rg, box), args.search)
            f1 = edge_f1(crop(sg, box), crop(tg, box), args.tol)
            b = edge_f1(crop(sg, box), crop(rg, box), args.tol)
            shifts[name].append(sh); f1s[name].append(f1); base[name].append(b)
            phases[name].append(ph); base_shift[name].append(bs)
            kps = a.get("keypoints") or []
            hp = args.kp_patch // 2
            for k in range(0, len(kps), 3):
                kx, ky, v = kps[k : k + 3]
                if v == 0 or not (hp <= kx < W - hp and hp <= ky < H - hp):
                    continue
                kb = (int(kx) - hp, int(ky) - hp, int(kx) + hp, int(ky) + hp)
                kp_shifts[name].append(chamfer_shift(crop(sg, kb), crop(tg, kb), args.search))
            frame_rows.append({"cat": name, "shift_px": round(sh, 3), "phase_px": round(ph, 3), "baseline_shift_px": round(bs, 3),
                               "edge_f1": round(f1, 3), "baseline_f1": round(b, 3)})
        per_frame.append({"file": rel, "anns": frame_rows})
        if i < args.overlays:
            ov = t.copy()
            for a in anns_by_file.get(rel, []):
                name = cats[a["category_id"]]["name"]
                col = COLORS.get(name, (200, 200, 200))
                x, y, w, h = (int(round(v)) for v in a["bbox"])
                cv2.rectangle(ov, (x, y), (x + w, y + h), col, 2)
                kps = a.get("keypoints") or []
                for k in range(0, len(kps), 3):
                    if kps[k + 2] > 0:
                        cv2.circle(ov, (int(kps[k]), int(kps[k + 1])), 4, col, -1)
            cv2.imwrite(str(overlay_dir / tp.name), np.hstack([s, ov]), [cv2.IMWRITE_JPEG_QUALITY, 85])

    small_shift = [v for n in SMALL for v in shifts.get(n, [])]
    all_kp = [v for vs in kp_shifts.values() for v in vs]
    sm, ak = stats(small_shift), stats(all_kp)
    passed = bool(sm.get("n") and sm["median"] <= 2.0 and sm["p90"] <= 4.0 and ak.get("n") and ak["median"] <= 2.0)
    out = {
        "frames": len(done),
        "metric": "edge-chamfer shift (px), search +-%d px; phase_px for reference" % args.search,
        "baseline_shift_px_all": stats([v for vs in base_shift.values() for v in vs]),
        "rule": "small-object bbox shift median <= 2.0 px and p90 <= 4.0 px; keypoint shift median <= 2.0 px",
        "pass": passed,
        "small_objects_shift_px": sm,
        "keypoint_shift_px": ak,
        "per_category": {n: {"shift_px": stats(shifts[n]), "edge_f1": stats(f1s[n]), "baseline_f1": stats(base[n]),
                             "keypoint_shift_px": stats(kp_shifts.get(n, [])),
                             "phase_px": stats(phases[n]), "baseline_shift_px": stats(base_shift[n])} for n in sorted(shifts)},
        "per_frame": per_frame,
    }
    (args.report / "geom_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("frames", "pass", "small_objects_shift_px", "keypoint_shift_px", "baseline_shift_px_all")}))
    for n, v in out["per_category"].items():
        print(n, "shift", v["shift_px"], "phase_med", v["phase_px"].get("median"), "f1", v["edge_f1"].get("median"),
              "base_f1", v["baseline_f1"].get("median"))


if __name__ == "__main__":
    main()
