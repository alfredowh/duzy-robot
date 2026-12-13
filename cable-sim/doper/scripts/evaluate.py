"""Score DOPER plug, holder and grasp poses on the recorded overhead frames.

Test data: every run under cable-sim/checks with motion.npz and SFP.png / SC.png.
These frames come from the simulator renderer; DOPER trains only on Blender
renders, so no test scene is in the training data.
Ground truth: the recorded PhysX sample just before each "<label> / RGB approach"
event. It is used only for scoring, never as an input to inference.

Usage (from cable-sim/doper):
    python scripts/evaluate.py --runs-dir work/runs --out work/eval
Writes eval.csv, summary.txt and CAD overlays (green: DOPER, red: ground truth).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

DOPER = Path(__file__).resolve().parents[1]
SIM = DOPER.parent
sys.path.insert(0, str(DOPER))
sys.path.insert(0, str(SIM))

from camera_config import disable_cable  # noqa: E402
from doper_pose import DoperPlugEstimator  # noqa: E402
from grasp import grasp_axes  # noqa: E402
from vision_run import offset_board  # noqa: E402

BASE = "/World/Station/Baseplate/"
MODEL = {"SFP": BASE + "ParkedSFP/Geometry", "SC": BASE + "ParkedSC/Geometry/SC_plug_connector"}


def rigid(T):
    out = np.eye(4)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    out[:3, :3], out[:3, 3] = U @ Vt, T[:3, 3]
    return out


def ground_truth(run):
    """Return {label: (frame index, pick order, holder, plug, grasp)} for one run."""
    data = np.load(run / "motion.npz")
    stage = Usd.Stage.Open(str(SIM / "cable_cell.usda"))
    stage.SetEditTarget(stage.GetSessionLayer())
    if not bool(data["cable"]):
        disable_cable(stage)
    offset_board(stage, data["board"])
    ops = []
    for name in data["paths"]:
        body = UsdGeom.Xformable(stage.GetPrimAtPath(str(name)))
        reset = body.GetResetXformStack()
        ops.append(body.MakeMatrixXform())
        body.SetResetXformStack(reset)
    events = sorted((int(i), str(n)) for i, n in data["events"])
    approaches = [(i, n.split(" / ")[0]) for i, n in events if n.endswith("RGB approach")]
    out = {}
    for order, (index, label) in enumerate(approaches, 1):
        frame = max(index - 1, 0)
        for op, value in zip(ops, data["poses"][frame]):
            op.Set(Gf.Matrix4d(value.tolist()))
        cache = UsdGeom.XformCache()

        def world(path):
            return rigid(np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T)
        M = world(MODEL[label])
        G = world(MODEL[label] + "/Grip")
        G[:3, :3] = M[:3, :3] @ grasp_axes(label)
        out[label] = (frame, order, world(BASE + label + "Park"), M, G)
    return out, [float(b) for b in data["board"]]


def errors(actual, estimated):
    delta = np.linalg.inv(actual) @ estimated
    return 1000 * np.linalg.norm(delta[:3, 3]), np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())


def project(P, T, pts):
    w = pts @ T[:3, :3].T + T[:3, 3]
    uvz = w @ P[:, :3].T + P[:, 3]
    return uvz[:, :2] / uvz[:, 2:]


def mesh_points(label, n=1500):
    tri = np.frombuffer((DOPER / "work/objects" / label.lower() / "centered.stl").read_bytes(),
                        offset=84, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    pts = np.unique(tri["v"].reshape(-1, 3).astype(float), axis=0)
    frames = json.loads((DOPER / "work/objects" / label.lower() / "usd_frame.json").read_text())
    T = np.array(frames["usd_model_from_doper"])
    pts = pts @ T[:3, :3].T + T[:3, 3]
    return pts[np.random.default_rng(0).choice(len(pts), min(n, len(pts)), replace=False)]


def overlay(rgb, P, label, est, gt, path):
    img = rgb[:, :, ::-1].copy()
    pts = mesh_points(label)
    for T, color in [(gt, (0, 0, 255)), (est, (0, 255, 0))]:
        if T is None:
            continue
        for u, v in project(P, T, pts):
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                cv2.circle(img, (int(u), int(v)), 1, color, -1)
    uv = project(P, gt, pts)
    c = uv.mean(0).astype(int)
    x0, y0 = max(c[0] - 200, 0), max(c[1] - 200, 0)
    cv2.imwrite(str(path), img[y0:y0 + 400, x0:x0 + 400])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(DOPER / "work/runs"))
    ap.add_argument("--checkpoint-name", default="best.pth")
    ap.add_argument("--checks", default=str(SIM / "checks"))
    ap.add_argument("--out", default=str(DOPER / "work/eval"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-reproj-px", type=float, default=4.0)
    ap.add_argument("--labels", nargs="+", default=["SFP", "SC"])
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--tile", type=int, default=640, help="0: one full-frame pass")
    ap.add_argument("--no-white-balance", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    estimators = {lab: DoperPlugEstimator(lab.lower(), Path(args.runs_dir) / lab.lower() / args.checkpoint_name,
                                          device=args.device, max_reproj_px=args.max_reproj_px,
                                          score_thr=args.score_thr, tile=args.tile,
                                          white_balance=not args.no_white_balance)
                  for lab in args.labels}
    runs = sorted({p.parent.resolve() for p in Path(args.checks).rglob("motion.npz")})
    rows = []
    for run in runs:
        try:
            gts, board = ground_truth(run)
        except Exception as exc:  # A run from an older scene layout.
            print(f"skip {run}: {exc}")
            continue
        for label, (frame, order, H, M, G) in gts.items():
            if label not in estimators:
                continue
            image = run / f"{label}.png"
            meta = run / f"{label}.json"
            if not image.exists() or not meta.exists():
                continue
            # sim_run.py writes the projection to its own file.
            alt = run / f"{label}_projection.json"
            P = np.array(json.loads((alt if alt.exists() else meta).read_text())["projection"])
            rgb = cv2.imread(str(image))[:, :, ::-1]
            row = dict(run=os.path.relpath(run, SIM), label=label, pick=order, frame=frame,
                       board=" ".join(f"{b:g}" for b in board))
            try:
                est = estimators[label].estimate(rgb, P)
                for name, actual, value in [("holder", H, est.holder), ("plug", M, est.plug),
                                            ("grasp", G, est.pick)]:
                    mm, deg = errors(actual, value)
                    row[f"{name}_mm"], row[f"{name}_deg"] = round(mm, 3), round(deg, 3)
                row.update(accepted=1, score=round(est.detection_score, 3),
                           reproj_px=round(est.reproj_error_px, 2), keypoints=est.keypoints_used,
                           ms=round(est.inference_s * 1e3, 1))
                plug = est.plug
            except RuntimeError as exc:
                row.update(accepted=0, reason=str(exc))
                plug = None
            tag = f"{row['run'].replace('/', '_')}_{label}.png"
            overlay(rgb, P, label, plug, M, out / "overlays" / tag)
            rows.append(row)
            print(row, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = []
    for label in ("SFP", "SC"):
        for pick in (1, 2):
            sel = [r for r in rows if r["label"] == label and r["pick"] == pick]
            acc = [r for r in sel if r.get("accepted")]
            line = f"{label} pick {pick}: {len(acc)} accepted, {len(sel)-len(acc)} rejected"
            for name in ("holder", "plug", "grasp"):
                if acc:
                    mm = np.array([r[f"{name}_mm"] for r in acc])
                    deg = np.array([r[f"{name}_deg"] for r in acc])
                    line += (f" | {name} median {np.median(mm):.2f} mm {np.median(deg):.2f} deg,"
                             f" max {mm.max():.2f} mm {deg.max():.2f} deg")
            if acc:
                line += f" | {np.median([r['ms'] for r in acc]):.0f} ms median"
            lines.append(line)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
