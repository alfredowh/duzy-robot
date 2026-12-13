#!/usr/bin/env python3
"""Score C1 ONNX models on the same frames (KIT-ADR-010 am.5): per-axis MAE, mean signed error (prediction - gt = the bias), sd, and the
slope of prediction on gt (does the model follow a real offset at all?), next to the "null" row (always predict 0).

    python eval_c1.py --model v1=<dir or .onnx> --model v2-synth=... --set real-heldout=<c1 folder> --set synth-heldout=<bench folder>:<ids file>
        --out <dir>
A --set is a collect_c1 folder (labels.jsonl) or a bench folder (bench_labels.jsonl) with an optional ':<ids file>' that keeps only those ids.
Writes <out>/eval_c1.json and eval_c1.md (one table per set) and per-frame rows. onnxruntime CPU; preprocess.py is the shared crop.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preprocess as pp  # noqa: E402

KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")


def load_set(spec):
    path, _, ids = spec.partition(":")
    d = pathlib.Path(path)
    keep = set(pathlib.Path(ids).read_text().split()) if ids else None
    rows = []
    if (d / "bench_labels.jsonl").exists():
        for ln in (d / "bench_labels.jsonl").read_text().splitlines():
            if ln.strip():
                b = json.loads(ln)
                if keep is None or b["id"] in keep:
                    rows.append({"id": b["id"], "img": d / b["cam2"], "gt": [float(b[k]) for k in KEYS]})
    else:
        for ln in (d / "labels.jsonl").read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                rid = r.get("id", str(r.get("i")))
                if keep is None or rid in keep:
                    rows.append({"id": rid, "img": d / r["cam2"], "gt": [float(r["label"][k]) for k in KEYS]})
    return rows


def run(model_path, rows):
    import onnxruntime as ort
    p = pathlib.Path(model_path)
    if p.is_dir():
        side = json.loads((p / "c1.json").read_text()) if (p / "c1.json").exists() else {"onnx": "c1.onnx"}
        p = p / side["onnx"]
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    stage = pp.stage_onehot("grasp", ("grasp", "pre_insert"))
    pred = []
    for r in rows:
        x = pp.to_input(pp.crop_cam2_u8(pp.decode_jpeg(pathlib.Path(r["img"]).read_bytes())))
        pred.append(sess.run(None, {"image": x, "stage": stage})[0][0, :4].tolist())
    return np.array(pred, np.float64)


def slope(pred, gt):
    """least-squares slope of prediction on ground truth (1 = follows the offset, 0 = ignores it); None when gt has no spread"""
    v = float(np.var(gt))
    return round(float(np.cov(pred, gt, bias=True)[0, 1] / v), 3) if v > 0.25 else None


def stats(pred, gt):
    e = pred - gt
    xy = np.linalg.norm(e[:, :2], axis=1)
    return {"n": len(gt), "mae": dict(zip(KEYS, np.abs(e).mean(0).round(3).tolist())), "bias": dict(zip(KEYS, e.mean(0).round(3).tolist())),
            "sd": dict(zip(KEYS, e.std(0).round(3).tolist())), "xy_err_median": round(float(np.median(xy)), 3),
            "success_1mm_2deg": round(float(((xy < 1.0) & (np.abs(e[:, 3]) < 2.0)).mean()), 3),
            "slope": {k: slope(pred[:, i], gt[:, i]) for i, k in enumerate(KEYS)}}


def fmt(v):
    return "-" if v is None else f"{v:+.2f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=<dir with c1.json or .onnx>")
    ap.add_argument("--set", action="append", required=True, help="name=<folder>[:<ids file>]")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sets = {n: load_set(s) for n, s in (x.split("=", 1) for x in a.set)}
    res, frames = {}, []
    for sname, rows in sets.items():  # "do nothing" (predict 0): the baseline every model has to beat
        gt = np.array([r["gt"] for r in rows])
        res.setdefault("null", {})[sname] = stats(np.zeros_like(gt), gt)
    for mname, mpath in (x.split("=", 1) for x in a.model):
        res[mname] = {}
        for sname, rows in sets.items():
            gt = np.array([r["gt"] for r in rows])
            pred = run(mpath, rows)
            res[mname][sname] = stats(pred, gt)
            frames += [{"model": mname, "set": sname, "id": r["id"], "gt": r["gt"], "pred": [round(v, 3) for v in p]} for r, p in zip(rows, pred.tolist())]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_c1.json").write_text(json.dumps({"results": res, "frames": frames}, indent=1))
    md = []
    for sname, rows in sets.items():
        md += [f"## {sname} (n = {len(rows)})", "",
               "| model | MAE dx | MAE dy | MAE dz | MAE yaw | bias dx | bias dy | bias yaw | sd dx | sd dy | slope dx | slope dy | median xy err | success <1 mm <2 deg |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in res:
            s = res[m][sname]
            md.append(f"| {m} | {s['mae']['dx_mm']:.2f} | {s['mae']['dy_mm']:.2f} | {s['mae']['dz_mm']:.2f} | {s['mae']['dyaw_deg']:.2f} | "
                      f"{s['bias']['dx_mm']:+.2f} | {s['bias']['dy_mm']:+.2f} | {s['bias']['dyaw_deg']:+.2f} | {s['sd']['dx_mm']:.2f} | "
                      f"{s['sd']['dy_mm']:.2f} | {fmt(s['slope']['dx_mm'])} | {fmt(s['slope']['dy_mm'])} | {s['xy_err_median']:.2f} | "
                      f"{100 * s['success_1mm_2deg']:.0f} % |")
        md.append("")
    (out / "eval_c1.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
