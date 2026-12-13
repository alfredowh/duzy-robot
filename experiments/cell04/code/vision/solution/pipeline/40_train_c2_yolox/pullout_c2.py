#!/usr/bin/env python3
"""C2 on the synthetic pull-out set (plan pose-pullout-benchmark P.T5), run on the Brev instance.

    python pullout_c2.py prep --synth ~/synth/out/bench-pullout-v1-jpg --heldout heldout_ids.txt --out ~/pt5/c2_data
    python pullout_c2.py fit  --synth ... --heldout ... --onnx out/c2.onnx --out out/c2_offset.json

prep: cam2 COCO of the generator (coco/cam2_{train,val}.json, merged) -> the exp_c02.py layout (annotations/instances_{train,val}.json,
train/, val/ symlinks); val = the held-out ids of the benchmark (same split as C1), train = the rest. Category names are mapped to
classes.txt (port_a -> port_a_cage, port_b -> port_b_adapter).
export: YOLOX tools/export_onnx.py calls torch.onnx._export, which torch 2.5 removed; this does the same export (decode in the graph,
opset 11, input `images` (1,3,S,S), output `output`) with torch.onnx.export and checks onnxruntime against torch on a held-out frame.
fit: runs the exported detector on every frame, fits the box-feature -> correction map on the TRAINING frames (c2_pullout.fit), reports
train and held-out MAE and the FULL/EMPTY accuracy, writes c2_offset.json.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_pullout as cp  # noqa: E402

NAME_MAP = {"port_a": "port_a_cage", "port_b": "port_b_adapter"}


def frame_of(i):
    return int(str(i).rsplit("-", 1)[-1])


def prep(a):
    src = pathlib.Path(a.synth).expanduser()
    held = {frame_of(i) for i in pathlib.Path(a.heldout).read_text().split()}
    out = pathlib.Path(a.out).expanduser()
    items = []
    for part in ("train", "val"):
        d = json.loads((src / "coco" / f"cam2_{part}.json").read_text())
        names = {c["id"]: NAME_MAP.get(c["name"], c["name"]) for c in d["categories"]}
        by = {}
        for an in d["annotations"]:
            by.setdefault(an["image_id"], []).append(an)
        for im in d["images"]:
            items.append((im, [(names[x["category_id"]], x["bbox"]) for x in by.get(im["id"], [])]))
    for split in ("train", "val"):
        sel = [(im, an) for im, an in items if (im["frame"] in held) == (split == "val")]
        (out / split).mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        for k, (im, an) in enumerate(sorted(sel, key=lambda t: t[0]["frame"]), 1):
            name = f"{im['frame']:06d}.jpg"
            dst = out / split / name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to((src / im["file_name"]).resolve())
            images.append({"id": k, "file_name": name, "width": im["width"], "height": im["height"], "frame": im["frame"]})
            for c, b in an:
                anns.append({"id": len(anns) + 1, "image_id": k, "category_id": cp.CLASSES.index(c) + 1, "bbox": b, "area": b[2] * b[3], "iscrowd": 0})
        (out / "annotations").mkdir(parents=True, exist_ok=True)
        (out / "annotations" / f"instances_{split}.json").write_text(json.dumps(
            {"images": images, "annotations": anns, "categories": [{"id": i + 1, "name": c} for i, c in enumerate(cp.CLASSES)]}))
        print(f"{split}: {len(images)} images, {len(anns)} boxes")


def fit(a):
    import cv2
    src = pathlib.Path(a.synth).expanduser()
    held = set(pathlib.Path(a.heldout).read_text().split())
    rows = [json.loads(ln) for ln in (src / "bench_labels.jsonl").read_text().splitlines() if ln.strip()]
    det = cp.Detector(a.onnx)
    X, Y, S, H, miss, st_ok = [], [], [], [], {"train": 0, "val": 0}, {"train": [], "val": []}
    for r in rows:
        part = "val" if r["id"] in held else "train"
        dets = det(cv2.imread(str(src / r["cam2"])))
        f, info = cp.features(dets)
        if f is None:
            miss[part] += 1
            continue
        st_ok[part].append(cp.state_of(dets, info["hl"]) == r["state"])
        X.append(f)
        Y.append([r[k] for k in cp.KEYS])
        S.append(r["state"])
        H.append(part == "val")
    X, Y, H, S = np.array(X), np.array(Y), np.array(H), np.array(S)
    tr = ~H
    model = cp.fit(X[tr], Y[tr], a.ridge)
    pred = np.array([[cp.predict(model, x)[k] for k in cp.KEYS] for x in X])
    rep = {}
    for nm, m in (("train", tr), ("val", H), ("val_full", H & (S == "FULL"))):
        rep[nm] = dict(zip(cp.KEYS, np.abs(pred[m] - Y[m]).mean(0).round(3).tolist())) if m.any() else None
    model.update({"onnx": pathlib.Path(a.onnx).name, "mae": rep, "no_features": miss,
                  "state_acc": {k: float(np.mean(v)) if v else None for k, v in st_ok.items()}, "score_thr": 0.3})
    pathlib.Path(a.out).write_text(json.dumps(model, indent=1) + "\n")
    print(json.dumps({"mae": rep, "no_features": miss, "state_acc": model["state_acc"]}, indent=1))


def export(a):
    import cv2
    import torch
    from yolox.exp import get_exp
    exp = get_exp(a.exp, None)
    model = exp.get_model()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    model.eval()
    model.head.decode_in_inference = True
    S = exp.test_size[0]
    torch.onnx.export(model, torch.zeros(1, 3, S, S), a.out, input_names=["images"], output_names=["output"], opset_version=11, dynamo=False)
    src = pathlib.Path(a.synth).expanduser()
    f = sorted(pathlib.Path(a.heldout).read_text().split())[0]
    x, _ = cp.letterbox(cv2.imread(str(src / "cam2" / f"{frame_of(f):06d}.jpg")), S)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    import onnxruntime as ort
    got = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"]).run(None, {"images": x})[0]
    d = float(abs(ref - got).max())
    rel = d / max(1e-9, float(abs(ref).max()))
    # box coordinates are input pixels (up to 640): an absolute limit of 1e-3 does not fit fp32 accumulation; check relative to the range
    print(f"ONNX CHECK {'OK' if rel < 1e-4 else 'FAIL'}: max abs diff {d:.2e} = {rel:.1e} of the output range, shape {got.shape}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("prep", "fit", "export"):
        s = sub.add_parser(n)
        s.add_argument("--synth", required=True)
        s.add_argument("--heldout", required=True)
        s.add_argument("--out", required=True)
        if n == "export":
            s.add_argument("--exp", required=True)
            s.add_argument("--ckpt", required=True)
        if n == "fit":
            s.add_argument("--onnx", required=True)
            s.add_argument("--ridge", type=float, default=1e-3)
    a = ap.parse_args()
    {"prep": prep, "fit": fit, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
