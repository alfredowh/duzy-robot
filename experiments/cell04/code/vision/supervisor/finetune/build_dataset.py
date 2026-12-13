#!/usr/bin/env python3
"""Build the K0 holder-state SFT dataset for Cosmos-Reason1-7B (KIT-ADR-008 amendment 8).

Every sample is exactly the holder_state prompt of cosmos_check.py: one user turn with
  [refs/holder_full.jpg bytes, refs/holder_empty.jpg bytes, crop of the cam1 holder area (crop_jpeg), HOLDER_FEWSHOT text]
and an assistant answer = one short reason line, then a last line with exactly FULL or EMPTY.

Real frames: labels_real.csv (hand-verified on the contact sheet). Whole runs are held out for evaluation (HOLDOUT_RUNS); the held-out
frames are written once, unaugmented, to eval.jsonl and never enter train.jsonl. Training frames are augmented (crop jitter, light
photometric jitter, JPEG quality); variant 0 is always the exact crop_jpeg crop.
Synthetic frames (Isaac Sim bench-pullout-synth-v1, cam1 + bench_labels.jsonl): a synth-specific crop (the provisional synth cam1 pose
does not match HOLDER_CROP), resized to the reference size like crop_jpeg; balanced FULL/EMPTY, capped (--synth-n), training only.

    python3 build_dataset.py --out <dir> [--main-root <main checkout TASK-realization>] [--aug 10] [--synth-n 150] [--no-synth]
Writes <dir>/images/*.jpg, train.jsonl, eval.jsonl, counts.json and contact sheets sheet_eval.jpg, sheet_train.jpg, sheet_synth.jpg.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import pathlib
import random
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SUP = HERE.parent
sys.path.insert(0, str(SUP))
import cosmos_check as cc  # noqa: E402

TASK_ROOT = SUP.parents[2]  # .../TASK-realization
RUNS_REL = "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"
GRABS_REL = "local-only/datasets/20261212-shared-grabs/cam1"
SYNTH_REL = "local-only/datasets/bench-pullout-synth-v1"
SYNTH_COSMOS_REL = "local-only/datasets/bench-pullout-synth-v1-cosmos"
DEFAULT_MAIN = pathlib.Path(os.environ.get("TASK_REALIZATION_DIR", "."))

# held out as whole runs: they contain the three frames the base model got wrong (0016 r1_0_home, 0032 r1_0_hover, 0033 r1_0_hover)
# and the two newest runs; none of them is a source of refs/holder_full.jpg (repeat-pull-2239 r2_0_start) or of the numeric refs
# (seg_check: repeat-pull-2239 r1/r2 start and lift_up)
HOLDOUT_RUNS = ("2026-12-13-batch-pull-0016", "2026-12-13-cycle-pull-0032", "2026-12-13-cycle-pull-0033",
                "2026-12-13-cycle-pull-0037", "2026-12-13-cycle-pull-0038")
SYNTH_CROP = (0.44, 0.64, 0.46, 0.70)  # synth cam1 (provisional pose): both holders, right holder near the middle

REASONS = {
    ("FULL", ""): "The silver SFP module stands upright in the right grey holder, as in image 1.",
    ("FULL", "gripper"): "The gripper is nearby, but the silver SFP module still stands upright in the right grey holder, as in image 1.",
    ("EMPTY", ""): "The right grey holder shows only its open square top with no module in it, as in image 2.",
    ("EMPTY", "rim"): "The SFP module is lying on top of the holder rim, not standing in it, so the right holder is not holding it.",
    ("EMPTY", "lying"): "The SFP module is lying on the table away from the holder; the right holder has no module in it.",
    ("EMPTY", "lifted"): "The module is up in the gripper, and the right holder below has no module in it.",
    ("EMPTY", "hand"): "A hand is over the board and the right holder has no module standing in it.",
}


def answer(label: str, flag: str) -> str:
    key = next((k for k in ("rim", "lying", "lifted", "hand", "gripper") if k in (flag or "").split()), "")
    reason = REASONS.get((label, key)) or REASONS[(label, "")]
    out = reason + "\n" + label
    assert cc.last_word_full_empty(out) == label, out
    return out


def read_labels(path: pathlib.Path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(l for l in fh if not l.startswith("#")):
            rows.append(r)
    return rows


def resolve(row, wt_root: pathlib.Path, main_root: pathlib.Path) -> pathlib.Path | None:
    rels = [f"{RUNS_REL}/{row['run']}/cam1/{row['file']}"] if row["source"] == "run" else [f"{GRABS_REL}/{row['file']}"]
    for root in (wt_root, main_root):
        for rel in rels:
            p = root / rel
            if p.exists():
                return p
    return None


def crop_frac(img, frac, size):
    h, w = img.shape[:2]
    y0, y1, x0, x1 = frac
    c = img[max(0, int(y0 * h)):min(h, int(y1 * h)), max(0, int(x0 * w)):min(w, int(x1 * w))]
    return cv2.resize(c, size, interpolation=cv2.INTER_CUBIC)


def jitter(img, frac, size, rng: random.Random):
    """crop shifted by up to 2 % of the frame and scaled by up to 5 %, brightness/contrast +-12 %"""
    y0, y1, x0, x1 = frac
    s = 1.0 + rng.uniform(-0.05, 0.05)
    cy, cx = (y0 + y1) / 2 + rng.uniform(-0.02, 0.02), (x0 + x1) / 2 + rng.uniform(-0.02, 0.02)
    hy, hx = (y1 - y0) * s / 2, (x1 - x0) * s / 2
    c = crop_frac(img, (cy - hy, cy + hy, cx - hx, cx + hx), size).astype(np.float32)
    a, b = 1.0 + rng.uniform(-0.12, 0.12), rng.uniform(-15, 15)
    return np.clip(c * a + b, 0, 255).astype(np.uint8)


def enc(img, q=90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return buf.tobytes()


def sheet(items, path, cols=5, w=320):
    """items: (jpeg bytes, caption, label)"""
    tiles = []
    for jpg, cap, lab in items:
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (w, int(w * im.shape[0] / im.shape[1])))
        col = (0, 160, 0) if lab == "FULL" else (0, 0, 220) if lab == "EMPTY" else (128, 128, 128)
        cv2.rectangle(im, (0, 0), (w, 34), (255, 255, 255), -1)
        cv2.putText(im, cap[:44], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        cv2.putText(im, lab, (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.rectangle(im, (0, 0), (w - 1, im.shape[0] - 1), col, 3)
        tiles.append(im)
    if not tiles:
        return
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=str(HERE / "labels_real.csv"))
    ap.add_argument("--wt-root", default=str(TASK_ROOT))
    ap.add_argument("--main-root", default=str(DEFAULT_MAIN))
    ap.add_argument("--aug", type=int, default=10, help="variants per real training frame (variant 0 = exact crop)")
    ap.add_argument("--synth-n", type=int, default=150, help="synthetic samples, balanced FULL/EMPTY")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    out = pathlib.Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    wt_root, main_root = pathlib.Path(a.wt_root), pathlib.Path(a.main_root)
    ref_size = cv2.imread(str(cc.HOLDER_REFS / "holder_full.jpg")).shape[1::-1]  # (w, h) as crop_jpeg resizes to
    # the refs are copied once; every sample points at the same two files, in the holder_state order
    for n in ("holder_full.jpg", "holder_empty.jpg"):
        (out / "images" / ("ref_" + n)).write_bytes((cc.HOLDER_REFS / n).read_bytes())
    refs = ["images/ref_holder_full.jpg", "images/ref_holder_empty.jpg"]

    train, evals, counts = [], [], collections.Counter()
    sh_eval, sh_train = [], []
    missing = []
    for row in read_labels(pathlib.Path(a.labels)):
        lab = row["label"].strip().upper()
        if lab == "DROP":
            counts["real_drop"] += 1
            continue
        p = resolve(row, wt_root, main_root)
        if p is None:
            missing.append(f"{row['run']}/{row['file']}")
            continue
        raw = p.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        sid = f"{row['run']}__{pathlib.Path(row['file']).stem}"
        base = {"id": sid, "source": "real", "run": row["run"], "file": row["file"], "label": lab, "flag": row.get("flag", ""),
                "frame": str(p), "answer": answer(lab, row.get("flag", "")), "question": cc.HOLDER_FEWSHOT}
        cap = f"{row['run'][11:]}/{pathlib.Path(row['file']).stem} {row.get('flag', '')}"
        if row["run"] in HOLDOUT_RUNS:
            crop = cc.crop_jpeg(raw)
            name = f"images/eval_{sid}.jpg"
            (out / name).write_bytes(crop)
            evals.append({**base, "split": "eval", "images": refs + [name]})
            counts[f"real_eval_{lab}"] += 1
            sh_eval.append((crop, cap, lab))
            continue
        counts[f"real_train_frames_{lab}"] += 1
        for k in range(max(1, a.aug)):
            jpg = cc.crop_jpeg(raw) if k == 0 else enc(jitter(img, cc.HOLDER_CROP, ref_size, rng), rng.randint(80, 95))
            name = f"images/train_{sid}_a{k:02d}.jpg"
            (out / name).write_bytes(jpg)
            train.append({**base, "split": "train", "aug": k, "images": refs + [name]})
            counts[f"real_train_samples_{lab}"] += 1
            if k == 0:
                sh_train.append((jpg, cap, lab))

    sh_synth = []
    if not a.no_synth:
        for rel, tag in ((SYNTH_REL, "synth"), (SYNTH_COSMOS_REL, "synth_cosmos")):
            d = main_root / rel
            if not (d / "bench_labels.jsonl").exists():
                counts[f"{tag}_missing"] = 1
                continue
            rows = [json.loads(l) for l in open(d / "bench_labels.jsonl")]
            n_each = a.synth_n // 2 if tag == "synth" else a.synth_n // 4
            for lab in ("FULL", "EMPTY"):
                pool = [r for r in rows if r["state"] == lab and (d / r["cam1"]).exists()]
                rng.shuffle(pool)
                for r in pool[:n_each]:
                    img = cv2.imread(str(d / r["cam1"]))
                    jpg = enc(crop_frac(img, SYNTH_CROP, ref_size))
                    name = f"images/{tag}_{r['id']}.jpg"
                    (out / name).write_bytes(jpg)
                    flag = "lying" if r.get("empty_variant") == "table" else ""
                    train.append({"id": r["id"], "source": tag, "label": lab, "flag": flag, "frame": str(d / r["cam1"]), "split": "train",
                                  "answer": answer(lab, flag), "question": cc.HOLDER_FEWSHOT, "images": refs + [name]})
                    counts[f"{tag}_{lab}"] += 1
                    if sum(1 for t in sh_synth if t[2] == lab) < 10:
                        sh_synth.append((jpg, f"{tag} {r['id'][-6:]} {flag}", lab))

    rng.shuffle(train)
    with open(out / "train.jsonl", "w") as fh:
        for s in train:
            fh.write(json.dumps(s) + "\n")
    with open(out / "eval.jsonl", "w") as fh:
        for s in evals:
            fh.write(json.dumps(s) + "\n")
    counts = dict(sorted(counts.items()))
    counts["train_samples"], counts["eval_frames"] = len(train), len(evals)
    counts["holdout_runs"] = list(HOLDOUT_RUNS)
    counts["missing"] = missing
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    sheet(sh_eval, out / "sheet_eval.jpg")
    sheet(sh_train, out / "sheet_train.jpg")
    sheet(sh_synth, out / "sheet_synth.jpg")
    print(json.dumps(counts, indent=1))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
