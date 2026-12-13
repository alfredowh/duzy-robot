"""Train one fused insertion-correction network (one plug, one stage) on fusion_generate.py data.

    python train_fusion.py --data DATA_DIR --plug SFP --stage coarse --out runs/x
    python train_fusion.py --data DATA_DIR --plug SFP --stage fine --init runs/x/SFP_coarse.pt --out runs/x

Validation every epoch on held-out groups (split column). Success = |d| within d_tol and |phi| within phi_tol
(fine: 0.25 mm / 1 deg; coarse: 2.5 mm / 4 deg, the fine stage's capture range). Training stops at --epochs, at
--max-minutes, or when neither the success share nor the validation loss improved for --patience epochs. The
checkpoint with the best (success, -loss) is kept and scored once on the test split, with both cameras and with
each camera alone.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import fusion_prep as fp
from fusion_model import TARGETS, FusionNet, scales, to_tensor

STAGES = {   # must match fusion_render.STAGES (copied so training does not import the renderer and OpenGL)
    "fine": dict(xy=4.0, rot=(6.0, 6.0, 6.0), height=(3.0, 20.0)),
    "coarse": dict(xy=20.0, rot=(20.0, 20.0, 20.0), height=(25.0, 50.0)),
}
TOL = {"fine": (0.25, 1.0), "coarse": (2.5, 4.0)}
cv2.setNumThreads(1)


class Pairs(Dataset):
    def __init__(self, root, rows, scale, offset, train):
        self.root, self.rows, self.train = Path(root), rows, train
        self.y = np.array([[float(r[k]) for k in TARGETS] for r in rows], np.float32)
        self.y = (self.y - offset) / scale
        self.vis = np.array([[float(r["vis1"]), float(r["vis2"])] for r in rows], np.float32)

    def __len__(self):
        return len(self.rows)

    def load(self, name, rng):
        im = cv2.imread(str(self.root / name))
        if self.train:
            # the crop centre is uncertain on the robot (calibration, TCP): a shift moves plug and socket together,
            # so the label is unchanged. Also a little extra photometric variation on top of the rendered one.
            tx, ty = rng.normal(0, 6, 2)
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            im = cv2.warpAffine(im, M, im.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
            im = cv2.convertScaleAbs(im, alpha=rng.uniform(0.8, 1.25), beta=rng.uniform(-20, 20))
        return fp.prep(im)

    def __getitem__(self, i):
        rng = np.random.default_rng()
        r = self.rows[i]
        present = np.ones(2, np.float32)
        if self.train:
            u = rng.random()
            if u < 0.15:
                present[0] = 0          # cam1 missing (blocked, dropped frame) -> cam2 alone
            elif u < 0.25:
                present[1] = 0          # cam2 missing -> cam1 alone
        c1 = self.load(r["cam1"], rng) if present[0] else np.zeros((fp.OUT, fp.OUT, 3), np.uint8)
        if present[0] and float(r.get("vis1", 1) or 0) == 0 and int(c1.max()) < 40:   # real look without cam1: a black placeholder
            present[0] = 0
            c1 = np.zeros((fp.OUT, fp.OUT, 3), np.uint8)
        c2 = self.load(r["cam2"], rng) if present[1] else np.zeros((fp.OUT, fp.OUT, 3), np.uint8)
        return to_tensor([c1])[0], to_tensor([c2])[0], torch.from_numpy(present), torch.from_numpy(self.y[i])


def read_rows(data, plug, stage, small=0):
    rows = []
    for d in data:
        d = Path(d).resolve()
        with (Path(d) / "labels.csv").open() as f:
            for r in csv.DictReader(f):
                if r["plug"] == plug and r["stage"] == stage:
                    r["cam1"], r["cam2"] = str(Path(d) / r["cam1"]), str(Path(d) / r["cam2"])
                    rows.append(r)
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if small:
        split = {k: v[:small] for k, v in split.items()}
    return split


def loss_fn(mu, log_sigma, y, warm):
    """robust regression of the means + Gaussian NLL for the uncertainties (means detached, so a confident wrong
    sigma cannot pull the means); height counts a quarter, it is only an auxiliary output"""
    w = torch.tensor([1, 1, 1, 1, 1, 0.25], device=y.device)
    reg = (nn.functional.smooth_l1_loss(mu, y, beta=0.05, reduction="none") * w).sum(1).mean()
    nll = (0.5 * ((y - mu.detach()) / log_sigma.exp()) ** 2 + log_sigma).mul(w).sum(1).mean()
    return reg + (0.1 if warm else 0.0) * nll


@torch.no_grad()
def evaluate(net, loader, device, scale, offset, stage, present_override=None):
    net.eval()
    errs, sig, total, n = [], [], 0.0, 0
    for c1, c2, present, y in loader:
        c1, c2, present, y = c1.to(device), c2.to(device), present.to(device), y.to(device)
        if present_override is not None:
            present = torch.tensor(present_override, device=device, dtype=torch.float32).expand_as(present).contiguous()
        c1 = c1 * present[:, :1, None, None]
        c2 = c2 * present[:, 1:, None, None]
        with torch.autocast(device.split(":")[0], enabled=device.startswith("cuda")):
            mu, ls = net(c1, c2, present)
        mu, ls = mu.float(), ls.float()
        total += loss_fn(mu, ls, y, True).item() * len(y)
        n += len(y)
        errs.append(((mu - y) * torch.from_numpy(scale).to(device)).cpu().numpy())
        sig.append((ls.exp() * torch.from_numpy(scale).to(device)).cpu().numpy())
    e, s = np.concatenate(errs), np.concatenate(sig)
    d_tol, a_tol = TOL[stage]
    d = np.linalg.norm(e[:, :2], axis=1)
    a = np.linalg.norm(e[:, 2:5], axis=1)
    m = {"loss": total / n, "n": int(n),
         "success": float(((d <= d_tol) & (a <= a_tol)).mean()),
         "success_2x_tol": float(((d <= 2 * d_tol) & (a <= 2 * a_tol)).mean()),
         "lateral_mm_p50": float(np.median(d)), "lateral_mm_p95": float(np.percentile(d, 95)),
         "angle_deg_p50": float(np.median(a)), "angle_deg_p95": float(np.percentile(a, 95))}
    for i, k in enumerate(TARGETS):
        m[k + "_abs_p50"] = float(np.median(np.abs(e[:, i])))
        m[k + "_abs_p95"] = float(np.percentile(np.abs(e[:, i]), 95))
    # calibration of the uncertainty: share of errors inside 2 sigma (0.95 if sigma is right)
    m["within_2sigma"] = float((np.abs(e[:, :5]) <= 2 * s[:, :5]).mean())
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--plug", choices=("SFP", "SC"), required=True)
    p.add_argument("--stage", choices=("fine", "coarse"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, help="start from this checkpoint (fine from coarse)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--max-minutes", type=float, default=60)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--small", type=int, default=0, help="use at most N rows per split (smoke test)")
    a = p.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.plug}_{a.stage}"
    torch.manual_seed(0)
    scale, mid = scales(STAGES[a.stage])
    offset = np.array([0, 0, 0, 0, 0, mid], np.float32)
    split = read_rows(a.data, a.plug, a.stage, a.small)
    print(name, {k: len(v) for k, v in split.items()}, "device", a.device, flush=True)
    if not split["train"] or not split["val"]:
        raise SystemExit("no training or validation rows for " + name)
    boxes = {k: int(split["train"][0][k]) for k in ("cam1_box", "cam2_box")}
    mk = lambda s, train: DataLoader(Pairs("/", split[s], scale, offset, train), batch_size=a.batch, shuffle=train,
                                     num_workers=a.workers, drop_last=train, pin_memory=a.device.startswith("cuda"),
                                     persistent_workers=a.workers > 0)
    train, val = mk("train", True), mk("val", False)
    net = FusionNet(pretrained=not a.no_pretrained).to(a.device).to(memory_format=torch.channels_last)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=a.device, weights_only=False)["model"])
        print("initialised from", a.init)
    enc = [q for n, q in net.named_parameters() if n.startswith("enc.")]
    rest = [q for n, q in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr / 3}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    steps = a.epochs * len(train)
    warmup = min(len(train), 500)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, i / max(1, steps)))))
    scaler = torch.amp.GradScaler(enabled=a.device.startswith("cuda"))
    config = {"plug": a.plug, "stage": a.stage, "scale": scale.tolist(), "offset": offset.tolist(), **boxes,
              "targets": TARGETS, "tolerance": TOL[a.stage], "data": [str(d) for d in a.data]}
    best_key, stale, best_success, best_loss = None, 0, -1.0, float("inf")
    log = (a.out / f"{name}_epochs.csv").open("w", newline="")
    writer = None
    print(f"{len(train)} batches of {a.batch} per epoch, at most {a.epochs} epochs ({steps} batches)", flush=True)
    for epoch in range(a.epochs):
        net.train()
        te, tl, tn = time.time(), 0.0, 0
        for c1, c2, present, y in train:
            c1 = c1.to(a.device, non_blocking=True).to(memory_format=torch.channels_last)
            c2 = c2.to(a.device, non_blocking=True).to(memory_format=torch.channels_last)
            present, y = present.to(a.device), y.to(a.device)
            with torch.autocast(a.device.split(":")[0], enabled=a.device.startswith("cuda")):
                mu, ls = net(c1, c2, present)
            loss = loss_fn(mu.float(), ls.float(), y, epoch >= 1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(y)
            tn += len(y)
        m = evaluate(net, val, a.device, scale, offset, a.stage)
        row = {"epoch": epoch + 1, "train_loss": tl / tn, "seconds": round(time.time() - te, 1), **m}
        if writer is None:
            writer = csv.DictWriter(log, row.keys())
            writer.writeheader()
        writer.writerow(row)
        log.flush()
        print(f"{name} epoch {epoch + 1}: train {tl / tn:.4f} val {m['loss']:.4f} success {m['success']:.3f} "
              f"(2x tol {m['success_2x_tol']:.3f}) lateral p50/p95 {m['lateral_mm_p50']:.2f}/{m['lateral_mm_p95']:.2f} mm "
              f"angle p50/p95 {m['angle_deg_p50']:.2f}/{m['angle_deg_p95']:.2f} deg  {row['seconds']} s", flush=True)
        key = (m["success"], -m["loss"])
        if best_key is None or key > best_key:
            best_key = key
            # half precision halves the download; load_state_dict casts back to float
            state = {k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()}
            torch.save({"model": state, "config": config, "epoch": epoch + 1, "val": m}, a.out / f"{name}.pt")
        if m["success"] > best_success + 0.005 or m["loss"] < best_loss * 0.99:
            stale = 0
        else:
            stale += 1
        best_success, best_loss = max(best_success, m["success"]), min(best_loss, m["loss"])
        if stale >= a.patience:
            print(f"{name}: no improvement for {a.patience} epochs, stopping", flush=True)
            break
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"{name}: time limit {a.max_minutes} min reached, stopping", flush=True)
            break
    ck = torch.load(a.out / f"{name}.pt", map_location=a.device, weights_only=False)
    net.load_state_dict(ck["model"])
    result = {"best_epoch": ck["epoch"], "val": ck["val"], "minutes": (time.time() - t0) / 60}
    if split["test"]:
        test = mk("test", False)
        for label, pres in (("both", None), ("cam1_only", (1.0, 0.0)), ("cam2_only", (0.0, 1.0))):
            result["test_" + label] = evaluate(net, test, a.device, scale, offset, a.stage, pres)
            t = result["test_" + label]
            print(f"{name} TEST {label}: success {t['success']:.3f} lateral p50/p95 {t['lateral_mm_p50']:.2f}/"
                  f"{t['lateral_mm_p95']:.2f} mm angle p50/p95 {t['angle_deg_p50']:.2f}/{t['angle_deg_p95']:.2f} deg "
                  f"within 2 sigma {t['within_2sigma']:.2f}", flush=True)
    (a.out / f"{name}_result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
