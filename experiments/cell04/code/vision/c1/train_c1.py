#!/usr/bin/env python3
"""Train the C1 offset regressor on the Brev L40S (KIT-ADR-008 item 2-3, KIT-ADR-010). Not run on the cell laptop.

    python train_c1.py --data c1-approach1-2026... c1-lin_at_port2-2026... --out runs/c1-v1 [--epochs 40] [--batch 32] [--seed 0]

Input: collect_c1.py dataset folders (images/NNNN_cam2.jpg, labels.jsonl, meta.json); several folders are pooled (each row carries its stage).
Model: torchvision ResNet-18 (ImageNet weights, BSD) on the cam2 crop 224 x 224 (preprocess.py), the stage one-hot is concatenated to the pooled
features -> MLP -> dx, dy, dz, dyaw (normalised by the sampling bounds) + ONE log-variance (heteroscedastic Gaussian NLL). Photometric
augmentation only (brightness, contrast, gamma, colour gain, noise): any shift, crop, flip or rotation would change the label.
Split 85 / 15 by sample (seeded). Metrics: MAE in mm / deg per axis on the held-out part, and the same for "predict zero" (do nothing).
Export: ONNX opset 17, static shape, inputs image (1,3,224,224) float [0,1] RGB and stage (1,S); output (1,5) = dx_mm, dy_mm, dz_mm, dyaw_deg,
logvar (ImageNet normalisation and the de-normalisation to mm / deg are INSIDE the graph). Then onnxruntime is run on held-out samples and must
match torch within 1e-3. conf (server side) = exp(-sigma), sigma = exp(0.5 * logvar) in units of the sampling bound. Writes c1.onnx, c1.json
(sidecar for the server), metrics.json, best.pt into --out.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preprocess as pp  # noqa: E402

KEYS = ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")
STAGES = ("grasp", "pre_insert")
DEFAULT_SCALES = (6.0, 6.0, 3.0, 5.0)


# ----- data (no torch)
def load_rows(folders):
    rows = []
    for f in folders:
        f = pathlib.Path(f)
        meta = json.loads((f / "meta.json").read_text())
        for line in (f / "labels.jsonl").read_text().splitlines():
            r = json.loads(line)
            r["_dir"], r["_meta"] = str(f), meta
            rows.append(r)
    return rows


def scales_from(rows):
    """per-axis normalisation = the sampling bounds recorded in meta.json (max over the folders)"""
    b = [r["_meta"].get("bounds") for r in rows if r.get("_meta", {}).get("bounds")]
    if not b:
        return list(DEFAULT_SCALES)
    return [max(x["xy_mm"] for x in b), max(x["xy_mm"] for x in b), max(x["z_mm"] for x in b), max(x["yaw_deg"] for x in b)]


def split(n, frac=0.15, seed=0):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    k = max(1, int(round(n * frac)))
    return sorted(idx[k:]), sorted(idx[:k])


def load_arrays(rows, stages=STAGES):
    """-> imgs uint8 (N,224,224,3), stage onehot (N,S), labels float32 (N,4) in mm / deg"""
    imgs, st, y = [], [], []
    for r in rows:
        bgr = pp.decode_jpeg((pathlib.Path(r["_dir"]) / r["cam2"]).read_bytes())
        imgs.append(pp.crop_cam2_u8(bgr))
        st.append(pp.stage_onehot(r["stage"], stages)[0])
        y.append([r["label"][k] for k in KEYS])
    return np.stack(imgs), np.stack(st).astype(np.float32), np.array(y, np.float32)


# ----- model
def build(stages=STAGES, pretrained=True, scales=DEFAULT_SCALES):
    import torch
    import torch.nn as nn
    import torchvision

    class C1Net(nn.Module):
        def __init__(self):
            super().__init__()
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            bb = torchvision.models.resnet18(weights=w)
            bb.fc = nn.Identity()
            self.bb = bb
            self.head = nn.Sequential(nn.Linear(512 + len(stages), 256), nn.ReLU(), nn.Linear(256, 5))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.register_buffer("scale", torch.tensor(list(scales) + [1.0]).view(1, 5))

        def forward_norm(self, img01, stage):
            f = self.bb((img01 - self.mean) / self.std)
            return self.head(torch.cat([f, stage], 1))

        def forward(self, img01, stage):
            """export form: mm / deg for the 4 axes, raw log-variance (units of the sampling bounds) last"""
            return self.forward_norm(img01, stage) * self.scale

    return C1Net()


def nll(out, y_norm):
    """heteroscedastic Gaussian NLL with one shared log-variance per sample"""
    import torch
    s = out[:, 4].clamp(-6.0, 4.0)
    mse = ((out[:, :4] - y_norm) ** 2).mean(1)
    return (0.5 * torch.exp(-s) * mse + 0.5 * s).mean()


def photometric(x, g):
    """x (B,3,H,W) in [0,1]: brightness, contrast, gamma, colour gain, noise. NO geometric change."""
    import torch
    b = x.shape[0]

    def u(lo, hi, shape=(b, 1, 1, 1)):
        return torch.empty(shape, device=x.device).uniform_(lo, hi, generator=g)

    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.7, 1.3) + m * u(0.75, 1.25)
    x = x * u(0.95, 1.05, (b, 3, 1, 1))
    x = x.clamp(0, 1) ** u(0.8, 1.25)
    x = x + torch.randn(x.shape, device=x.device, generator=g) * 0.02
    return x.clamp(0, 1)


def to_t(imgs_u8, device):
    import torch
    return torch.from_numpy(imgs_u8).to(device).permute(0, 3, 1, 2).float() / 255.0


def evaluate(model, imgs, st, y, scales, device, bs=64):
    import torch
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            outs.append(model(to_t(imgs[i:i + bs], device), torch.from_numpy(st[i:i + bs]).to(device)).cpu().numpy())
    o = np.concatenate(outs)
    err = np.abs(o[:, :4] - y)
    sigma = np.exp(0.5 * o[:, 4])
    conf = np.exp(-sigma)
    norm_err = (err / np.array(scales)).mean(1)
    corr = float(np.corrcoef(conf, -norm_err)[0, 1]) if len(o) > 2 and conf.std() > 1e-9 else float("nan")
    return {"mae": dict(zip(KEYS, map(float, err.mean(0)))), "mae_zero_baseline": dict(zip(KEYS, map(float, np.abs(y).mean(0)))),
            "conf_mean": float(conf.mean()), "conf_vs_neg_error_corr": corr, "n": len(y)}


def train(rows, out, epochs=40, batch=32, lr=3e-4, seed=0, pretrained=True, device=None, log=print):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    scales = scales_from(rows)
    imgs, st, y = load_arrays(rows)
    tr, va = split(len(rows), 0.15, seed)
    log(f"{len(rows)} samples, train {len(tr)}, held-out {len(va)}, scales {scales}, device {device}")
    model = build(pretrained=pretrained, scales=scales).to(device)
    ynorm = y / np.array(scales, np.float32)
    opt = torch.optim.AdamW([{"params": model.bb.parameters(), "lr": lr}, {"params": model.head.parameters(), "lr": lr * 3}], weight_decay=1e-4)
    steps = epochs * max(1, (len(tr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr * 3], total_steps=steps, pct_start=0.15)
    g = torch.Generator(device=device).manual_seed(seed)
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    best, best_state, hist = 1e9, None, []
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot, t0 = 0.0, time.time()
        for i in range(0, len(perm), batch):
            ix = perm[i:i + batch]
            if len(ix) < 2:
                continue
            x = photometric(to_t(imgs[ix], device), g)
            s = torch.from_numpy(st[ix]).to(device)
            yt = torch.from_numpy(ynorm[ix]).to(device)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=(device == "cuda")):
                o = model.forward_norm(x, s)
            loss = nll(o.float(), yt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()) * len(ix)
        m = evaluate(model, imgs[va], st[va], y[va], scales, device)
        score = float(np.mean([m["mae"][k] / s_ for k, s_ in zip(KEYS, scales)]))
        hist.append({"epoch": ep, "train_loss": tot / len(tr), "val_mae": m["mae"], "val_score": score})
        if score < best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"epoch {ep:3d} loss {tot / len(tr):+.4f} val MAE " + " ".join(f"{k} {v:.2f}" for k, v in m["mae"].items()) + f" ({time.time() - t0:.1f} s)")
    model.load_state_dict(best_state)
    final = evaluate(model, imgs[va], st[va], y[va], scales, device)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "best.pt")
    (out / "metrics.json").write_text(json.dumps({"final": final, "history": hist, "scales": scales, "val_index": va}, indent=1))
    log("held-out MAE (mm / deg): " + json.dumps({k: round(v, 3) for k, v in final["mae"].items()}))
    log("do-nothing baseline     : " + json.dumps({k: round(v, 3) for k, v in final["mae_zero_baseline"].items()}))
    log(f"confidence mean {final['conf_mean']:.2f}, corr(conf, -error) {final['conf_vs_neg_error_corr']:.2f}")
    return model.cpu(), scales, (imgs[va], st[va], y[va]), final


def export_onnx(model, scales, val, out, log=print, tol=1e-3):
    """ONNX opset 17, static shapes; onnxruntime vs torch on held-out samples. Returns True when they match within tol."""
    import torch
    out = pathlib.Path(out)
    model.eval()
    img = torch.zeros(1, 3, pp.SIZE, pp.SIZE)
    stg = torch.zeros(1, len(STAGES))
    stg[0, 0] = 1
    path = out / "c1.onnx"
    kw = dict(opset_version=17, input_names=["image", "stage"], output_names=["out"], dynamic_axes=None)
    try:
        torch.onnx.export(model, (img, stg), str(path), dynamo=False, **kw)
    except TypeError:  # torch < 2.5 has no dynamo argument
        torch.onnx.export(model, (img, stg), str(path), **kw)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    imgs, st, _ = val
    worst = 0.0
    for i in range(min(8, len(imgs))):
        x = pp.to_input(imgs[i])
        s = st[i:i + 1]
        ref = model(torch.from_numpy(x), torch.from_numpy(s)).detach().numpy()
        got = sess.run(["out"], {"image": x, "stage": s})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    ok = worst < tol
    log(f"ONNX CHECK {'OK' if ok else 'FAIL'}: onnxruntime vs torch, max abs diff {worst:.2e} over {min(8, len(imgs))} held-out samples (limit {tol})")
    side = {"model": "c1-resnet18", "onnx": "c1.onnx", "stages": list(STAGES), "input": {"image": [1, 3, pp.SIZE, pp.SIZE], "stage": [1, len(STAGES)]},
            "preprocess": {"mask_bottom": pp.MASK_BOTTOM, "size": pp.SIZE, "rgb_0_1": True}, "output": ["dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "logvar"],
            "scales": list(scales), "conf": "exp(-exp(0.5*logvar))", "onnx_vs_torch_max_abs_diff": worst, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "c1.json").write_text(json.dumps(side, indent=1) + "\n")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", required=True, help="collect_c1.py dataset folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline smoke test only)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    rows = load_rows(a.data)
    if len(rows) < 20:
        print(f"only {len(rows)} samples: collect more (150-250 per look pose)")
        return 2
    model, scales, val, _ = train(rows, a.out, a.epochs, a.batch, a.lr, a.seed, not a.no_pretrained, a.device)
    return 0 if export_onnx(model, scales, val, a.out) else 1


if __name__ == "__main__":
    sys.exit(main())
