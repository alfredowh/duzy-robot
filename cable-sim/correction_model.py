"""Fit wrist corrections in socket axes. Inputs are OpenCV BGR images."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "correction_data/v1"
OUT = ROOT / "correction_models"
cv2.setNumThreads(1)


def preprocess(bgr, full=False, paired=False):
    if bgr.shape == (768,1024,3):
        bgr = bgr[152:408,384:640]
    if paired:
        if bgr.shape == (256,256,3):
            bgr = bgr[48:240,32:224]
        if bgr.shape != (192,192,3):
            raise ValueError("Expected a single 192x192 view, 256x256 wrist crop or 1024x768 frame")
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    if bgr.shape != (256,256,3):
        raise ValueError("Expected 1024x768 cam2 image or 256x256 crop")
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    if full:
        return gray
    return cv2.resize(gray[32:224,32:224],(64,64),interpolation=cv2.INTER_AREA)


def load(plug, splits, full=False, data=DATA, raw=False, relative=False, paired=False):
    with (data/"labels.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["plug"]==plug and r["split"] in splits]
    rows.sort(key=lambda r:splits.index(r["split"]))
    def read(row):
        img = cv2.imread(str(data/row["image"]))
        if paired:
            if img.shape != (192,384,3):
                raise ValueError("relative192 requires a paired v5 dataset")
            return np.stack([preprocess(v,paired=True) for v in np.hsplit(img,2)])
        return preprocess(img,full)
    with ThreadPoolExecutor(8) as pool:
        x = np.stack(list(pool.map(read,rows)))
    fields = ("local_x_mm","local_y_mm","local_z_mm","rx_deg","ry_deg","rz_deg") if relative else ("dx_mm","dy_mm","dyaw_deg")
    y = torch.tensor([[float(r[k]) for k in (*fields,"height_mm")] for r in rows])
    x = torch.from_numpy(x)
    if paired and (not raw or splits!=["train"]):
        x = x.flatten(0,1)
        y = y.repeat_interleave(2,dim=0)
    return (x if raw else normalize(x)),y[:,:-1].contiguous(),y[:,-1:]


def normalize(x):
    x = x.float().reshape(-1,1,*x.shape[-2:])
    return (x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True).clamp(min=5)


def stats(err):
    xy = err[:,:2].norm(dim=1)
    if err.shape[1] == 6:
        rotation = err[:,3:].norm(dim=1)
        return torch.stack([xy.mean(),xy.median(),xy.quantile(.95),(xy<.5).float().mean(),
                            rotation.mean(),rotation.quantile(.95),err[:,2].abs().mean()]).cpu().numpy().round(4)
    return torch.stack([xy.mean(),xy.median(),xy.quantile(.95),(xy<.5).float().mean(),
                        err[:,2].abs().mean(),err[:,2].abs().quantile(.95)]).cpu().numpy().round(4)


def network(kind):
    if kind in ("jitter256","relative256","relative192"):
        # Pack each 4x4 block into 16 channels without discarding pixels.
        layers = [nn.PixelUnshuffle(4)]
        channels = 16
        for width,stride in ((24,1),(32,2),(48,2),(64,2)):
            layers.extend([nn.Conv2d(channels,width,3,stride=stride,padding=1,bias=False),
                           nn.BatchNorm2d(width),nn.SiLU()])
            channels = width
        return nn.Sequential(*layers,nn.Flatten(),nn.Linear(64*(6 if kind=="relative192" else 8)**2,128),
                             nn.BatchNorm1d(128),nn.SiLU(),nn.Linear(128,6 if kind.startswith("relative") else 3))
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(),nn.Linear(4096,256),nn.BatchNorm1d(256),nn.SiLU(),
                             nn.Linear(256,128),nn.SiLU(),nn.Linear(128,3))
    return nn.Sequential(nn.PixelUnshuffle(4),nn.Conv2d(16,24,3,padding=1,bias=False),
                         nn.BatchNorm2d(24),nn.SiLU(),nn.Conv2d(24,32,3,stride=2,padding=1,bias=False),
                         nn.BatchNorm2d(32),nn.SiLU(),nn.Flatten(),nn.Linear(2048,96),
                         nn.BatchNorm1d(96),nn.SiLU(),nn.Linear(96,3))


def train(plug,kind,x,y,val_x,val_y,epochs):
    torch.manual_seed(42)
    model = network(kind).to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(x),device=x.device).split(256):
            batch = normalize(x[ids])
            if kind in ("jitter","jitter256","relative256","relative192"):
                # Displace the entire image. The relative correction stays fixed.
                affine = torch.eye(2,3,device=x.device).repeat(len(batch),1,1)
                shift = 12/batch.shape[-1] if kind!="jitter" else 2/32  # ±6 native pixels
                affine[:,:,2].uniform_(-shift,shift)
                grid = nn.functional.affine_grid(affine,batch.shape,align_corners=False)
                batch = nn.functional.grid_sample(batch,grid,padding_mode="border",align_corners=False)
            pred = model(batch)
            if kind=="relative192":
                target = y[ids].repeat_interleave(2,dim=0)
                supervised = nn.functional.smooth_l1_loss(pred,target,beta=.25)
                consistency = nn.functional.smooth_l1_loss(pred[0::2],pred[1::2],beta=.25)
                loss = supervised + .25*consistency
            else:
                loss = nn.functional.smooth_l1_loss(pred,y[ids],beta=.25)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            err = torch.cat([model(normalize(b)) for b in val_x.split(128)])-val_y
            metrics = stats(err)
            score = metrics[0]+(.5*metrics[4]+metrics[6] if kind.startswith("relative") else .1*metrics[4])
            if score < best:
                best = score
                torch.save(model.state_dict(),OUT/f"{plug}_{kind}.pt")
            if epoch%5==0 or epoch==epochs-1:
                print(plug,kind,epoch+1,metrics,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind",choices=["cnn","mlp","jitter","jitter256","relative256","relative192"],required=True)
    parser.add_argument("--epochs",type=int,default=40)
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--plug",choices=["SFP","SC"],help="Train only this connector.")
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.device=="cuda":
        print(torch.cuda.get_device_name(),flush=True)
        OUT = ROOT / "correction_models_cuda"
    if args.out:
        OUT = args.out
    elif args.data.resolve()!=DATA:
        OUT = OUT.with_name(OUT.name+"_"+args.data.resolve().name)
    torch.set_num_threads(args.threads)
    OUT.mkdir(exist_ok=True)
    for plug in ([args.plug] if args.plug else ["SFP","SC"]):
        relative = args.kind.startswith("relative")
        paired = args.kind=="relative192"
        full = relative or args.kind=="jitter256"
        x,y,_ = load(plug,["train"],full,args.data,raw=True,relative=relative,paired=paired)
        vx,vy,_ = load(plug,["val"],full,args.data,raw=True,relative=relative,paired=paired)
        print(f"{plug}: {len(x)} train, {len(vx)} val, {x.shape[1:]} -> {OUT}",flush=True)
        train(plug,args.kind,x.to(args.device),y.to(args.device),
              vx.to(args.device),vy.to(args.device),args.epochs)
        del x,y,vx,vy
