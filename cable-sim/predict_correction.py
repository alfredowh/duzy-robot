"""Predict socket-frame corrections from one OpenCV wrist frame."""
import argparse
import time
from pathlib import Path

from correction_model import DATA, OUT, load, network, normalize, preprocess, stats
import cv2
import numpy as np
import torch

KINDS = ("cnn","mlp","kernel","height","jitter")


class Predictor:
    def __init__(self,plug,kind="jitter",folder=OUT,device="cpu"):
        self.kind = kind
        self.device = device
        state = torch.load(folder/f"{plug}_{kind}.pt",map_location=device,weights_only=True)
        if kind in ("kernel","height"):
            self.params = state
        else:
            self.model = network(kind).to(device).eval()
            self.model.load_state_dict(state)

    @torch.inference_mode()
    def batch(self,x,h=None):
        if self.kind not in ("kernel","height"):
            return torch.cat([self.model(b) for b in x.split(128)])
        p = self.params
        keys = (x.flatten(1)-p["mean"])/p["scale"]
        if self.kind=="height":
            if h is None:
                raise ValueError("Supply the tip height in mm")
            keys = torch.cat([keys,(h-15)/20],1)
        return ((1+keys@p["keys"].T).pow(p["degree"]).double()@p["weights"]).float()

    def __call__(self,bgr,height_mm=None):
        x = normalize(torch.from_numpy(preprocess(bgr,full=self.kind in ("jitter256","relative256"), paired=self.kind=="relative192"))).to(self.device)
        h = None if height_mm is None else torch.tensor([[height_mm]],device=self.device)
        return self.batch(x,h)[0].cpu().numpy()


def benchmark(folder,kinds,full=False,data=DATA,connector=None):
    torch.set_num_threads(4)
    paired = kinds == ["relative192"]
    relative = paired or kinds == ["relative256"]
    angles = "mean_rot_deg p95_rot_deg mean_abs_local_z_mm" if relative else "mean_abs_yaw p95_abs_yaw"
    print("plug model mean_xy median_xy p95_xy frac_lt_0.5",angles,"shifted_mean_xy median_ms")
    for plug in ([connector] if connector else ("SFP","SC")):
        x,y,h = load(plug,["test"],full=full,data=data,relative=relative,paired=paired)
        print(plug,len(y),"test samples")
        img = cv2.imread(str(data/plug/"00000/00.jpg"))
        if paired:
            img = img[:,:192]
        print(plug,"zero",stats(y))
        d = 3 if full else 1
        shifted = torch.nn.functional.pad(x,(d,0,0,d),mode="replicate")[:,:,d:,:-d]
        for kind in kinds:
            predict = Predictor(plug,kind,folder)
            predictions = predict.batch(x,h)
            if paired:
                print(plug,"paired disagreement",stats(predictions[::2]-predictions[1::2]))
            err = predictions-y
            stress = stats(predict.batch(shifted,h)-y)[0]
            timings = []
            for _ in range(55):
                start = time.perf_counter()
                predict(img,15.)
                timings.append(1000*(time.perf_counter()-start))
            print(plug,kind,stats(err),stress,round(np.median(timings[5:]),3),flush=True)
            if kind=="height":
                for bias in (-1,1):
                    print(plug,"height bias",bias,stats(predict.batch(x,h+bias)-y))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-weights",action="store_true")
    parser.add_argument("--kinds",nargs="+",choices=KINDS+("jitter256","relative256","relative192"),default=KINDS)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--plug", choices=("SFP","SC"))
    args = parser.parse_args()
    folder = OUT.with_name("correction_models_cuda") if args.cuda_weights else OUT
    if args.weights:
        folder = args.weights
    legacy = [kind for kind in args.kinds if kind in KINDS]
    if legacy:
        benchmark(folder,legacy,data=args.data,connector=args.plug)
    if "jitter256" in args.kinds:
        benchmark(folder,["jitter256"],full=True,data=args.data,connector=args.plug)
    if "relative256" in args.kinds:
        benchmark(folder,["relative256"],full=True,data=args.data,connector=args.plug)
    if "relative192" in args.kinds:
        benchmark(folder,["relative192"],full=True,data=args.data,connector=args.plug)
