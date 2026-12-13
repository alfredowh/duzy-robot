"""Compare regularized linear and polynomial image regressors on validation grasps."""
from correction_model import OUT, load, stats
import torch


def fit(plug,device):
    x,y,h = load(plug,["train","val"])
    x,y,h = x.flatten(1).to(device),y.to(device),h.to(device)
    mean=x[:8000].mean(0)
    x=x-mean
    scale=x[:8000].norm(dim=1).mean()
    x=x/scale
    gram=x@x[:8000].T
    for use_height in (False,True):
        keys = x
        kernel = gram
        if use_height:
            height=(h-15)/20
            keys=torch.cat([x,height],1)
            kernel=gram+height@height[:8000].T
        best=float("inf")
        for degree,reg in [(1,.003),(2,.001),(3,.001),(2,.00005)]:
            k=(1+kernel).pow(degree)
            k[:8000].diagonal().add_(reg)
            chol=torch.linalg.cholesky(k[:8000].double())
            weights=torch.cholesky_solve(y[:8000].double(),chol)
            err=(k[8000:].double()@weights).float()-y[8000:]
            metrics=stats(err)
            print(plug,use_height,degree,reg,metrics,flush=True)
            score=metrics[0]+.1*metrics[4]
            if score<best:
                best=score
                torch.save(dict(mean=mean,scale=scale,keys=keys[:8000].clone(),degree=degree,
                                weights=weights,reg=reg),OUT/f"{plug}_{'height' if use_height else 'kernel'}.pt")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args = parser.parse_args()
    if args.device=="cuda":
        print(torch.cuda.get_device_name(),flush=True)
        OUT = OUT.with_name("correction_models_cuda")
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True)
    for plug in ("SFP","SC"):
        fit(plug,args.device)
