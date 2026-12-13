"""Measure the effect of replacing only the left edge of an SC crop, offline."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
import torch
from predict_correction import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("checks/sc_v4_1797128725"))
    parser.add_argument("--out",type=Path,default=Path("checks/sc_coverage"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = Predictor("SC","relative256",args.run/"weights")
    rows = []
    def test(name,img,other):
        for width in (0,8,16,24,32,48):
            swap = img.copy()
            swap[:,:width] = other[:,:width]
            a = model(swap)
            rows.append(dict(name=name,width=width,dx=a[0],dy=a[1],distance=np.linalg.norm(a[:3]),rotation=np.linalg.norm(a[3:])))
    for i in range(1,11):
        names = ["fixed_1",f"moved_{i}"]
        a,b = [cv2.imread(str(args.out/"probe"/(n+"_ideal.png"))) for n in names]
        test(f"aligned_fixed_{i}",a,b)
        test(f"aligned_moved_{i}",b,a)
        images=[]
        for n in (f"fixed_{i}",f"moved_{i}"):
            images.append(cv2.imread(str(sorted((args.run/"trials"/n).glob("SC_wrist_*.png"))[-1])))
        test(f"observed_fixed_{i}",*images)
        test(f"observed_moved_{i}",*images[::-1])
    with (args.out/"border.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for k in ("aligned_fixed","aligned_moved","observed_fixed","observed_moved"):
        for w in (0,8,16,24,32,48):
            print(k,w,np.median([[r["dx"],r["dy"],r["distance"],r["rotation"]]
                                 for r in rows if r["name"].startswith(k) and r["width"]==w],axis=0).round(3))


if __name__=="__main__":
    main()
