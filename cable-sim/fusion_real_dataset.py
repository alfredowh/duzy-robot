"""Real frames saved by fusion_dryrun.py --seated-tcp ... --save DIR  ->  a dataset train_fusion.py reads (labels.csv + crops).

    .venv/bin/python fusion_real_dataset.py ~/ws/real_SFP --plug SFP --out ~/ws/real_SFP_ds
    .venv/bin/python train_fusion.py --data <sim data> ~/ws/real_SFP_ds --plug SFP --stage coarse --init $W/SFP_coarse.pt --lr 1e-4 ...

Each saved look becomes one row per stage whose range covers it (coarse: |d| <= 20 mm, |phi| <= 20 deg, height 25-50 mm; fine: 4 mm,
6 deg, 3-20 mm, with a 25 % margin): the label is the TRUE offset from the TCP poses, the crops are made exactly as on the robot
(cam1 centred on the projected tip, cam2 fixed). Height above the mouth = height above the seated tip - seating depth, the depth from
the seated TCP against the CAD socket (auxiliary output only). Split: every 10th pose test, the next val, by capture order.
"""
import argparse
import csv
import json
import pathlib

import cv2
import numpy as np

import fusion_controller as fc
import fusion_prep as fp
from fusion_render import STAGES

HERE = pathlib.Path(__file__).resolve().parent
FIELDS = ["cam1", "cam2", "plug", "stage", "split", "group", "dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm", "vis1", "vis2",
          "scale1", "scale2", "cam1_cx", "cam1_cy", "cam1_box", "cam2_box", "ik_err_mm", "tries"]


def in_range(true, cfg, margin=1.25):
    d = bool(np.all(np.abs(true[:2]) <= np.asarray(cfg["xy"], float) * margin))
    a = bool(np.all(np.abs(true[2:5]) <= np.asarray(cfg["rot"], float) * margin))
    h = cfg["height"][0] / margin <= true[5] <= cfg["height"][1] * margin
    return d and a and h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=pathlib.Path)
    p.add_argument("--plug", required=True, choices=("SFP", "SC"))
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--seated-tcp", required=True, help="the seated pose JSON used while collecting")
    p.add_argument("--frames", default=str(HERE / "fusion_frames.json"))
    p.add_argument("--cam1-calibration", default=str(HERE.parent / "calibrations/cam1_20261213.json"))
    a = p.parse_args()
    from fusion_dryrun import truth
    frames = fc.Frames.load(a.frames)
    cal = json.loads(open(a.cam1_calibration).read())
    seated = json.loads(pathlib.Path(a.seated_tcp).read_text())
    Xs = fc.T_from_pose(seated)
    tip_s = (Xs @ np.r_[frames.tip_in_tool(a.plug), 1])[:3]
    depth = -float(frames.socket_R(a.plug)[:, 2] @ (tip_s - frames.socket_p(a.plug))) * 1000
    print(f"seating depth below the CAD mouth: {depth:.1f} mm")
    rows, n = [], 0
    for k, js in enumerate(sorted(a.src.glob("*.json"))):
        rec = json.loads(js.read_text())
        c2 = cv2.imread(str(js.with_name(js.stem + "_cam2.jpg")))
        c1p = js.with_name(js.stem + "_cam1.jpg")
        c1 = cv2.imread(str(c1p)) if c1p.is_file() else None
        t = truth(rec["tcp"], seated, frames, a.plug)
        t[5] -= depth
        split = "test" if k % 10 == 0 else "val" if k % 10 == 1 else "train"
        centre = fc.cam1_centre(rec["tcp"], frames, a.plug, cal)
        for stage, cfg in STAGES.items():
            if not in_range(t, cfg):
                continue
            d = a.out / stage
            d.mkdir(parents=True, exist_ok=True)
            n2 = f"{stage}/{js.stem}_cam2.jpg"
            cv2.imwrite(str(a.out / n2), fp.crop(c2, "cam2", fp.CAM2_CENTRE, cfg["cam2_box"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
            if c1 is not None:
                n1 = f"{stage}/{js.stem}_cam1.jpg"
                cv2.imwrite(str(a.out / n1), fp.crop(c1, "cam1", centre, cfg["cam1_box"]), [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:   # a black cam1 image with vis1 = 0 (the network has seen that in training: modality dropout)
                n1 = f"{stage}/{js.stem}_cam1.jpg"
                cv2.imwrite(str(a.out / n1), np.zeros((fp.OUT, fp.OUT, 3), np.uint8))
            rows.append([n1, n2, a.plug, stage, split, k, *np.round(t, 4), 1.0 if c1 is not None else 0.0, 1.0,
                         1.0, 1.0, *np.round(centre, 2), cfg["cam1_box"], cfg["cam2_box"], 0.0, 1])
            n += 1
    with (a.out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    by = {}
    for r in rows:
        by[(r[3], r[4])] = by.get((r[3], r[4]), 0) + 1
    print(f"{n} rows from {k + 1 if rows else 0} looks -> {a.out / 'labels.csv'}", by)


if __name__ == "__main__":
    main()
