"""Error of a fusion network on real labelled rows (fusion_real_dataset.py output), split by train/val/test.

    eval_real.py <net.pt> <dataset dir> [<dataset dir> ...] --stage fine
"""
import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

import train_fusion as tf
from fusion_model import Estimator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("data", nargs="+")
    p.add_argument("--stage", default="fine")
    a = p.parse_args()
    est = Estimator(a.net)
    net, dev = est.net, est.device
    scale, mid = tf.scales(tf.STAGES[a.stage])
    offset = np.array([0, 0, 0, 0, 0, mid], np.float32)
    plug = est.cfg["plug"]
    for split in ("train", "val", "test", "all"):
        rows = []
        for d in a.data:
            s = tf.read_rows([d], plug, a.stage)
            rows += sum(s.values(), []) if split == "all" else s[split]
        if not rows:
            continue
        m = tf.evaluate(net, DataLoader(tf.Pairs("/", rows, scale, offset, False), batch_size=32), str(dev), scale, offset, a.stage)
        print(f"{a.net.parent.name}/{a.net.name} {split:5s} n {m['n']:3d}: lateral p50/p95 {m['lateral_mm_p50']:.2f}/"
              f"{m['lateral_mm_p95']:.2f} mm  angle p50/p95 {m['angle_deg_p50']:.2f}/{m['angle_deg_p95']:.2f} deg  "
              f"dx|dy p50 {m['dx_mm_abs_p50']:.2f}/{m['dy_mm_abs_p50']:.2f} mm  height p50 {m['height_mm_abs_p50']:.1f} mm")


if __name__ == "__main__":
    main()
