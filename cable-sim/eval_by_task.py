"""Test-split errors of trained fusion networks, split by task (target x mode): which tasks the error comes from.

    python eval_by_task.py --data ../data/coarse ../data/fine --results ../results [--device cuda]
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_fusion as tf
from fusion_model import FusionNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    for plug in ("SFP", "SC"):
        for stage in ("coarse", "fine"):
            data = [d for d in a.data if Path(d).name == stage]
            rows = tf.read_rows(data, plug, stage)["test"]
            ck = torch.load(a.results / f"{plug}_{stage}.pt", map_location=a.device, weights_only=False)
            net = FusionNet(pretrained=False).to(a.device)
            net.load_state_dict(ck["model"])
            scale, mid = tf.scales(tf.STAGES[stage])
            offset = np.array([0, 0, 0, 0, 0, mid], np.float32)
            groups = defaultdict(list)
            for r in rows:
                groups[f"{r.get('target', 'port')}-{r.get('mode', 'insert')}"].append(r)
            for task, rs in sorted(groups.items()):
                dl = DataLoader(tf.Pairs("/", rs, scale, offset, False), batch_size=128, num_workers=a.workers)
                m = tf.evaluate(net, dl, a.device, scale, offset, stage)
                print(f"{plug} {stage:6s} {task:14s} n {m['n']:5d}  success {m['success']:.3f}  lateral p50/p95 "
                      f"{m['lateral_mm_p50']:.2f}/{m['lateral_mm_p95']:.2f} mm  angle p50/p95 {m['angle_deg_p50']:.2f}/"
                      f"{m['angle_deg_p95']:.2f} deg  height |e| p50 {m['height_mm_abs_p50']:.2f} mm", flush=True)


if __name__ == "__main__":
    main()
