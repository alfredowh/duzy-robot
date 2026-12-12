#!/usr/bin/env python3
"""ACT training on the Brev L40S and ONNX export of the policy (KIT-ADR-010, C3 stretch). Needs `lerobot` (Apache-2.0) on the instance.

    python train_act.py train  --config act_config.yaml [--dry-run]       # builds and runs: lerobot-train --dataset.repo_id=... --policy.type=act ...
    python train_act.py export --checkpoint outputs/act-c02-v1/checkpoints/last/pretrained_model --dataset-root ~/c02/lerobot-c02 --out act.onnx

`train` is a thin wrapper that turns act_config.yaml into the official CLI (so LeRobot's own loop, checkpoints and logging are used).
`export` loads the checkpoint and exports ONE graph for the Jetson: inputs = one image per camera (1,3,S,S) float RGB in [0,1] and the state
(1,7) = 6 joints (rad) + gripper width (m); output = the action chunk (1, chunk, 7) = the next joint targets (rad) + gripper width targets (m), already
UNnormalised (dataset mean / std are folded in). The VAE latent is fixed to zeros as at inference (use_vae stays a training-only branch). Static shapes, opset 17.
When onnxruntime is installed, the graph is run against torch and must match within 1e-3.

TensorRT on the Jetson (not done, no Jetson access): copy act.onnx to ~/team04/models/, build ON the Jetson with
  /usr/src/tensorrt/bin/trtexec --onnx=act.onnx --fp16 --memPoolSize=workspace:1024M --saveEngine=act.engine
(transformer attention + ResNet-18: expected 10-20 ms for 1 camera; verify; if an op is not supported, fall back to onnxruntime or run FP32). The laptop (or a
server like c1/jetson/infer_server.py) sends the cam2 frame and joints, gets the chunk, and forwards it as servo batches with the guards of policy_loop.py
(--max-delta-deg, STOP). The policy never gets a token.
KIT-ADR-012: no ACT sender exists in this repo yet. Any future sender of a policy output must pass every target point through
code/vision/guard.py (guarded_move_l, or check_target kind "correction" against the previous commanded point, quality None) before the
arm moves; the joint-space servo batches of policy_loop.py need the same box and max-jump check on their forward-kinematics pose. Validate ONNX vs engine on 20 recorded observations before the arm follows it.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shlex
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def load_cfg(path):
    import yaml
    return yaml.safe_load(pathlib.Path(path).read_text())


def cli_args(cfg):
    """act_config.yaml -> lerobot-train arguments (list of str)"""
    def v(x):
        return str(x).lower() if isinstance(x, bool) else str(x)
    a = [f"--dataset.repo_id={cfg['dataset']['repo_id']}", f"--dataset.root={pathlib.Path(cfg['dataset']['root']).expanduser()}"]
    a += [f"--policy.{k}={v(x)}" for k, x in cfg["policy"].items()]
    a += [f"--{k}={v(x)}" for k, x in cfg["train"].items()]
    return a


def cmd_train(a):
    cfg = load_cfg(a.config)
    cmd = ["lerobot-train", *cli_args(cfg)]
    print(" ".join(shlex.quote(c) for c in cmd))
    if a.dry_run:
        return 0
    return subprocess.call(cmd)


def build_wrapper(policy, stats, cam_keys, image_size):
    """torch module: (image per camera, state) -> unnormalised action chunk. stats: dict key -> dict(mean, std) of numpy arrays"""
    import torch
    import torch.nn as nn
    from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

    def t(key, field, shape):
        return torch.tensor(stats[key][field], dtype=torch.float32).reshape(shape)

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = policy
            self.keys = list(cam_keys)
            for i, k in enumerate(self.keys):
                self.register_buffer(f"im_m{i}", t(k, "mean", (1, 3, 1, 1)))
                self.register_buffer(f"im_s{i}", t(k, "std", (1, 3, 1, 1)))
            self.register_buffer("st_m", t("observation.state", "mean", (1, -1)))
            self.register_buffer("st_s", t("observation.state", "std", (1, -1)))
            self.register_buffer("ac_m", t(ACTION, "mean", (1, 1, -1)))
            self.register_buffer("ac_s", t(ACTION, "std", (1, 1, -1)))

        def forward(self, state, *images):
            imgs = [(im - getattr(self, f"im_m{i}")) / getattr(self, f"im_s{i}") for i, im in enumerate(images)]
            batch = {OBS_STATE: (state - self.st_m) / self.st_s, OBS_IMAGES: imgs}
            act = self.policy.model(batch)[0]
            return act * self.ac_s + self.ac_m

    return W()


def export(policy, stats, out, opset=17, image_size=224, log=print):
    import numpy as np
    import torch
    cfg = policy.config
    for kind in ("VISUAL", "STATE", "ACTION"):
        mode = str(cfg.normalization_mapping.get(kind))
        if "MEAN_STD" not in mode:
            raise SystemExit(f"normalization {kind}={mode}: only MEAN_STD is folded into the export")
    cams = list(cfg.image_features)
    w = build_wrapper(policy.eval(), stats, cams, image_size).eval()
    shape = cfg.image_features[cams[0]].shape
    state_dim = cfg.robot_state_feature.shape[0]
    state = torch.zeros(1, state_dim)
    imgs = [torch.zeros(1, *shape) for _ in cams]
    names = ["state"] + [k.split(".")[-1] for k in cams]
    kw = dict(opset_version=opset, input_names=names, output_names=["actions"], dynamic_axes=None)
    try:
        torch.onnx.export(w, (state, *imgs), str(out), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(w, (state, *imgs), str(out), **kw)
    log(f"exported {out}: inputs {names}, output actions (1, {cfg.chunk_size}, {cfg.action_feature.shape[0]})")
    try:
        import onnxruntime as ort
    except ImportError:
        log("onnxruntime not installed: ONNX-vs-torch check SKIPPED (pip install onnxruntime, run again)")
        return None
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rng = np.random.RandomState(0)
    worst = 0.0
    for _ in range(3):
        s = torch.from_numpy(rng.randn(1, state_dim).astype(np.float32))
        ims = [torch.from_numpy(rng.rand(1, *shape).astype(np.float32)) for _ in cams]
        ref = w(s, *ims).detach().numpy()
        got = sess.run(["actions"], {"state": s.numpy(), **{n: i.numpy() for n, i in zip(names[1:], ims)}})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    log(f"ONNX CHECK {'OK' if worst < 1e-3 else 'FAIL'}: max abs diff {worst:.2e} (limit 1e-3)")
    return worst < 1e-3


def cmd_export(a):
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.policies.act.modeling_act import ACTPolicy
    policy = ACTPolicy.from_pretrained(a.checkpoint)
    meta = LeRobotDatasetMetadata(a.repo_id, root=pathlib.Path(a.dataset_root).expanduser())
    stats = {k: {f: v[f] for f in ("mean", "std")} for k, v in meta.stats.items() if "mean" in v}
    ok = export(policy, stats, a.out, a.opset, a.image_size)
    return 0 if ok in (None, True) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", default=str(HERE / "act_config.yaml"))
    t.add_argument("--dry-run", action="store_true", help="print the lerobot-train command only")
    e = sub.add_parser("export")
    e.add_argument("--checkpoint", required=True, help=".../checkpoints/last/pretrained_model")
    e.add_argument("--dataset-root", required=True)
    e.add_argument("--repo-id", default="local/lerobot-c02")
    e.add_argument("--out", default="act.onnx")
    e.add_argument("--opset", type=int, default=17)
    e.add_argument("--image-size", type=int, default=224)
    a = ap.parse_args(argv)
    return cmd_train(a) if a.cmd == "train" else cmd_export(a)


if __name__ == "__main__":
    sys.exit(main())
