#!/usr/bin/env python3
"""Open-loop evaluation of a fine-tuned GR00T checkpoint on the HELD-OUT episodes, per joint (KIT-ADR-010 am.2). Runs in the GR00T env on Brev (lines n1.6 default, n1.7: same API; n1.5: its own API, written only).

GR00T's own gr00t/eval/open_loop_eval.py (n1.7-release) logs only ONE overall MSE/MAE and writes every trajectory's plot to the same path; this script
reuses its loader / policy calls (same API, copied from that file) but reports MSE and MAE per joint and per gripper, one plot per trajectory, and a
report.json that the closed-loop gate of policy_client.py reads.

    python eval_open_loop.py --model-path /home/ubuntu/vla/ckpt/checkpoint-2000 --dataset-path <out>/heldout --split-json <out>/split.json --out-dir <dir>

Metric: at every `--action-horizon` steps the policy gets the recorded observation (cam1, cam2, joints, gripper) and predicts a chunk of absolute targets;
the chunks are laid end to end and compared with the recorded actions (next-step targets). Errors are in rad (also shown in deg) for the joints and in m for
the gripper. It is an OPEN-LOOP number: it says how well the policy copies recorded trajectories from recorded observations, nothing about drift in closed loop.
report.json: checkpoint, checkpoint_id, dataset_role ("heldout" only when --dataset-path is the split's heldout folder), episodes (source names),
overlap_with_train (must be empty), per-episode and mean metrics (mse_per_dim, rmse_deg per joint, gripper_rmse_m), created.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
JOINTS = [f"joint{i + 1}" for i in range(6)]
DIMS = JOINTS + ["gripper_m"]


def compute_metrics(gt, pred):
    """gt, pred: (T, 7) absolute actions (6 joints rad + gripper m) -> dict with per-dim mse/mae/rmse and rmse_deg of the joints"""
    gt, pred = np.asarray(gt, float), np.asarray(pred, float)
    if gt.shape != pred.shape or gt.ndim != 2 or gt.shape[1] != 7:
        raise ValueError(f"shape mismatch gt {gt.shape} pred {pred.shape}, expected (T, 7)")
    err = pred - gt
    mse = (err ** 2).mean(0)
    mae = np.abs(err).mean(0)
    return {"steps": int(len(gt)), "mse_per_dim": dict(zip(DIMS, map(float, mse))), "mae_per_dim": dict(zip(DIMS, map(float, mae))),
            "rmse_deg_per_joint": {k: float(math.degrees(math.sqrt(v))) for k, v in zip(JOINTS, mse[:6])},
            "gripper_rmse_m": float(math.sqrt(mse[6])), "mse_joints_mean": float(mse[:6].mean()), "mae_joints_mean": float(mae[:6].mean())}


def mean_report(per_episode):
    """mean over episodes of rmse_deg per joint and gripper rmse (the numbers the gate compares with its thresholds) and the worst episode"""
    out = {"rmse_deg_per_joint": {}, "gripper_rmse_m": 0.0, "worst_rmse_deg": 0.0}
    for j in JOINTS:
        out["rmse_deg_per_joint"][j] = float(np.mean([e["rmse_deg_per_joint"][j] for e in per_episode]))
    out["gripper_rmse_m"] = float(np.mean([e["gripper_rmse_m"] for e in per_episode]))
    out["worst_rmse_deg"] = float(max(v for e in per_episode for v in e["rmse_deg_per_joint"].values()))
    return out


def build_report(checkpoint, checkpoint_id, dataset_path, split, traj_ids, per_episode, action_horizon, extra=None):
    ds = pathlib.Path(dataset_path).resolve()
    held = split.get("heldout", [])
    train = set(split.get("train", []))
    names = [held[i] for i in traj_ids if i < len(held)] if ds.name == split.get("heldout_dir") else []
    if ds.name == split.get("train_dir"):
        names = [split["train"][i] for i in traj_ids if i < len(split["train"])]
    role = "heldout" if ds.name == split.get("heldout_dir") else ("train" if ds.name == split.get("train_dir") else "unknown")
    rep = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "checkpoint": str(checkpoint), "checkpoint_id": checkpoint_id,
           "dataset_path": str(ds), "dataset_role": role, "episodes": names, "overlap_with_train": sorted(train & set(names)),
           "action_horizon": action_horizon, "per_episode": per_episode, "mean": mean_report(per_episode) if per_episode else None}
    rep.update(extra or {})
    return rep


def plot_episode(gt, pred, state, path, title):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(7, 1, figsize=(9, 18), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(state[:len(gt), i], label="state", lw=0.8, alpha=0.6)
        ax.plot(gt[:, i], label="recorded action")
        ax.plot(pred[:, i], label="predicted action")
        ax.set_ylabel(DIMS[i])
    axes[0].legend(loc="best")
    axes[0].set_title(title)
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def run_policy_n15(model_path, dataset_path, traj_ids, action_horizon, steps, out_dir):
    """N1.5 part (n1.5-release API, calls copied from scripts/eval_policy.py and gr00t/utils/eval.py): Gr00tPolicy with our data config, LeRobotSingleDataset,
    get_step_data. WRITTEN ONLY: not run. Needs PYTHONPATH to hold this folder (eval_open_loop.sh does it through gpy)."""
    import torch
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.model.policy import Gr00tPolicy
    from cell04_n15_data_config import Cell04DataConfig
    cfg = Cell04DataConfig()
    policy = Gr00tPolicy(model_path=model_path, modality_config=cfg.modality_config(), modality_transform=cfg.transform(),
                         embodiment_tag=EmbodimentTag("new_embodiment"), denoising_steps=4, device="cuda" if torch.cuda.is_available() else "cpu")
    ds = LeRobotSingleDataset(dataset_path=dataset_path, modality_configs=policy.get_modality_config(), video_backend="torchcodec", video_backend_kwargs=None,
                              transforms=None, embodiment_tag=EmbodimentTag("new_embodiment"))
    keys = ["joints", "gripper"]
    ids = [i for i in (traj_ids or range(len(ds.trajectory_lengths))) if i < len(ds.trajectory_lengths)]
    per, used = [], []
    for tid in ids:
        n = min(steps or int(ds.trajectory_lengths[tid]), int(ds.trajectory_lengths[tid]))
        preds, gts, states = [], [], []
        for step in range(0, n, action_horizon):
            dp = ds.get_step_data(tid, step)
            chunk = policy.get_action(dp)
            for j in range(action_horizon):
                preds.append(np.concatenate([np.atleast_1d(chunk[f"action.{k}"][j]) for k in keys]))
                gts.append(np.concatenate([np.atleast_1d(dp[f"action.{k}"][j]) for k in keys]))
            states.append(np.concatenate([np.atleast_1d(dp[f"state.{k}"][0]) for k in keys]))
        pred, gt = np.array(preds)[:n], np.array(gts)[:n]
        state = np.repeat(np.array(states), action_horizon, axis=0)[:n]
        m = compute_metrics(gt, pred)
        m["traj_id"] = tid
        plot_episode(gt, pred, state, pathlib.Path(out_dir) / f"traj_{tid}.png", f"held-out trajectory {tid} (n1.5)")
        np.savez(pathlib.Path(out_dir) / f"traj_{tid}.npz", gt=gt, pred=pred, state=state)
        per.append(m)
        used.append(tid)
        print(f"traj {tid}: rmse deg {m['rmse_deg_per_joint']} gripper {m['gripper_rmse_m']:.4f} m", flush=True)
    return per, used


def run_policy(model_path, dataset_path, traj_ids, action_horizon, steps, out_dir, embodiment="NEW_EMBODIMENT"):
    """GR00T part: the calls of gr00t/eval/open_loop_eval.py (n1.7-release). Returns (per_episode, traj_ids_used)."""
    from copy import deepcopy
    import torch
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    tag = EmbodimentTag.resolve(embodiment) if hasattr(EmbodimentTag, "resolve") else EmbodimentTag.NEW_EMBODIMENT    # n1.6.1 has no resolve()
    policy = Gr00tPolicy(embodiment_tag=tag, model_path=model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    modality = policy.get_modality_config()
    loader = LeRobotEpisodeLoader(dataset_path=dataset_path, modality_configs=modality, video_backend="torchcodec", video_backend_kwargs=None)
    state_keys = loader.modality_configs["state"].modality_keys
    action_keys = loader.modality_configs["action"].modality_keys
    assert action_keys == ["joints", "gripper"] and state_keys == ["joints", "gripper"], (action_keys, state_keys)
    ids = [i for i in (traj_ids or range(len(loader))) if i < len(loader)]
    per, used = [], []
    for tid in ids:
        traj = loader[tid]
        n = min(steps or len(traj), len(traj))
        obs_cfg = deepcopy(loader.modality_configs)
        obs_cfg.pop("action")
        preds = []
        for step in range(0, n, action_horizon):
            dp = extract_step_data(traj, step, obs_cfg, tag)
            obs = {f"state.{k}": v for k, v in dp.states.items()}
            obs.update({f"video.{k}": np.array(v) for k, v in dp.images.items()})
            for lk in loader.modality_configs["language"].modality_keys:
                obs[lk] = dp.text
            parsed = {"video": {}, "state": {}, "language": {}}
            for mod in ("video", "state", "language"):
                for key in loader.modality_configs[mod].modality_keys:
                    arr = obs[key if mod == "language" else f"{mod}.{key}"]
                    parsed[mod][key] = [[arr]] if isinstance(arr, str) else arr[None, :]
            act, _ = policy.get_action(parsed)
            chunk = np.concatenate([np.atleast_2d(act[k][0]).reshape(len(act[k][0]), -1) for k in action_keys], axis=1)   # (H, 7)
            preds.append(chunk[:action_horizon])
        pred = np.concatenate(preds, 0)[:n]
        stack = lambda col: np.vstack([a for a in traj[col]])          # noqa: E731
        gt = np.concatenate([stack(f"action.{k}") for k in action_keys], 1)[:n]
        state = np.concatenate([stack(f"state.{k}") for k in state_keys], 1)
        m = compute_metrics(gt, pred)
        m["traj_id"] = tid
        plot_episode(gt, pred, state, pathlib.Path(out_dir) / f"traj_{tid}.png", f"held-out trajectory {tid}: rmse deg " + ", ".join(f"{v:.2f}" for v in m["rmse_deg_per_joint"].values()))
        np.savez(pathlib.Path(out_dir) / f"traj_{tid}.npz", gt=gt, pred=pred, state=state)
        per.append(m)
        used.append(tid)
        print(f"traj {tid}: rmse deg {m['rmse_deg_per_joint']} gripper {m['gripper_rmse_m']:.4f} m", flush=True)
    return per, used


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--dataset-path", required=True, help="the HELD-OUT folder of prepare_dataset.py")
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--traj-ids", type=int, nargs="*", default=None, help="default: every episode of the dataset")
    ap.add_argument("--line", choices=["n1.5", "n1.6", "n1.7"], default="n1.6", help="GR00T line of the environment this runs in")
    ap.add_argument("--action-horizon", type=int, default=16)
    ap.add_argument("--steps", type=int, default=None, help="max steps per trajectory (default: all)")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    import ckpt_id
    split = json.loads(pathlib.Path(a.split_json).read_text())
    cid = ckpt_id.checkpoint_id(a.model_path)
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fn = run_policy_n15 if a.line == "n1.5" else run_policy                 # n1.6 and n1.7 share the API (same calls in both tags)
    per, used = fn(a.model_path, a.dataset_path, a.traj_ids, a.action_horizon, a.steps, out)
    rep = build_report(a.model_path, cid, a.dataset_path, split, used, per, a.action_horizon, extra={"line": a.line})
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"report: {out / 'report.json'}  role={rep['dataset_role']} overlap_with_train={rep['overlap_with_train']}")
    if rep["dataset_role"] != "heldout" or rep["overlap_with_train"]:
        print("WARNING: this report does NOT cover held-out episodes only; the closed-loop gate will refuse it", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
