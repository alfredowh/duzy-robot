#!/usr/bin/env python3
"""Organisers' episodes (gs://hackathon-nvidia/UFactory_850_3/, fetch_episodes.sh) -> LeRobot dataset for ACT (KIT-ADR-010, C3).

Two steps, because the two halves need different packages:
  extract   needs `mcap mcap-ros2-support numpy opencv` (the cell venv ~/venvs/cell): reads every complete episode with the organisers'
            code/cell/examples/read_episode.py (one step per camera frame, joints, gripper width, action = next joints) and writes a
            DOCUMENTED INTERMEDIATE (below) under --out. Filters: outcome (default success only), score, required cameras.
  lerobot   needs `lerobot` (Apache-2.0; ~/venvs/hack has 0.7.1, Brev: pip install lerobot): intermediate -> LeRobotDataset (v3 layout,
            written with LeRobotDataset.create / add_frame / save_episode / finalize).
  all       both, when one environment has everything.
    python episodes_to_lerobot.py extract --episodes local-only/episodes/UFactory_850_3 --out local-only/datasets/c02-intermediate
    python episodes_to_lerobot.py lerobot --intermediate local-only/datasets/c02-intermediate --out local-only/datasets/lerobot-c02

INTERMEDIATE (the stated, stable format; the LeRobot step is the only part that depends on the lerobot version):
  <out>/index.json                       list of kept episodes + the filters used + skipped episodes with the reason
  <out>/<episode>/meta.json              episode, task (raw), task_norm, outcome, score, fps, joint_names, n_steps, cameras, source (episode.json)
  <out>/<episode>/steps.npz              t (N,) s, joints (N,6) rad, tcp_pose (N,7), width (N,) m, action (N,7): next joints (rad) + next gripper width (m)
  <out>/<episode>/<camera>/000000.jpg    N frames per camera, resized to --size x --size (default 224, squeezed, the whole frame: ACT sees the gripper)
LeRobot features: observation.images.cam1 / cam2 (video or image, H W 3), observation.state (7: 6 joints rad + gripper width m), action (7: the next
step's joints + next gripper width = the targets policy_loop.py sends), task = the episode's record_start task with a trailing ", run N" removed
(so all runs of one program share one task string). The last step of an episode repeats its last action (read_episode already drops the final frame).
Not verified against real episodes (none downloadable without the team key): the converter is tested with a fake reader and a synthetic LeRobot write.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
READ_EPISODE = TASK / "code" / "cell" / "examples"
DEFAULT_CAMERAS = ("cam1", "cam2")
TASK_RUN_SUFFIX = re.compile(r",?\s*run\s+\d+\s*$", re.I)


def norm_task(task):
    return TASK_RUN_SUFFIX.sub("", task or "").strip() or "c02 cable insertion"


def want(info, outcomes, min_score):
    """(keep, reason). outcomes: set of 'success' / 'failure' / 'null' or {'any'}"""
    oc = info.get("outcome")
    key = oc if oc in ("success", "failure") else "null"
    if "any" not in outcomes and key not in outcomes:
        return False, f"outcome {oc!r} not in {sorted(outcomes)}"
    sc = info.get("score")
    if min_score is not None and (sc is None or sc < min_score):
        return False, f"score {sc!r} < {min_score}"
    return True, ""


def default_reader(episode_dir):
    sys.path.insert(0, str(READ_EPISODE))
    import read_episode  # needs mcap, mcap-ros2-support
    return read_episode.read(episode_dir)


def resize_jpeg(data, size, quality=95):
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("undecodable frame")
    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def build_action(steps):
    """(N,7): next joints (read_episode's action[:, :6]) + the next gripper width (m); the last step repeats its width"""
    n = len(steps["t"])
    joints_next = np.asarray(steps["action"], float)[:, :steps["joints"].shape[1]]
    w = steps.get("gripper_width")
    w = np.zeros(n) if w is None else np.asarray(w, float)
    w_next = np.concatenate([w[1:], w[-1:]])
    return np.column_stack([joints_next, w_next]).astype(np.float32), w.astype(np.float32)


def extract(episodes_dir, out, outcomes=("success",), min_score=None, cameras=DEFAULT_CAMERAS, size=224, reader=default_reader, log=print, limit=None):
    episodes_dir, out = pathlib.Path(episodes_dir), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kept, skipped = [], []
    for d in sorted(p for p in episodes_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if not (d / "uploaded.json").is_file():
            skipped.append({"episode": d.name, "reason": "no uploaded.json (incomplete)"})
            continue
        try:
            info = json.loads((d / "episode.json").read_text())
        except (OSError, ValueError) as e:
            skipped.append({"episode": d.name, "reason": f"episode.json: {e}"})
            continue
        ok, why = want(info, set(outcomes), min_score)
        if not ok:
            skipped.append({"episode": d.name, "reason": why})
            continue
        if limit and len(kept) >= limit:
            break
        try:
            st = reader(d)
        except Exception as e:
            skipped.append({"episode": d.name, "reason": f"read failed: {type(e).__name__}: {e}"})
            continue
        missing = [c for c in cameras if c not in st["frames"]]
        if missing:
            skipped.append({"episode": d.name, "reason": f"camera(s) {missing} not in the recording (has {sorted(st['frames'])})"})
            continue
        action, width = build_action(st)
        e = out / d.name
        e.mkdir(exist_ok=True)
        for c in cameras:
            (e / c).mkdir(exist_ok=True)
            for k, jpg in enumerate(st["frames"][c]):
                (e / c / f"{k:06d}.jpg").write_bytes(resize_jpeg(jpg, size))
        np.savez(e / "steps.npz", t=np.asarray(st["t"], np.float64), joints=np.asarray(st["joints"], np.float32), tcp_pose=np.asarray(st["tcp_pose"], np.float32),
                 width=width, action=action)
        meta = {"episode": d.name, "task": info.get("task"), "task_norm": norm_task(info.get("task")), "outcome": info.get("outcome"), "score": info.get("score"),
                "fps": float(st["fps"]), "joint_names": (info.get("robot") or {}).get("joint_names"), "n_steps": int(len(st["t"])),
                "cameras": list(cameras), "size": size, "freedrive_share": st.get("freedrive"), "source": info}
        (e / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
        kept.append({"episode": d.name, "n_steps": meta["n_steps"], "outcome": meta["outcome"], "task_norm": meta["task_norm"]})
        log(f"kept {d.name}: {meta['n_steps']} steps at {meta['fps']:g} Hz, outcome {meta['outcome']}, task {meta['task_norm']!r}")
    for s in skipped:
        log(f"skipped {s['episode']}: {s['reason']}")
    (out / "index.json").write_text(json.dumps({"kept": kept, "skipped": skipped, "filters": {"outcomes": list(outcomes), "min_score": min_score, "cameras": list(cameras), "size": size}}, indent=1) + "\n")
    log(f"{len(kept)} episode(s) kept, {len(skipped)} skipped -> {out}")
    return kept, skipped


def features(size, joints, use_videos, cams=DEFAULT_CAMERAS):
    img = {"dtype": "video" if use_videos else "image", "shape": (size, size, 3), "names": ["height", "width", "channels"]}
    names = [f"joint{i + 1}" for i in range(joints)] + ["gripper_width_m"]
    return {**{f"observation.images.{c}": dict(img) for c in cams},
            "observation.state": {"dtype": "float32", "shape": (joints + 1,), "names": names},
            "action": {"dtype": "float32", "shape": (joints + 1,), "names": names}}


def to_lerobot(intermediate, out, repo_id="local/lerobot-c02", use_videos=True, log=print, cams=DEFAULT_CAMERAS):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import cv2
    inter, out = pathlib.Path(intermediate), pathlib.Path(out)
    idx = json.loads((inter / "index.json").read_text())
    if not idx["kept"]:
        raise SystemExit("no episodes in the intermediate")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty: choose another --out (nothing is deleted here)")
    first = json.loads((inter / idx["kept"][0]["episode"] / "meta.json").read_text())
    size = first["size"]
    z = np.load(inter / idx["kept"][0]["episode"] / "steps.npz")
    ds = LeRobotDataset.create(repo_id=repo_id, fps=int(round(first["fps"])), features=features(size, z["joints"].shape[1], use_videos, cams), root=out,
                               robot_type="ufactory_850", use_videos=use_videos)
    for e in idx["kept"]:
        meta = json.loads((inter / e["episode"] / "meta.json").read_text())
        z = np.load(inter / e["episode"] / "steps.npz")
        n = meta["n_steps"]
        for k in range(n):
            fr = {"task": meta["task_norm"], "observation.state": np.concatenate([z["joints"][k], z["width"][k:k + 1]]).astype(np.float32),
                  "action": z["action"][k].astype(np.float32)}
            for c in cams:
                fr[f"observation.images.{c}"] = cv2.cvtColor(cv2.imread(str(inter / e["episode"] / c / f"{k:06d}.jpg")), cv2.COLOR_BGR2RGB)
            ds.add_frame(fr)
        ds.save_episode()
        log(f"episode {e['episode']}: {n} frames")
    ds.finalize()
    log(f"LeRobot dataset {repo_id} at {out}: {len(idx['kept'])} episode(s)")
    return ds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "all"):
        p = sub.add_parser(name)
        p.add_argument("--episodes", required=True)
        p.add_argument("--outcomes", nargs="+", default=["success"], help="success failure null any (default: success only)")
        p.add_argument("--min-score", type=float, default=None)
        p.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS))
        p.add_argument("--size", type=int, default=224)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--out", required=True, help="intermediate folder (extract) / intermediate folder, the LeRobot dataset goes to --lerobot-out (all)")
        if name == "all":
            p.add_argument("--lerobot-out", required=True)
    p = sub.add_parser("lerobot")
    p.add_argument("--intermediate", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repo-id", default="local/lerobot-c02")
    p.add_argument("--cams", nargs="+", default=list(DEFAULT_CAMERAS), help="cameras in the dataset; cam2 only = the deployment input (Jetson)")
    p.add_argument("--images", action="store_true", help="store frames as images, not mp4 videos (no ffmpeg/pyav needed)")
    a = ap.parse_args(argv)
    if a.cmd in ("extract", "all"):
        kept, _ = extract(a.episodes, a.out, a.outcomes, a.min_score, a.cameras, a.size, limit=a.limit)
        if not kept:
            print("nothing kept (see the skipped reasons above)")
            return 1
        if a.cmd == "all":
            to_lerobot(a.out, a.lerobot_out)
    else:
        to_lerobot(a.intermediate, a.out, a.repo_id, not a.images, cams=tuple(a.cams))
    return 0


if __name__ == "__main__":
    sys.exit(main())
