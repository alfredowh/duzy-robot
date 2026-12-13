#!/usr/bin/env python3
"""Cell 04 episodes -> GR00T N1.7 dataset (LeRobot v2.1 + meta/modality.json), a train folder and a held-out folder (KIT-ADR-010 am.2).

INPUT is the documented INTERMEDIATE of act/episodes_to_lerobot.py (`extract` step: index.json, <episode>/meta.json, steps.npz, <camera>/NNNNNN.jpg),
NOT the stage-20 LeRobot output: stage 20 writes LeRobot v3 (cam2 only by default, images instead of mp4), and GR00T needs v2.1 with mp4 videos for
BOTH cameras. (Alternative route, not used here: GR00T's scripts/lerobot_conversion/convert_v3_to_v2.py on the stage-20 dataset, which then still
needs mp4 videos and a hand-copied modality.json.) The intermediate keeps one JPEG per step and camera, so the step count of the videos equals the rows.

    ~/venvs/cell/bin/python code/vision/act/episodes_to_lerobot.py extract --episodes <episodes> --out <inter> --cameras cam1 cam2 [--size 224]
    ~/venvs/cell/bin/python code/vision/vla/prepare_dataset.py --intermediate <inter> --out local-only/datasets/gr00t-c02 [--holdout 2]

OUTPUT   <out>/train/      GR00T-LeRobot dataset the fine-tune trains on
         <out>/heldout/    same layout, episodes the training NEVER sees (open-loop eval, closed-loop gate)
         <out>/split.json  which source episodes went where (the eval report and the gate read it)
each dataset:  meta/{info.json, episodes.jsonl, tasks.jsonl, modality.json, source_episodes.json}
               data/chunk-000/episode_NNNNNN.parquet   observation.state (7: 6 joints rad + gripper width m), action (7: next joints + next width, absolute),
                                                       timestamp (= frame_index / fps exactly), frame_index, episode_index, index, task_index, next.done
               videos/chunk-000/observation.images.cam1|cam2/episode_NNNNNN.mp4   H.264 yuv420p (ffmpeg from the JPEGs; torchcodec-decodable)
meta/stats.json and meta/relative_stats.json are NOT written here: finetune.sh runs GR00T's own gr00t/data/stats.py on the Brev instance.

Validation: validate_dataset() is a schema check (no GR00T needed); `--validate-gr00t` additionally loads every episode with GR00T's
LeRobotEpisodeLoader when `gr00t` imports (on the Brev instance, after stats.py), otherwise it says so and keeps the schema check only.

Needs numpy, pandas, pyarrow and the ffmpeg binary (libx264); ~/venvs/cell has the Python parts. Nothing is deleted; --out must be empty or absent.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ACTION_HORIZON = 16                       # keep equal to cell04_gr00t_config.py
CAMERAS = ("cam1", "cam2")
N_JOINTS = 6
STATE_DIM = N_JOINTS + 1
CHUNK = 1000
CODEBASE = "v2.1"
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
MIN_STEPS = 2 * ACTION_HORIZON           # the loader trims the last action_horizon steps of an episode
STATE_NAMES = [f"joint{i + 1}" for i in range(N_JOINTS)] + ["gripper_width_m"]


class DatasetError(Exception):
    pass


def modality_json():
    return json.loads((HERE / "modality.json").read_text())


# ---------------------------------------------------------------- reading the intermediate
def read_intermediate(inter, cameras=CAMERAS):
    inter = pathlib.Path(inter)
    idx = json.loads((inter / "index.json").read_text())
    eps = []
    for k in idx["kept"]:
        d = inter / k["episode"]
        meta = json.loads((d / "meta.json").read_text())
        z = np.load(d / "steps.npz")
        n = int(meta["n_steps"])
        state = np.column_stack([z["joints"], z["width"]]).astype(np.float32)
        action = np.asarray(z["action"], np.float32)
        if state.shape != (n, STATE_DIM) or action.shape != (n, STATE_DIM):
            raise DatasetError(f"{k['episode']}: steps.npz shapes state {state.shape} action {action.shape}, expected ({n}, {STATE_DIM})")
        for c in cameras:
            have = len(list((d / c).glob("*.jpg")))
            if have != n:
                raise DatasetError(f"{k['episode']}: camera {c} has {have} frames for {n} steps")
        eps.append({"name": k["episode"], "dir": d, "meta": meta, "state": state, "action": action, "n": n,
                    "task": meta.get("task_norm") or meta.get("task") or "c02 cable insertion", "fps": float(meta["fps"])})
    return idx, eps


def pick_holdout(n_eps, n_holdout):
    """evenly spaced episode positions (deterministic): 10 episodes, 2 held out -> positions 2 and 7"""
    if n_holdout <= 0:
        return []
    if n_holdout >= n_eps:
        raise DatasetError(f"cannot hold out {n_holdout} of {n_eps} episodes: nothing would be left to train on")
    return sorted({int((j + 0.5) * n_eps / n_holdout) for j in range(n_holdout)})


# ---------------------------------------------------------------- writing
def encode_video(frames_dir, out_mp4, fps, ffmpeg="ffmpeg"):
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-i", str(frames_dir / "%06d.jpg"),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast", str(out_mp4)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out_mp4.is_file():
        raise DatasetError(f"ffmpeg failed for {frames_dir}: {r.stderr.strip()[:400]}")


def write_dataset(root, eps, fps, cameras=CAMERAS, encode=encode_video, robot_type="ufactory_850"):
    """eps: list of episode dicts of read_intermediate; renumbered 0.. inside this dataset"""
    import pandas as pd
    root = pathlib.Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    tasks = []
    for e in eps:
        if e["task"] not in tasks:
            tasks.append(e["task"])
    rows_total, ep_lines, sources, size = 0, [], [], None
    for ei, e in enumerate(eps):
        n = e["n"]
        ti = tasks.index(e["task"])
        df = pd.DataFrame({
            "observation.state": list(e["state"]),
            "action": list(e["action"]),
            "timestamp": (np.arange(n) / fps).astype(np.float32),
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.full(n, ei, dtype=np.int64),
            "index": np.arange(rows_total, rows_total + n, dtype=np.int64),
            "task_index": np.full(n, ti, dtype=np.int64),
            "next.done": np.arange(n) == n - 1,
        })
        p = root / DATA_PATH.format(episode_chunk=ei // CHUNK, episode_index=ei)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        for c in cameras:
            encode(e["dir"] / c, root / VIDEO_PATH.format(episode_chunk=ei // CHUNK, video_key=f"observation.images.{c}", episode_index=ei), fps)
        size = size or e["meta"].get("size")
        ep_lines.append({"episode_index": ei, "tasks": [e["task"]], "length": n})
        sources.append({"episode_index": ei, "source_episode": e["name"], "outcome": e["meta"].get("outcome"), "score": e["meta"].get("score")})
        rows_total += n
    size = int(size or 224)
    img = {"dtype": "video", "shape": [size, size, 3], "names": ["height", "width", "channels"],
           "info": {"video.height": size, "video.width": size, "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                    "video.fps": fps, "video.channels": 3, "has_audio": False}}
    vec = {"dtype": "float32", "shape": [STATE_DIM], "names": STATE_NAMES}
    info = {"codebase_version": CODEBASE, "robot_type": robot_type, "total_episodes": len(eps), "total_frames": rows_total, "total_tasks": len(tasks),
            "total_videos": len(eps) * len(cameras), "total_chunks": 1 + (len(eps) - 1) // CHUNK, "chunks_size": CHUNK, "fps": fps,
            "splits": {"train": f"0:{len(eps)}"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH,
            "features": {**{f"observation.images.{c}": json.loads(json.dumps(img)) for c in cameras},
                         "observation.state": vec, "action": dict(vec),
                         "timestamp": {"dtype": "float32", "shape": [1], "names": None}, "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                         "episode_index": {"dtype": "int64", "shape": [1], "names": None}, "index": {"dtype": "int64", "shape": [1], "names": None},
                         "task_index": {"dtype": "int64", "shape": [1], "names": None}, "next.done": {"dtype": "bool", "shape": [1], "names": None}}}
    m = root / "meta"
    (m / "info.json").write_text(json.dumps(info, indent=4) + "\n")
    (m / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ep_lines))
    (m / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n" for i, t in enumerate(tasks)))
    (m / "modality.json").write_text(json.dumps(modality_json(), indent=4) + "\n")
    (m / "source_episodes.json").write_text(json.dumps(sources, indent=1) + "\n")
    return info


# ---------------------------------------------------------------- validation (schema check, no GR00T)
def validate_dataset(root, cameras=CAMERAS, check_video_frames=True):
    """list of problems (empty = ok). Checks what GR00T's LeRobotEpisodeLoader reads: info.json keys, modality.json slices against the state/action
    width, tasks and episodes, parquet columns, dtypes and lengths, timestamp = frame_index / fps, one mp4 per camera and episode (frame count via ffprobe)."""
    import pandas as pd
    root = pathlib.Path(root)
    bad = []
    m = root / "meta"
    for f in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json"):
        if not (m / f).is_file():
            bad.append(f"meta/{f} missing")
    if bad:
        return bad
    info = json.loads((m / "info.json").read_text())
    mod = json.loads((m / "modality.json").read_text())
    eps = [json.loads(line) for line in (m / "episodes.jsonl").read_text().splitlines() if line.strip()]
    tasks = {json.loads(line)["task_index"]: json.loads(line)["task"] for line in (m / "tasks.jsonl").read_text().splitlines() if line.strip()}
    for k in ("codebase_version", "data_path", "video_path", "chunks_size", "fps", "features", "total_episodes", "total_frames"):
        if k not in info:
            bad.append(f"info.json lacks {k}")
    if bad:
        return bad
    if info["codebase_version"] != CODEBASE:
        bad.append(f"codebase_version {info['codebase_version']!r}, GR00T N1.7 reads v2.x (this tool writes {CODEBASE})")
    for kind in ("state", "action"):
        end = 0
        for key, sl in mod.get(kind, {}).items():
            if not (0 <= sl["start"] < sl["end"]):
                bad.append(f"modality.json {kind}.{key}: bad slice {sl}")
            end = max(end, sl["end"])
        feat = "observation.state" if kind == "state" else "action"
        want = info["features"].get(feat, {}).get("shape", [None])[0]
        if want != end:
            bad.append(f"modality.json {kind} slices end at {end}, features[{feat}].shape is {want}")
    for c in cameras:
        vk = mod.get("video", {}).get(c, {}).get("original_key")
        if vk is None:
            bad.append(f"modality.json video.{c} missing")
        elif vk not in info["features"]:
            bad.append(f"video original_key {vk!r} is not in info.json features (the loader asserts it)")
    for k, v in mod.get("annotation", {}).items():
        ok = v.get("original_key", k)
        if ok != "task_index":
            bad.append(f"annotation {k}: original_key {ok!r}, this tool writes task_index")
    if info["total_episodes"] != len(eps):
        bad.append(f"total_episodes {info['total_episodes']} != {len(eps)} lines of episodes.jsonl")
    fps, total = float(info["fps"]), 0
    for e in eps:
        ei, n = e["episode_index"], e["length"]
        if n < MIN_STEPS:
            bad.append(f"episode {ei}: {n} steps, fewer than {MIN_STEPS} (twice the action horizon): the loader would trim it away")
        p = root / info["data_path"].format(episode_chunk=ei // info["chunks_size"], episode_index=ei)
        if not p.is_file():
            bad.append(f"episode {ei}: {p.relative_to(root)} missing")
            continue
        df = pd.read_parquet(p)
        for col in ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"):
            if col not in df.columns:
                bad.append(f"episode {ei}: column {col} missing")
        if bad and any(b.startswith(f"episode {ei}: column") for b in bad):
            continue
        if len(df) != n:
            bad.append(f"episode {ei}: {len(df)} rows, episodes.jsonl says {n}")
        for col in ("observation.state", "action"):
            a = np.stack(df[col].to_numpy())
            if a.shape[1] != STATE_DIM or a.dtype != np.float32:
                bad.append(f"episode {ei}: {col} is {a.dtype} {a.shape}, expected float32 (n, {STATE_DIM})")
            if not np.isfinite(a).all():
                bad.append(f"episode {ei}: {col} has non-finite values")
        if not np.allclose(df["timestamp"].to_numpy(), df["frame_index"].to_numpy() / fps, atol=1e-4):
            bad.append(f"episode {ei}: timestamp is not frame_index / fps")
        if (df["episode_index"] != ei).any():
            bad.append(f"episode {ei}: episode_index column differs")
        if int(df["index"].iloc[0]) != total or not (np.diff(df["index"].to_numpy()) == 1).all():
            bad.append(f"episode {ei}: global index is not contiguous from {total}")
        if (~df["task_index"].isin(list(tasks))).any():
            bad.append(f"episode {ei}: task_index not in tasks.jsonl")
        total += n
        for c in cameras:
            v = root / info["video_path"].format(episode_chunk=ei // info["chunks_size"], video_key=f"observation.images.{c}", episode_index=ei)
            if not v.is_file() or v.stat().st_size == 0:
                bad.append(f"episode {ei}: video {v.relative_to(root)} missing or empty")
            elif check_video_frames and shutil.which("ffprobe"):
                r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames,codec_name,pix_fmt",
                                    "-of", "json", str(v)], capture_output=True, text=True)
                try:
                    st = json.loads(r.stdout)["streams"][0]
                except (ValueError, KeyError, IndexError):
                    bad.append(f"episode {ei}: ffprobe cannot read {v.name}")
                    continue
                if int(st["nb_read_frames"]) != n:
                    bad.append(f"episode {ei}: {v.name} has {st['nb_read_frames']} frames, {n} rows")
                if st.get("codec_name") != "h264" or st.get("pix_fmt") != "yuv420p":
                    bad.append(f"episode {ei}: {v.name} is {st.get('codec_name')} {st.get('pix_fmt')}, expected h264 yuv420p")
    if total != info["total_frames"]:
        bad.append(f"total_frames {info['total_frames']} != {total} rows")
    return bad


def validate_with_gr00t(root, config_path=HERE / "cell04_gr00t_config.py"):
    """(status, detail): 'ok' | 'skipped' (gr00t not importable) | 'failed'. Needs meta/stats.json (gr00t/data/stats.py)."""
    try:
        import importlib.util
        sys.path.insert(0, str(config_path.parent))
        import importlib
        importlib.import_module(config_path.stem)                                    # registers NEW_EMBODIMENT
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
        from gr00t.data.embodiment_tags import EmbodimentTag
    except Exception as e:  # noqa: BLE001 - any import problem means "cannot check here"
        return "skipped", f"gr00t not importable here ({type(e).__name__}: {e}); schema check only"
    try:
        cfg = MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value]
        loader = LeRobotEpisodeLoader(dataset_path=root, modality_configs=cfg, video_backend="torchcodec")
        for i in range(len(loader)):
            df = loader[i]
            if len(df) == 0:
                return "failed", f"episode {i} loads empty"
        return "ok", f"{len(loader)} episode(s) loaded by LeRobotEpisodeLoader"
    except Exception as e:  # noqa: BLE001
        return "failed", f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------- main
def prepare(intermediate, out, holdout=None, cameras=CAMERAS, encode=encode_video, log=print):
    out = pathlib.Path(out)
    if out.exists() and any(out.iterdir()):
        raise DatasetError(f"{out} exists and is not empty: choose another --out (nothing is deleted here)")
    idx, eps = read_intermediate(intermediate, cameras)
    short = [e["name"] for e in eps if e["n"] < MIN_STEPS]
    if short:
        log(f"dropped (fewer than {MIN_STEPS} steps): {short}")
        eps = [e for e in eps if e["n"] >= MIN_STEPS]
    if len(eps) < 2:
        raise DatasetError(f"{len(eps)} usable episode(s): need at least 2 (one to train, one held out)")
    fpss = sorted({round(e["fps"], 3) for e in eps})
    fps = float(round(float(np.median([e["fps"] for e in eps]))))
    if len(fpss) > 1:
        log(f"WARNING: episodes have different rates {fpss}; the dataset is written at {fps:g} Hz (video and timestamps), rows are not resampled")
    if holdout is None:
        holdout = max(1, round(0.2 * len(eps)))
    held_pos = set(pick_holdout(len(eps), holdout))
    train = [e for i, e in enumerate(eps) if i not in held_pos]
    held = [e for i, e in enumerate(eps) if i in held_pos]
    out.mkdir(parents=True, exist_ok=True)
    info_t = write_dataset(out / "train", train, fps, cameras, encode)
    info_h = write_dataset(out / "heldout", held, fps, cameras, encode)
    split = {"train_dir": "train", "heldout_dir": "heldout", "fps": fps, "action_horizon": ACTION_HORIZON,
             "train": [e["name"] for e in train], "heldout": [e["name"] for e in held],
             "tasks": sorted({e["task"] for e in eps}), "source_filters": idx.get("filters")}
    (out / "split.json").write_text(json.dumps(split, indent=1) + "\n")
    log(f"train: {len(train)} episode(s), {info_t['total_frames']} frames; heldout: {len(held)} episode(s), {info_h['total_frames']} frames; {fps:g} Hz -> {out}")
    return split


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--intermediate", required=True, help="folder written by act/episodes_to_lerobot.py extract (index.json, <episode>/..., --cameras cam1 cam2)")
    ap.add_argument("--out", required=True, help="empty or new folder; gets train/, heldout/, split.json")
    ap.add_argument("--holdout", type=int, default=None, help="episodes kept out of training for the open-loop eval (default: 20%%, at least 1)")
    ap.add_argument("--validate-gr00t", action="store_true", help="also load every episode with GR00T's LeRobotEpisodeLoader (needs gr00t and meta/stats.json)")
    ap.add_argument("--validate-only", metavar="DATASET", help="only validate an existing dataset folder (train or heldout)")
    a = ap.parse_args(argv)
    if a.validate_only:
        bad = validate_dataset(a.validate_only)
        print("\n".join(bad) if bad else "schema check OK")
        return 1 if bad else 0
    try:
        split = prepare(a.intermediate, a.out, a.holdout)
    except (DatasetError, OSError, KeyError) as e:
        print(f"prepare_dataset: {e}", file=sys.stderr)
        return 2
    rc = 0
    for part in ("train", "heldout"):
        bad = validate_dataset(pathlib.Path(a.out) / part)
        print(f"{part}: " + ("schema check OK" if not bad else "PROBLEMS:\n  " + "\n  ".join(bad)))
        rc = rc or (1 if bad else 0)
        if a.validate_gr00t:
            st, detail = validate_with_gr00t(pathlib.Path(a.out) / part)
            print(f"{part}: gr00t loader {st}: {detail}")
            rc = rc or (1 if st == "failed" else 0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
