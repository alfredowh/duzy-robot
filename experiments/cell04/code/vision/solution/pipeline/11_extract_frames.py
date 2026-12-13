#!/usr/bin/env python3
"""Stage 11: episode MCAPs -> JPEG sequences per camera + state.csv (for hand labelling, C2 real frames and C1 checks).

    ~/venvs/cell/bin/python 11_extract_frames.py [--episodes DIR] [--out DIR] [--cameras cam1 cam2] [--limit N] [--force] [--dry-run]

Reads every COMPLETE episode (uploaded.json present) of --episodes (default local-only/episodes/UFactory_850_3) and writes
  <out>/<episode>/cam1/000000.jpg ...      the camera's JPEG messages, byte for byte (no re-encode), one file per message
  <out>/<episode>/cam1/index.csv           idx, stamp_s (the message's own header stamp: when it was taken)
  <out>/<episode>/state.csv                one row per /robot/state message: stamp_s, j0..jN (rad), x y z qx qy qz qw (tcp, m), mode,
                                           gripper_width_m (the latest /gripper/state width at that time, empty before the first)
  <out>/<episode>/meta.json                episode.json copy + counts
  <out>/<episode>/extract.done             written last: the episode is skipped on the next run (idempotent; --force redoes it)
Streams the MCAP (no episode is held in memory). Needs the cell venv: mcap, mcap-ros2-support (decoding with the definitions in the file).
Field names follow the organisers' read_episode.py (header.stamp, position, tcp_pose.position/orientation, mode, width, data).
Without the modules, the episodes folder or a complete episode it prints `MISSING: <what> - do <action>` and exits 2 (0 with --dry-run).
NOT verified on a real episode (no team key yet); tested on a synthetic MCAP written by the test (tests/test_extract_frames.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def default_dirs():
    lo = os.environ.get("FORGIS_LOCAL_ONLY")
    if not lo:
        import subprocess
        try:
            common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                    capture_output=True, text=True, check=True).stdout.strip()
            lo = str(pathlib.Path(common).parent / "TASK-realization" / "local-only")
        except Exception:
            lo = str(HERE.parents[3] / "local-only")
    lo = pathlib.Path(lo)
    return lo / "episodes" / "UFactory_850_3", lo / "episodes_frames"


def stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def list_episodes(root: pathlib.Path):
    """(complete, incomplete) episode folders: complete = has uploaded.json and bag/bag_0.mcap."""
    complete, incomplete = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if d.name.startswith("."):
            continue
        (complete if (d / "uploaded.json").is_file() and (d / "bag" / "bag_0.mcap").is_file() else incomplete).append(d)
    return complete, incomplete


def extract_episode(ep: pathlib.Path, out: pathlib.Path, cameras, force=False):
    """Returns a dict of counts, or None when skipped (already done)."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    dest = out / ep.name
    if (dest / "extract.done").exists() and not force:
        return None
    dest.mkdir(parents=True, exist_ok=True)
    info = json.loads((ep / "episode.json").read_text()) if (ep / "episode.json").is_file() else {}
    idx_files, idx_writers, n_frames = {}, {}, {}
    last_width = ""
    n_state = 0
    sw = None
    state_f = open(dest / "state.csv", "w", newline="")
    try:
        sw = csv.writer(state_f)
        with open(ep / "bag" / "bag_0.mcap", "rb") as f:
            for _, channel, _, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
                topic = channel.topic
                if topic == "/robot/state":
                    if n_state == 0:
                        nj = len(msg.position)
                        sw.writerow(["stamp_s"] + [f"j{i}" for i in range(nj)] + ["x", "y", "z", "qx", "qy", "qz", "qw", "mode", "gripper_width_m"])
                    p, q = msg.tcp_pose.position, msg.tcp_pose.orientation
                    sw.writerow([f"{stamp(msg):.6f}"] + [f"{v:.6f}" for v in msg.position]
                                + [f"{v:.6f}" for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)] + [int(msg.mode), last_width])
                    n_state += 1
                elif topic == "/gripper/state":
                    w = float(msg.width)
                    last_width = "" if w != w else f"{w:.6f}"  # NaN: not measurable, keep empty
                elif topic.startswith("/cameras/") and topic.endswith("/image"):
                    cam = topic.split("/")[2]
                    if cameras and cam not in cameras:
                        continue
                    if cam not in idx_files:
                        (dest / cam).mkdir(exist_ok=True)
                        idx_files[cam] = open(dest / cam / "index.csv", "w", newline="")
                        idx_writers[cam] = csv.writer(idx_files[cam])
                        idx_writers[cam].writerow(["idx", "stamp_s"])
                        n_frames[cam] = 0
                    i = n_frames[cam]
                    (dest / cam / f"{i:06d}.jpg").write_bytes(bytes(msg.data))
                    idx_writers[cam].writerow([i, f"{stamp(msg):.6f}"])
                    n_frames[cam] = i + 1
    finally:
        state_f.close()
        for fh in idx_files.values():
            fh.close()
    if n_state < 2:
        raise ValueError(f"{ep.name}: no robot state in the recording")
    counts = {"state_rows": n_state, "frames": n_frames}
    (dest / "meta.json").write_text(json.dumps({"episode": ep.name, "episode_json": info, "counts": counts}, indent=1))
    (dest / "extract.done").write_text("ok\n")
    return counts


def main(argv=None):
    d_ep, d_out = default_dirs()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", default=str(d_ep))
    ap.add_argument("--out", default=str(d_out))
    ap.add_argument("--cameras", nargs="+", default=["cam1", "cam2"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    root, out = pathlib.Path(a.episodes), pathlib.Path(a.out)
    refuse = 0 if a.dry_run else 2
    print(f"[11_extract_frames] episodes {root} -> {out} cameras {a.cameras}")
    try:
        import mcap  # noqa: F401
        import mcap_ros2  # noqa: F401
    except ImportError as e:
        print(f"MISSING: python module {e.name} - do run with ~/venvs/cell/bin/python (it has mcap and mcap-ros2-support) or pip install mcap mcap-ros2-support in that venv", file=sys.stderr)
        return refuse
    if not root.is_dir():
        print(f"MISSING: episodes folder {root} - do run stage 10_fetch_episodes.sh first (needs the team key)", file=sys.stderr)
        return refuse
    complete, incomplete = list_episodes(root)
    for d in incomplete:
        print(f"  ignored INCOMPLETE {d.name} (no uploaded.json or no bag)")
    if a.limit:
        complete = complete[: a.limit]
    if not complete:
        print(f"MISSING: a complete episode in {root} - do run stage 10_fetch_episodes.sh again once the cell has uploaded (uploaded.json is written last)", file=sys.stderr)
        return refuse
    for ep in complete:
        done = (out / ep.name / "extract.done").exists() and not a.force
        print(f"  {'skip (done)' if done else 'extract'} {ep.name}")
        if a.dry_run or done:
            continue
        c = extract_episode(ep, out, a.cameras, a.force)
        print(f"    state rows {c['state_rows']}, frames {c['frames']}")
    if a.dry_run:
        print("[11_extract_frames] dry-run: nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
