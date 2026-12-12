import argparse
import json
import sys
from pathlib import Path

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

FREEDRIVE = 3


def taken(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def nearest(stamps: np.ndarray, times: np.ndarray) -> np.ndarray:
    after = np.clip(np.searchsorted(stamps, times), 1, len(stamps) - 1) if len(stamps) > 1 else np.zeros(len(times), int)
    before = np.maximum(after - 1, 0)
    return np.where(times - stamps[before] <= stamps[after] - times, before, after)


def read(episode, fps: float | None = None) -> dict:
    episode = Path(episode)
    info = json.loads((episode / "episode.json").read_text())
    state_t, joints, poses, modes = [], [], [], []
    grip_t, widths = [], []
    seen: dict[str, list[tuple[float, bytes]]] = {}
    targets = {"/robot/servo_applied": 0, "/jog/target": 0}
    with open(episode / "bag" / "bag_0.mcap", "rb") as f:
        for _, channel, _, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            topic = channel.topic
            if topic == "/robot/state":
                p, q = msg.tcp_pose.position, msg.tcp_pose.orientation
                state_t.append(taken(msg))
                joints.append(list(msg.position))
                poses.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
                modes.append(msg.mode)
            elif topic == "/gripper/state":
                grip_t.append(taken(msg))
                widths.append(msg.width)
            elif topic.startswith("/cameras/") and topic.endswith("/image"):
                seen.setdefault(topic.split("/")[2], []).append((taken(msg), bytes(msg.data)))
            elif topic in targets:
                targets[topic] += 1
    if len(state_t) < 2:
        raise ValueError(f"{episode.name}: no robot state in the recording")
    order = np.argsort(state_t)
    state_t, joints, poses = np.array(state_t)[order], np.array(joints)[order], np.array(poses)[order]
    modes = np.array(modes)[order]
    cameras = {name: sorted(frames, key=lambda frame: frame[0]) for name, frames in sorted(seen.items())}

    if fps is None:
        fps = min((camera["fps"] for camera in info.get("cameras") or []), default=15.0)
    starts = [state_t[0], *(frames[0][0] for frames in cameras.values())]
    ends = [state_t[-1], *(frames[-1][0] for frames in cameras.values())]
    start, end = max(starts), min(ends)
    count = int((end - start) * fps) + 1
    if count < 2:
        raise ValueError(f"{episode.name}: less than two steps where the robot and every camera are there")
    times = start + np.arange(count) / fps

    at = nearest(state_t, times)
    joints_at = np.column_stack([np.interp(times, state_t, joints[:, j]) for j in range(joints.shape[1])])
    position_at = np.column_stack([np.interp(times, state_t, poses[:, axis]) for axis in range(3)])
    pose_at = np.hstack([position_at, poses[at, 3:]])

    width_at = closed_at = None
    if grip_t:
        order = np.argsort(grip_t)
        grip_t, widths = np.array(grip_t)[order], np.array(widths, float)[order]
        known = np.where(np.isfinite(widths), np.arange(len(widths)), -1)
        held = np.maximum.accumulate(known)
        widths = np.where(held >= 0, widths[np.maximum(held, 0)], np.nan)
        width_at = widths[nearest(grip_t, times)]
        gripper = info.get("gripper") or {}
        opened, closed = gripper.get("open_width_m"), gripper.get("closed_width_m")
        if opened is not None and closed is not None and opened != closed:
            closed_at = np.clip((opened - width_at) / (opened - closed), 0.0, 1.0)

    frames, off = {}, {}
    for name, recorded in cameras.items():
        stamps = np.array([stamp for stamp, _ in recorded])
        index = nearest(stamps, times[:-1])
        frames[name] = [recorded[i][1] for i in index]
        off[name] = float(np.max(np.abs(stamps[index] - times[:-1])))

    action = joints_at[1:] if closed_at is None else np.column_stack([joints_at[1:], closed_at[1:]])
    return {
        "info": info,
        "fps": fps,
        "skipped": float(start - min(starts)),
        "t": times[:-1] - start,
        "joints": joints_at[:-1],
        "tcp_pose": pose_at[:-1],
        "gripper_width": None if width_at is None else width_at[:-1],
        "gripper": None if closed_at is None else closed_at[:-1],
        "action": action,
        "frames": frames,
        "frame_off": off,
        "freedrive": float(np.mean(modes[at[:-1]] == FREEDRIVE)),
        "servo_targets": targets["/robot/servo_applied"],
        "jog_targets": targets["/jog/target"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "One downloaded episode as arrays, step by step at the"
            " cameras' rate: where your training dataset starts"
        )
    )
    parser.add_argument("episode", help="the episode's folder, as downloaded (episode.json and bag/ in it)")
    parser.add_argument("--fps", type=float, help="steps a second (the cameras' own rate unless given)")
    parser.add_argument("--save", metavar="FOLDER", help="write the arrays (steps.npz) and each camera's frames there")
    args = parser.parse_args(argv)
    try:
        steps = read(args.episode, args.fps)
    except (OSError, ValueError) as e:
        print(f"not read: {e}")
        return 1

    info, count = steps["info"], len(steps["t"])
    robot = info.get("robot") or {}
    gripper = (info.get("gripper") or {}).get("model") or "no gripper"
    print(f'{info.get("episode")}: "{info.get("task")}" ({robot.get("robot")}, {gripper}), outcome: {info.get("outcome") or "none given"}')
    print(
        f"{count} steps at {steps['fps']:g} a second ({count / steps['fps']:.1f} s), "
        f"after {steps['skipped']:.1f} s of the recording without a camera or the robot"
    )
    print(f"  joints    {steps['joints'].shape}  rad: {', '.join(robot.get('joint_names') or [])}")
    print(f"  tcp_pose  {steps['tcp_pose'].shape}  x, y, z (m), qx, qy, qz, qw")
    if steps["gripper_width"] is None:
        print("  gripper   none in the recording")
    elif steps["gripper"] is None:
        print(f"  gripper_width {steps['gripper_width'].shape}  m (the episode doesn't say its open and closed widths)")
    else:
        print(f"  gripper   {steps['gripper'].shape}  0 open .. 1 closed (gripper_width: m)")
    print(f"  action    {steps['action'].shape}  the next step's joints" + ("" if steps["gripper"] is None else " and gripper"))
    for name, frames in steps["frames"].items():
        print(f"  {name:9s} {len(frames)} JPEGs, each within {steps['frame_off'][name] * 1000:.0f} ms of its step")
    moved = np.degrees(np.max(np.ptp(steps["joints"], axis=0)))
    how = [f"in freedrive (guided by hand) for {steps['freedrive']:.0%} of it"]
    how += [f"{steps['servo_targets']} servo targets"] if steps["servo_targets"] else []
    how += [f"{steps['jog_targets']} gamepad targets"] if steps["jog_targets"] else []
    print(f"the arm: its furthest joint moved {moved:.1f} deg; {', '.join(how)}")

    if args.save:
        folder = Path(args.save)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {k: steps[k] for k in ("t", "joints", "tcp_pose", "gripper_width", "gripper", "action") if steps[k] is not None}
        np.savez(folder / "steps.npz", **arrays)
        for name, frames in steps["frames"].items():
            (folder / name).mkdir(exist_ok=True)
            for k, jpeg in enumerate(frames):
                (folder / name / f"{k:06d}.jpg").write_bytes(jpeg)
        print(f"saved: {folder / 'steps.npz'} ({', '.join(arrays)}) and {len(steps['frames'])} folder(s) of frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
