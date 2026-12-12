"""Is your cell ready? What it has and whether each part answers, from your laptop: it moves nothing
(https://cell-api.readthedocs.io).

    python check_cell.py --host <the cell's address> --token <your team's token>
    python check_cell.py --host 10.0.0.20 --token ... --cameras cam1 cam2 cam3 --save

One line per part: the robot and its mode, the commands it takes, the gripper, each camera (--save keeps its image as
<camera>.jpg, to see what it sees), the recording, jogging. A part that isn't ready says what to do, or what to tell the
organisers. Run it first, and again whenever something stops answering.
"""

import argparse
import statistics
import sys
import time

from cell_api import PORT, Cell, CellError, Unreachable

# a mode that isn't "ready": what to do
ADVICE = {
    "disabled": "cell.enable() powers the arm and releases its brakes",
    "protective_stop": "cell.recover(), once what stopped the arm is out of its way",
    "emergency_stop": "the emergency stop is pressed: that is the people at the cell's, then cell.enable()",
    "freedrive": "the arm is in freedrive: cell.freedrive(False) to hold it again",
    "error": "cell.recover(); if it stays, the organisers",
}
FRAME_HEADERS = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}  # a JPEG's start-of-frame markers


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG's frame header; None when it has none."""
    at = 2
    while at + 9 <= len(data) and data[at] == 0xFF:
        if data[at + 1] in FRAME_HEADERS:
            return int.from_bytes(data[at + 7 : at + 9], "big"), int.from_bytes(data[at + 5 : at + 7], "big")
        at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", required=True, help="the cell's address (the organisers give it to your team)"
    )
    parser.add_argument("--token", required=True, help="your team's token")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--cameras", nargs="*", default=["cam1", "cam2"], help="the cameras to ask (cam1 cam2 by default)"
    )
    parser.add_argument("--save", action="store_true", help="keep each camera's image as <camera>.jpg, here")
    args = parser.parse_args(argv)

    cell = Cell(args.host, args.token, port=args.port, timeout_s=15.0)
    missing: list[str] = []  # what to tell the organisers

    def say(ok: bool | None, part: str, text: str) -> None:
        print(f"{'ok' if ok else '--' if ok is None else '!!'}  {part}: {text}")

    # ----- the robot: without it, nothing else is asked
    try:
        caps = cell.capabilities()
        state = cell.state()
    except Unreachable as e:
        print(f"!!  {e}")
        print("    your laptop on the cell's network? the address as the organisers gave it? the cell started?")
        return 1
    except CellError as e:
        print(f"!!  the cell didn't answer as expected: {e}")
        return 1
    mode = state.get("mode", "unknown")
    say(True, "robot", f"{caps['robot']}, {len(caps['joint_names'])} joints ({', '.join(caps['joint_names'])})")
    if mode == "ready":
        say(True, "mode", "ready: the arm moves when told to")
    else:
        say(False, "mode", f"{mode}: {ADVICE.get(mode, 'ask the organisers')}")
    commands = caps.get("commands", [])
    say(True, "commands", ", ".join(commands))
    if "servo" not in commands:
        say(None, "servo", "this robot has none: servo_wave.py and policy_loop.py won't run on it")

    # ----- the network: how long a quick call takes from here
    took = []
    try:
        for _ in range(5):
            began = time.monotonic()
            cell.state()
            took.append((time.monotonic() - began) * 1000)
        say(True, "network", f"a call takes {statistics.median(took):.0f} ms from here ({max(took):.0f} ms at worst of 5)")
    except CellError as e:
        say(False, "network", str(e))

    # ----- the gripper
    try:
        gripper = cell.gripper_state()
        width = gripper.get("width", float("nan"))
        say(True, "gripper", f"{width * 1000:.0f} mm wide, {'moving' if gripper.get('busy') else 'idle'}")
    except CellError as e:
        say(None, "gripper", f"none answers ({e})")

    # ----- the cameras: one image each
    for camera in args.cameras:
        try:
            began = time.monotonic()
            jpeg = cell.image(camera)
            seconds = time.monotonic() - began
        except CellError as e:
            say(False, camera, f"{e} (or this cell has no {camera})")
            missing.append(camera)
            continue
        size = jpeg_size(jpeg)
        text = f"{size[0]}x{size[1]}, " if size else ""
        text += f"{len(jpeg) // 1024} kB in {seconds:.2f} s"
        if args.save:
            with open(f"{camera}.jpg", "wb") as f:
                f.write(jpeg)
            text += f", saved as {camera}.jpg"
        say(True, camera, text)

    # ----- the recording
    try:
        status = cell.record_status()
        recorder, uploads = status.get("recorder", {}), status.get("uploads", {})
        text = f"recording {recorder.get('episode')}" if recorder.get("recording") else "ready"
        if recorder.get("free_gb") is not None:
            text += f", {recorder['free_gb']:.0f} GB free on the cell"
        text += f"; {uploads.get('queue', 0)} episode(s) waiting for upload"
        if uploads.get("error") or uploads.get("blocked"):
            say(False, "recording", f"{text}; uploads stuck: {uploads.get('error') or uploads.get('blocked')}")
            missing.append("the uploads")
        else:
            say(True, "recording", text)
    except CellError as e:
        say(None, "recording", f"not on this cell ({e})")

    # ----- jogging
    try:
        jog = cell.jog_status()
        if jog.get("on"):
            say(True, "jogging", f"on, with the {jog.get('device')}: cell.jog_stop() before your program moves the arm")
        else:
            say(None, "jogging", f"off ({jog.get('why') or 'cell.jog_start() turns it on'})")
        for warning in jog.get("warnings") or []:
            print(f"      careful: {warning}")
    except CellError as e:
        say(None, "jogging", f"not on this cell ({e})")

    if missing:
        print(f"not answering: {', '.join(missing)}: tell the organisers, with these lines")
        if mode == "ready":
            print("the arm is ready meanwhile: first_steps.py works without them, someone at the emergency stop")
    elif mode == "ready":
        print("the cell is ready: first_steps.py next, someone at the emergency stop")
    if mode != "ready":
        print(f"the arm won't move as it is ({mode}): its mode line above says what to do")
    return 0


if __name__ == "__main__":
    sys.exit(main())
