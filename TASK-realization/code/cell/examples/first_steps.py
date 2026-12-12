"""A team's first program: the cell from your laptop, through its gateway (https://cell-api.readthedocs.io).

Prints the robot's capabilities and state; after you type "go", moves ONE joint a few degrees and back, slowly; opens
and closes the gripper (if the cell has one); saves one camera image. Ctrl-C during a move stops the arm.

    python first_steps.py --host <the cell's address> --token <your team's token>
    python first_steps.py --host 10.0.0.20 --token ... --joint 6 --delta -5 --camera cam2

Someone at the cell's emergency stop, the first time and every time a program moves the arm in a new way.
"""

import argparse
import math
import sys

from cell_api import PORT, Cell, CellError

MAX_DELTA_DEG = 10.0


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):.1f}" for v in values) + "]"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host", required=True, help="the cell's address (the organisers give it to your team)"
    )
    parser.add_argument("--token", required=True, help="your team's token")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--joint", type=int, default=1, help="the joint to move, 1 = the first")
    parser.add_argument(
        "--delta", type=float, default=5.0, help=f"degrees, at most {MAX_DELTA_DEG:g}"
    )
    parser.add_argument("--speed", type=float, default=0.1, help="rad/s")
    parser.add_argument("--camera", default="cam1", help="the camera to save an image of")
    args = parser.parse_args(argv)
    if not 0 < abs(args.delta) <= MAX_DELTA_DEG:
        print(f"refused: 0 < |--delta| <= {MAX_DELTA_DEG:g}")
        return 2

    cell = Cell(args.host, args.token, port=args.port, timeout_s=10.0)
    try:
        caps = cell.capabilities()
        state = cell.state()
    except CellError as e:
        print(f"the cell didn't answer as expected: {e}")
        return 1
    names = caps["joint_names"]
    print(f"{caps['robot']}: joints {', '.join(names)}; commands: {', '.join(caps['commands'])}")
    print(
        f"joints (deg): {degrees(state['position'])}; mode: {state['mode']}; sample {state['age_s']:.2f} s old"
    )
    print(f"tool at {[round(v, 3) for v in state['tcp_pose'][:3]]} m")

    joint = args.joint - 1
    if not 0 <= joint < len(names):
        print(f"refused: --joint 1..{len(names)}")
        return 2
    at = state["position"][joint]
    print(
        f"{names[joint]}: {math.degrees(at):.1f} -> {math.degrees(at) + args.delta:.1f} deg and back"
    )
    if input('type "go" to move (anything else skips it): ').strip() == "go":
        # from where the arm is now (it may have been moved while the prompt waited): only this joint changes
        start = list(cell.state()["position"])
        out = list(start)
        out[joint] += math.radians(args.delta)
        for target, label in ((out, "out"), (start, "back")):
            try:
                print(f"  {label}: {cell.move_j(target, speed=args.speed)}")
            except KeyboardInterrupt:
                print(f"  {label}: Ctrl-C: {cell.stop()}")
                return 1
            except CellError as e:
                print(f"  {label}: {e}")
                return 1
    else:
        print("  skipped")

    for name, call in (("gripper open", cell.gripper_open), ("gripper close", cell.gripper_close)):
        try:
            print(f"{name}: {call()}")
        except CellError as e:
            print(e)  # e.g. "gripper_open: no gripper node on this cell, ..."
            break

    try:
        jpeg = cell.image(args.camera)
    except CellError as e:
        print(f"image: {e}")
    else:
        path = f"{args.camera}.jpg"
        with open(path, "wb") as f:
            f.write(jpeg)
        print(f"image: {path} ({len(jpeg) // 1024} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
