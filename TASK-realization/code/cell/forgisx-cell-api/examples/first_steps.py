import argparse
import math
import sys

from cell_api import PORT, Cell, CellError

MAX_DELTA_DEG = 10.0


def degrees(values) -> str:
    return "[" + ", ".join(f"{math.degrees(v):.1f}" for v in values) + "]"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "A team's first program: the cell from your laptop, through"
            " its gateway (https://cell-api.readthedocs.io)."
        )
    )
    parser.add_argument(
        "--host", required=True, help="the cell's address (the organisers give it to your team)"
    )
    parser.add_argument("--token", required=True, help="your team's token")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--joint",
        type=int,
        default=0,
        help="the joint to move, 1 = the first (by default the last one, at the wrist: the arm stays where it is)",
    )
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

    joint = (args.joint or len(names)) - 1
    if not 0 <= joint < len(names):
        print(f"refused: --joint 1..{len(names)}")
        return 2
    at = state["position"][joint]
    print(
        f"{names[joint]}: {math.degrees(at):.1f} -> {math.degrees(at) + args.delta:.1f} deg and back"
    )
    if input('type "go" to move (anything else skips it): ').strip() == "go":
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

    try:
        width = cell.gripper_state().get("width", math.nan)
    except CellError as e:
        print(f"gripper: {e}")
    else:
        where = f"{width * 1000:.0f} mm wide" if math.isfinite(width) else "between its ends"
        print(f"the gripper is {where}: it would open, then close (it lets go of what it holds)")
        if input('type "go" to move the gripper (anything else skips it): ').strip() == "go":
            for name, call in (("open", cell.gripper_open), ("close", cell.gripper_close)):
                try:
                    print(f"  {name}: {call()}")
                except CellError as e:
                    print(f"  {name}: {e}")
                    break
        else:
            print("  skipped")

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
