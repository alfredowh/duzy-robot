"""The servo from your laptop: ONE joint waves slowly around where it is, driven by batches of timed targets
(https://cell-api.readthedocs.io).

Every 0.1 s it sends the next second of the wave as a batch of 20 points; the cell's servo follows them smoothly. After
a whole number of waves the joint is back where it started, and the servo ends. Ctrl-C ends it at once (the arm stops
where it is); if this program dies, the cell ends the servo itself 1 s after the last batch ran out.

    python servo_wave.py --host <the cell's address> --token <your team's token>
    python servo_wave.py --host 10.0.0.20 --token ... --joint 6 --amplitude-deg 10 --period-s 5 --seconds 20

Someone at the cell's emergency stop, the first time and every time a program moves the arm in a new way.
"""

import argparse
import importlib.metadata
import math
import sys
import time

from cell_api import PORT, Cell, CellError

INSTALL = 'pip install "cell-api @ https://github.com/corentinplumet/cell-api/archive/refs/tags/v0.4.0.zip"'
MAX_AMPLITUDE_DEG = 10.0
EVERY_S = 0.1  # a batch every 0.1 s ...
POINTS, SPACING_S = (
    20,
    0.05,
)  # ... of 20 points 0.05 s apart: the next second of the wave


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host",
        required=True,
        help="the cell's address (the organisers give it to your team)",
    )
    parser.add_argument("--token", required=True, help="your team's token")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--joint",
        type=int,
        default=6,
        help="the joint to wave, 1 = the first (6: a UR's last wrist)",
    )
    parser.add_argument(
        "--amplitude-deg",
        type=float,
        default=10.0,
        help=f"at most {MAX_AMPLITUDE_DEG:g}",
    )
    parser.add_argument(
        "--period-s", type=float, default=5.0, help="one wave, at least 2 s"
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=20.0,
        help="how long (rounded up to whole waves)",
    )
    args = parser.parse_args(argv)
    if not hasattr(Cell, "servo_start"):  # a client from before the servo
        try:
            installed = importlib.metadata.version("cell-api")
        except importlib.metadata.PackageNotFoundError:
            installed = "unknown"
        print(f"servo_wave.py needs cell-api 0.2.0 or later (installed: {installed}): {INSTALL}")
        return 1
    if not 0 < args.amplitude_deg <= MAX_AMPLITUDE_DEG or args.period_s < 2.0:
        print(f"refused: 0 < --amplitude-deg <= {MAX_AMPLITUDE_DEG:g}, --period-s >= 2")
        return 2

    cell = Cell(args.host, args.token, port=args.port, timeout_s=10.0)
    try:
        caps = cell.capabilities()
        start = list(cell.state()["position"])
    except CellError as e:
        print(f"the cell didn't answer as expected: {e}")
        return 1
    joint = args.joint - 1
    if not 0 <= joint < len(caps["joint_names"]):
        print(f"refused: --joint 1..{len(caps['joint_names'])}")
        return 2
    if "servo" not in caps["commands"]:
        print(
            f"{caps['robot']} has no servo (its commands: {', '.join(caps['commands'])})"
        )
        return 1
    name = caps["joint_names"][joint]
    print(f"{caps['robot']}: servo at {caps['servo_rate_hz']:g} Hz")
    print(
        f"{name} will wave +-{args.amplitude_deg:g} deg around {math.degrees(start[joint]):.1f} deg, "
        f"one wave every {args.period_s:g} s"
    )
    if input("someone at the e-stop? type go: ").strip().lower() != "go":
        print("nothing moved")
        return 0

    amplitude = math.radians(args.amplitude_deg)
    waves = max(1, math.ceil(args.seconds / args.period_s))
    duration = waves * args.period_s

    def wave(t: float) -> list[float]:
        q = list(start)
        q[joint] += amplitude * math.sin(2 * math.pi * min(t, duration) / args.period_s)
        return q

    try:
        print(cell.servo_start())
        # the arm's pose now, held by the servo: it may have moved while you read the prompt (the wave is around
        # it, never pulling the arm back to the pose read before)
        start[:] = cell.state()["position"]
        began = time.monotonic()
        sent = 0
        while (now := time.monotonic() - began) < duration:
            times = [SPACING_S * (k + 1) for k in range(POINTS)]
            cell.servo(times, [wave(now + t) for t in times])
            sent += 1
            time.sleep(max(0.0, began + sent * EVERY_S - time.monotonic()))
        time.sleep(
            SPACING_S * POINTS
        )  # the last batch plays out: back where it started
        print(f"{sent} batches sent")
    except CellError as e:
        print(f"the cell refused: {e}")
    except KeyboardInterrupt:
        print("Ctrl-C: the servo ends, the arm stops where it is")
    finally:
        try:
            print(cell.servo_stop())
        except CellError as e:
            print(f"servo_stop: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
