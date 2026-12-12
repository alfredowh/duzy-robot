import argparse
import math
import sys
import threading
import time

from cell_api import PORT, Cell, CellError

STEPS, STEP_S = 16, 1 / 15
MAX_AMPLITUDE_DEG = 10.0
HORIZON_MAX_S = 3.0
HOLD_S = 2.0
AHEAD_MIN_S = 0.02
GRIPPER_STEP_M = 0.001


class Wave:
    def __init__(self, joint: int, amplitude: float, period_s: float):
        self.joint, self.amplitude, self.period_s = joint, amplitude, period_s
        self.reset()

    def reset(self) -> None:
        self._centre: list[float] | None = None
        self._began = 0.0

    def __call__(self, observation: dict, task: str) -> tuple[list[list[float]], float | None]:
        if self._centre is None:
            self._centre, self._began = list(observation["position"]), observation["at"]
        targets = []
        for k in range(STEPS):
            t = observation["at"] + (k + 1) * STEP_S - self._began
            q = list(self._centre)
            q[self.joint] += self.amplitude * math.sin(2 * math.pi * t / self.period_s)
            targets.append(q)
        return targets, None


def as_recorded(image, width: int, height: int):
    import cv2

    h, w = image.shape[:2]
    if w * height > h * width:
        keep = round(h * width / height)
        image = image[:, (w - keep) // 2 : (w - keep) // 2 + keep]
    else:
        keep = round(w * height / width)
        image = image[(h - keep) // 2 : (h - keep) // 2 + keep]
    if (image.shape[1], image.shape[0]) != (width, height):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image


def observe(cell: Cell, cameras: list[str], gripper: bool, image_size: tuple[int, int] | None = None) -> dict:
    at = time.monotonic()
    state = cell.state()
    images, came = {}, {}
    for name in cameras:
        image = cell.image_array(name)
        came[name] = (image.shape[1], image.shape[0])
        images[name] = as_recorded(image, *image_size) if image_size else image
    return {
        "at": at,
        "stamp": state.get("stamp"),
        "position": list(state["position"]),
        "velocity": list(state.get("velocity", [])),
        "tcp_pose": list(state.get("tcp_pose", [])),
        "gripper_width": cell.gripper_state()["width"] if gripper else None,
        "images": images,
        "camera_sizes": came,
    }


def batch(
    targets: list[list[float]], step_s: float, elapsed_s: float, low: list[float], high: list[float]
) -> tuple[list[float], list[list[float]], int, int]:
    times, positions, late, held = [], [], 0, 0
    for k, q in enumerate(targets):
        ahead = (k + 1) * step_s - elapsed_s
        if ahead < AHEAD_MIN_S:
            late += 1
            continue
        inside = [min(max(float(v), lo), hi) for v, lo, hi in zip(q, low, high, strict=True)]
        held += inside != [float(v) for v in q]
        times.append(ahead)
        positions.append(inside)
    return times, positions, late, held


class Gripper:
    def __init__(self, cell: Cell, force: float):
        self._cell, self._force = cell, force
        self._wanted: float | None = None
        self._sent: float | None = None
        self._wake = threading.Event()
        self._closing = False
        self.error: str | None = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def ask(self, width: float | None) -> None:
        if width is not None:
            self._wanted = float(width)
            self._wake.set()

    def _work(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._closing:
                return
            wanted = self._wanted
            if wanted is None or (self._sent is not None and abs(wanted - self._sent) <= GRIPPER_STEP_M):
                continue
            self._sent = wanted
            try:
                self._cell.gripper_move(wanted, self._force)
            except CellError as e:
                self.error = str(e)

    def close(self) -> None:
        self._closing = True
        self._wake.set()
        self._thread.join(timeout=1.0)


def run(
    cell: Cell,
    caps: dict,
    policy,
    task: str = "",
    cameras: tuple[str, ...] | list[str] = (),
    seconds: float = 20.0,
    every_s: float = 0.5,
    step_s: float = STEP_S,
    max_delta: float = math.radians(10.0),
    gripper_force: float = 20.0,
    image_size: tuple[int, int] | None = (640, 480),
) -> int:
    cameras = list(cameras)
    try:
        cell.gripper_state()
        has_gripper = True
    except CellError as e:
        has_gripper = False
        print(f"no gripper: {e}")
    try:
        observation = observe(cell, cameras, has_gripper, image_size)
        targets, _ = policy(observation, task)
        took = time.monotonic() - observation["at"]
    except CellError as e:
        print(f"the cell didn't answer as expected: {e}")
        return 1
    except ImportError as e:
        print(e)
        return 1
    joints = len(caps["joint_names"])
    horizon = len(targets) * step_s
    if not targets or any(len(q) != joints for q in targets):
        names = ", ".join(caps["joint_names"])
        print(f"refused: the policy must give at least one target, each of {joints} joints ({names})")
        return 2
    if horizon > HORIZON_MAX_S:
        print(
            f"refused: the policy's targets cover {horizon:.2f} s, the cell takes at most {HORIZON_MAX_S:g} s ahead "
            "(fewer targets)"
        )
        return 2
    sizes = ", ".join(
        f"{name} {w}x{h}" + ("" if (a.shape[1], a.shape[0]) == (w, h) else f" as {a.shape[1]}x{a.shape[0]}")
        for (name, a), (w, h) in zip(observation["images"].items(), observation["camera_sizes"].values(), strict=True)
    )
    print(f"observation + policy: {took:.2f} s ({sizes or 'no camera'}); its targets cover {horizon:.2f} s")
    if took >= horizon:
        print(
            f"refused: the policy takes {took:.2f} s and its targets cover {horizon:.2f} s: every one would be late "
            "(a faster policy, smaller images or more targets)"
        )
        return 1
    if input("someone at the e-stop? type go: ").strip().lower() != "go":
        print("nothing moved")
        return 0

    gripper = Gripper(cell, gripper_force) if has_gripper else None
    turns = dropped = held_total = 0
    slowest = total = 0.0
    said = None
    try:
        print(cell.servo_start())
        if hasattr(policy, "reset"):
            policy.reset()
        start = list(cell.state()["position"])
        low = [max(q - max_delta, lo) for q, lo in zip(start, caps["joint_min"], strict=True)]
        high = [min(q + max_delta, hi) for q, hi in zip(start, caps["joint_max"], strict=True)]
        cell.servo([HOLD_S], [start])
        began = time.monotonic()
        while time.monotonic() - began < seconds:
            observation = observe(cell, cameras, has_gripper, image_size)
            targets, width = policy(observation, task)
            elapsed = time.monotonic() - observation["at"]
            times, positions, late, held = batch(targets, step_s, elapsed, low, high)
            if times:
                cell.servo(times, positions)
            else:
                print(f"this turn took {elapsed:.2f} s: every target was late, nothing sent")
            if gripper is not None:
                gripper.ask(width)
                if gripper.error != said:
                    said = gripper.error
                    print(f"gripper: {said}")
            turns, dropped, held_total = turns + 1, dropped + late, held_total + held
            slowest, total = max(slowest, elapsed), total + elapsed
            time.sleep(max(0.0, began + turns * every_s - time.monotonic()))
    except CellError as e:
        print(f"the cell refused: {e}")
    except KeyboardInterrupt:
        print("Ctrl-C: the servo ends, the arm stops where it is")
    finally:
        if gripper is not None:
            gripper.close()
        try:
            print(cell.servo_stop())
        except CellError as e:
            print(f"servo_stop: {e}")
    if turns:
        print(
            f"{turns} turns: observation + policy {total / turns:.2f} s on average, {slowest:.2f} s at worst; "
            f"{dropped} late targets dropped, {held_total} held inside the limits"
        )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "A policy's loop from your laptop: the cell's state and images"
            " in, the next joint targets and the gripper out"
        )
    )
    parser.add_argument(
        "--host", required=True, help="the cell's address (the organisers give it to your team)"
    )
    parser.add_argument("--token", required=True, help="your team's token")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--task", default="", help="what the policy should do, in words")
    parser.add_argument(
        "--cameras", nargs="*", default=[], help="the cameras the policy sees (cam1 cam2 ...): none by default"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[640, 480],
        metavar=("WIDTH", "HEIGHT"),
        help="your dataset's image size (its episodes' episode.json: the cameras' width and height): 640 480",
    )
    parser.add_argument("--seconds", type=float, default=20.0, help="how long")
    parser.add_argument("--every-s", type=float, default=0.5, help="the policy asked this often")
    parser.add_argument(
        "--max-delta-deg",
        type=float,
        default=10.0,
        help="every joint stays within this of where the arm started",
    )
    parser.add_argument("--gripper-force", type=float, default=20.0, help="N")
    parser.add_argument(
        "--joint", type=int, default=6, help="the stand-in's joint, 1 = the first (6: a UR's last wrist)"
    )
    parser.add_argument(
        "--amplitude-deg", type=float, default=5.0, help=f"the stand-in's wave, at most {MAX_AMPLITUDE_DEG:g}"
    )
    parser.add_argument("--period-s", type=float, default=6.0, help="one wave, at least 2 s")
    args = parser.parse_args(argv)
    if not 0 < args.amplitude_deg <= MAX_AMPLITUDE_DEG or args.period_s < 2.0:
        print(f"refused: 0 < --amplitude-deg <= {MAX_AMPLITUDE_DEG:g}, --period-s >= 2")
        return 2
    if args.every_s <= 0 or args.seconds <= 0 or args.max_delta_deg <= 0 or min(args.image_size) <= 0:
        print("refused: --every-s, --seconds, --max-delta-deg and --image-size above 0")
        return 2

    cell = Cell(args.host, args.token, port=args.port, timeout_s=10.0)
    try:
        caps = cell.capabilities()
    except CellError as e:
        print(f"the cell didn't answer as expected: {e}")
        return 1
    if "servo" not in caps["commands"]:
        print(f"{caps['robot']} has no servo (its commands: {', '.join(caps['commands'])})")
        return 1
    joint = args.joint - 1
    if not 0 <= joint < len(caps["joint_names"]):
        print(f"refused: --joint 1..{len(caps['joint_names'])}")
        return 2
    print(f"{caps['robot']}: servo at {caps['servo_rate_hz']:g} Hz")
    print(
        f"the stand-in policy: {caps['joint_names'][joint]} waves +-{args.amplitude_deg:g} deg, one wave every "
        f"{args.period_s:g} s"
    )
    policy = Wave(joint, math.radians(args.amplitude_deg), args.period_s)
    return run(
        cell,
        caps,
        policy,
        task=args.task,
        cameras=args.cameras,
        seconds=args.seconds,
        every_s=args.every_s,
        max_delta=math.radians(args.max_delta_deg),
        gripper_force=args.gripper_force,
        image_size=(args.image_size[0], args.image_size[1]),
    )


if __name__ == "__main__":
    sys.exit(main())
