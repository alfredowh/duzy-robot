from __future__ import annotations

import itertools
import json
import math

PORT = 5560
POSE = "[x, y, z, qx, qy, qz, qw]"
SERVO_POINTS_MAX = 1000
OUTCOMES = ("success", "failure")
TASK_MAX = 1000
CALIBRATION_STEPS = ("plan_main", "collect_main", "plan_val", "collect_val", "solve", "save")
MOUNTS = ("fixed", "tool")

COMMANDS: dict[str, tuple[str, ...]] = {
    "capabilities": (),
    "state": (),
    "move_j": ("joints",),
    "move_l": ("pose",),
    "move_c": ("via", "pose"),
    "stop": (),
    "enable": ("on",),
    "recover": (),
    "freedrive": ("on",),
    "set_output": ("name", "value"),
    "gripper_state": (),
    "gripper_open": (),
    "gripper_close": (),
    "gripper_move": ("width", "force"),
    "gripper_stop": (),
    "image": ("camera",),
    "servo_start": (),
    "servo": ("times", "positions"),
    "servo_stop": (),
    "record_start": ("task",),
    "record_stop": (),
    "record_status": (),
    "jog_start": (),
    "jog_stop": (),
    "jog_status": (),
    "calibration_select": ("camera",),
    "calibration_live": ("camera", "on"),
    "calibration_step": ("camera", "step"),
    "calibration_stop": (),
    "calibration_status": (),
    "calibration_image": (),
}
OPTIONAL: dict[str, tuple[str, ...]] = {
    "move_j": ("speed", "acceleration"),
    "move_l": ("speed", "acceleration"),
    "move_c": ("speed", "acceleration"),
    "jog_start": ("gripper_force",),
    "record_stop": ("keep", "outcome", "score"),
    "calibration_select": ("mount",),
}
KINDS = {
    "joints": "joints",
    "pose": "pose",
    "via": "pose",
    "speed": "amount",
    "acceleration": "amount",
    "width": "amount",
    "force": "amount",
    "on": "bool",
    "value": "bool",
    "name": "name",
    "camera": "name",
    "times": "times",
    "positions": "positions",
    "task": "task",
    "keep": "bool",
    "gripper_force": "amount",
    "outcome": "outcome",
    "score": "fraction",
    "mount": "mount",
    "step": "step",
}


class ProtocolError(ValueError):
    pass


class CellError(RuntimeError):
    pass


def request(token: str, command: str, **args) -> bytes:
    return json.dumps({"token": token, "command": command, "args": args}).encode()


def parse_request(data: bytes) -> tuple[str, str, dict]:
    try:
        message = json.loads(data.decode())
    except (UnicodeDecodeError, ValueError) as e:
        raise ProtocolError(f"not a request: invalid JSON ({e})") from None
    if not isinstance(message, dict):
        raise ProtocolError('not a request: a JSON object {"token", "command", "args"} expected')
    token = message.get("token")
    if not isinstance(token, str) or not token:
        raise ProtocolError("no token: every request carries the cell's token (given to its team)")
    command = message.get("command")
    if command not in COMMANDS:
        raise ProtocolError(f"unknown command {command!r} (the commands: {', '.join(COMMANDS)})")
    args = message.get("args", {})
    if not isinstance(args, dict):
        raise ProtocolError(f"{command}: args must be a JSON object (name: value)")
    missing = [name for name in COMMANDS[command] if name not in args]
    if missing:
        raise ProtocolError(f"{command} needs {', '.join(missing)}")
    extra = [name for name in args if name not in COMMANDS[command] + OPTIONAL.get(command, ())]
    if extra:
        raise ProtocolError(f"{command} doesn't take {', '.join(extra)}")
    for name, value in args.items():
        _check(command, name, value)
    if command == "servo" and len(args["positions"]) != len(args["times"]):
        raise ProtocolError(
            f"servo: positions must have one joint list per time "
            f"({len(args['times'])} times, {len(args['positions'])} joint lists)"
        )
    return token, command, args


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _check(command: str, name: str, value) -> None:
    kind = KINDS[name]
    if kind == "joints":
        if not isinstance(value, list) or not value or not all(_number(v) for v in value):
            raise ProtocolError(f"{command}: {name} must be a list of numbers (rad)")
        if not all(math.isfinite(v) for v in value):
            raise ProtocolError(f"{command}: {name} must be finite (NaN or infinity given)")
    elif kind == "pose":
        if not (isinstance(value, list) and len(value) == 7 and all(_number(v) for v in value)):
            raise ProtocolError(f"{command}: {name} must be 7 numbers {POSE} (m, quaternion)")
        if not all(math.isfinite(v) for v in value):
            raise ProtocolError(f"{command}: {name} must be finite (NaN or infinity given)")
    elif kind == "amount":
        if not (_number(value) and math.isfinite(value) and value >= 0):
            raise ProtocolError(f"{command}: {name} must be a number, 0 or more")
    elif kind == "times":
        if not isinstance(value, list) or not value or not all(_number(v) for v in value):
            raise ProtocolError(f"{command}: {name} must be a non-empty list of numbers (s)")
        if not all(math.isfinite(v) for v in value):
            raise ProtocolError(f"{command}: {name} must be finite (NaN or infinity given)")
        if len(value) > SERVO_POINTS_MAX:
            raise ProtocolError(f"{command}: at most {SERVO_POINTS_MAX} times in a batch")
        if any(b <= a for a, b in itertools.pairwise(value)):
            raise ProtocolError(f"{command}: {name} must increase")
    elif kind == "positions":
        if not isinstance(value, list) or not all(
            isinstance(p, list) and p and all(_number(v) for v in p) for p in value
        ):
            raise ProtocolError(f"{command}: {name} must be lists of numbers (rad), one per time")
        if not all(math.isfinite(v) for p in value for v in p):
            raise ProtocolError(f"{command}: {name} must be finite (NaN or infinity given)")
    elif kind == "task":
        if not (isinstance(value, str) and value.strip()):
            raise ProtocolError(f"{command}: {name} must be what the demonstration does (text, not empty)")
        if len(value) > TASK_MAX:
            raise ProtocolError(f"{command}: {name}: at most {TASK_MAX} characters")
    elif kind == "outcome":
        if not (isinstance(value, str) and value in OUTCOMES):
            raise ProtocolError(f"{command}: {name} must be {' or '.join(map(repr, OUTCOMES))}")
    elif kind == "fraction":
        if not (_number(value) and math.isfinite(value) and 0 <= value <= 1):
            raise ProtocolError(f"{command}: {name} must be a number from 0 to 1")
    elif kind == "mount":
        if value not in MOUNTS:
            raise ProtocolError(f"{command}: {name} must be one of {', '.join(MOUNTS)}")
    elif kind == "step":
        if value not in CALIBRATION_STEPS:
            raise ProtocolError(f"{command}: {name} must be one of {', '.join(CALIBRATION_STEPS)}")
    elif kind == "bool":
        if not isinstance(value, bool):
            raise ProtocolError(f"{command}: {name} must be true or false")
    elif not (isinstance(value, str) and value):
        raise ProtocolError(f"{command}: {name} must be a name (text)")


def reply(result=None, error: str | None = None) -> bytes:
    if error is not None:
        return json.dumps({"ok": False, "error": error}).encode()
    return json.dumps({"ok": True, "result": result}).encode()


def parse_reply(data: bytes):
    try:
        message = json.loads(data.decode())
    except (UnicodeDecodeError, ValueError):
        message = None
    if not isinstance(message, dict) or not isinstance(message.get("ok"), bool):
        raise CellError(f"not a reply from a cell's gateway: {data[:80]!r}")
    if not message["ok"]:
        raise CellError(str(message.get("error", "failed (no reason given)")))
    return message.get("result")
