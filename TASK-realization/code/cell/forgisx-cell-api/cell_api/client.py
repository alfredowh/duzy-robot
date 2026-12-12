from __future__ import annotations

from collections.abc import Iterable

import zmq

from cell_api.protocol import PORT, CellError, parse_reply, request

STOP_TIMEOUT_S = 5.0
STOPS = {
    "move_j": "stop",
    "move_l": "stop",
    "move_c": "stop",
    "gripper_move": "gripper_stop",
    "gripper_open": "gripper_stop",
    "gripper_close": "gripper_stop",
}
LONG = (*STOPS, "enable", "record_start", "record_stop")


class NoAnswer(CellError):
    pass


class Unreachable(NoAnswer):
    pass


def floats(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values]


class Cell:
    def __init__(
        self,
        host: str,
        token: str,
        port: int = PORT,
        timeout_s: float = 30.0,
        move_timeout_s: float = 600.0,
        connect_timeout_s: float = 3.0,
    ):
        self.host, self.port = host, port
        self.timeout_s, self.move_timeout_s = timeout_s, move_timeout_s
        self.connect_timeout_s = connect_timeout_s
        self._token = token
        self._ctx: zmq.Context = zmq.Context.instance()

    def __repr__(self) -> str:
        return f"Cell({self.host!r}, port={self.port})"

    def capabilities(self) -> dict:
        return self._call("capabilities")

    def state(self) -> dict:
        return self._call("state")

    def move_j(self, joints, speed: float = 0.0, acceleration: float = 0.0) -> str:
        return self._call(
            "move_j", joints=floats(joints), speed=float(speed), acceleration=float(acceleration)
        )

    def move_l(self, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        return self._call(
            "move_l", pose=floats(pose), speed=float(speed), acceleration=float(acceleration)
        )

    def move_c(self, via, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        return self._call(
            "move_c",
            via=floats(via),
            pose=floats(pose),
            speed=float(speed),
            acceleration=float(acceleration),
        )

    def stop(self) -> str:
        return self._call("stop")

    def enable(self, on: bool = True) -> str:
        return self._call("enable", on=on)

    def recover(self) -> str:
        return self._call("recover")

    def freedrive(self, on: bool) -> str:
        return self._call("freedrive", on=on)

    def set_output(self, name: str, value: bool) -> str:
        return self._call("set_output", name=name, value=value)

    def gripper_state(self) -> dict:
        return self._call("gripper_state")

    def gripper_open(self) -> str:
        return self._call("gripper_open")

    def gripper_close(self) -> str:
        return self._call("gripper_close")

    def gripper_move(self, width: float, force: float) -> dict:
        return self._call("gripper_move", width=float(width), force=float(force))

    def gripper_stop(self) -> str:
        return self._call("gripper_stop")

    def servo_start(self) -> str:
        return self._call("servo_start")

    def servo(self, times, positions) -> str:
        return self._call("servo", times=floats(times), positions=[floats(p) for p in positions])

    def servo_stop(self) -> str:
        return self._call("servo_stop")

    def record_start(self, task: str) -> str:
        return self._call("record_start", task=task)

    def record_stop(self, keep: bool = True, outcome: str | None = None, score: float | None = None) -> str:
        args: dict = {"keep": bool(keep)}
        if outcome is not None:
            args["outcome"] = outcome
        if score is not None:
            args["score"] = score
        return self._call("record_stop", **args)

    def record_status(self) -> dict:
        return self._call("record_status")

    def jog_start(self, gripper_force: float | None = None) -> str:
        if gripper_force is None:
            return self._call("jog_start")
        return self._call("jog_start", gripper_force=gripper_force)

    def jog_stop(self) -> str:
        return self._call("jog_stop")

    def jog_status(self) -> dict:
        return self._call("jog_status")

    def image(self, camera: str) -> bytes:
        frames = self._exchange("image", camera=camera)
        if len(frames) < 2:
            raise CellError(f"image: the cell's answer has no JPEG for {camera}")
        return frames[1]

    def image_array(self, camera: str):
        try:
            import cv2
            import numpy as np
        except ImportError as e:
            raise ImportError(
                f"image_array needs numpy and opencv-python: the client's images extra (https://cell-api.readthedocs.io/en/latest/guide/#install; "
                f"{e})"
            ) from None
        return cv2.imdecode(np.frombuffer(self.image(camera), np.uint8), cv2.IMREAD_COLOR)

    def calibrate(self, camera: str, mount: str | None = None) -> dict | None:
        from cell_api.wizard import run

        return run(self, camera, mount)

    def calibration_select(self, camera: str, mount: str | None = None) -> str:
        if mount is None:
            return self._call("calibration_select", camera=camera)
        return self._call("calibration_select", camera=camera, mount=mount)

    def calibration_live(self, camera: str, on: bool) -> str:
        return self._call("calibration_live", camera=camera, on=bool(on))

    def calibration_step(self, camera: str, step: str) -> str:
        return self._call("calibration_step", camera=camera, step=step)

    def calibration_stop(self) -> str:
        return self._call("calibration_stop")

    def calibration_status(self) -> dict:
        return self._call("calibration_status")

    def calibration_image(self) -> bytes:
        frames = self._exchange("calibration_image")
        if len(frames) < 2:
            raise CellError("calibration_image: the cell's answer has no JPEG")
        return frames[1]

    def _call(self, command: str, **args):
        return parse_reply(self._exchange(command, **args)[0])

    def _exchange(self, command: str, **args) -> list[bytes]:
        try:
            timeout = self.move_timeout_s if command in LONG else self.timeout_s
            frames = self._ask(command, timeout, **args)
        except Unreachable:
            raise
        except NoAnswer as e:
            if command not in STOPS:
                raise
            stop = STOPS[command]
            try:
                said = parse_reply(self._ask(stop, STOP_TIMEOUT_S)[0])
            except CellError as failed:
                what = "gripper" if stop == "gripper_stop" else "arm"
                raise NoAnswer(
                    f"{e}: {stop} unanswered too: the {what} may still be moving ({failed})"
                ) from None
            raise NoAnswer(f"{e}: {stop} sent ({said})") from None
        parse_reply(frames[0])
        return frames

    def _ask(self, command: str, timeout_s: float, **args) -> list[bytes]:
        s = self._ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.IMMEDIATE, 1)
        try:
            try:
                s.connect(f"tcp://{self.host}:{self.port}")
            except zmq.ZMQError as e:
                raise Unreachable(
                    f"{self.host!r} isn't an address a cell can be reached at: nothing sent (the cell's address, "
                    f"as the organisers gave it; {e})"
                ) from None
            if not s.poll(self.connect_timeout_s * 1000, zmq.POLLOUT):
                raise Unreachable(
                    f"the cell at {self.host}:{self.port} isn't reachable: nothing sent (its address, your "
                    "Wi-Fi, the cell started?)"
                )
            s.send(request(self._token, command, **args), zmq.NOBLOCK)
            if not s.poll(timeout_s * 1000):
                raise NoAnswer(
                    f"no answer from the cell at {self.host}:{self.port} in {timeout_s:g} s"
                )
            return s.recv_multipart()
        finally:
            s.close()
