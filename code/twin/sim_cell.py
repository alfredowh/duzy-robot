"""SimCell: cell_api.Cell's methods on a simulated UFactory 850, for rehearsing in the twin (P16, KIT-ADR-006).

It is the organisers' FakeCell (code/cell/forgisx-december-docs/tools/check_api/fake.py: the gateway's own checks and
refusals, and robot_sdk's own ServoLoop) set up as cell 04's UFactory 850:
- the UF850's kinematics from its URDF (robot_sdk.kinematics), not FakeCell's toy;
- the cell's joint names and ranges (cells/UFactory_850_3/joint_limits.yaml);
- the UF850 servo: 100 Hz, 2 deg per step (so the loop keeps the command within 0.026 rad of the arm, as on the cell);
- a lag model (dead time + first-order) between command and arm, to be fitted from a real run
  (/robot/servo_applied vs /robot/state);
- a mirror: the arm's joints and the gripper's width go to the Isaac Sim twin over UDP (code/twin/isaac_twin.py).

The same program drives SimCell and the real cell: `cell = SimCell() if sim else Cell(host, os.environ["CELL_TOKEN"])`.
"""

from __future__ import annotations

import json
import math
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "code/cell/forgisx-december-docs"
for p in (DOCS / "ros2_ws/src/robot/robot_sdk", DOCS / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from check_api import fake  # noqa: E402  # type: ignore[import-untyped]
from robot_sdk.kinematics import Chain, matrix, pose_of  # noqa: E402  # type: ignore[import-untyped]

URDF = DOCS / "ros2_ws/src/robot/robot_sdk/test/data/models/uf850.urdf"
LIMITS = DOCS / "cells/UFactory_850_3/joint_limits.yaml"
JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6"]
TCP_M = 0.172  # cells/UFactory_850_3/tool.yaml: flange face to the closed fingertips
SERVO_RATE_HZ = 100.0  # robot_sdk/ufactory/backend.py SERVO_RATE_HZ
SERVO_MAX_STEP = math.radians(2.0)  # robot_sdk/ufactory/backend.py servo_max_step
STATE_RATE_HZ = 125.0  # the gateway publishes the UF850's state every 8 ms
TWIN_ADDR = ("127.0.0.1", 5570)


def chain() -> Chain:
    return Chain.from_urdf(URDF.read_text(), JOINTS, base="base", tip="tcp")


def tool() -> np.ndarray:
    """The gripper's TCP from the flange (the URDF's tcp is at the flange)."""
    t = np.eye(4)
    t[2, 3] = TCP_M
    return t


def limits() -> tuple[list[float], list[float]]:
    data = yaml.safe_load(LIMITS.read_text())["joint_limits"]
    return [data[j]["min_position"] for j in JOINTS], [data[j]["max_position"] for j in JOINTS]


def home(ch: Chain | None = None) -> list[float]:
    """A tool-down pose in front of the robot: the gripper's TCP at (0.40, 0, 0.30) in the base frame."""
    ch = ch or chain()
    target = np.eye(4)
    target[:3, :3] = np.diag([1.0, -1.0, -1.0])  # tool z pointing down
    target[:3, 3] = [0.40, 0.0, 0.30]
    seeds = ([0, -0.6, -1.2, 0, 1.8, 0], [0, -0.3, -1.5, 0, 1.8, 0], [0, 0.2, -1.8, 0, 2.0, 0])
    last = None
    for seed in seeds:
        try:
            return [float(v) for v in ch.ik(target, np.array(seed, float), tool())]
        except Exception as e:  # noqa: BLE001  # KinematicsError: try the next seed
            last = e
    raise RuntimeError(f"no home pose found: {last}")


@dataclass
class Lag:
    """Command -> arm: a dead time, then a first-order lag. Defaults are guesses until a real run is fitted."""

    dead_s: float = 0.05  # first real run (2026-12-12-02-null-replay-wiggle): the arm ~0.1 s behind the stream
    tau_s: float = 0.05


class LagArm(fake.Arm):
    """FakeCell's arm, but the servo's command reaches the joints through Lag (FakeCell's follows at once)."""

    def __init__(self, start, rate_hz: float, lag: Lag):
        self.lag = lag
        self.commands: deque[tuple[float, list[float]]] = deque()
        super().__init__(start, rate_hz)

    def _tick(self, now: float) -> None:
        if not self.servoing:
            self.commands.clear()
            return super()._tick(now)
        with self.lock:
            self.commands.append((now, list(self.servo_q)))
            due = now - self.lag.dead_s
            target = self.commands[0][1]
            while len(self.commands) > 1 and self.commands[1][0] <= due:
                self.commands.popleft()
                target = self.commands[0][1]
            a = 1.0 - math.exp(-self.period / max(self.lag.tau_s, 1e-6))
            new = [q + a * (t - q) for q, t in zip(self.q, target, strict=True)]
            velocity = [(b - q) / self.period for q, b in zip(self.q, new, strict=True)]
            self.q = new
            moving = any(abs(v) > 1e-6 for v in velocity)
            self.sample = fake.Sample(now, list(self.q), velocity, self.mode, moving)


class UF850ServoBackend(fake.ServoBackend):
    servo_max_step = SERVO_MAX_STEP

    def capabilities(self):
        caps = super().capabilities()
        caps.servo_rate_hz = SERVO_RATE_HZ
        return caps


class SimCell(fake.FakeCell):
    """cell_api.Cell's methods on the simulated UF850 (see the module's text)."""

    def __init__(self, start: list[float] | None = None, lag: Lag | None = None, mirror: bool = True, **kw):
        low, high = limits()
        super().__init__(
            joints=6,
            state_rate_hz=STATE_RATE_HZ,
            robot="UFactory 850 (sim)",
            cameras=("cam1",),
            limits=(low, high),
            name="sim",
            host="sim",
            **kw,
        )
        _use_uf850_kinematics()
        g = self.gateway
        g.names = list(JOINTS)
        g.arm.close()
        g.arm = LagArm(start or home(), STATE_RATE_HZ, lag or Lag())
        g.servo_backend = UF850ServoBackend(g)
        self._mirror_alive = mirror
        if mirror:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            threading.Thread(target=self._mirror, name="twin mirror", daemon=True).start()

    def _mirror(self, rate_hz: float = 50.0) -> None:
        """The arm's joints and the gripper's width to the Isaac Sim twin, as the leader arm."""
        while self._mirror_alive:
            s = self.gateway.arm.sample
            msg = {"t": s.stamp, "leader": s.position, "gripper": float(self.gateway.width)}
            try:
                self._sock.sendto(json.dumps(msg).encode(), TWIN_ADDR)
            except OSError:
                pass
            time.sleep(1.0 / rate_hz)

    def close(self) -> None:
        self._mirror_alive = False
        self.gateway.arm.close()


_KIN: dict = {}


def _use_uf850_kinematics() -> None:
    """FakeCell's toy kinematics (module functions tool_pose, joints_for) replaced by the UF850's from its URDF.
    tool_pose is the flange (the URDF's tcp), as the cell reports it."""
    if _KIN:
        return
    ch = chain()
    _KIN["chain"] = ch

    def tool_pose(q):
        return pose_of(ch.fk(np.asarray(q, float)))

    def joints_for(pose, q):
        try:
            return [float(v) for v in ch.ik(matrix(pose), np.asarray(q, float))]
        except Exception as e:  # noqa: BLE001
            raise fake.Refused(f"refused: target pose unreachable or outside the robot's safety limits ({e})") from e

    fake.tool_pose = tool_pose
    fake.joints_for = joints_for


if __name__ == "__main__":  # a smoke test: hold, then a small servo wave on J6
    cell = SimCell()
    print("capabilities:", {k: cell.capabilities()[k] for k in ("robot", "joint_names")})
    q0 = cell.state()["position"]
    print("home:", [round(v, 3) for v in q0])
    cell.servo_start()
    t0 = time.monotonic()
    while (now := time.monotonic() - t0) < 3.0:
        times = [0.05 * (k + 1) for k in range(20)]
        pos = [[*q0[:5], q0[5] + 0.2 * math.sin(2 * math.pi * (now + t) / 3.0)] for t in times]
        cell.servo(times, pos)
        time.sleep(0.1)
    print("after wave:", [round(v, 3) for v in cell.state()["position"]])
    cell.servo_stop()
    cell.close()
