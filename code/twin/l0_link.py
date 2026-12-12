"""The laptop's side of the Jetson L0 watchdog (l0_watchdog.py, README_l0.md): arm it with the plan before play(),
start it as play() begins (play's on_start), heartbeats every 0.1 s while playing, disarm after.

    l0 = JetsonL0("192.168.x.y:5591")
    l0.arm(traj, band=0.05, lag_s=0.1)       # waits for the watchdog's ack; raises if none
    log, outcome = play(cell, traj, ..., on_start=l0.on_start)
    l0.disarm()
"""

from __future__ import annotations

import json
import socket
import threading
import time
import zlib

UDP_MAX = 65000


class JetsonL0:
    def __init__(self, address: str, default_port: int = 5591, heartbeat_s: float = 0.1):
        host, _, port = address.partition(":")
        self.addr = (host, int(port or default_port))
        self.heartbeat_s = heartbeat_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.began: float | None = None
        self.started = False  # the watchdog acked "start"
        self.halt = threading.Event()
        self.thread: threading.Thread | None = None

    def _send(self, msg: dict) -> None:
        data = json.dumps(msg).encode()
        if len(data) > 1200:
            data = zlib.compress(data, 9)
        if len(data) > UDP_MAX:
            raise ValueError(f"L0 {msg['cmd']}: {len(data)} bytes, more than one UDP datagram: a shorter plan")
        self.sock.sendto(data, self.addr)

    def _acks(self, timeout_s: float) -> list[dict]:
        """The acks that arrive within timeout_s (0: those already waiting)."""
        out = []
        self.sock.settimeout(timeout_s)  # 0: non-blocking
        try:
            while True:
                data, _ = self.sock.recvfrom(65535)
                out.append(json.loads(data))
                self.sock.settimeout(0.0)
        except (BlockingIOError, TimeoutError, ValueError):
            return out

    def _ask(self, msg: dict, tries: int = 5, wait_s: float = 0.3) -> dict:
        self._acks(0)  # old acks away
        for _ in range(tries):
            self._send(msg)
            for ack in self._acks(wait_s):
                if ack.get("ack") == msg["cmd"]:
                    return ack
        raise RuntimeError(f"the Jetson L0 watchdog at {self.addr[0]}:{self.addr[1]} didn't ack {msg['cmd']!r}")

    def arm(self, traj, band: float, lag_s: float) -> dict:
        plan = [[round(t, 4), [round(v, 5) for v in q]] for t, q in traj]
        return self._ask({"cmd": "arm", "traj": plan, "band": band, "lag_s": lag_s})

    def on_start(self, began: float) -> None:
        """play()'s on_start: "start" now (never blocks), then the heartbeat thread."""
        self.began, self.started = began, False
        try:
            self._send({"cmd": "start", "t": time.monotonic() - began})
        except OSError:
            pass
        self.halt.clear()
        self.thread = threading.Thread(target=self._beat, name="L0 heartbeat", daemon=True)
        self.thread.start()

    def _beat(self) -> None:
        """Every heartbeat_s: "start" again until acked, then "ping"; both carry the play's time."""
        warned = False
        while not self.halt.wait(self.heartbeat_s):
            if not self.started:
                self.started = any(a.get("ack") == "start" and a.get("armed") for a in self._acks(0))
            try:
                self._send({"cmd": "ping" if self.started else "start", "t": time.monotonic() - self.began})
            except OSError:
                pass
            if not self.started and not warned and time.monotonic() - self.began > 1.0:
                warned = True
                print("WARNING: the Jetson L0 watchdog hasn't acked start after 1 s", flush=True)

    def disarm(self) -> None:
        self.halt.set()
        if self.thread:
            self.thread.join(timeout=1.0)
        self._ask({"cmd": "disarm"})
