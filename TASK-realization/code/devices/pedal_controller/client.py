"""Laptop side: JetsonEventSource reads the Jetson event stream (KIT-ADR-005 amendment 3).

It is a SpaceMouseSource, so StartStopController works unchanged. Physical controls are mapped
to the logical button STOP_BUTTON (1) with mapping.yaml (STOP only, no START: pedal, SpaceMouse
left and right all STOP). The logical STOP is "pressed" while any of its controls is held.
Use it with StartStopController(src, on_start=lambda: None, on_stop=..., 0, 1); START_BUTTON (0) is never emitted.

Link loss: no line (heartbeat or event) for `hb_timeout_s` (2 s) or no connection = a LinkEvent
(up=False) is emitted. With stop_on_link_loss=True the logical STOP is also pressed (and released
when the link is back), so a StartStopController calls on_stop. Default False: nothing happens to
the robot on link loss unless the operator chooses it.
"""
from __future__ import annotations

import json
import logging
import os
import select
import socket
import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spacemouse"))
from base import SpaceMouseSource  # noqa: E402

log = logging.getLogger("spacemouse")
START_BUTTON, STOP_BUTTON = 0, 1
DEFAULT_HOST, DEFAULT_PORT = "192.168.252.29", 5590
DEFAULT_MAPPING = {"pedal": "stop", "sm_left": "stop", "sm_right": "stop"}
_HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class LinkEvent:
    up: bool
    t: float
    reason: str = ""


def load_mapping(path: Optional[str] = None) -> Dict[str, str]:
    """Read mapping.yaml (flat `name: action`); no yaml dependency needed."""
    path = path or os.path.join(_HERE, "mapping.yaml")
    out = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = (x.strip() for x in line.split(":", 1))
                out[k] = v
    for k, v in out.items():
        if v != "stop":   # owner decision (KIT-ADR-005 amendment 3): STOP only, there is no START
            raise ValueError(f"mapping {k}: unknown action {v!r}")
    return out


class JetsonEventSource(SpaceMouseSource):
    debounce_s = 0.0   # the Jetson reads evdev, which is clean

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, mapping: Optional[Dict[str, str]] = None,
                 stop_on_link_loss: bool = False, hb_timeout_s: float = 2.0,
                 backoff_s: tuple = (0.5, 1.0, 2.0, 4.0), debounce_s=None, clock=time.monotonic):
        super().__init__(debounce_s=debounce_s, clock=clock)
        self.host, self.port = host, port
        self.mapping = dict(mapping) if mapping is not None else load_mapping()
        self.stop_on_link_loss = stop_on_link_loss
        self.hb_timeout_s = hb_timeout_s
        self.backoff_s = backoff_s
        self.link_up = False
        self.devices: Dict[str, bool] = {}
        self._sock: Optional[socket.socket] = None
        self._buf = b""
        self._last_rx = 0.0
        self._attempt = 0
        self._next_try = 0.0
        self._t_start = 0.0
        self._link_known = False       # a LinkEvent was emitted at least once
        self._held: Dict[str, bool] = {}
        self._link_stop = False

    # ---- back end -----------------------------------------------------------------
    def _open(self) -> None:
        self._t_start = self._clock()
        self._next_try = 0.0
        self._attempt = 0
        self._link_known = False

    def _close(self) -> None:
        self._drop("closed", announce=False)

    def _drop(self, reason: str, announce: bool = True) -> None:
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock, self._buf = None, b""
        # release every held physical control so a logical button never sticks down
        for name in [n for n, d in self._held.items() if d]:
            self._physical(name, False)
        if announce:
            self._set_link(False, reason)

    def _set_link(self, up: bool, reason: str = "") -> None:
        if self._link_known and up == self.link_up:
            return
        self._link_known = True
        self.link_up = up
        self._emit(LinkEvent(up, self._clock(), reason))
        if self.stop_on_link_loss:
            if not up and not self._link_stop:
                self._link_stop = True
                self.feed_button(STOP_BUTTON, True)
            elif up and self._link_stop:
                self._link_stop = False
                self.feed_button(STOP_BUTTON, False)

    def _read(self) -> None:
        now = self._clock()
        if self._sock is None:
            if not self._link_known and now - self._t_start >= self.hb_timeout_s:
                self._set_link(False, "no connection")
            if now < self._next_try:
                time.sleep(0.01)
                return
            try:
                s = socket.create_connection((self.host, self.port), timeout=1.0)
                s.setblocking(False)
                self._sock, self._last_rx = s, now
                self._attempt = 0
            except OSError as e:
                delay = self.backoff_s[min(self._attempt, len(self.backoff_s) - 1)]
                self._attempt += 1
                self._next_try = now + delay
                log.debug("connect failed: %s", e)
            return
        r, _, _ = select.select([self._sock], [], [], 0.01)
        if r:
            try:
                data = self._sock.recv(4096)
            except BlockingIOError:
                data = None
            except OSError as e:
                return self._lost(f"socket error: {e}")
            if data == b"":
                return self._lost("server closed")
            if data:
                self._buf += data
                self._last_rx = self._clock()
                while b"\n" in self._buf:
                    line, self._buf = self._buf.split(b"\n", 1)
                    self._handle(line)
        if self._sock is not None and self._clock() - self._last_rx > self.hb_timeout_s:
            self._lost("heartbeat lost")

    def _lost(self, reason: str) -> None:
        self._drop(reason)
        self._next_try = self._clock() + self.backoff_s[0]

    def _handle(self, line: bytes) -> None:
        try:
            msg = json.loads(line)
            kind = msg["type"]
        except (ValueError, KeyError, TypeError):
            log.warning("bad line from Jetson: %r", line[:80])
            return
        if kind in ("hello", "hb"):
            if kind == "hb":
                self.devices = dict(msg.get("devices", {}))
            self._set_link(True, kind)
        elif kind == "btn":
            self._set_link(True, "btn")
            self._physical(str(msg.get("name")), bool(msg.get("down")))

    def _physical(self, name: str, down: bool) -> None:
        if name not in self.mapping:
            return
        self._held[name] = down
        any_down = self._link_stop or any(d for n, d in self._held.items() if d and n in self.mapping)
        if down and any_down and not self._logical_down(STOP_BUTTON):
            self.feed_button(STOP_BUTTON, True)
        elif not down and not any_down:
            self.feed_button(STOP_BUTTON, False)

    def _logical_down(self, logical: int) -> bool:
        return logical in self._announced or logical in self._pending
