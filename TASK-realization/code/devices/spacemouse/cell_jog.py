"""Back end for the SpaceMouse plugged into the cell's Jetson (read-only).

What the cell publishes (probed 2026-12-12, cell_api 0.4.0, Foxglove ws://<host>:8765):
  /jog/status   std_msgs/String, JSON: on, why, device, mode, speed, gripper_force, warnings, refused.
                NO button state. `mode` (translate / rotate / both) changes when button 1 is clicked.
  /jog/command  geometry_msgs/TwistStamped: the puck deflection as a velocity, published only
                while jogging is ON. Needs jog_start(), which this module never calls.
So real button press/release events are NOT available from the cell. This back end gives:
  * MotionEvent from /jog/command (only while somebody else has jogging on),
  * status via `.status` (latest /jog/status dict),
  * optionally (derive_clicks=True) a synthetic click of button 1 (index 0) each time `mode` changes.
Never use it as the STOP path. Read-only: it never sends anything but subscribe.
"""
from __future__ import annotations

import asyncio
import json
import struct
import threading
import time
from typing import Optional

from base import SpaceMouseSource


def cdr_string(buf: bytes) -> str:
    """std_msgs/String from a ROS 2 CDR (little endian) message."""
    n = struct.unpack_from("<I", buf, 4)[0]
    return buf[8:8 + max(n - 1, 0)].decode("utf-8", "replace")


def cdr_twist_stamped(buf: bytes):
    """geometry_msgs/TwistStamped -> (vx, vy, vz, wx, wy, wz)."""
    off = 4 + 8                              # header, stamp (sec, nanosec)
    n = struct.unpack_from("<I", buf, off)[0]
    off += 4 + n                             # frame_id incl. NUL
    off = 4 + ((off - 4 + 7) // 8) * 8       # align doubles to 8 from the payload start
    return struct.unpack_from("<6d", buf, off)


class CellJogSource(SpaceMouseSource):
    def __init__(self, host: str, port: int = 8765, derive_clicks: bool = False, **kw):
        super().__init__(**kw)
        self.url = f"ws://{host}:{port}"
        self.derive_clicks = derive_clicks
        self.status: Optional[dict] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ready = threading.Event()

    def _open(self) -> None:
        pass  # connection is made in the reader thread; failures land in .error

    # the base class polls _read(); here the whole read loop is one asyncio run
    def _read(self) -> None:
        asyncio.run(self._session())
        self._stop_evt.set()

    async def _session(self) -> None:
        import websockets
        async with websockets.connect(self.url, subprotocols=["foxglove.sdk.v1", "foxglove.websocket.v1"],
                                      open_timeout=8) as ws:
            subbed, ids = False, {}
            while not self._stop_evt.is_set():
                try:
                    m = await asyncio.wait_for(ws.recv(), 0.2)
                except asyncio.TimeoutError:
                    self.flush()
                    continue
                if isinstance(m, str):
                    d = json.loads(m)
                    if d.get("op") == "advertise" and not subbed:
                        want = [c for c in d["channels"] if c["topic"] in ("/jog/status", "/jog/command")]
                        ids = {i + 1: c["topic"] for i, c in enumerate(want)}
                        await ws.send(json.dumps({"op": "subscribe", "subscriptions": [
                            {"id": i + 1, "channelId": c["id"]} for i, c in enumerate(want)]}))
                        subbed = True
                elif m[0] == 1:
                    topic = ids.get(struct.unpack_from("<I", m, 1)[0])
                    self._handle(topic, m[13:])

    def _handle(self, topic: Optional[str], body: bytes) -> None:
        if topic == "/jog/status":
            st = json.loads(cdr_string(body))
            old, self.status = self.status, st
            if self.derive_clicks and old and old.get("mode") != st.get("mode"):
                now = time.monotonic()
                self.feed_button(0, True, now)
                self.feed_button(0, False, now + self.debounce_s)
        elif topic == "/jog/command":
            self.feed_motion(*cdr_twist_stamped(body))
