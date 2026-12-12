"""Back end for a SpaceMouse plugged into THIS computer: hidapi, else Linux evdev."""
from __future__ import annotations

import os
import struct
import time
from typing import Optional

from base import SpaceMouseSource

VENDORS = (0x256F, 0x046D)  # 3Dconnexion (current), Logitech (old SpaceMouse / SpaceNavigator)

UDEV_RULE = (
    '# /etc/udev/rules.d/99-spacemouse.rules  (then: sudo udevadm control --reload && sudo udevadm trigger,\n'
    '# unplug and replug the SpaceMouse)\n'
    'KERNEL=="hidraw*", ATTRS{idVendor}=="256f", MODE="0660", TAG+="uaccess"\n'
    'KERNEL=="hidraw*", ATTRS{idVendor}=="046d", MODE="0660", TAG+="uaccess"\n'
    'SUBSYSTEM=="input", ATTRS{idVendor}=="256f", MODE="0660", TAG+="uaccess"\n'
    'SUBSYSTEM=="input", ATTRS{idVendor}=="046d", MODE="0660", TAG+="uaccess"\n'
)


class SpaceMouseNotFound(RuntimeError):
    pass


class SpaceMousePermission(RuntimeError):
    pass


def permission_help() -> str:
    return "No permission to open the SpaceMouse. Add this udev rule and replug it:\n" + UDEV_RULE


class HidDecoder:
    """Decodes 3Dconnexion HID reports (report id 1 = translation, 2 = rotation, 3 = buttons).

    Translation and rotation are 3 x int16 little endian. Some devices send all six
    axes in report 1 (12 bytes). Buttons are a bitmask, bit 0 = button 0.
    Returns a list of ("motion", (x,y,z,rx,ry,rz)) / ("button", index, pressed).
    """

    def __init__(self):
        self.axes = [0, 0, 0, 0, 0, 0]
        self.mask = 0

    def decode(self, data) -> list:
        data = bytes(data)
        out: list = []
        if len(data) < 2:
            return out
        rid, body = data[0], data[1:]
        if rid == 1 and len(body) >= 12:
            self.axes = list(struct.unpack_from("<6h", body))
            out.append(("motion", tuple(self.axes)))
        elif rid == 1 and len(body) >= 6:
            self.axes[0:3] = struct.unpack_from("<3h", body)
            out.append(("motion", tuple(self.axes)))
        elif rid == 2 and len(body) >= 6:
            self.axes[3:6] = struct.unpack_from("<3h", body)
            out.append(("motion", tuple(self.axes)))
        elif rid == 3:
            mask = int.from_bytes(body, "little")
            changed = mask ^ self.mask
            for bit in range(len(body) * 8):
                if changed >> bit & 1:
                    out.append(("button", bit, bool(mask >> bit & 1)))
            self.mask = mask
        return out


EVDEV_AXES = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}  # REL_X..REL_RZ -> x,y,z,rx,ry,rz
BTN_MISC = 0x100


class LocalHidSource(SpaceMouseSource):
    """backend: "auto" (hidapi, then evdev), "hidapi" or "evdev"."""

    def __init__(self, backend: str = "auto", path: Optional[str] = None, **kw):
        super().__init__(**kw)
        self.backend, self.path = backend, path
        self._dev = None
        self._kind = None
        self._dec = HidDecoder()
        self._axes = [0.0] * 6

    def _open(self) -> None:
        errors = []
        if self.backend in ("auto", "hidapi"):
            try:
                self._open_hid()
                return
            except (SpaceMouseNotFound, SpaceMousePermission, ImportError) as e:
                errors.append(f"hidapi: {e}")
                if isinstance(e, SpaceMousePermission) and self.backend == "hidapi":
                    raise
        if self.backend in ("auto", "evdev"):
            try:
                self._open_evdev()
                return
            except (SpaceMouseNotFound, SpaceMousePermission, ImportError) as e:
                errors.append(f"evdev: {e}")
        msg = "No usable SpaceMouse on this computer.\n  " + "\n  ".join(errors)
        if any("ermission" in e for e in errors):
            msg += "\n" + permission_help()
        raise SpaceMouseNotFound(msg)

    def _open_hid(self) -> None:
        import hid  # pip install hidapi
        infos = [d for v in VENDORS for d in hid.enumerate(v, 0)]
        if self.path:
            infos = [d for d in infos if d["path"] == self.path.encode()]
        if not infos:
            raise SpaceMouseNotFound("no 3Dconnexion HID device (vendor 0x256f / 0x046d) found")
        d = hid.device()
        try:
            d.open_path(infos[0]["path"])
        except (OSError, IOError) as e:
            raise SpaceMousePermission(f"{e}") from e
        d.set_nonblocking(1)
        self._dev, self._kind = d, "hidapi"

    def _open_evdev(self) -> None:
        import evdev  # pip install evdev
        paths = [self.path] if self.path else evdev.list_devices()
        denied = False
        for p in paths:
            try:
                dev = evdev.InputDevice(p)
            except PermissionError:
                denied = True
                continue
            except OSError:
                continue
            if dev.info.vendor in VENDORS and evdev.ecodes.EV_REL in dev.capabilities():
                self._dev, self._kind = dev, "evdev"
                return
        if denied:
            raise SpaceMousePermission("cannot open /dev/input/event* (permission denied)")
        raise SpaceMouseNotFound("no 3Dconnexion input device in /dev/input/event*")

    def _read(self) -> None:
        if self._kind == "hidapi":
            data = self._dev.read(64)
            if not data:
                time.sleep(0.005)
                return
            for item in self._dec.decode(data):
                if item[0] == "motion":
                    self.feed_motion(*item[1])
                else:
                    self.feed_button(item[1], item[2])
        else:
            import select
            import evdev
            r, _, _ = select.select([self._dev.fd], [], [], 0.01)
            if not r:
                return
            for ev in self._dev.read():
                if ev.type == evdev.ecodes.EV_REL and ev.code in EVDEV_AXES:
                    self._axes[EVDEV_AXES[ev.code]] = ev.value
                elif ev.type == evdev.ecodes.EV_SYN:
                    self.feed_motion(*self._axes)
                elif ev.type == evdev.ecodes.EV_KEY and ev.code >= BTN_MISC:
                    self.feed_button(ev.code - BTN_MISC, ev.value != 0)

    def _close(self) -> None:
        if self._dev is not None:
            try:
                self._dev.close()
            finally:
                self._dev = None
