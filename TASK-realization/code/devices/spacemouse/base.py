"""Abstract SpaceMouse source: thread, subscribers, debounce.

A back end implements `_open()`, `_read()` and `_close()`. `_read()` blocks for at
most about 10 ms and calls `self.feed_button(...)` / `self.feed_motion(...)`.

Debounce: a press is announced only after it has been held `debounce_s` (50 ms,
like the organisers' jog). A release is announced only for a press that was
announced; a shorter press is dropped silently.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, Optional, Union

from events import ButtonEvent, MotionEvent

log = logging.getLogger("spacemouse")
Event = Union[ButtonEvent, MotionEvent]
Callback = Callable[[Event], None]


class SpaceMouseSource:
    debounce_s = 0.05

    def __init__(self, debounce_s: Optional[float] = None, clock: Callable[[], float] = time.monotonic):
        if debounce_s is not None:
            self.debounce_s = debounce_s
        self._clock = clock
        self._subs: Dict[int, tuple] = {}
        self._next_id = 0
        self._sub_lock = threading.Lock()
        self._pending: Dict[int, float] = {}   # button -> raw press time, not yet announced
        self._announced: set = set()
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self.error: Optional[BaseException] = None

    # ---- back end interface -------------------------------------------------
    def _open(self) -> None:
        raise NotImplementedError

    def _read(self) -> None:
        raise NotImplementedError

    def _close(self) -> None:
        pass

    # ---- subscribers ----------------------------------------------------------
    def subscribe(self, callback: Callback, kinds: Optional[tuple] = None) -> Callable[[], None]:
        """Register callback(event). Returns a function that unsubscribes it.

        `kinds` limits events, e.g. (ButtonEvent,). Callbacks run in the reader
        thread: keep them short. An exception in a callback is logged, not raised.
        """
        with self._sub_lock:
            sid = self._next_id
            self._next_id += 1
            self._subs[sid] = (callback, kinds)

        def unsubscribe() -> None:
            with self._sub_lock:
                self._subs.pop(sid, None)
        return unsubscribe

    def _emit(self, ev: Event) -> None:
        with self._sub_lock:
            subs = list(self._subs.values())
        for cb, kinds in subs:
            if kinds is not None and not isinstance(ev, kinds):
                continue
            try:
                cb(ev)
            except Exception:
                log.exception("spacemouse subscriber failed")

    # ---- feeding (called by back ends and by tests) ---------------------------
    def feed_motion(self, x, y, z, rx, ry, rz, t: Optional[float] = None) -> None:
        self._emit(MotionEvent(x, y, z, rx, ry, rz, self._clock() if t is None else t))

    def feed_button(self, button: int, pressed: bool, t: Optional[float] = None) -> None:
        t = self._clock() if t is None else t
        if pressed:
            if button not in self._pending and button not in self._announced:
                self._pending[button] = t
            self.flush(t)
        else:
            self.flush(t)  # a press held long enough is announced before its release
            if button in self._pending:        # too short: dropped
                del self._pending[button]
            elif button in self._announced:
                self._announced.discard(button)
                self._emit(ButtonEvent(button, False, t))

    def flush(self, now: Optional[float] = None) -> None:
        """Announce presses that have been held for the debounce time."""
        now = self._clock() if now is None else now
        for button, t0 in list(self._pending.items()):
            if now - t0 >= self.debounce_s:
                del self._pending[button]
                self._announced.add(button)
                self._emit(ButtonEvent(button, True, now))

    # ---- lifecycle --------------------------------------------------------------
    def start(self) -> "SpaceMouseSource":
        if self._thread and self._thread.is_alive():
            return self
        self._stop_evt.clear()
        self.error = None
        self._open()  # raises with a clear message when the device is missing
        self._thread = threading.Thread(target=self._loop, name=type(self).__name__, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        try:
            while not self._stop_evt.is_set():
                self._read()
                self.flush()
        except BaseException as e:  # noqa: BLE001 - keep the cause for the caller
            self.error = e
            log.error("spacemouse reader stopped: %s", e)
        finally:
            try:
                self._close()
            except Exception:
                log.exception("spacemouse close failed")

    def stop(self) -> None:
        self._stop_evt.set()
        th = self._thread
        if th and th is not threading.current_thread():
            th.join(timeout=2.0)
        self._thread = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def __enter__(self) -> "SpaceMouseSource":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
