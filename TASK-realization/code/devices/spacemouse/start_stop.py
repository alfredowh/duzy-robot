"""StartStopController: one button starts the work, another stops it (KIT-ADR-005)."""
from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from events import ButtonEvent

log = logging.getLogger("spacemouse")


class StartStopController:
    """Binds two buttons of a source to on_start / on_stop.

    Stop wins over start: a start press is ignored while the stop button is held,
    and a stop press is never ignored. on_stop runs in the reader thread, first
    and synchronously: keep it fast and safe (intended: cell.stop()). on_start
    runs in its own thread so a slow start can never delay a stop; if a stop
    arrives, a start that has not begun yet is cancelled.
    """

    def __init__(self, source, on_start: Callable[[], None], on_stop: Callable[[], None],
                 start_button: int = 0, stop_button: int = 1):
        if start_button == stop_button:
            raise ValueError("start_button and stop_button must differ")
        self.source = source
        self.on_start, self.on_stop = on_start, on_stop
        self.start_button, self.stop_button = start_button, stop_button
        self._stop_held = False
        self._unsub: Optional[Callable[[], None]] = None
        self._cancel = threading.Event()
        self.last_stop_error: Optional[BaseException] = None

    def attach(self) -> "StartStopController":
        if self._unsub is None:
            self._unsub = self.source.subscribe(self._on_event, kinds=(ButtonEvent,))
        return self

    def detach(self) -> None:
        if self._unsub:
            self._unsub()
            self._unsub = None

    def _on_event(self, ev: ButtonEvent) -> None:
        if ev.button == self.stop_button:
            self._stop_held = ev.pressed
            if ev.pressed:
                self._cancel.set()
                try:
                    self.on_stop()
                except Exception as e:  # a failing stop must be seen, never swallowed silently
                    self.last_stop_error = e
                    log.exception("on_stop failed")
        elif ev.button == self.start_button and ev.pressed:
            if self._stop_held:
                return
            self._cancel.clear()
            threading.Thread(target=self._run_start, daemon=True).start()

    def _run_start(self) -> None:
        if self._cancel.is_set() or self._stop_held:
            return
        try:
            self.on_start()
        except Exception:
            log.exception("on_start failed")

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
