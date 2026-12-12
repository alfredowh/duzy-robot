"""Tests with a fake TCP server; no hardware, no robot."""
import json
import socket
import threading
import time

import pytest

from client import STOP_BUTTON, START_BUTTON, JetsonEventSource, LinkEvent, load_mapping
from events import ButtonEvent
from start_stop import StartStopController


class FakeServer:
    def __init__(self, port=0):
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(2)
        self.srv.settimeout(0.2)
        self.port = self.srv.getsockname()[1]
        self.conn = None
        self.alive = True
        threading.Thread(target=self._acc, daemon=True).start()

    def _acc(self):
        while self.alive:
            try:
                self.conn, _ = self.srv.accept()
                self.send({"type": "hello", "version": 1})
            except (socket.timeout, OSError):
                pass

    def send(self, obj):
        self.conn.sendall((json.dumps(obj) + "\n").encode())

    def raw(self, b):
        self.conn.sendall(b)

    def drop(self):
        self.conn.close()

    def close(self):
        self.alive = False
        self.srv.close()


def wait(cond, t=3.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


def make(server, **kw):
    kw.setdefault("hb_timeout_s", 0.5)
    kw.setdefault("backoff_s", (0.05, 0.1))
    src = JetsonEventSource("127.0.0.1", server.port, **kw)
    ev = []
    src.subscribe(ev.append)
    return src, ev


def btn(name, down):
    return {"type": "btn", "name": name, "code": "X", "down": down}


def test_mapping_file():
    assert load_mapping() == {"pedal": "stop", "sm_left": "stop", "sm_right": "stop"}


def test_parsing_and_mapping(server):
    src, ev = make(server)
    with src:
        assert wait(lambda: src.link_up and server.conn)
        server.send(btn("sm_right", True))
        server.send(btn("sm_right", False))
        server.send(btn("pedal", True))
        server.send(btn("pedal", False))
        server.send(btn("unknown", True))
        assert wait(lambda: len([e for e in ev if isinstance(e, ButtonEvent)]) == 4)
    got = [(e.button, e.pressed) for e in ev if isinstance(e, ButtonEvent)]
    assert got == [(STOP_BUTTON, True), (STOP_BUTTON, False), (STOP_BUTTON, True), (STOP_BUTTON, False)]


def test_two_stop_controls_share_logical_button(server):
    src, ev = make(server)
    with src:
        assert wait(lambda: src.link_up)
        for m in (btn("pedal", True), btn("sm_left", True), btn("pedal", False), btn("sm_left", False)):
            server.send(m)
        assert wait(lambda: len([e for e in ev if isinstance(e, ButtonEvent)]) == 2)
    got = [(e.button, e.pressed) for e in ev if isinstance(e, ButtonEvent)]
    assert got == [(STOP_BUTTON, True), (STOP_BUTTON, False)]


def test_start_in_mapping_rejected(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("pedal: start\n")
    with pytest.raises(ValueError):
        load_mapping(str(p))


def test_split_and_bad_lines(server):
    src, ev = make(server)
    with src:
        assert wait(lambda: src.link_up)
        server.raw(b"not json\n")
        line = (json.dumps(btn("pedal", True)) + "\n").encode()
        server.raw(line[:10])
        time.sleep(0.05)
        server.raw(line[10:])
        assert wait(lambda: any(isinstance(e, ButtonEvent) for e in ev))


def test_start_stop_controller_integration(server):
    calls = []
    src, _ = make(server)
    with src, StartStopController(src, lambda: calls.append("start"), lambda: calls.append("stop"), 0, 1):
        assert wait(lambda: src.link_up)
        server.send(btn("pedal", True))
        assert wait(lambda: "stop" in calls)


def test_heartbeat_loss_emits_link_lost_without_stop_by_default(server):
    calls = []
    src, ev = make(server)
    with src, StartStopController(src, lambda: None, lambda: calls.append("stop"), 0, 1):
        assert wait(lambda: src.link_up)
        server.send({"type": "hb", "seq": 1, "devices": {"pedal": True}})
        assert wait(lambda: src.devices == {"pedal": True})
        # silence from now on
        assert wait(lambda: any(isinstance(e, LinkEvent) and not e.up for e in ev), 3)
        assert calls == []


def test_stop_on_link_loss_flag(server):
    calls = []
    src, ev = make(server, stop_on_link_loss=True)
    with src, StartStopController(src, lambda: None, lambda: calls.append("stop"), 0, 1):
        assert wait(lambda: src.link_up)
        assert wait(lambda: "stop" in calls, 3)


def test_reconnect_after_drop(server):
    src, ev = make(server)
    with src:
        assert wait(lambda: src.link_up)
        server.drop()
        assert wait(lambda: not src.link_up)
        assert wait(lambda: src.link_up, 5)   # the fake server accepts again
        server.send(btn("sm_right", True))
        assert wait(lambda: any(isinstance(e, ButtonEvent) for e in ev))


def test_held_control_released_on_link_loss(server):
    src, ev = make(server)
    with src:
        assert wait(lambda: src.link_up)
        server.send(btn("pedal", True))
        assert wait(lambda: any(isinstance(e, ButtonEvent) for e in ev))
        server.drop()
        assert wait(lambda: any(isinstance(e, ButtonEvent) and not e.pressed for e in ev))


def test_no_server_reports_link_lost():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    src = JetsonEventSource("127.0.0.1", port, hb_timeout_s=0.3, backoff_s=(0.05,))
    ev = []
    src.subscribe(ev.append)
    with src:
        assert wait(lambda: any(isinstance(e, LinkEvent) and not e.up for e in ev))
