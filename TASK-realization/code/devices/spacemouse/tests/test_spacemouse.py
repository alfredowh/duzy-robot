import json
import struct
import threading
import time

from base import SpaceMouseSource
from cell_jog import CellJogSource, cdr_string, cdr_twist_stamped
from events import ButtonEvent, MotionEvent
from local_hid import HidDecoder
from start_stop import StartStopController


class FakeSource(SpaceMouseSource):
    """No hardware: tests call feed_button / flush with explicit times."""
    def _open(self): pass
    def _read(self): time.sleep(0.005)


def collect(src, **kw):
    got = []
    src.subscribe(got.append, **kw)
    return got


def test_debounce_press_needs_50ms():
    s = FakeSource(); got = collect(s)
    s.feed_button(0, True, 1.000)
    assert got == []
    s.flush(1.049); assert got == []
    s.flush(1.050)
    assert got == [ButtonEvent(0, True, 1.050)]
    s.feed_button(0, False, 1.2)
    assert got[-1] == ButtonEvent(0, False, 1.2)


def test_short_press_dropped_no_release():
    s = FakeSource(); got = collect(s)
    s.feed_button(0, True, 1.0); s.feed_button(0, False, 1.03)
    s.flush(2.0)
    assert got == []


def test_release_after_long_press_announces_press_first():
    s = FakeSource(); got = collect(s)
    s.feed_button(1, True, 1.0); s.feed_button(1, False, 1.5)
    assert [(e.pressed) for e in got] == [True, False]


def test_subscribe_unsubscribe_and_kinds():
    s = FakeSource()
    all_ev, btn = [], []
    un = s.subscribe(all_ev.append)
    s.subscribe(btn.append, kinds=(ButtonEvent,))
    s.feed_motion(1, 2, 3, 4, 5, 6, 0.0)
    assert len(all_ev) == 1 and btn == []
    un()
    s.feed_motion(0, 0, 0, 0, 0, 0, 0.1)
    assert len(all_ev) == 1


def test_bad_subscriber_does_not_break_others():
    s = FakeSource(); got = collect(s)
    s.subscribe(lambda e: 1 / 0)
    s.feed_motion(0, 0, 0, 0, 0, 0, 0.0)
    assert len(got) == 1


def test_thread_context_manager_flushes_real_time():
    got = []
    with FakeSource() as s:
        s.subscribe(got.append)
        s.feed_button(0, True)
        time.sleep(0.2)
        assert s.running
    assert not s.running
    assert got and got[0].pressed


def press(s, b, t0, hold=0.1):
    s.feed_button(b, True, t0); s.feed_button(b, False, t0 + hold)


def test_start_and_stop_callbacks():
    s = FakeSource(); calls = []
    done = threading.Event()
    c = StartStopController(s, lambda: (calls.append("start"), done.set()), lambda: calls.append("stop")).attach()
    press(s, 0, 1.0)
    assert done.wait(1)
    press(s, 1, 2.0)
    assert calls == ["start", "stop"]


def test_stop_wins_over_start_while_stop_held():
    s = FakeSource(); calls = []
    StartStopController(s, lambda: calls.append("start"), lambda: calls.append("stop")).attach()
    s.feed_button(1, True, 1.0); s.flush(1.1)          # stop held
    press(s, 0, 1.2)                                   # start pressed meanwhile
    time.sleep(0.1)
    assert calls == ["stop"]


def test_stop_cancels_pending_start_and_survives_failing_stop():
    s = FakeSource(); calls = []
    gate = threading.Event()
    def slow_start():
        gate.wait(1); calls.append("start")
    def bad_stop():
        calls.append("stop"); raise RuntimeError("boom")
    c = StartStopController(s, slow_start, bad_stop).attach()
    press(s, 0, 1.0)
    press(s, 1, 2.0)           # stop runs synchronously although start is blocked
    assert calls == ["stop"] and isinstance(c.last_stop_error, RuntimeError)
    gate.set(); time.sleep(0.1)


def test_detach_stops_events():
    s = FakeSource(); calls = []
    c = StartStopController(s, lambda: None, lambda: calls.append("stop")).attach()
    c.detach(); press(s, 1, 1.0)
    assert calls == []


def test_hid_decoder_sample_reports():
    d = HidDecoder()
    r1 = bytes([1]) + struct.pack("<3h", 100, -200, 350)
    assert d.decode(r1) == [("motion", (100, -200, 350, 0, 0, 0))]
    r2 = bytes([2]) + struct.pack("<3h", 1, 2, -3)
    assert d.decode(r2) == [("motion", (100, -200, 350, 1, 2, -3))]
    assert d.decode(bytes([3, 0b01])) == [("button", 0, True)]
    assert d.decode(bytes([3, 0b11])) == [("button", 1, True)]
    assert d.decode(bytes([3, 0b10])) == [("button", 0, False)]
    assert d.decode(bytes([3, 0b00])) == [("button", 1, False)]
    assert d.decode(bytes([9, 1, 2])) == []


def cdr_str(text):
    b = text.encode() + b"\0"
    return b"\x00\x01\x00\x00" + struct.pack("<I", len(b)) + b


def cdr_twist(vals, frame="base"):
    f = frame.encode() + b"\0"
    body = struct.pack("<iI", 1, 2) + struct.pack("<I", len(f)) + f
    body += b"\0" * ((-len(body)) % 8)
    return b"\x00\x01\x00\x00" + body + struct.pack("<6d", *vals)


def test_cdr_decoding_matches_probe_sample():
    st = {"on": False, "mode": "translate", "device": "spacemouse"}
    assert json.loads(cdr_string(cdr_str(json.dumps(st)))) == st
    assert cdr_twist_stamped(cdr_twist((0.1, 0.2, 0.3, 1, 2, 3))) == (0.1, 0.2, 0.3, 1, 2, 3)


def test_cell_jog_no_buttons_unless_derived():
    plain = CellJogSource("x"); got = collect(plain)
    plain._handle("/jog/status", cdr_str(json.dumps({"mode": "translate"})))
    plain._handle("/jog/status", cdr_str(json.dumps({"mode": "rotate"})))
    plain._handle("/jog/command", cdr_twist((1, 0, 0, 0, 0, 0)))
    assert [type(e) for e in got] == [MotionEvent]       # no ButtonEvent from the cell
    d = CellJogSource("x", derive_clicks=True); got = collect(d)
    d._handle("/jog/status", cdr_str(json.dumps({"mode": "translate"})))
    d._handle("/jog/status", cdr_str(json.dumps({"mode": "rotate"})))
    assert [(e.button, e.pressed) for e in got] == [(0, True), (0, False)]
