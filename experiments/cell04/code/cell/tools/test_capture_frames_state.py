"""Run: ~/venvs/cell/bin/python -m unittest test_capture_frames_state (fake cell, no network)."""
import json
import pathlib
import tempfile
import threading
import types
import unittest

from cell_api import CellError

import capture_frames_state as c


class FakeCell:
    """Only the read calls exist: a motion call would raise AttributeError."""
    def __init__(self, stop=None, dead=()):
        self.stop, self.dead, self.images = stop, dead, 0

    def capabilities(self):
        return {"robot": "fake", "speed": float("inf")}

    def state(self):
        return {"stamp": 1.0, "position": [0.0] * 6, "current": [float("nan")] * 6, "mode": "ready",
                "extras": {"estimated_tcp_wrench_2": 6.5}}

    def gripper_state(self):
        return {"width": 0.05, "grip_detected": False, "left_proximity": float("nan")}

    def image(self, camera):
        if camera in self.dead:
            raise CellError(f"{camera} does not answer")
        self.images += 1
        if self.stop and self.images == 2:
            self.stop.set()
        return b"\xff\xd8jpeg"


def rows(out):
    return [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]


class RecordTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = pathlib.Path(tmp.name)

    def test_one_row_and_one_image_per_camera_per_tick(self):
        n, reason = c.record(FakeCell(), self.out, ["cam1", "cam2"], interval=0, count=2)
        self.assertEqual((n, reason), (2, "count reached"))
        r = rows(self.out)
        self.assertEqual(sorted(r[1]["images"]), ["cam1", "cam2"])
        self.assertTrue(all((self.out / i["file"]).read_bytes() for x in r for i in x["images"].values()))
        self.assertEqual(r[0]["state"]["current"], [None] * 6)
        self.assertEqual(r[0]["state"]["estimated_tcp_wrench"], [None, None, 6.5, None, None, None])
        self.assertIsNone(r[0]["gripper"]["left_proximity"])

    def test_stop_finishes_the_tick_in_progress(self):
        stop = threading.Event()
        self.assertEqual(c.record(FakeCell(stop), self.out, interval=0, stop=stop)[0], 2)
        self.assertEqual(len(rows(self.out)), 2)

    def test_slow_ping_ends_before_the_next_cell_call(self):
        pings = iter([20.0, 450.0])
        cell = FakeCell()
        n, reason = c.record(cell, self.out, interval=0, ping=lambda: next(pings))
        self.assertEqual((n, reason, cell.images), (1, "ping 450 ms", 1))

    def test_lost_ping_ends(self):
        self.assertEqual(c.record(FakeCell(), self.out, ping=lambda: None), (0, "ping lost"))

    def test_failed_call_ends_at_once(self):
        n, reason = c.record(FakeCell(dead=("cam2",)), self.out, ["cam1", "cam2"], interval=0)
        self.assertEqual(n, 0)
        self.assertTrue(reason.startswith("cell calls failed"))

    def test_ping_parses_time_and_loss(self):
        def run(code, text):
            return lambda *a, **k: types.SimpleNamespace(returncode=code, stdout=text)
        self.assertEqual(c.ping_ms("h", run(0, "64 bytes: icmp_seq=1 ttl=64 time=12.3 ms")), 12.3)
        self.assertIsNone(c.ping_ms("h", run(1, "")))


if __name__ == "__main__":
    unittest.main()
