"""Hardware-free tests for joint_jog_log.py (fake Cell, temp dirs only)."""
import json
import math
import pathlib
import sys
import tempfile
import time
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import joint_jog_log as jj  # noqa: E402

START = [0.1, -0.5, 0.8, 0.0, 0.3, 0.2]


class FakeCell:
    def __init__(self, mode="ready", drift_joint=None, interrupt=False):
        self.pos, self.mode, self.drift_joint, self.interrupt = list(START), mode, drift_joint, interrupt
        self.stopped, self.calls, self.moving, self.polls = 0, [], False, 0

    def state(self):
        time.sleep(0.005)
        self.polls += 1
        if self.moving:
            if self.interrupt and self.polls > 3:
                raise KeyboardInterrupt
            if self.drift_joint is not None:
                self.pos[self.drift_joint] += math.radians(0.3)
        return {"position": list(self.pos), "velocity": [0.01] * 6, "effort": [0.1, 0.2, 0.3, 0.4, 0.5, -0.9],
                "tcp_pose": [0.3, 0, 0.2, 0, 0, 0, 1], "mode": self.mode, "moving": self.moving, "age_s": 0.01, "stamp": 1.0}

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        self.calls.append(("move_j", list(joints), speed))
        self.moving = True
        end = time.monotonic() + 0.15
        while time.monotonic() < end and self.stopped == 0:
            time.sleep(0.01)
        self.moving = False
        if self.stopped:
            raise RuntimeError("stopped")
        if self.drift_joint is None:
            self.pos = list(joints)
        return "target reached"

    def stop(self):
        self.stopped += 1
        return "stopped"

    def record_start(self, task):
        self.calls.append(("record_start", task))
        return "episode-1"

    def record_stop(self, keep=True, outcome=None, score=None):
        self.calls.append(("record_stop", keep, outcome))
        return "episode-1 kept"


def args(**kw):
    d = dict(host="h", port=1, joint=6, delta=5.0, speed=0.1, yes=True)
    d.update(kw)
    return types.SimpleNamespace(**d)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name) / "run"
        self.runs = pathlib.Path(self.tmp.name) / "RUNS.md"
        self.lines = []

    def tearDown(self):
        self.tmp.cleanup()

    def go(self, cell, **kw):
        return jj.run(cell, args(**kw), self.dir, self.runs, log=self.lines.append)


class RunTests(Base):
    def test_normal_run(self):
        cell = FakeCell()
        self.assertEqual(self.go(cell), 0)
        self.assertEqual(cell.stopped, 0)
        moves = [c for c in cell.calls if c[0] == "move_j"]
        self.assertEqual(len(moves), 2)
        out, back = moves[0][1], moves[1][1]
        self.assertAlmostEqual(out[5], START[5] + math.radians(5))
        self.assertEqual(out[:5], START[:5])
        self.assertEqual(back, START)
        self.assertIn(("record_stop", True, "success"), cell.calls)
        summary = json.loads((self.dir / "summary.json").read_text())
        self.assertEqual(summary["result"], "ok")
        self.assertEqual(summary["episode"], "episode-1")
        self.assertGreater(summary["samples"], 2)
        self.assertAlmostEqual(summary["max_abs_effort_moved_joint"], 0.9)
        self.assertTrue(all(abs(e) < 1e-9 for e in summary["return_error_deg"]))
        for name in ("start_state.json", "poll_samples.csv", "README.md"):
            self.assertTrue((self.dir / name).exists(), name)
        rows = (self.dir / "poll_samples.csv").read_text().splitlines()
        self.assertEqual(rows[0].split(",")[0:2], ["t_s", "phase"])
        self.assertGreater(len(rows), 3)
        runs = self.runs.read_text()
        self.assertTrue(runs.startswith("| Time | PC |"))
        self.assertEqual(len(runs.strip().splitlines()), 3)

    def test_not_ready_exits_3_without_moving(self):
        cell = FakeCell(mode="emergency_stop")
        self.assertEqual(self.go(cell), 3)
        self.assertEqual(cell.calls, [])
        self.assertTrue((self.dir / "start_state.json").exists())
        self.assertTrue(any("recover" in line for line in self.lines))
        self.assertFalse(self.runs.exists())

    def test_drift_calls_stop(self):
        cell = FakeCell(drift_joint=2)
        self.assertEqual(self.go(cell), 1)
        self.assertGreaterEqual(cell.stopped, 1)
        self.assertIn(("record_stop", True, "failure"), cell.calls)
        self.assertIn("ABORTED", self.runs.read_text())

    def test_ctrl_c_calls_stop(self):
        cell = FakeCell(interrupt=True)
        self.assertEqual(self.go(cell), 130)
        self.assertGreaterEqual(cell.stopped, 1)
        self.assertIn(("record_stop", True, "failure"), cell.calls)

    def test_cancel_at_prompt(self):
        cell = FakeCell()
        rc = jj.run(cell, args(yes=False), self.dir, self.runs, ask=lambda _: "no", log=self.lines.append)
        self.assertEqual(rc, 0)
        self.assertEqual(cell.calls, [])


class HelperTests(unittest.TestCase):
    start = [0.0] * 6

    def test_anomaly_checks(self):
        ok = [0, 0, 0, 0, 0, 3.0]
        self.assertIsNone(jj.check_anomaly(ok, self.start, 5, 5.0, "ready"))
        self.assertIn("mode", jj.check_anomaly(ok, self.start, 5, 5.0, "protective_stop"))
        self.assertIn("drifted", jj.check_anomaly([0, 0.6, 0, 0, 0, 3], self.start, 5, 5.0, "ready"))
        self.assertIn("outside", jj.check_anomaly([0, 0, 0, 0, 0, 6.5], self.start, 5, 5.0, "ready"))
        self.assertIn("outside", jj.check_anomaly([0, 0, 0, 0, 0, -1.5], self.start, 5, 5.0, "ready"))
        self.assertIn("outside", jj.check_anomaly([0, 0, 0, 0, 0, 1.5], self.start, 5, -5.0, "ready"))
        self.assertIn("took", jj.check_anomaly(ok, self.start, 5, 5.0, "ready", 20, 10))

    def test_timeout_and_csv(self):
        self.assertAlmostEqual(jj.move_timeout_s(5, 0.1), 3 * math.radians(5) / 0.1 + 3)
        row = jj.csv_row(1.0, "out", {"position": [0.0] * 6, "mode": "ready", "moving": True, "age_s": 0.1})
        self.assertEqual(len(row), len(jj.csv_header(6)))


if __name__ == "__main__":
    unittest.main()
