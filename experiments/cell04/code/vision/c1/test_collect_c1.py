"""Offline tests of geometry.py and collect_c1.py with a fake cell. Run: ~/venvs/cell/bin/python -m unittest discover -s code/vision/c1 -t code/vision/c1"""
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import collect_c1 as cc  # noqa: E402
import geometry as geo  # noqa: E402

TAUGHT = [0.548, 0.080, 0.0047, 0.6724125954691671, 0.7304633539574299, 0.08072956677601002, 0.08813244026939396]


class FakeCell:
    def __init__(self, pose, mode="ready", fail_after=None, land_err=0.0):
        self.pose, self.mode, self.moves, self.calls, self.stopped = list(pose), mode, [], [], False
        self.fail_after, self.land_err, self._moving = fail_after, land_err, 0

    def state(self):
        self.calls.append("state")
        moving = self._moving > 0
        self._moving = max(0, self._moving - 1)
        return {"tcp_pose": list(self.pose), "moving": moving, "mode": self.mode, "position": [0] * 6, "target_position": [0] * 6, "current": [0] * 6}

    def move_l(self, pose, speed=0.0, acc=0.0):
        if self.fail_after is not None and len([m for m in self.moves]) >= self.fail_after:
            raise RuntimeError("cell fault")
        self.moves.append((list(pose), speed))
        self.pose = geo.displace(pose, [self.land_err, 0, 0, 0])
        self._moving = 2

    def move_j(self, joints, speed=0.0, acc=0.0):
        self.moves.append(("j", speed))
        self._moving = 1

    def image(self, cam):
        return b"\xff\xd8" + cam.encode() + b"\xff\xd9"

    def stop(self):
        self.stopped = True


class Geometry(unittest.TestCase):
    def test_roundtrip(self):
        rng = random.Random(1)
        for _ in range(50):
            o = cc.sample_offset(rng, {"xy_mm": 8, "z_mm": 8, "yaw_deg": 8})
            cur = geo.displace(TAUGHT, o)
            c = geo.correction(cur, TAUGHT)
            self.assertLess(c["tilt_deg"], 1e-6)
            back = geo.displace(cur, c)
            t, a = geo.distance(back, TAUGHT)
            self.assertLess(t, 1e-6)
            self.assertLess(a, 1e-6)

    def test_sign_pure_translation(self):
        cur = geo.displace(TAUGHT, {"dx_mm": 5, "dy_mm": -2, "dz_mm": 1, "dyaw_deg": 0})
        c = geo.correction(cur, TAUGHT)
        self.assertAlmostEqual(c["dx_mm"], -5, 6)
        self.assertAlmostEqual(c["dy_mm"], 2, 6)
        self.assertAlmostEqual(c["dz_mm"], -1, 6)
        self.assertAlmostEqual(c["dyaw_deg"], 0, 6)

    def test_yaw_turns_the_frame(self):
        cur = geo.displace(TAUGHT, {"dx_mm": 5, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 90})
        c = geo.correction(cur, TAUGHT)
        self.assertAlmostEqual(c["dyaw_deg"], -90, 5)
        # the commanded +5 mm along taught x is along the displaced -y axis after a +90 deg turn, so the way back is +... in the displaced frame: (0, +5)?
        self.assertAlmostEqual(c["dx_mm"], 0, 5)
        self.assertAlmostEqual(abs(c["dy_mm"]), 5, 5)
        self.assertAlmostEqual(c["dy_mm"], 5, 5)

    def test_clamp(self):
        b, w = cc.clamp_bounds(20, 9, 30)
        self.assertEqual(b, {"xy_mm": 8.0, "z_mm": 8.0, "yaw_deg": 8.0})
        self.assertEqual(len(w), 3)
        b, w = cc.clamp_bounds(6, 3, 5)
        self.assertEqual((b["xy_mm"], w), (6.0, []))


class Plan(unittest.TestCase):
    def test_bounds_and_determinism(self):
        b = {"xy_mm": 6.0, "z_mm": 3.0, "yaw_deg": 5.0}
        p1, p2 = cc.plan(TAUGHT, 200, 7, b), cc.plan(TAUGHT, 200, 7, b)
        self.assertEqual(p1, p2)
        for it in p1:
            o = it["offset"]
            self.assertLessEqual(abs(o["dx_mm"]), 6)
            self.assertLessEqual(abs(o["dy_mm"]), 6)
            self.assertLessEqual(abs(o["dz_mm"]), 3)
            self.assertLessEqual(abs(o["dyaw_deg"]), 5)
            cc.check_target(TAUGHT, it["target"])

    def test_check_target_rejects_far(self):
        far = geo.displace(TAUGHT, {"dx_mm": 30, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
        with self.assertRaises(ValueError):
            cc.check_target(TAUGHT, far)
        with self.assertRaises(ValueError):
            cc.check_target(TAUGHT, geo.displace(TAUGHT, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 20}))

    def test_stage_of(self):
        pdir = cc.resolve_program(cc.DEFAULT_PROGRAM)
        self.assertEqual(cc.stage_of(pdir, "approach1"), "grasp")
        self.assertEqual(cc.stage_of(pdir, "lin_at_port2"), "pre_insert")


class Collect(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())

    def make(self, cell, n=4):
        items = cc.plan(TAUGHT, n, 3, {"xy_mm": 6.0, "z_mm": 3.0, "yaw_deg": 5.0})
        col = cc.Collector(cell, TAUGHT, "approach1", "grasp", self.tmp / "ds", 0.05, 0.3, log=lambda *_: None, sleep=lambda s: None)
        return col, items

    def test_samples_speed_return_and_label(self):
        cell = FakeCell(TAUGHT)
        col, items = self.make(cell)
        rows = col.run(items)
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(cell.moves), 8)  # out and back
        self.assertTrue(all(sp <= 0.01 for _, sp in cell.moves), "speed capped at 0.01 m/s")
        for k in range(4):
            self.assertEqual(cell.moves[2 * k + 1][0], TAUGHT)  # returns to the taught pose between samples
        for row, it in zip(rows, items):
            c = geo.correction(it["target"], TAUGHT)
            for key in geo.KEYS:
                self.assertAlmostEqual(row["label"][key], c[key], 6)
                self.assertAlmostEqual(row["label_from_cmd"][key], c[key], 6)
            # the label is the opposite sign of the commanded offset in the no-yaw part
            o = it["offset"]
            self.assertAlmostEqual(row["label"]["dz_mm"], -o["dz_mm"], 6)
            self.assertAlmostEqual(row["label"]["dyaw_deg"], -o["dyaw_deg"], 6)
        lines = [json.loads(l) for l in (self.tmp / "ds" / "labels.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0]["stage"], "grasp")
        self.assertEqual((self.tmp / "ds" / lines[0]["cam2"]).read_bytes()[:2], b"\xff\xd8")
        self.assertTrue((self.tmp / "ds" / lines[0]["cam1"]).is_file())

    def test_label_is_measured_not_commanded(self):
        cell = FakeCell(TAUGHT, land_err=0.5)  # lands 0.5 mm off along tool x
        col, items = self.make(cell, 1)
        row = col.run(items)[0]
        self.assertNotAlmostEqual(row["label"]["dx_mm"], row["label_from_cmd"]["dx_mm"], 3)
        self.assertAlmostEqual(row["label"]["dx_mm"] - row["label_from_cmd"]["dx_mm"], -0.5, 3)

    def test_refuses_when_not_at_taught_pose(self):
        far = geo.displace(TAUGHT, {"dx_mm": 20, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
        col, items = self.make(FakeCell(far))
        with self.assertRaises(RuntimeError):
            col.run(items)

    def test_speed_argument_is_capped(self):
        cell = FakeCell(TAUGHT)
        col = cc.Collector(cell, TAUGHT, "approach1", "grasp", self.tmp / "d2", 0.5, 0.3, log=lambda *_: None, sleep=lambda s: None)
        col.run(cc.plan(TAUGHT, 1, 1, {"xy_mm": 1, "z_mm": 1, "yaw_deg": 1}))
        self.assertTrue(all(sp <= 0.01 for _, sp in cell.moves))


class GuardWiring(unittest.TestCase):
    def test_sample_outside_box_aborts_without_move(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        bad = [0.9, 0.0, 0.2] + TAUGHT[3:]
        cell = FakeCell(bad)
        col = cc.Collector(cell, bad, "approach1", "grasp", tmp / "ds", 0.05, 0.3, log=lambda *_: None, sleep=lambda s: None, guard_report=tmp / "r.jsonl")
        with self.assertRaises(RuntimeError):
            col.run(cc.plan(bad, 1, 1, {"xy_mm": 1, "z_mm": 1, "yaw_deg": 1}))
        self.assertEqual(cell.moves, [])
        self.assertTrue((tmp / "r.jsonl").is_file())


class Main(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.lock = self.tmp / "motion.lock"
        self._lp = cc.lock_path
        cc.lock_path = lambda: self.lock
        import board_ref  # the default program is taught for the OLD board: the board gate (tested in code/vision/test_board_ref.py) is opened here
        self._cb = board_ref.check_program_board
        board_ref.check_program_board = lambda p, world=None: (True, {"reason": "test", "d_mm": 0.0, "dyaw_deg": 0.0})

    def tearDown(self):
        cc.lock_path = self._lp
        import board_ref
        board_ref.check_program_board = self._cb

    def test_dry_run_calls_nothing(self):
        def boom(a):
            raise AssertionError("the cell must not be called in a dry run")
        self.assertEqual(cc.main(["--samples", "3", "--seed", "1"], cell_factory=boom), 0)
        self.assertFalse(self.lock.exists())

    def test_live_needs_go(self):
        cell = FakeCell(cc.goals.pose_item(cc.goals.load_key_poses(str(cc.resolve_program(cc.DEFAULT_PROGRAM))), "approach1")["tcp_pose"])
        rc = cc.main(["--live", "--pose", "approach1", "--samples", "1", "--out-root", str(self.tmp / "o")], ask=lambda *_: "no", cell_factory=lambda a: cell)
        self.assertEqual(rc, 3)
        self.assertEqual(cell.moves, [])

    def test_live_run_lock_and_dataset(self):
        taught = cc.goals.pose_item(cc.goals.load_key_poses(str(cc.resolve_program(cc.DEFAULT_PROGRAM))), "approach1")["tcp_pose"]
        cell = FakeCell(taught)
        seen = []
        orig = cell.move_l

        def spy(*a, **k):
            seen.append(self.lock.is_file())
            return orig(*a, **k)
        cell.move_l = spy
        rc = cc.main(["--live", "--yes", "--pose", "approach1", "--samples", "2", "--seed", "5", "--out-root", str(self.tmp / "o"), "--settle", "0"],
                     cell_factory=lambda a: cell, sleep=lambda s: None)
        self.assertEqual(rc, 0)
        self.assertTrue(all(seen) and seen)
        self.assertFalse(self.lock.exists(), "lock removed on exit")
        ds = next((self.tmp / "o").iterdir())
        meta = json.loads((ds / "meta.json").read_text())
        self.assertEqual((meta["stage"], meta["samples_done"]), ("grasp", 2))
        self.assertEqual(meta["bounds"], {"xy_mm": 6.0, "z_mm": 3.0, "yaw_deg": 5.0})

    def test_lock_held_refuses(self):
        self.lock.write_text(json.dumps({"pid": os.getpid(), "program": "other", "since": "x"}))
        with self.assertRaises(RuntimeError):
            cc.take_lock("x", self.lock)
        self.lock.write_text(json.dumps({"pid": 99999999, "program": "dead", "since": "x"}))  # stale pid
        cc.take_lock("x", self.lock)
        self.assertEqual(json.loads(self.lock.read_text())["pid"], os.getpid())

    def test_error_stops_and_drops_lock(self):
        taught = cc.goals.pose_item(cc.goals.load_key_poses(str(cc.resolve_program(cc.DEFAULT_PROGRAM))), "approach1")["tcp_pose"]
        cell = FakeCell(taught, fail_after=2)
        rc = cc.main(["--live", "--yes", "--pose", "approach1", "--samples", "5", "--out-root", str(self.tmp / "o"), "--settle", "0"],
                     cell_factory=lambda a: cell, sleep=lambda s: None)
        self.assertEqual(rc, 1)
        self.assertTrue(cell.stopped)
        self.assertFalse(self.lock.exists())

    def test_not_ready(self):
        cell = FakeCell(TAUGHT, mode="disabled")
        self.assertEqual(cc.main(["--live", "--yes", "--pose", "approach1"], cell_factory=lambda a: cell), 3)
        self.assertEqual(cell.moves, [])


if __name__ == "__main__":
    unittest.main()
