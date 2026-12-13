"""Tests of guard.py (KIT-ADR-012). Run: ~/venvs/cell/bin/python -m unittest discover -s code/vision -p test_guard.py -t code/vision"""
import json
import math
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard as g  # noqa: E402

TASK = HERE.parents[1]
PROGRAMS = [TASK / "programs/pullplace-reference", TASK / "programs/pullplace-reference-run5b"]
Q = [0.0, 0.0, 0.0, 1.0]
NOM = [0.55, 0.0, 0.20] + Q


class Cell:
    def __init__(self):
        self.moves = []

    def move_l(self, pose, speed):
        self.moves.append((pose, speed))


class Box(unittest.TestCase):
    def test_box_contains_every_taught_pose(self):
        out = g.poses_outside_box(PROGRAMS)
        self.assertEqual(out, [], f"taught poses outside WORKSPACE_BOX (widen it consciously in guard.py): {out}")

    def test_recomputed_box_is_not_larger_than_constant_by_much(self):
        box, poses = g.box_from_programs(PROGRAMS, 0.030, floor=g.TABLE_Z + 0.010)
        self.assertGreater(len(poses), 20)
        for k in "xyz":
            self.assertAlmostEqual(box[k][1], g.WORKSPACE_BOX[k][1], delta=0.002)
        for k in "xy":
            self.assertAlmostEqual(box[k][0], g.WORKSPACE_BOX[k][0], delta=0.002)

    def test_a_pose_outside_is_named(self):
        d = pathlib.Path(tempfile.mkdtemp()) / "prog"
        d.mkdir()
        (d / "key_poses.json").write_text(json.dumps({"items": [{"kind": "pose", "name": "far", "tcp_pose": [0.9, 0.0, 0.2] + Q}]}))
        self.assertEqual([x[1] for x in g.poses_outside_box([d])], ["far"])


class Check(unittest.TestCase):
    def test_incident_target_rejected(self):
        r = g.check_target([0.795, 0.425, -0.102] + Q, NOM, "correction")
        self.assertFalse(r.ok)
        self.assertTrue(any("workspace box" in x for x in r.reasons) and any("from the nominal" in x for x in r.reasons), r.reasons)

    def test_below_table_floor(self):
        self.assertFalse(g.check_target([0.55, 0.0, g.TABLE_Z + 0.005] + Q, NOM, "look").ok)
        # fingertips 6.8 mm below the TCP: TCP at table + 15 mm puts them 8.2 mm above the table, under the 10 mm margin
        self.assertFalse(g.check_target([0.55, 0.0, g.TABLE_Z + 0.015] + Q, NOM, "look").ok)
        self.assertTrue(g.check_target([0.55, 0.0, g.TABLE_Z + 0.020] + Q, NOM, "look").ok)

    def test_correction_distance(self):
        self.assertFalse(g.check_target([0.59, 0.0, 0.20] + Q, NOM, "correction").ok)
        self.assertTrue(g.check_target([0.552, 0.0, 0.20] + Q, NOM, "correction").ok)

    def test_correction_vs_current(self):
        cur = [0.50, 0.0, 0.20] + Q
        self.assertFalse(g.check_target([0.552, 0.0, 0.20] + Q, NOM, "correction", current_pose=cur).ok)

    def test_rotation_limit(self):
        h = math.radians(15) / 2
        self.assertFalse(g.check_target(NOM[:3] + [math.sin(h), 0, 0, math.cos(h)], NOM, "offset").ok)

    def test_nan_inf_rejected(self):
        self.assertFalse(g.check_target([float("nan"), 0, 0.2] + Q, NOM, "look").ok)
        self.assertFalse(g.check_target([0.5, float("inf"), 0.2] + Q, NOM, "look").ok)
        self.assertFalse(g.check_target(NOM[:6], NOM, "look").ok)

    def test_quality(self):
        t = [0.551, 0.0, 0.20] + Q
        self.assertTrue(g.check_target(t, NOM, "correction", quality=0.8, min_quality=0.7).ok)
        self.assertFalse(g.check_target(t, NOM, "correction", quality=0.5, min_quality=0.7).ok)
        self.assertFalse(g.check_target(t, NOM, "correction", quality=None, min_quality=0.7).ok)
        self.assertFalse(g.check_target(t, NOM, "correction", quality=float("nan"), min_quality=0.7).ok)
        self.assertTrue(g.check_target(t, NOM, "correction").ok)  # no threshold given: quality not checked

    def test_q_and_minus_q(self):
        q = [0.1, 0.2, 0.3, 0.9]
        n = math.sqrt(sum(v * v for v in q))
        q = [v / n for v in q]
        self.assertAlmostEqual(g.rotation_deg(q, [-v for v in q]), 0.0, places=4)
        self.assertTrue(g.check_target(NOM[:3] + [-v for v in q], NOM[:3] + q, "offset").ok)


class Move(unittest.TestCase):
    def test_reject_sends_nothing_and_reports(self):
        cell, lines, rp = Cell(), [], pathlib.Path(tempfile.mkdtemp()) / "sub" / "r.jsonl"
        r = g.guarded_move_l(cell, [0.795, 0.425, -0.102] + Q, 0.01, NOM, "correction", log=lines.append, report_path=rp)
        self.assertFalse(r.ok)
        self.assertEqual(cell.moves, [])
        self.assertTrue(lines[0].startswith("GUARD REJECT correction: "))
        rec = json.loads(rp.read_text().splitlines()[0])
        self.assertEqual(rec["kind"], "correction")
        self.assertTrue(rec["reasons"])

    def test_ok_moves_once(self):
        cell = Cell()
        r = g.guarded_move_l(cell, [0.552, 0.0, 0.20] + Q, 0.01, NOM, "correction", report_path="/nonexistent/never")
        self.assertTrue(r.ok)
        self.assertEqual(len(cell.moves), 1)


if __name__ == "__main__":
    unittest.main()
