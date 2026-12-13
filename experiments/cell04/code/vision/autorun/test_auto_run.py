"""Offline tests of auto_run.py / analyse_run.py. Run: ~/venvs/cell/bin/python -m unittest discover -s code/vision/autorun -t code/vision"""
import json
import pathlib
import random
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import analyse_run as an  # noqa: E402
import auto_run as ar  # noqa: E402
from servo import goals  # noqa: E402

P5 = ar.TASK / "programs/pullplace-reference"
P5B = ar.TASK / "programs/pullplace-reference-run5b"


def st(name, rc=0):
    return {"name": name, "rc": rc}


class Outcome(unittest.TestCase):
    ok = [st(n) for n in ar.STAGES]

    def test_success(self):
        self.assertEqual(ar.evaluate_end(self.ok, True, False), ("success", None))

    def test_rc_failure_named(self):
        self.assertEqual(ar.evaluate_end([st("grasp"), st("pull_out", 1)], None, None), ("failure", "pull_out"))
        self.assertEqual(ar.evaluate_end(self.ok[:2] + [st("transit", 1)], True, None), ("failure", "transit"))

    def test_not_holding_after_pull_out(self):
        self.assertEqual(ar.evaluate_end(self.ok[:2], False, None), ("failure", "pull_out"))

    def test_still_holding_after_release(self):
        self.assertEqual(ar.evaluate_end(self.ok, True, True), ("failure", "insert"))

    def test_unreached_stage(self):
        self.assertEqual(ar.evaluate_end(self.ok[:3], True, None), ("failure", "insert"))

    def test_run_names_end_and_stage(self):
        ends = [{"end": "A", "outcome": "success", "failing": None}, {"end": "B", "outcome": "failure", "failing": "transit"}]
        self.assertEqual(ar.evaluate_run(ends), ("failure", "B:transit"))
        self.assertEqual(ar.evaluate_run(ends[:1]), ("success", None))

    def test_grip(self):
        self.assertTrue(ar.grip_ok({"width": 0.012, "holding": True}))
        self.assertFalse(ar.grip_ok({"width": 0.012, "holding": False}))
        self.assertFalse(ar.grip_ok({"width": 0.02, "holding": True}))
        self.assertTrue(ar.grip_ok({"width": 0.0119, "grip_detected": True}))  # gripper_state() field, 2026-12-12 22:31
        self.assertFalse(ar.grip_ok({"width": None, "holding": True}))


class Offsets(unittest.TestCase):
    def test_bounds(self):
        rng = random.Random(1)
        for _ in range(500):
            o = ar.sample_offsets(rng)
            self.assertLessEqual(abs(o["dx_mm"]), 3.0)
            self.assertLessEqual(abs(o["dy_mm"]), 3.0)
            self.assertLessEqual(abs(o["dz_mm"]), 2.0)
            self.assertLessEqual(abs(o["yaw_deg"]), 3.0)

    def test_seed_repeats(self):
        self.assertEqual(ar.sample_offsets(random.Random(5)), ar.sample_offsets(random.Random(5)))

    def test_offset_pose(self):
        t = [0.5, 0.1, 0.2, 0.0, 0.0, 0.0, 1.0]
        p = ar.offset_pose(t, {"dx_mm": 2, "dy_mm": -1, "dz_mm": 1, "yaw_deg": 2})
        self.assertAlmostEqual(p[0], 0.502)
        self.assertAlmostEqual(p[1], 0.099)
        self.assertAlmostEqual(p[2], 0.201)
        self.assertAlmostEqual(p[5], __import__("math").sin(__import__("math").radians(1)), 6)
        self.assertAlmostEqual(sum(v * v for v in p[3:]), 1.0, 9)

    def test_only_lin_poses_move(self):
        kp = json.loads((P5 / "key_poses.json").read_text())
        kp2, applied, skipped = ar.apply_offsets(kp, {"approach1", "lin_at_port2"}, {"dx_mm": 2, "dy_mm": 0, "dz_mm": 0, "yaw_deg": 0})
        self.assertEqual(applied, ["lin_at_port2"])
        self.assertEqual(skipped, ["approach1"])
        by = lambda k, n: next(i for i in k["items"] if i.get("name") == n)
        self.assertEqual(by(kp2, "approach1")["tcp_pose"], by(kp, "approach1")["tcp_pose"])
        self.assertAlmostEqual(by(kp2, "lin_at_port2")["tcp_pose"][0] - by(kp, "lin_at_port2")["tcp_pose"][0], 0.002)
        self.assertEqual(by(kp2, "lin_at_port2")["joints"], by(kp, "lin_at_port2")["joints"])


class Specs(unittest.TestCase):
    def test_run5_stages(self):
        s = ar.stage_specs(P5)
        self.assertEqual([(x["from_pose"], x["to_pose"]) for x in s],
                         [(None, "approach1"), ("approach1", "lift_up"), ("lift_up", "lin_at_port2"), ("lin_at_port2", None)])

    def test_fallback_without_stages_json_and_custom_map(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "key_poses.json").write_text((P5 / "key_poses.json").read_text())
            self.assertEqual(goals.stage_map(d)["grasp"], "approach1")
            (d / "stages.json").write_text(json.dumps({"grasp": "pre_connector1", "pull_out_end": "pull_out"}))
            s = ar.stage_specs(d)
            self.assertEqual(s[0]["to_pose"], "pre_connector1")
            self.assertEqual(s[1]["to_pose"], "pull_out")
            self.assertEqual(s[2]["to_pose"], "lin_at_port2")  # key missing: default
            (d / "stages.json").write_text(json.dumps({"grasp": "nope"}))
            with self.assertRaises(ValueError):
                ar.stage_specs(d)


class FakeCell:
    def __init__(self, img, holds=(True, False)):
        self.img, self.calls, self.grips = img, [], list(holds)

    def state(self):
        return {"moving": False, "mode": "ready", "tcp_pose": [0.5, 0, 0.2, 0, 0, 0, 1], "current": [0.1] * 6,
                "position": [0.0] * 6, "target_position": [0.001] * 6}

    def image_array(self, cam):
        self.calls.append("image")
        return self.img

    def gripper_state(self):
        h = self.grips.pop(0)
        return {"width": 0.012 if h else 0.09, "holding": h}

    def record_start(self, task):
        self.calls.append(("record_start", task))
        return "ep1"

    def record_stop(self, keep=True, outcome=None, score=None):
        self.calls.append(("record_stop", outcome, score))
        return "stopped"


class Flow(unittest.TestCase):
    def runner_with(self, fail_at=None):
        seen = []

        def run(cmd, env, logf, echo):
            seen.append(cmd)
            n = len(seen)
            if "--dry-run" in cmd:
                return 0, ["plan: 3 step(s), mode key poses", "estimated total 12 s"]
            return (1 if fail_at == n else 0), ["step"]
        return run, seen

    def make(self, programs, dry, fail_at=None, holds=(True, False, True, False), offsets="none"):
        import cv2
        tmp = tempfile.mkdtemp()
        img, _ = goals.load_goal("pullplace-reference", "grasp")
        args = ar.parse(["--program", "x", "--offsets", offsets] + (["--dry-run"] if dry else []))
        run, seen = self.runner_with(fail_at)
        cell = None if dry else FakeCell(img, holds)
        r = ar.Runner(args, programs, tmp, cell, random.Random(2), lambda s: None, run)
        r.runs_md = pathlib.Path(tmp) / "RUNS.md"
        return r, seen, cell, tmp

    def test_dry_run_makes_no_cell_call_and_no_token(self):
        r, seen, cell, _ = self.make([P5], True)
        rec = r.one_run(1)
        self.assertEqual(rec["outcome"], "success")
        self.assertEqual(len(seen), 4)
        for cmd in seen:
            self.assertIn("--dry-run", cmd)
            self.assertNotIn("--yes", cmd)
            self.assertIn("--no-cell-record", cmd)

    def test_two_ends_one_recording(self):
        r, seen, cell, _ = self.make([P5, P5B], False)
        rec = r.one_run(1)
        self.assertEqual(rec["outcome"], "success", rec)
        self.assertEqual([c[0] for c in cell.calls if isinstance(c, tuple)], ["record_start", "record_stop"])
        self.assertEqual(len(seen), 8)
        self.assertEqual([e["end"] for e in rec["ends"]], ["A", "B"])
        self.assertTrue(all("--yes" in c for c in seen))

    def test_replay_failure_aborts_names_stage(self):
        r, seen, cell, _ = self.make([P5, P5B], False, fail_at=3)
        rec = r.one_run(1)
        self.assertEqual((rec["outcome"], rec["failing"]), ("failure", "A:transit"))
        self.assertEqual(len(seen), 3)  # nothing after the failed stage, end B never started
        self.assertEqual(cell.calls[-1][1], "failure")

    def test_not_holding_after_pull_out(self):
        r, seen, cell, _ = self.make([P5], False, holds=(False,))
        rec = r.one_run(1)
        self.assertEqual(rec["failing"], "A:pull_out")
        self.assertEqual(len(seen), 2)

    def test_out_of_box_offset_is_guard_reject_and_nothing_runs(self):
        orig = ar.sample_offsets
        ar.sample_offsets = lambda rng, bounds=None: {"dx_mm": 50.0, "dy_mm": 0.0, "dz_mm": 0.0, "yaw_deg": 0.0}
        try:
            r, seen, cell, tmp = self.make([P5], False, offsets="small")
            r.guard_report = pathlib.Path(tmp) / "rej.jsonl"
            rec = r.one_run(1)
        finally:
            ar.sample_offsets = orig
        self.assertEqual(rec["outcome"], "guard_reject")
        self.assertEqual(seen, [])  # replay never called
        self.assertEqual(cell.calls, [])  # no recording either
        self.assertTrue(r.guard_report.is_file())
        an.write_run_analysis(rec, pathlib.Path(tmp) / "a.md")

    def test_small_offsets_pass_the_guard(self):
        r, seen, cell, _ = self.make([P5], False, offsets="small")
        self.assertEqual(r.one_run(1)["outcome"], "success")

    def test_analysis_files(self):
        r, seen, cell, tmp = self.make([P5], False)
        rec = r.one_run(1)
        (pathlib.Path(tmp) / "runs.jsonl").write_text(json.dumps(rec, default=str) + "\n")
        an.write_run_analysis(rec, pathlib.Path(tmp) / "a.md")
        an.write_session(pathlib.Path(tmp) / "runs.jsonl", pathlib.Path(tmp) / "README.md", "cmd")
        txt = (pathlib.Path(tmp) / "README.md").read_text()
        self.assertIn("successful 1", txt)
        self.assertIn("A:grasp", txt)


if __name__ == "__main__":
    unittest.main()
