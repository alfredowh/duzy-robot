"""Unit tests for op_check.py decision rules with fake inputs (no cell, no Cosmos, no stream).
    cd code/vision/autorun && ~/venvs/cell/bin/python -m unittest test_op_check"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import op_check as oc  # noqa: E402


def holder(state):
    return lambda im: None if state == "DOWN" else {"state": state, "votes": [state] * 3, "ms": 5}


HOLD = {"width": 0.0125, "grip_detected": True}


class Decide(unittest.TestCase):
    def test_all_ok_proceeds(self):
        self.assertEqual(oc.decide([oc.chk("a", 1, 1, True), oc.chk("b", 1, 1, True, oc.SOFT)]), "proceed")

    def test_hard_fail_aborts_even_on_attempt_1(self):
        self.assertEqual(oc.decide([oc.chk("a", 0, 1, False, oc.HARD), oc.chk("b", 0, 1, False, oc.SOFT)]), "abort")

    def test_soft_fail_retries_once_then_aborts(self):
        c = [oc.chk("offset_mm", 4.0, "<= 3", False, oc.SOFT)]
        self.assertEqual(oc.decide(c, attempt=1), "retry")
        self.assertEqual(oc.decide(c, attempt=2), "abort")

    def test_unknown_hard_retries_then_aborts(self):
        c = [oc.chk("cosmos", None, "EMPTY", None, oc.HARD)]
        self.assertEqual(oc.decide(c, 1), "retry")
        self.assertEqual(oc.decide(c, 2), "abort")

    def test_warn_and_info_never_change_the_decision(self):
        c = [oc.chk("a", 1, 1, True), oc.chk("force", 99, "<= 10", False, oc.WARN), oc.chk("x", None, "", None, oc.INFO)]
        self.assertEqual(oc.decide(c), "proceed")


class GraspPull(unittest.TestCase):
    """im = a lift_up view with the holder column free (no plug standing); occl = the column hidden (arm in view)"""
    def setUp(self):
        p = mock.patch.dict(os.environ, {"CAM1_MOUNT": "20261212-0000"})   # the archived mount: the old column test
        p.start()
        self.addCleanup(p.stop)
        self.im = HolderUpright().frame("empty")
        self.occl = np.zeros((600, 960, 3), np.uint8)

    def run_(self, g, state):
        return oc.after_grasp_pull(g, self.im, holder=holder(state))

    def test_held_and_empty_proceeds(self):
        self.assertEqual(self.run_(HOLD, "EMPTY")["decision"], "proceed")

    def test_no_grip_aborts(self):
        self.assertEqual(self.run_({"width": 0.0125, "grip_detected": False}, "EMPTY")["decision"], "abort")

    def test_width_outside_10_14_aborts(self):
        self.assertEqual(self.run_({"width": -0.0013, "grip_detected": True}, "EMPTY")["decision"], "abort")
        self.assertEqual(self.run_({"width": 0.0145, "grip_detected": True}, "EMPTY")["decision"], "abort")

    def test_cosmos_full_with_free_column_is_only_a_warning(self):
        # KIT-ADR-008 am.7 (2026-12-13 00:58): the numeric column test decides, Cosmos FULL is a warning
        self.assertEqual(self.run_(HOLD, "FULL")["decision"], "proceed")

    def test_cosmos_down_with_occluded_column_retries_then_aborts(self):
        self.assertEqual(oc.after_grasp_pull(HOLD, self.occl, holder=holder("DOWN"))["decision"], "retry")
        self.assertEqual(oc.after_grasp_pull(HOLD, self.occl, attempt=2, holder=holder("DOWN"))["decision"], "abort")

    def test_occluded_column_and_cosmos_empty_proceeds(self):
        self.assertEqual(oc.after_grasp_pull(HOLD, self.occl, holder=holder("EMPTY"))["decision"], "proceed")

    def test_cosmos_down_with_free_column_lets_the_numeric_checks_decide(self):
        free = HolderUpright().frame("empty")
        self.assertEqual(oc.after_grasp_pull(HOLD, free, holder=holder("DOWN"))["decision"], "proceed")

    def test_plug_still_standing_aborts_even_if_cosmos_says_empty(self):
        up = HolderUpright().frame("upright")
        self.assertEqual(oc.after_grasp_pull(HOLD, up, holder=holder("EMPTY"))["decision"], "abort")

    def test_cosmos_full_with_free_column_proceeds(self):
        free = HolderUpright().frame("empty")
        self.assertEqual(oc.after_grasp_pull(HOLD, free, holder=holder("FULL"))["decision"], "proceed")

    def test_holding_alias_and_missing_gripper(self):
        self.assertEqual(self.run_({"width": 0.012, "holding": True}, "EMPTY")["decision"], "proceed")
        self.assertEqual(self.run_({}, "EMPTY")["decision"], "retry")

    def test_result_shape(self):
        r = self.run_(HOLD, "EMPTY")
        self.assertEqual(set(r) >= {"op", "decision", "checks", "evidence", "ms"}, True)
        for c in r["checks"]:
            self.assertTrue({"name", "value", "expect", "ok"} <= set(c))


class HolderUpright(unittest.TestCase):
    """the column test on synthetic frames: background = the stored column, a vertical bar = upright, a diagonal bar = lying"""

    def setUp(self):
        p = mock.patch.dict(os.environ, {"CAM1_MOUNT": "20261212-0000"})   # the archived mount: the old column test
        p.start()
        self.addCleanup(p.stop)

    def frame(self, kind):
        bg = oc.cv2.imread(str(oc.REFS / "holder_column_bg.png"), oc.cv2.IMREAD_GRAYSCALE)
        im = np.full((600, 960), 200, np.uint8)
        y0, y1, x0, x1 = oc.COL_ROI
        im[y0:y1, x0:x1] = bg
        if kind == "upright":
            im[y0:y1, 643:657] = 90
            im[y0:y1, 642] = 30
            im[y0:y1, 657] = 30
        elif kind == "lying":
            for i in range(40):
                im[y1 - 25 + i // 4, x0 + i: x0 + i + 10] = 90
        elif kind == "arm":
            im[y0:y1, x0:x1 - 10] = 40
        return oc.cv2.cvtColor(im, oc.cv2.COLOR_GRAY2BGR)

    def test_states(self):
        self.assertEqual(oc.holder_column(self.frame("upright"))["state"], "UPRIGHT")
        self.assertEqual(oc.holder_column(self.frame("lying"))["state"], "NOT_UPRIGHT")
        self.assertEqual(oc.holder_column(self.frame("empty"))["state"], "NOT_UPRIGHT")
        self.assertEqual(oc.holder_column(self.frame("arm"))["state"], "OCCLUDED")

    def test_decisions(self):
        self.assertEqual(oc.holder_upright("after_put_back", self.frame("upright"), holder=holder("EMPTY"))["decision"], "proceed",
                         "Cosmos is a warning only here")
        self.assertEqual(oc.holder_upright("after_put_back", self.frame("lying"), holder=holder("FULL"))["decision"], "abort")
        self.assertEqual(oc.holder_upright("after_put_back", self.frame("arm"))["decision"], "retry")
        self.assertEqual(oc.holder_upright("after_put_back", self.frame("arm"), attempt=2)["decision"], "abort")


class HolderUprightNewMount(unittest.TestCase):
    """new cam1 mount (20261213-0539): holder_upright check = upright_check against the sim EMPTY reference (VISION_BACKEND=sim)"""
    SIM = oc.REFS / "sim"

    def setUp(self):
        p = mock.patch.dict(os.environ, {"CAM1_MOUNT": oc.CAM1_MOUNT_NEW, "VISION_BACKEND": "sim"})
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop("OP_CHECK_PROGRAM", None)

    def img(self, name):
        return oc.cv2.imread(str(self.SIM / name))

    def test_mount_override_and_world_model(self):
        self.assertTrue(oc.new_mount())
        with mock.patch.dict(os.environ, {"CAM1_MOUNT": "20261212-0000"}):
            self.assertFalse(oc.new_mount())
        os.environ.pop("CAM1_MOUNT")
        self.assertEqual(oc.cam1_mount(), oc.CAM1_MOUNT_NEW)   # read from the world model / calibration folder

    def test_seated_proceeds(self):
        r = oc.holder_upright("before_round", self.img("cam1_full_home_a.jpg"))
        self.assertEqual(r["decision"], "proceed")
        c = r["checks"][0]
        self.assertEqual((c["name"], c["value"], c["ok"], c["severity"]), ("holder_upright", "UPRIGHT", True, oc.HARD))
        self.assertEqual(oc.holder_upright("after_put_back", self.img("cam1_full_home_b.jpg"))["decision"], "proceed")

    def test_empty_does_not_proceed(self):
        r = oc.holder_upright("before_round", self.img("cam1_empty_home_b.jpg"))
        self.assertEqual(r["decision"], "abort")
        self.assertEqual(r["checks"][0]["value"], "NOT_UPRIGHT")
        self.assertIs(r["checks"][0]["ok"], False)

    def test_unsure_retries_then_aborts(self):
        busy = self.img("cam1_full_home_a.jpg").copy()
        busy[60:190, 330:465] = 30          # the arm fills the search box
        r = oc.holder_upright("before_round", busy)
        self.assertEqual(r["checks"][0]["value"], "UNSURE")
        self.assertEqual(r["decision"], "retry")
        self.assertEqual(oc.holder_upright("before_round", busy, attempt=2)["decision"], "abort")

    def test_cell_without_empty_reference_is_unsure(self):
        with mock.patch.dict(os.environ, {"VISION_BACKEND": "cell"}), mock.patch.object(oc, "REFS", pathlib.Path(tempfile.mkdtemp())):
            r = oc.holder_upright("before_round", self.img("cam1_full_home_a.jpg"))
        self.assertEqual(r["checks"][0]["value"], "UNSURE")
        self.assertIn("no EMPTY reference", r["checks"][0]["reason"])
        self.assertEqual(r["decision"], "retry")

    def test_program_env_override(self):
        with mock.patch.dict(os.environ, {"OP_CHECK_PROGRAM": "programs/does-not-exist"}):
            r = oc.holder_upright("before_round", self.img("cam1_full_home_a.jpg"))
        self.assertEqual(r["checks"][0]["value"], "UNSURE")

    def test_after_grasp_pull_holder_must_be_empty(self):
        g = {"width": 0.0125, "grip_detected": True}
        r = oc.after_grasp_pull(g, self.img("cam1_empty_home_b.jpg"), holder=holder("EMPTY"))
        self.assertEqual(r["decision"], "proceed")
        c = [c for c in r["checks"] if c["name"] == "holder_empty"][0]
        self.assertIs(c["ok"], True)
        r = oc.after_grasp_pull(g, self.img("cam1_full_home_a.jpg"), holder=holder("EMPTY"))
        self.assertEqual(r["decision"], "abort")
        self.assertEqual([c for c in r["checks"] if c["name"] == "holder_empty"][0]["value"], "UPRIGHT")

    def test_after_grasp_pull_lying_is_not_ok_and_unsure_is_none(self):
        g = {"width": 0.0125, "grip_detected": True}
        lying = self.img("cam1_empty_home_a.jpg").copy()
        lying[95:125, 380:440] = 20          # a dark blob in the search box, off the axis direction
        with mock.patch.object(oc, "holder_upright_new", return_value={"state": "NOT_UPRIGHT", "reason": "plug tilted or lying"}):
            r = oc.after_grasp_pull(g, lying, holder=holder("EMPTY"))
        self.assertEqual(r["decision"], "abort")
        with mock.patch.object(oc, "holder_upright_new", return_value={"state": "UNSURE", "reason": "occluded or arm in view"}):
            r = oc.after_grasp_pull(g, lying, holder=holder("EMPTY"))
        c = [c for c in r["checks"] if c["name"] == "holder_empty"][0]
        self.assertIsNone(c["ok"])
        self.assertEqual(c["severity"], oc.INFO)
        self.assertEqual(r["decision"], "proceed")     # Cosmos EMPTY decides alone (as with OCCLUDED before)
        self.assertEqual(oc.after_grasp_pull(g, lying, holder=None)["decision"], "retry")


class Approach(unittest.TestCase):
    def test_offset_to_mm(self):
        self.assertAlmostEqual(oc.px_to_mm(9.0, 0.0)[0], 3.0)
        self.assertIn("UNCALIBRATED", oc.px_to_mm(1, 1)[1])
        mm, src = oc.px_to_mm(4.0, 0.0, {"Jinv": [[0.5, 0], [0, 0.5]]})
        self.assertEqual((mm, src), (2.0, "measured"))

    def test_decision_from_fake_offsets(self):
        def run(mm_ok, scale_ok, ncc_ok, attempt=1):
            c = [oc.chk("offset_mm", 0, "", mm_ok, oc.SOFT), oc.chk("view_scale", 1, "", scale_ok, oc.SOFT),
                 oc.chk("plug_between_fingers_ncc", 0.9, "", ncc_ok, oc.SOFT), oc.chk("cosmos", "EMPTY", "FULL", False, oc.WARN)]
            return oc.decide(c, attempt)
        self.assertEqual(run(True, True, True), "proceed")
        self.assertEqual(run(False, True, True), "retry")
        self.assertEqual(run(False, True, True, 2), "abort")
        self.assertEqual(run(True, False, True), "retry")
        self.assertEqual(run(True, True, False), "retry")

    def test_same_frame_proceeds(self):
        import goals
        try:
            g, _ = goals.load_goal("pullplace-reference", "grasp")
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"no goal frame: {e}")
        r = oc.after_approach(g, g)
        self.assertEqual(r["decision"], "proceed", r)


class Move(unittest.TestCase):
    def test_joint_error(self):
        st = [{"step": "lift_up", "final_error_deg": 0.001, "force_n": 50.0}]
        self.assertEqual(oc.after_move(st, {"lift_up": [48, 50, 52]})["decision"], "proceed")
        st[0]["final_error_deg"] = 0.06
        self.assertEqual(oc.after_move(st, {})["decision"], "abort")

    def test_force_is_a_warning_only(self):
        st = [{"step": "lift_up", "final_error_deg": 0.001, "force_n": 90.0}]
        r = oc.after_move(st, {"lift_up": [48, 50, 52]})
        self.assertEqual(r["decision"], "proceed")
        self.assertFalse([c for c in r["checks"] if c["name"] == "lift_up:force_n"][0]["ok"])

    def test_missing_error_retries(self):
        self.assertEqual(oc.after_move([{"step": "x", "final_error_deg": None, "force_n": None}])["decision"], "retry")

    def test_summary_parsing_and_wrap(self):
        s = {"steps": [{"step": "approach1", "kind": "move_j", "max_force_n": 12.0, "final_error": {"max_joint_deg": 0.001}},
                       {"step": "gripper_move", "kind": "gripper", "max_force_n": None, "final_error": None}]}
        self.assertEqual([x["step"] for x in oc.steps_from_summary(s)], ["approach1"])
        self.assertAlmostEqual(oc.joint_error_deg([np.radians(0.02)] + [0] * 5, [0.0] * 6), 0.02, places=6)
        # one full wrist turn off is an error, not 0 (J4/J6 have more than one turn of range)
        self.assertGreater(oc.joint_error_deg([2 * np.pi] + [0] * 5, [0.0] * 6), 359.0)

    def test_no_steps_is_not_a_pass(self):
        self.assertNotEqual(oc.after_move([], {})["decision"], "proceed")
        self.assertEqual(oc.after_move([], {}, attempt=2)["decision"], "abort")


class Cli(unittest.TestCase):
    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            sj = pathlib.Path(d) / "s.json"
            sj.write_text(json.dumps({"steps": [{"step": "a", "kind": "move_j", "max_force_n": 1.0, "final_error": {"max_joint_deg": 0.001}}]}))
            self.assertEqual(oc.main(["after_move", "--set", d, "--round", "1", "--summary", str(sj)]), 0)
            sj.write_text(json.dumps({"steps": [{"step": "a", "kind": "move_j", "max_force_n": 1.0, "final_error": {"max_joint_deg": 0.2}}]}))
            self.assertEqual(oc.main(["after_move", "--set", d, "--round", "1", "--summary", str(sj)]), 20)
            sj.write_text(json.dumps({"steps": []}))
            self.assertEqual(oc.main(["after_move", "--set", d, "--round", "1", "--summary", str(sj)]), 10)
            self.assertEqual(oc.main(["after_move", "--set", d, "--round", "1", "--summary", str(sj), "--attempt", "2"]), 20)

    def test_internal_error_exits_2_and_is_recorded(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, str(pathlib.Path(oc.__file__)), "after_move", "--set", d, "--round", "3",
                                "--summary", str(pathlib.Path(d) / "missing.json")], capture_output=True, text=True)
            self.assertEqual(p.returncode, 2, p.stderr)
            rows = [json.loads(x) for x in (pathlib.Path(d) / "ops.jsonl").read_text().splitlines()]
            self.assertEqual((rows[-1]["decision"], rows[-1]["round"]), ("abort", "3"))


class Records(unittest.TestCase):
    def test_ops_jsonl_history_and_rounds_md(self):
        with tempfile.TemporaryDirectory() as d:
            for k, f in ((1, 40.0), (2, 42.0)):
                r = oc.after_move([{"step": "pre_connector1", "final_error_deg": 0.001, "force_n": f}], {}, round=k, source="live")
                oc.record(d, r)
            pr = pathlib.Path(d) / "r1-pull"
            pr.mkdir()
            (pr / "summary.json").write_text(json.dumps({"steps": [{"step": "lift_up", "kind": "move_j", "max_force_n": 70.0,
                                                                     "final_error": {"max_joint_deg": 0.001}}]}))
            h = oc.history_from_set(d, exclude_round=3)
            self.assertEqual(h["live:pre_connector1"], [40.0, 42.0])
            self.assertEqual(h["replay:lift_up"], [70.0])
            self.assertEqual(oc.history_from_set(d, exclude_round=2)["live:pre_connector1"], [40.0])
            oc.record(d, oc.after_grasp_pull({"width": 0.0, "grip_detected": False}, np.zeros((600, 960, 3), np.uint8),
                                             holder=holder("FULL"), round=2, label="lift_up"))
            md = oc.write_rounds_md(d).read_text()
            self.assertEqual(len(pathlib.Path(d, "ops.jsonl").read_text().splitlines()), 3)
            self.assertIn("| 2 | after_grasp_pull | 1 | lift_up | abort |", md)
            self.assertIn("grip_detected=False FAIL", md)


if __name__ == "__main__":
    unittest.main()
