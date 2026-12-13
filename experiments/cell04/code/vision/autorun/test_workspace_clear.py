"""workspace_clear (F5): per-pose references, exposure / white-balance invariance, the real hand frames stay NOT CLEAR."""
import os
import pathlib
import subprocess
import sys
import unittest

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import workspace_clear as w  # noqa: E402

REFS = HERE / "refs"
CASES = REFS / "ws_cases"
RUN0104 = HERE.parents[2] / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-13-adaptive-0104/cam1"
CLEAN = {k: v for k, v in os.environ.items() if k not in ("VISION_BACKEND", "WORKSPACE_REF")}


def img(p):
    a = cv2.imread(str(p))
    assert a is not None, p
    return a


def pert(a, gain=1.0, r=1.0, b=1.0):
    x = a.astype(float) * gain
    x[..., 2] *= r
    x[..., 0] *= b
    return np.clip(x, 0, 255).astype(np.uint8)


class PoseRefs(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.pop(k) for k in ("VISION_BACKEND", "WORKSPACE_REF") if k in os.environ}

    def tearDown(self):
        os.environ.update(self._env)

    def test_pose_files_and_aliases(self):
        for pose in ("approach1", "grasp1"):
            p, key, fb = w.ref_for_pose(pose)
            self.assertEqual((p.name, key, fb), ("cam1_clear_cell_approach1.jpg", "approach1", False), pose)
        # pull_out has its own reference since 2026-12-13 (the station-now cam1 view); without the file: the home fallback
        p, key, fb = w.ref_for_pose("pull_out")
        self.assertEqual((p.name, key, fb), ("cam1_clear.jpg", "home", True))
        self.assertEqual(w.ref_for_pose("hover")[0].name, "cam1_clear_cell_hover.jpg")
        self.assertEqual(w.ref_for_pose(None), (REFS / "cam1_clear.jpg", "home", False))
        self.assertEqual(w.ref_for_pose("home"), (REFS / "cam1_clear.jpg", "home", False))

    def test_unknown_pose_falls_back_to_home(self):
        p, key, fb = w.ref_for_pose("lin_pre_insert")
        self.assertEqual((p, key, fb), (REFS / "cam1_clear.jpg", "home", True))

    def test_cli_fallback_warns(self):
        r = subprocess.run([sys.executable, str(HERE / "workspace_clear.py"), "--pose", "no_such_pose", "--image",
                            str(CASES / "clear_approach1_0044.jpg")], capture_output=True, text=True, env=CLEAN)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("fallback home ref", r.stderr)
        self.assertIn("'ref_fallback': True", r.stdout)


class Verdicts(unittest.TestCase):
    """real cam1 frames; the false NOT CLEAR of 02:55 (grasp1, no person) must read CLEAR, every hand frame NOT CLEAR"""

    def setUp(self):
        self._env = {k: os.environ.pop(k) for k in ("VISION_BACKEND", "WORKSPACE_REF") if k in os.environ}

    def tearDown(self):
        os.environ.update(self._env)

    def judge(self, frame, pose):
        return w.measure(img(frame), img(w.ref_for_pose(pose)[0]))

    def test_grasp1_without_person_is_clear(self):
        for pose in ("grasp1", "home"):
            for f in ("clear_grasp1_0256_noperson.jpg", "clear_approach1_closed_0255.jpg", "clear_approach1_0044.jpg"):
                m = self.judge(CASES / f, pose)
                self.assertTrue(m["clear"], (f, pose, m))

    def test_clean_frames_survive_exposure_and_white_balance(self):
        for f in ("clear_grasp1_0256_noperson.jpg", "clear_approach1_closed_0255.jpg"):
            for g in (0.7, 0.8, 1.2, 1.3):
                for r, b in ((1, 1), (1.15, 0.87), (0.87, 1.15)):
                    m = w.measure(pert(img(CASES / f), g, r, b), img(w.ref_for_pose("grasp1")[0]))
                    self.assertTrue(m["clear"], (f, g, r, b, m))

    def test_hand_frames_stay_not_clear(self):
        cases = [(CASES / "hand_left_0043.jpg", "home"), (CASES / "hand_left_0043.jpg", "approach1")]
        if RUN0104.is_dir():
            cases += [(RUN0104 / "r1_1_approach1_i0.jpg", p) for p in ("approach1", "grasp1", "home")]
            cases += [(RUN0104 / "r1_pb_align_i0.jpg", p) for p in ("approach1", "home")]
        for f, pose in cases:
            for g in (0.7, 1.0, 1.3):
                m = w.measure(pert(img(f), g), img(w.ref_for_pose(pose)[0]))
                self.assertFalse(m["clear"], (f.name, pose, g, m))

    def test_0104_hand_numbers(self):
        if not RUN0104.is_dir():
            self.skipTest("run 0104 not present")
        m = self.judge(RUN0104 / "r1_1_approach1_i0.jpg", "home")
        self.assertGreater(m["diff"], 30)
        self.assertGreater(m["skin"], 15000)
        for f in ("r1_0_hover.jpg", "r1_2_lift_up.jpg", "r1_3_put_back.jpg", "r1_pb_seat_t1.jpg"):
            self.assertTrue(self.judge(RUN0104 / f, "home")["clear"], f)

    def test_save_dir_keeps_the_judged_frame(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(HERE / "workspace_clear.py"), "--pose", "grasp1", "--save-dir", d, "--image",
                                str(CASES / "clear_grasp1_0256_noperson.jpg")], capture_output=True, text=True, env=CLEAN)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(len(list(pathlib.Path(d).glob("ws_grasp1_*.jpg"))), 1)


if __name__ == "__main__":
    unittest.main()
