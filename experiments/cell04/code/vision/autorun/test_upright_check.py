"""Unit tests for upright_check.py: sim refs (960x600), synthetic tilts, live frames without a reference (offline)
    cd code/vision/autorun && ~/venvs/sim/bin/python -m pytest test_upright_check.py"""
import pathlib
import sys
import unittest

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upright_check as uc  # noqa: E402

SIM = HERE / "refs" / "sim"
TASK = HERE.parents[2]


def sim(name):
    return cv2.imread(str(SIM / name))


class Sim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from world import World
        cls.w = World.load()
        cls.fa, cls.fb = sim("cam1_full_home_a.jpg"), sim("cam1_full_home_b.jpg")
        cls.ea, cls.eb = sim("cam1_empty_home_a.jpg"), sim("cam1_empty_home_b.jpg")
        cls.u = uc.axis_from_program(uc.PROGRAM_DEFAULT)
        cls.G = uc.geometry(cls.w, cls.u, (960, 600))

    def test_axis_from_program(self):
        np.testing.assert_allclose(self.u, [-0.668, -0.002, 0.744], atol=0.01)

    def test_projection_matches_brief(self):
        g = self.G["g"]
        for t, uv in ((-0.03, (423.5, 140.9)), (0.0, (402.6, 129.8)), (0.04, (372.5, 113.7))):
            np.testing.assert_allclose(self.w.project("cam1", g + t * self.u) * 0.5, uv, atol=0.6)

    def test_seated_is_upright(self):
        for f, e in ((self.fa, self.eb), (self.fb, self.ea)):
            r = uc.check(f, e, world=self.w)
            self.assertEqual(r["state"], "UPRIGHT", r)
            self.assertLess(r["angle_dev_deg"], 6)
            self.assertAlmostEqual(r["len_ratio"], 1.0, delta=0.15)

    def test_empty_is_no_plug(self):
        r = uc.check(self.ea, self.eb, world=self.w)
        self.assertEqual(r["state"], "NOT_UPRIGHT")
        self.assertIn("no plug", r["reason"])

    def test_no_reference_is_unsure(self):
        r = uc.check(self.fa, None, world=self.w)
        self.assertEqual(r["state"], "UNSURE")
        self.assertIn("no EMPTY reference", r["reason"])

    def test_exposure_robust(self):
        dark = np.clip(self.fa.astype(np.float32) * 0.8 + 5, 0, 255).astype(np.uint8)
        self.assertEqual(uc.check(dark, self.ea, world=self.w)["state"], "UPRIGHT")

    def test_size_mismatch_is_resized(self):
        big = cv2.resize(self.fa, (1920, 1200))
        self.assertEqual(uc.check(big, self.ea, world=self.w)["state"], "UPRIGHT")

    def tilted(self, ang):
        x0, y0, x1, y1 = self.G["box"]
        diff, _, _ = uc.difference(self.fa, self.ea, self.G["box"])
        m = np.zeros(diff.shape, np.uint8)
        m[y0:y1, x0:x1] = diff[y0:y1, x0:x1] > 12
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        M = cv2.getRotationMatrix2D(tuple(float(v) for v in self.G["end_px"]), ang, 1.0)
        patch = cv2.warpAffine(np.where(m[..., None] > 0, self.fa, 0).astype(np.uint8), M, (960, 600))
        rm = cv2.warpAffine(m * 255, M, (960, 600)) > 127
        o = self.ea.copy()
        o[rm] = patch[rm]
        return o

    def test_tilts(self):
        self.assertEqual(uc.check(self.tilted(0), self.ea, world=self.w)["state"], "UPRIGHT")
        for ang in (30, -30, 80, -80):
            r = uc.check(self.tilted(ang), self.ea, world=self.w)
            self.assertEqual(r["state"], "NOT_UPRIGHT", (ang, r))
        for ang in (15, -15):
            r = uc.check(self.tilted(ang), self.ea, world=self.w)
            self.assertIn(r["state"], ("NOT_UPRIGHT", "UNSURE"), (ang, r))   # never UPRIGHT

    def test_arm_in_view_is_unsure(self):
        busy = self.fa.copy()
        x0, y0, x1, y1 = self.G["box"]
        busy[y0:y1, x0:x1] = 30
        r = uc.check(busy, self.ea, world=self.w)
        self.assertEqual(r["state"], "UNSURE")
        self.assertIn("occluded", r["reason"])


class Live(unittest.TestCase):
    FRAMES = ["_analysis/2026-12-12-trajectory-automation/data/2026-12-13-station-now/cam1/now1.jpg",
              "_analysis/2026-12-12-trajectory-automation/data/2026-12-13-station-now/cam1/p01_054053.jpg"]

    def test_live_frames_without_reference_are_unsure(self):
        n = 0
        for f in self.FRAMES:
            im = cv2.imread(str(TASK / f))
            if im is None:
                continue
            n += 1
            self.assertEqual(uc.check(cv2.resize(im, (960, 600)), None)["state"], "UNSURE")
        if not n:
            self.skipTest("live frames not present")


if __name__ == "__main__":
    unittest.main()
