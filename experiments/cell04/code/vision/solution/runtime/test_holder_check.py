"""F6: the numeric holder check with its UNSURE band and the op_check column test, scored on the labelled real frames of holder_labels.json."""
import json
import os
import pathlib
import sys
import unittest

import cv2

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # TASK-realization
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "autorun"))
import seg_check as s  # noqa: E402
import op_check as oc  # noqa: E402

LABELS = json.loads((HERE / "holder_labels.json").read_text())


def scored(groups=("arm_out", "arm_above")):
    out = []
    for f in LABELS["frames"]:
        p = ROOT / f["path"]
        if f["group"] in groups and not f.get("held_out") and p.is_file():
            out.append((f, cv2.imread(str(p))))
    return out


class Band(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.pop(k) for k in ("VISION_BACKEND",) if k in os.environ}

    def tearDown(self):
        os.environ.update(self._env)

    def test_states_from_ratio(self):
        st = lambda de, df: s.holder_state({"d_empty": de, "d_full_min": df})["state"]  # noqa: E731
        self.assertEqual(st(20.0, 10.0), "FULL")
        self.assertEqual(st(10.0, 20.0), "EMPTY")
        self.assertEqual(st(10.0, 10.0), "UNSURE")
        self.assertEqual(st(12.0, 10.0), "UNSURE")
        self.assertEqual(st(5.0, 0.0), "FULL")

    def test_vote(self):
        self.assertEqual(s.vote(["FULL", "UNSURE", "FULL"]), "FULL")
        self.assertEqual(s.vote(["FULL", "UNSURE", "EMPTY"]), "UNSURE")
        self.assertEqual(s.vote(["EMPTY", "EMPTY", None]), "EMPTY")
        self.assertEqual(s.vote(["UNSURE"]), "UNSURE")

    def test_labelled_acceptance(self):
        """zero wrong FULL, zero wrong EMPTY on a FULL plug, UNSURE on at most 10 % of the arm-out / arm-above frames"""
        rows = scored()
        self.assertGreaterEqual(len(rows), 30)
        refs = s.load_refs()
        res = [(f, s.holder_check(img, refs)) for f, img in rows]
        wrong_full = [f["path"] for f, r in res if r["state"] == "FULL" and f["holder"] == "EMPTY"]
        wrong_empty = [f["path"] for f, r in res if r["state"] == "EMPTY" and f["holder"] == "FULL"]
        unsure = [f["path"] for f, r in res if r["state"] == "UNSURE"]
        self.assertEqual(wrong_full, [])
        self.assertEqual(wrong_empty, [])
        self.assertLessEqual(len(unsure), 0.10 * len(res), unsure)

    def test_release_frames_never_full(self):
        refs = s.load_refs()
        for f, img in scored(("release_at_pull_out",)):
            self.assertNotEqual(s.holder_check(img, refs)["state"], "FULL", f["path"])


class Column(unittest.TestCase):
    def test_labelled_upright(self):
        """no UPRIGHT on a frame labelled not upright; every labelled upright arm-out frame UPRIGHT (disputed frames skipped)"""
        for f, img in scored():
            if f.get("disputed") or f["upright"] is None:
                continue
            c = oc.holder_column(img)
            if f["upright"]:
                self.assertEqual(c["state"], "UPRIGHT", (f["path"], c))
            else:
                self.assertNotEqual(c["state"], "UPRIGHT", (f["path"], c))

    def test_body_x_is_reported(self):
        for f, img in scored()[:3]:
            self.assertIn("body_x", oc.holder_column(img))


if __name__ == "__main__":
    unittest.main()
