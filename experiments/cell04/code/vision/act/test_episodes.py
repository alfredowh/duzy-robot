"""Tests of episodes_to_lerobot.py with a fake reader (no mcap) and, when lerobot is installed, a synthetic LeRobot write.
Run: ~/venvs/hack/bin/python -m unittest discover -s code/vision/act -t code/vision/act"""
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import episodes_to_lerobot as e2l  # noqa: E402

try:
    import cv2
    HAVE_CV = True
except ImportError:
    HAVE_CV = False
try:
    import lerobot.datasets.lerobot_dataset  # noqa: F401  (needs lerobot[dataset]: the `datasets` package)
    HAVE_LR = HAVE_CV
except ImportError:
    HAVE_LR = False


def jpeg(w=64, h=48, v=100):
    ok, b = cv2.imencode(".jpg", np.full((h, w, 3), v, np.uint8))
    return b.tobytes()


def fake_read(n=12):
    def read(d):
        rng = np.random.RandomState(abs(hash(d.name)) % 1000)
        j = rng.rand(n, 6)
        return {"t": np.arange(n) / 15.0, "fps": 15.0, "joints": j, "tcp_pose": rng.rand(n, 7), "gripper_width": np.linspace(0.09, 0.012, n),
                "action": np.vstack([j[1:], j[-1:]]), "frames": {"cam1": [jpeg(v=50)] * n, "cam2": [jpeg(v=200)] * n}, "freedrive": 0.0}
    return read


def make_episodes(root, spec):
    for name, outcome, complete, task in spec:
        d = pathlib.Path(root) / name
        d.mkdir(parents=True)
        (d / "episode.json").write_text(json.dumps({"episode": name, "task": task, "outcome": outcome, "score": 1.0 if outcome == "success" else 0.0,
                                                    "robot": {"joint_names": [f"j{i}" for i in range(6)]}}))
        if complete:
            (d / "uploaded.json").write_text("{}")
    (pathlib.Path(root) / ".store_check").mkdir()


class Pure(unittest.TestCase):
    def test_norm_task(self):
        self.assertEqual(e2l.norm_task("c02 pull plug, programs, run 7"), "c02 pull plug, programs")
        self.assertEqual(e2l.norm_task("pick the cube"), "pick the cube")

    def test_want(self):
        self.assertTrue(e2l.want({"outcome": "success"}, {"success"}, None)[0])
        self.assertFalse(e2l.want({"outcome": None}, {"success"}, None)[0])
        self.assertTrue(e2l.want({"outcome": None}, {"null"}, None)[0])
        self.assertTrue(e2l.want({"outcome": "failure"}, {"any"}, None)[0])
        self.assertFalse(e2l.want({"outcome": "success", "score": 0.5}, {"success"}, 0.8)[0])

    def test_action_is_next_joints_and_next_width(self):
        st = fake_read(5)(pathlib.Path("x"))
        a, w = e2l.build_action(st)
        self.assertEqual(a.shape, (5, 7))
        np.testing.assert_allclose(a[:4, :6], st["joints"][1:], atol=1e-6)
        np.testing.assert_allclose(a[:4, 6], w[1:], atol=1e-6)
        self.assertAlmostEqual(float(a[4, 6]), float(w[4]), 6)


@unittest.skipUnless(HAVE_CV, "needs cv2")
class Extract(unittest.TestCase):
    def test_filters_and_files(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        make_episodes(tmp / "ep", [("e1", "success", True, "c02 task, run 1"), ("e2", "failure", True, "c02 task, run 2"), ("e3", "success", False, "c02 task, run 3"),
                                   ("e4", None, True, "c02 task, run 4"), ("e5", "success", True, "c02 task, run 5")])
        kept, skipped = e2l.extract(tmp / "ep", tmp / "inter", reader=fake_read(), size=32, log=lambda *_: None)
        self.assertEqual([k["episode"] for k in kept], ["e1", "e5"])
        self.assertEqual({s["episode"] for s in skipped}, {"e2", "e3", "e4"})
        self.assertTrue(any("incomplete" in s["reason"] for s in skipped))
        m = json.loads((tmp / "inter" / "e1" / "meta.json").read_text())
        self.assertEqual((m["task_norm"], m["n_steps"], m["size"]), ("c02 task", 12, 32))
        z = np.load(tmp / "inter" / "e1" / "steps.npz")
        self.assertEqual((z["joints"].shape, z["action"].shape, z["width"].shape), ((12, 6), (12, 7), (12,)))
        self.assertEqual(len(list((tmp / "inter" / "e1" / "cam2").glob("*.jpg"))), 12)
        img = cv2.imread(str(tmp / "inter" / "e1" / "cam2" / "000000.jpg"))
        self.assertEqual(img.shape, (32, 32, 3))

    def test_missing_camera_skips(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        make_episodes(tmp / "ep", [("e1", "success", True, "t")])

        def r(d):
            s = fake_read()(d)
            s["frames"].pop("cam2")
            return s
        kept, skipped = e2l.extract(tmp / "ep", tmp / "inter", reader=r, size=16, log=lambda *_: None)
        self.assertEqual((kept, len(skipped)), ([], 1))

    def test_all_outcomes(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        make_episodes(tmp / "ep", [("e1", "success", True, "t"), ("e2", "failure", True, "t")])
        kept, _ = e2l.extract(tmp / "ep", tmp / "inter", outcomes=("any",), reader=fake_read(), size=16, log=lambda *_: None)
        self.assertEqual(len(kept), 2)


@unittest.skipUnless(HAVE_LR, "lerobot not installed")
class LeRobotWrite(unittest.TestCase):
    def test_synthetic_write_and_read_back(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        make_episodes(tmp / "ep", [("e1", "success", True, "c02 task, run 1"), ("e2", "success", True, "c02 task, run 2")])
        e2l.extract(tmp / "ep", tmp / "inter", reader=fake_read(10), size=32, log=lambda *_: None)
        import pickle
        try:
            e2l.to_lerobot(tmp / "inter", tmp / "lr", use_videos=False, log=lambda *_: None)
        except pickle.PicklingError as e:  # seen 2026-12-12 with datasets 5.2 + pyarrow 21/26 + dill on python 3.12.3: inside `datasets`, not in our code
            self.skipTest(f"datasets/pyarrow pickling problem in this environment: {e}")
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/lerobot-c02", root=tmp / "lr")
        self.assertEqual((ds.num_episodes, ds.num_frames), (2, 20))
        item = ds[0]
        self.assertEqual(tuple(item["observation.state"].shape), (7,))
        self.assertEqual(tuple(item["action"].shape), (7,))
        self.assertEqual(tuple(item["observation.images.cam2"].shape), (3, 32, 32))
        self.assertEqual(item["task"], "c02 task")


if __name__ == "__main__":
    unittest.main()
