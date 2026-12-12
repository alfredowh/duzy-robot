"""Offline tests of prepare_dataset.py on a tiny synthetic intermediate (no GR00T, no network). Run: ~/venvs/cell/bin/python code/vision/vla/test_prepare_dataset.py
Needs numpy, pandas, pyarrow, cv2 and the ffmpeg binary (libx264); skips the video parts with a message when ffmpeg is missing."""
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare_dataset as pd_  # noqa: E402

FFMPEG = shutil.which("ffmpeg")


def fake_encode(frames_dir, out_mp4, fps):
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(b"x")


def make_intermediate(root, n_eps=6, n=40, size=32, tasks=("c02 pull plug", "c02 pull plug"), fps=15.0, short=None):
    import cv2
    root.mkdir(parents=True, exist_ok=True)
    kept = []
    for i in range(n_eps):
        name = f"UFactory_850_3-20261212-{i:06d}"
        steps = short if (short and i == n_eps - 1) else n
        d = root / name
        rng = np.random.default_rng(i)
        j = np.cumsum(rng.normal(0, 0.01, (steps, 6)), 0).astype(np.float32)
        w = np.linspace(0.08, 0.01, steps).astype(np.float32)
        act = np.column_stack([np.vstack([j[1:], j[-1:]]), np.concatenate([w[1:], w[-1:]])]).astype(np.float32)
        d.mkdir()
        np.savez(d / "steps.npz", t=np.arange(steps) / fps, joints=j, tcp_pose=np.zeros((steps, 7), np.float32), width=w, action=act)
        for c in ("cam1", "cam2"):
            (d / c).mkdir()
            for k in range(steps):
                img = np.full((size, size, 3), (k * 5 + i * 20) % 255, np.uint8)
                cv2.imwrite(str(d / c / f"{k:06d}.jpg"), img)
        meta = {"episode": name, "task": tasks[i % len(tasks)] + f", run {i}", "task_norm": tasks[i % len(tasks)], "outcome": "success", "score": 1.0, "fps": fps,
                "n_steps": steps, "cameras": ["cam1", "cam2"], "size": size}
        (d / "meta.json").write_text(json.dumps(meta))
        kept.append({"episode": name, "n_steps": steps, "outcome": "success", "task_norm": meta["task_norm"]})
    (root / "index.json").write_text(json.dumps({"kept": kept, "skipped": [], "filters": {"cameras": ["cam1", "cam2"]}}))
    return root


class Prepare(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_layout_split_and_schema_without_ffmpeg(self):
        inter = make_intermediate(self.tmp / "inter", tasks=("task A", "task B"))
        out = self.tmp / "out"
        split = pd_.prepare(inter, out, holdout=2, encode=fake_encode, log=lambda *_: None)
        self.assertEqual(len(split["train"]), 4)
        self.assertEqual(len(split["heldout"]), 2)
        self.assertFalse(set(split["train"]) & set(split["heldout"]))
        for part in ("train", "heldout"):
            self.assertEqual(pd_.validate_dataset(out / part, check_video_frames=False), [], part)
        info = json.loads((out / "train/meta/info.json").read_text())
        self.assertEqual((info["codebase_version"], info["total_episodes"], info["total_frames"], info["fps"]), ("v2.1", 4, 160, 15.0))
        tasks = [json.loads(x) for x in (out / "train/meta/tasks.jsonl").read_text().splitlines()]
        self.assertEqual({t["task"] for t in tasks}, {"task A", "task B"})
        import pandas as pd
        df = pd.read_parquet(out / "train/data/chunk-000/episode_000001.parquet")
        self.assertEqual(np.stack(df["observation.state"]).shape, (40, 7))
        self.assertTrue(isinstance(df["action"].iloc[0], np.ndarray))
        np.testing.assert_allclose(df["timestamp"], np.arange(40) / 15.0, atol=1e-6)
        # action = next state (joints) by construction of the converter: row k action joints == row k+1 state joints
        s, a = np.stack(df["observation.state"]), np.stack(df["action"])
        np.testing.assert_allclose(a[:-1, :6], s[1:, :6], atol=1e-6)

    def test_modality_json_matches_gr00t_config_keys(self):
        mod = pd_.modality_json()
        self.assertEqual(set(mod["video"]), {"cam1", "cam2"})
        self.assertEqual(mod["state"], {"joints": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}})
        self.assertEqual(mod["action"], mod["state"])
        self.assertEqual(mod["annotation"]["human.task_description"]["original_key"], "task_index")
        cfg = (HERE / "cell04_gr00t_config.py").read_text()
        for k in ('"cam1", "cam2"', '"joints", "gripper"', "annotation.human.task_description", f"ACTION_HORIZON = {pd_.ACTION_HORIZON}"):
            self.assertIn(k, cfg)

    def test_validator_catches_broken_datasets(self):
        inter = make_intermediate(self.tmp / "inter")
        out = self.tmp / "out"
        pd_.prepare(inter, out, holdout=1, encode=fake_encode, log=lambda *_: None)
        tr = out / "train"
        (tr / "meta/modality.json").write_text(json.dumps({**pd_.modality_json(), "state": {"joints": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 9}}}))
        self.assertTrue(any("slices end at" in b for b in pd_.validate_dataset(tr, check_video_frames=False)))
        (tr / "meta/modality.json").write_text(json.dumps(pd_.modality_json()))
        (tr / "videos/chunk-000/observation.images.cam2/episode_000000.mp4").unlink()
        self.assertTrue(any("missing" in b for b in pd_.validate_dataset(tr, check_video_frames=False)))
        info = json.loads((tr / "meta/info.json").read_text())
        info["codebase_version"] = "v3.0"
        (tr / "meta/info.json").write_text(json.dumps(info))
        self.assertTrue(any("codebase_version" in b for b in pd_.validate_dataset(tr, check_video_frames=False)))

    def test_short_episode_dropped_and_holdout_guard(self):
        inter = make_intermediate(self.tmp / "inter", n_eps=4, short=10)
        out = self.tmp / "out"
        split = pd_.prepare(inter, out, holdout=1, encode=fake_encode, log=lambda *_: None)
        self.assertEqual(len(split["train"]) + len(split["heldout"]), 3)
        with self.assertRaises(pd_.DatasetError):
            pd_.prepare(inter, self.tmp / "out2", holdout=3, encode=fake_encode, log=lambda *_: None)
        with self.assertRaises(pd_.DatasetError):     # non-empty --out
            pd_.prepare(inter, out, holdout=1, encode=fake_encode, log=lambda *_: None)

    def test_pick_holdout(self):
        self.assertEqual(pd_.pick_holdout(10, 2), [2, 7])
        self.assertEqual(pd_.pick_holdout(5, 0), [])

    @unittest.skipUnless(FFMPEG, "ffmpeg binary missing: real mp4 encode not tested")
    def test_real_h264_encode_and_frame_count(self):
        inter = make_intermediate(self.tmp / "inter", n_eps=3)
        out = self.tmp / "out"
        pd_.prepare(inter, out, holdout=1, log=lambda *_: None)
        for part in ("train", "heldout"):
            self.assertEqual(pd_.validate_dataset(out / part), [], part)   # ffprobe: h264, yuv420p, frames == rows (when ffprobe exists)

    def test_validate_with_gr00t_skips_without_gr00t(self):
        st, detail = pd_.validate_with_gr00t(self.tmp)
        self.assertIn(st, ("skipped", "failed"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
