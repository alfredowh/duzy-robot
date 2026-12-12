"""offline tests of record_episode.py: a fake MJPEG server on localhost and a fake cell (no robot, no Jetson).
    ~/venvs/cell/bin/python -m unittest code/vision/record/test_record_episode.py   # pc1-test-ok: offline unit suite
"""
import http.server
import json
import math
import pathlib
import shutil
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "act"))
sys.path.insert(0, str(HERE.parent / "vla"))
import cv2  # noqa: E402
import episodes_to_lerobot as e2l  # noqa: E402
import prepare_dataset as pd_  # noqa: E402
import record_episode as rec  # noqa: E402


def jpeg(k, w=64, h=48):
    img = np.full((h, w, 3), (k * 7) % 255, np.uint8)
    cv2.putText(img, str(k), (2, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FakeStream:
    """serves /camN.mjpg at a per-camera frame rate, /camN.jpg and /stats.json"""

    def __init__(self, fps):
        self.fps, self.hits = dict(fps), []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.hits.append(self.path)
                if self.path == "/stats.json":
                    body = json.dumps({"fps": 5.0}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                cam = self.path.split("/")[1].split(".")[0]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                k = 0
                try:
                    while True:
                        b = jpeg(k)
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")
                        self.wfile.flush()
                        k += 1
                        time.sleep(1.0 / outer.fps[cam])
                except OSError:
                    pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class FakeCell:
    calls = []

    def __init__(self):
        self.t0 = time.time()

    def state(self):
        FakeCell.calls.append("state")
        t = time.time() - self.t0
        q = [0.1 * math.sin(t + i) for i in range(6)]
        return {"position": q, "velocity": [0.0] * 6, "target_position": q, "tcp_pose": [0.5, 0.1, 0.2, 0, 0, 0, 1.0], "mode": "enabled",
                "moving": False, "joint_names": ["J1", "J2", "J3", "J4", "J5", "J6"]}

    def gripper_state(self):
        FakeCell.calls.append("gripper_state")
        return {"width": 0.01 + 0.001 * math.sin(time.time()), "grip_detected": True}

    def image(self, camera):
        FakeCell.calls.append("image")
        raise AssertionError("image() must never be called by the recorder")

    def move_j(self, *a, **k):
        FakeCell.calls.append("move_j")
        raise AssertionError("the recorder must never command the arm")


def record_one(root, stream, seconds, rate=20.0, outcome="success", task="c02 pull the SFP plug out of its holder", now=None, max_age_ms=200.0):
    r = rec.EpisodeRecorder(task, root=root, stream=stream, cell_factory=FakeCell, rate=rate, max_age_ms=max_age_ms, log=lambda *_: None, now=now)
    with r:
        time.sleep(seconds)
        r.set_outcome(outcome)
    return r


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = FakeStream({"cam1": 40, "cam2": 2})
        cls.tmp = pathlib.Path(tempfile.mkdtemp())

    @classmethod
    def tearDownClass(cls):
        cls.srv.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_tick_timing_and_layout(self):
        r = record_one(self.tmp / "a", self.srv.url, 3.0, rate=20.0)
        meta = json.loads((r.dir / "meta.json").read_text())
        z = np.load(r.dir / "steps.npz")
        n = meta["n_steps"]
        self.assertTrue(40 <= n <= 62, n)
        dt = np.diff(z["t"])
        self.assertAlmostEqual(float(np.median(dt)), 0.05, delta=0.01)
        self.assertLess(float(dt.max()), 0.15)
        self.assertEqual(z["joints"].shape, (n, 6))
        self.assertEqual(z["tcp_pose"].shape, (n, 7))
        self.assertEqual(z["action"].shape, (n, 7))
        np.testing.assert_allclose(z["action"][:-1, :6], z["joints"][1:], atol=1e-6)      # action = next joints
        np.testing.assert_allclose(z["action"][:-1, 6], z["width"][1:], atol=1e-6)
        for c in ("cam1", "cam2"):
            self.assertEqual(len(list((r.dir / c).glob("*.jpg"))), n)
            img = cv2.imread(str(r.dir / c / "000000.jpg"))
            self.assertEqual(img.shape[:2], (48, 64))                                      # native size
        self.assertEqual(meta["outcome"], "success")
        self.assertEqual(meta["score"], 1.0)
        self.assertEqual(meta["task_norm"], "c02 pull the SFP plug out of its holder")
        self.assertEqual(r.dir.name[16:], "c02-pull-the-sfp-plug-out-of-its-holder")
        for k in ("velocity", "target_position", "moving", "grip_detected", "mode", "cam1_age_ms", "cam2_age_ms", "state_age_ms", "stale"):
            self.assertIn(k, z.files)

    def test_02_stale_frames_are_flagged(self):
        r = record_one(self.tmp / "b", self.srv.url, 3.0, rate=20.0)
        z = np.load(r.dir / "steps.npz")
        self.assertLess(float(np.median(z["cam1_age_ms"])), 100)                         # 40 fps camera: fresh
        self.assertTrue((z["cam2_age_ms"] > 200).any())                                  # 2 fps camera: ages up to 500 ms
        self.assertTrue(z["stale"].any() and not z["stale"].all())
        np.testing.assert_array_equal(z["stale"], (z["cam1_age_ms"] > 200) | (z["cam2_age_ms"] > 200))
        self.assertEqual(json.loads((r.dir / "meta.json").read_text())["source"]["stale_ticks"], int(z["stale"].sum()))

    def test_03_no_image_and_no_motion_call(self):
        FakeCell.calls.clear()
        record_one(self.tmp / "c", self.srv.url, 1.0)
        self.assertNotIn("image", FakeCell.calls)
        self.assertNotIn("move_j", FakeCell.calls)
        self.assertTrue({"state", "gripper_state"} <= set(FakeCell.calls))
        self.assertFalse([h for h in self.srv.hits if "/image" in h])
        ro = rec.ReadOnlyCell(FakeCell())
        for name in ("image", "move_j", "gripper_move", "stop", "image_array"):
            with self.assertRaises(PermissionError):
                getattr(ro, name)
        self.assertIn("position", ro.state())

    def test_04_export_is_read_by_the_loaders(self):
        root = self.tmp / "d"
        names = []
        for i, oc in enumerate(("success", "success", "success", "failure")):
            names.append(record_one(root, self.srv.url, 2.4, rate=20.0, outcome=oc, now=__import__("datetime").datetime(2026, 12, 13, 10, 0, i)).dir.name)
        inter = self.tmp / "d-inter"
        kept, skipped = rec.export_intermediate(root, inter, size=32, log=lambda *_: None)
        self.assertEqual(len(kept), 3)
        self.assertEqual(len(skipped), 1)
        idx = json.loads((inter / "index.json").read_text())
        self.assertEqual(set(idx), {"kept", "skipped", "filters"})                        # the index of episodes_to_lerobot.extract
        # same fields as the meta that extract writes
        meta = json.loads((inter / kept[0]["episode"] / "meta.json").read_text())
        for k in ("episode", "task", "task_norm", "outcome", "score", "fps", "joint_names", "n_steps", "cameras", "size", "freedrive_share", "source"):
            self.assertIn(k, meta)
        self.assertEqual(meta["size"], 32)
        self.assertEqual(e2l.norm_task(meta["task"]), meta["task_norm"])
        self.assertTrue(e2l.want(meta, {"success"}, None)[0])
        # shapes as e2l.extract writes them
        z = np.load(inter / kept[0]["episode"] / "steps.npz")
        n = meta["n_steps"]
        self.assertEqual((z["t"].shape, z["joints"].shape, z["tcp_pose"].shape, z["width"].shape, z["action"].shape), ((n,), (n, 6), (n, 7), (n,), (n, 7)))
        im = cv2.imread(str(inter / kept[0]["episode"] / "cam1" / "000000.jpg"))
        self.assertEqual(im.shape[:2], (32, 32))
        # prepare_dataset: its reader and the full dataset write + schema validation
        _, eps = pd_.read_intermediate(inter)
        self.assertEqual(len(eps), 3)
        self.assertEqual(eps[0]["task"], "c02 pull the SFP plug out of its holder")

        def fake_encode(frames_dir, out_mp4, fps, ffmpeg="ffmpeg"):
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"x")
        enc = pd_.encode_video if shutil.which("ffmpeg") else fake_encode
        split = pd_.prepare(inter, self.tmp / "d-gr00t", holdout=1, encode=enc, log=lambda *_: None)
        self.assertEqual(len(split["train"]) + len(split["heldout"]), 3)
        for part in ("train", "heldout"):
            self.assertEqual(pd_.validate_dataset(self.tmp / "d-gr00t" / part, check_video_frames=bool(shutil.which("ffmpeg"))), [], part)

    def test_05_export_age_filter(self):
        root = self.tmp / "e"
        r = record_one(root, self.srv.url, 3.0, rate=20.0)
        kept, _ = rec.export_intermediate(root, self.tmp / "e-inter", size=16, max_age_ms=200, log=lambda *_: None)
        z = np.load(r.dir / "steps.npz")
        fresh = int((~z["stale"]).sum())
        self.assertEqual(kept[0]["n_steps"], fresh)
        self.assertEqual(len(list((self.tmp / "e-inter" / r.dir.name / "cam2").glob("*.jpg"))), fresh)

    def test_06_outcome_from_the_context_and_the_file(self):
        r = rec.EpisodeRecorder("t", root=self.tmp / "f", stream=self.srv.url, cell_factory=FakeCell, rate=20, log=lambda *_: None)
        with self.assertRaises(KeyError):
            with r:
                time.sleep(0.3)
                raise KeyError("x")
        meta = json.loads((r.dir / "meta.json").read_text())
        self.assertEqual((meta["outcome"], meta["score"]), ("failure", 0.0))
        f = self.tmp / "oc.txt"
        self.assertIsNone(rec.read_outcome_file(f))
        f.write_text("success 0.8\n")
        self.assertEqual(rec.read_outcome_file(f), ("success", 0.8))
        with self.assertRaises(ValueError):
            r.set_outcome("maybe")

    def test_07_stream_down_fails_fast(self):
        r = rec.EpisodeRecorder("t", root=self.tmp / "g", stream="http://127.0.0.1:9", cell_factory=FakeCell, start_timeout=1.0, log=lambda *_: None)
        t0 = time.time()
        with self.assertRaises(RuntimeError):
            r.start()
        self.assertLess(time.time() - t0, 4)

    def test_08_episodes_root_is_outside_the_worktree_when_in_one(self):
        p = rec.episodes_root()
        self.assertEqual(p.parts[-2:], ("local-only", "episodes_own"))


if __name__ == "__main__":
    unittest.main()
