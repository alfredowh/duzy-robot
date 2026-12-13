"""Offline tests of the pose service: fake Jetson stream (HTTP), fake cell, fake estimators. No network beyond 127.0.0.1, no arm.
Run: ~/venvs/cell/bin/python -m unittest discover -s code/vision/pose_service   (from TASK-realization/)"""
import http.server
import json
import math
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest import mock

import importlib.util

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import client  # noqa: E402
import poses as P  # noqa: E402

# pose_service.py is loaded by file path: under pytest (rootdir code/vision, prepend import mode) this file is imported as
# pose_service.test_pose_service, so the name "pose_service" is already the PACKAGE (this directory), not the module
# pose_service.py; a plain "import pose_service" then has no PoseService. Loading by path works for pytest and unittest alike.
_spec = importlib.util.spec_from_file_location("pose_service_impl", HERE / "pose_service.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

KEY = P.load_key_poses()
J = dict(KEY)


def _jpeg(val):
    import cv2
    import numpy as np
    ok, buf = cv2.imencode(".jpg", np.full((60, 80, 3), val, np.uint8))
    return buf.tobytes()


class FakeStream:
    """HTTP server with /stats.json and /camN.jpg; counters are set by the test"""

    def __init__(self):
        self.frames = {"cam1": 10, "cam2": 20}
        self.images = {"cam1": _jpeg(50), "cam2": _jpeg(100)}
        self.hits = []
        fs = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                fs.hits.append(self.path)
                if self.path == "/stats.json":
                    body = json.dumps({c: {"frames": n, "age_ms": 400} for c, n in fs.frames.items()}).encode()
                elif self.path in ("/cam1.jpg", "/cam2.jpg"):
                    body = fs.images[self.path[1:5]]
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class RecordingCell:
    """records every attribute access; image() and every motion call fail the test if reached"""
    FORBIDDEN = ("image", "image_array", "move_j", "move_l", "move_c", "stop", "enable", "recover", "freedrive", "set_output",
                 "gripper_open", "gripper_close", "gripper_move", "gripper_stop", "servo_start", "servo", "servo_stop", "jog_start")

    def __init__(self, joints, moving=False):
        object.__setattr__(self, "accessed", [])
        object.__setattr__(self, "joints", joints)
        object.__setattr__(self, "moving", moving)

    def __getattribute__(self, name):
        if name not in ("accessed", "joints", "moving", "FORBIDDEN", "__class__", "__dict__"):
            object.__getattribute__(self, "accessed").append(name)
        if name in RecordingCell.FORBIDDEN:
            raise AssertionError(f"forbidden cell call: {name}")
        return object.__getattribute__(self, name)

    def state(self):
        return {"position": list(self.joints), "tcp_pose": [0.4, 0.05, 0.3, 0, 0, 0, 1], "moving": self.moving, "mode": "ready",
                "age_s": 0.01}

    def gripper_state(self):
        return {"width": 0.1, "grip_detected": False, "busy": False, "left_proximity": float("nan")}


def fake(name, **out):
    calls = []

    def est(img, jpeg, ctx):
        calls.append(dict(ctx))
        return {"ok": True, **out}
    est.name, est.calls = name, calls
    return est


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.tmp.name)
        self.fs = FakeStream()
        self.gi = fake("goal_image", dx_mm=0.5, dy_mm=-0.25, dz_mm=0.0, dyaw_deg=0.1, conf=0.9)
        self.c1 = fake("c1", dx_mm=-1.0, dy_mm=-6.0, dz_mm=0.2, dyaw_deg=2.5, conf=0.5)
        self.hold = fake("holder_numeric", state="FULL", margin=7.0)
        self.clear = fake("workspace_clear", clear=True, diff=3.0, skin=100)
        self.ests = {"cam2": {"approach1": [self.gi, self.c1], "pull_out": [self.gi, self.c1]},
                     "cam1": {"*": [self.hold, self.clear]}}

    def tearDown(self):
        self.fs.close()
        self.tmp.cleanup()

    def svc(self, joints, moving=False):
        self.cell = RecordingCell(joints, moving)
        return S.PoseService(S.Stream(self.fs.base), cell=self.cell, estimators=self.ests, out_dir=self.out, key_poses=KEY,
                             min_robot_s=0.0)


class TestNewFrames(Base):
    def test_only_advanced_cameras_are_processed(self):
        s = self.svc(J["approach1"])
        self.assertEqual({r["cam"] for r in s.tick()}, {"cam1", "cam2"})
        self.assertEqual(s.tick(), [])  # no counter moved: nothing fetched, nothing run
        self.assertEqual(len(self.gi.calls), 1)
        self.fs.frames["cam2"] += 1
        recs = s.tick()
        self.assertEqual([r["cam"] for r in recs], ["cam2"])
        self.assertEqual(recs[0]["frame"], 21)
        self.assertEqual(len(self.gi.calls), 2)
        self.assertEqual(len(self.hold.calls), 1)
        jpg_hits = [h for h in self.fs.hits if h.endswith(".jpg")]
        self.assertEqual(jpg_hits.count("/cam2.jpg"), 2)
        self.assertEqual(jpg_hits.count("/cam1.jpg"), 1)

    def test_capture_time_and_one_robot_read_per_tick(self):
        s = self.svc(J["approach1"])
        t0 = time.time()
        recs = s.tick()
        for r in recs:
            self.assertAlmostEqual(r["capture_t"], t0 - 0.4, delta=0.5)
            self.assertEqual(r["robot"]["joints"], J["approach1"])
            self.assertIsNone(r["robot"]["gripper"].get("left_proximity"))
        self.assertEqual(self.cell.accessed.count("state"), 1)  # shared by both cameras
        self.assertEqual(self.cell.accessed.count("gripper_state"), 1)


class TestPoseMatching(unittest.TestCase):
    def test_exact_alias_and_tolerance(self):
        m = P.match_pose(J["approach1"], KEY)
        self.assertEqual(m["pose"], "approach1")  # grasp1 has the same joints: approach1 is preferred
        self.assertIn("grasp1", m["aliases"])
        self.assertEqual(P.match_pose(J["grasp1"], KEY)["pose"], "approach1")
        self.assertEqual(P.match_pose(J["home"], KEY)["pose"], "home")
        self.assertIn("start", P.match_pose(J["home"], KEY)["aliases"])
        near = list(J["pull_out"])
        near[0] += math.radians(2.5)
        self.assertEqual(P.match_pose(near, KEY)["pose"], "pull_out")
        far = list(J["pull_out"])
        far[5] += math.radians(4.0)
        m = P.match_pose(far, KEY)
        self.assertIsNone(m["pose"])
        self.assertEqual(m["nearest"], "pull_out")

    def test_moving_and_unknown(self):
        self.assertIsNone(P.match_pose(J["approach1"], KEY, moving=True)["pose"])
        self.assertIsNone(P.match_pose(None, KEY)["pose"])

    def test_estimators_follow_the_pose(self):
        for joints, moving, cam2_runs in ((J["pre_connector1"], False, False), (J["approach1"], True, False), (J["pull_out"], False, True)):
            b = Base()
            b.setUp()
            try:
                s = b.svc(joints, moving)
                recs = {r["cam"]: r for r in s.tick()}
                self.assertEqual(len(b.gi.calls), 1 if cam2_runs else 0)
                self.assertEqual(len(b.hold.calls), 1)  # cam1 runs at every pose
                self.assertEqual(recs["cam1"]["chosen"]["holder"], "FULL")
                if cam2_runs:
                    self.assertEqual(b.gi.calls[0]["pose"], "pull_out")
                else:
                    self.assertIsNone(recs["cam2"]["chosen"])
            finally:
                b.tearDown()


class TestOutput(Base):
    def test_latest_json_jsonl_http_and_winner(self):
        s = self.svc(J["approach1"])
        srv = S.make_server(s, port=0)
        try:
            s.tick()
            doc = json.loads((self.out / "latest.json").read_text())
            self.assertEqual(doc["schema"], S.SCHEMA)
            self.assertEqual(doc["cams"]["cam2"]["chosen"]["source"], "goal_image")
            self.assertEqual(doc["cams"]["cam2"]["chosen"]["dx_mm"], 0.5)
            self.assertIn("c1", doc["cams"]["cam2"]["estimators"])
            self.assertIn("ms", doc["cams"]["cam2"]["estimators"]["c1"])
            url = f"http://127.0.0.1:{srv.server_address[1]}/latest"
            self.assertEqual(json.load(urllib.request.urlopen(url, timeout=2)), doc)
            (self.out / "winner.json").write_text(json.dumps({"cam2": "c1"}))
            self.fs.frames["cam2"] += 1
            s.tick()
            doc = json.loads((self.out / "latest.json").read_text())
            self.assertEqual(doc["cams"]["cam2"]["chosen"]["source"], "c1")
            self.assertEqual(doc["cams"]["cam2"]["chosen"]["dy_mm"], -6.0)
            self.assertEqual(doc["cams"]["cam1"]["frame"], 10)  # cam1 record kept from the earlier tick
            lines = (self.out / "estimates.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertNotIn("_jpeg", lines[0])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_server_refuses_non_local_bind(self):
        with self.assertRaises(ValueError):
            S.make_server(self.svc(J["approach1"]), host="0.0.0.0", port=0)

    def test_atomic_write(self):
        p = self.out / "latest.json"
        S.write_json_atomic(p, {"a": 1})
        with mock.patch.object(S.os, "replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                S.write_json_atomic(p, {"a": 2})
        self.assertEqual(json.loads(p.read_text()), {"a": 1})  # the old file is intact
        self.assertEqual([x.name for x in self.out.iterdir()], ["latest.json"])  # no tmp left behind
        S.write_json_atomic(p, {"a": 3})
        self.assertEqual(json.loads(p.read_text()), {"a": 3})


class TestClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = pathlib.Path(self.tmp.name) / "latest.json"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, capture_t, pose="approach1", aliases=("grasp1",)):
        S.write_json_atomic(self.p, {"schema": S.SCHEMA, "cams": {
            "cam2": {"cam": "cam2", "capture_t": capture_t, "pose": pose, "pose_aliases": list(aliases), "chosen": {"ok": True}},
            "cam1": {"cam": "cam1", "capture_t": capture_t - 10, "pose": pose, "pose_aliases": [], "chosen": {"ok": True}}}})

    def test_age_and_pose(self):
        now = 1000.0
        self.write(now - 2)
        self.assertIsNotNone(client.latest(5, url=None, path=self.p, cam="cam2", now=now))
        self.assertIsNone(client.latest(1, url=None, path=self.p, cam="cam2", now=now))
        self.assertIsNone(client.latest(5, url=None, path=self.p, cam="cam1", now=now))  # 12 s old
        doc = client.latest(5, url=None, path=self.p, now=now)
        self.assertEqual(list(doc["cams"]), ["cam2"])
        self.assertIsNotNone(client.latest(5, "approach1", url=None, path=self.p, cam="cam2", now=now))
        self.assertIsNotNone(client.latest(5, "grasp1", url=None, path=self.p, cam="cam2", now=now))
        self.assertIsNone(client.latest(5, "pull_out", url=None, path=self.p, cam="cam2", now=now))
        self.write(now - 2, pose=None, aliases=())
        self.assertIsNone(client.latest(5, "approach1", url=None, path=self.p, now=now))
        self.assertIsNone(client.latest(5, url=None, path=self.p, now=now + 100))

    def test_service_down_returns_none(self):
        self.assertIsNone(client.latest(5, url="http://127.0.0.1:9/latest", path=pathlib.Path(self.tmp.name) / "missing.json"))


class TestNeverCommands(Base):
    def test_no_image_or_motion_call(self):
        s = self.svc(J["approach1"])
        for i in range(5):
            self.fs.frames["cam1"] += 1
            self.fs.frames["cam2"] += 1
            s.tick()
        self.assertTrue(set(self.cell.accessed) <= {"state", "gripper_state"}, self.cell.accessed)
        self.assertGreater(len(self.cell.accessed), 0)
        ro = s.cell
        self.assertIsInstance(ro, S.ReadOnlyCell)
        for name in RecordingCell.FORBIDDEN:
            with self.assertRaises(AttributeError):
                getattr(ro, name)

    def test_source_has_no_image_or_motion_call(self):
        import re
        for f in ("pose_service.py", "estimators.py", "poses.py", "client.py"):
            src = (HERE / f).read_text()
            self.assertIsNone(re.search(r"\.(image|image_array|move_[jlc]|gripper_(move|open|close)|servo|jog_start|enable)\(", src), f)


class TestRealEstimators(unittest.TestCase):
    """the real estimators on the committed seated references (no stream, no cell)"""

    def test_goal_image_against_itself_is_zero(self):
        import cv2
        import estimators as E
        img = cv2.imread(str(E.SEATED_REFS / "cam2" / "seated_at_approach1.jpg"))
        out = E.GoalImage(jacobian_root=tempfile.mkdtemp())(img, None, {"pose": "approach1"})
        self.assertTrue(out["ok"], out)
        self.assertLess(abs(out["dx_mm"]) + abs(out["dy_mm"]), 0.5)
        self.assertIn("NOMINAL", out["jacobian"])
        self.assertFalse(E.GoalImage()(img, None, {"pose": "lin_retreat"})["ok"])  # no reference for that pose

    def test_cam1_holder_and_clear(self):
        import cv2
        import estimators as E
        img = cv2.imread(str(E.SEATED_REFS / "cam1" / "seated_at_pull_out.jpg"))
        h = E.HolderNumeric()(img, None, {})
        self.assertIn(h["state"], ("FULL", "EMPTY"))
        w = E.WorkspaceClear()(img, None, {})
        self.assertIn("clear", w)

    def test_c1_when_onnxruntime_is_there(self):
        import estimators as E
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("no onnxruntime in this venv (~/venvs/cell); the service runs in ~/venvs/ml")
        import cv2
        c1 = E.C1()
        out = c1(cv2.imread(str(E.SEATED_REFS / "cam2" / "seated_at_pull_out.jpg")), None, {"pose": "pull_out"})
        if not out["ok"] and "FileNotFoundError" in out.get("error", ""):
            self.skipTest(out["error"])
        self.assertTrue(out["ok"], out)
        self.assertTrue(out["out_of_training_pose"])
        self.assertFalse(out["bias_subtracted"])

    def test_c1_without_model_reports_not_raises(self):
        import estimators as E
        out = E.C1(model_path="/nonexistent/c1.onnx")(None, None, {"pose": "approach1"})
        self.assertFalse(out["ok"])
        self.assertIn("error", out)


if __name__ == "__main__":
    unittest.main()
