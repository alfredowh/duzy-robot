"""Offline tests of the C1 server (stub and, when onnxruntime is present, a real ONNX backend) and the client, on localhost.
Run: ~/venvs/ml/bin/python -m unittest discover -s code/vision/c1 -t code/vision/c1 -p 'test_infer*.py'  (stub tests also run with plain python3)"""
import base64
import http.client
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import c1_client as cl  # noqa: E402
import infer_server as srv  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0fake\xff\xd9"


def start(svc):
    s = srv.serve(svc, ["127.0.0.1"], 0)[0]
    return s, s.server_address[1]


def post(port, obj, raw=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/infer", raw if raw is not None else json.dumps(obj), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, json.loads(r.read())


class StubServer(unittest.TestCase):
    def setUp(self):
        self.svc = srv.Service(srv.Stub(), {"stages": ["grasp", "pre_insert"]}, log=lambda *_: None)
        self.s, self.port = start(self.svc)

    def tearDown(self):
        self.s.shutdown()
        self.s.server_close()

    def test_round_trip(self):
        st, d = post(self.port, {"stage": "grasp", "camera": "cam2", "jpeg_b64": base64.b64encode(JPEG).decode()})
        self.assertEqual(st, 200)
        self.assertEqual((d["conf"], d["model"], d["backend"], d["dx_mm"]), (0.0, "stub", "stub", 0.0))
        for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "conf", "ms", "model"):
            self.assertIn(k, d)

    def test_health(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", "/health")
        d = json.loads(c.getresponse().read())
        self.assertTrue(d["ok"])
        self.assertEqual(d["backend"], "stub")

    def test_bad_requests(self):
        b64 = base64.b64encode(JPEG).decode()
        self.assertEqual(post(self.port, {"stage": "nope", "jpeg_b64": b64})[0], 400)
        self.assertEqual(post(self.port, {"stage": "grasp", "camera": "cam1", "jpeg_b64": b64})[0], 400)
        self.assertEqual(post(self.port, {"stage": "grasp", "jpeg_b64": base64.b64encode(b"not a jpeg").decode()})[0], 400)
        self.assertEqual(post(self.port, {"stage": "grasp", "jpeg_b64": "!!!"})[0], 400)
        self.assertEqual(post(self.port, None, raw="{broken")[0], 400)

    def test_client(self):
        r = cl.infer("grasp", JPEG, "127.0.0.1", self.port)
        self.assertIsNotNone(r)
        self.assertEqual(r["conf"], 0.0)
        self.assertEqual(cl.health("127.0.0.1", self.port)["backend"], "stub")
        self.assertIsNone(cl.infer("bad-stage", JPEG, "127.0.0.1", self.port))

    def test_client_no_server_is_none(self):
        t = time.time()
        self.assertIsNone(cl.infer("grasp", JPEG, "127.0.0.1", 1))
        self.assertLess(time.time() - t, 1.0)

    def test_fallback_when_nothing_to_load(self):
        be, side = srv.load_backend(tempfile.mkdtemp(), log=lambda *_: None)
        self.assertEqual(be.name, "stub")
        self.assertEqual(side["model"], "stub")


class Timeout(unittest.TestCase):
    def test_client_times_out_in_about_500_ms(self):
        # a listener that accepts but never answers
        import socket
        ls = socket.socket()
        ls.bind(("127.0.0.1", 0))
        ls.listen(1)
        t = time.time()
        self.assertIsNone(cl.infer("grasp", JPEG, "127.0.0.1", ls.getsockname()[1]))
        dt = time.time() - t
        ls.close()
        self.assertTrue(0.4 < dt < 1.0, dt)


def have_ort():
    try:
        import cv2  # noqa: F401
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(have_ort(), "onnx / onnxruntime / cv2 not installed")
class OnnxServer(unittest.TestCase):
    def test_onnx_backend_round_trip(self):
        import cv2
        import numpy as np
        import onnx
        from onnx import TensorProto as T, helper, numpy_helper
        d = pathlib.Path(tempfile.mkdtemp())
        W = numpy_helper.from_array(np.zeros((3 * 224 * 224, 5), np.float32), "W")
        B = numpy_helper.from_array(np.array([1.0, -2.0, 0.5, 3.0, -9.0], np.float32), "B")
        g = helper.make_graph(
            [helper.make_node("Flatten", ["image"], ["f"], axis=1), helper.make_node("MatMul", ["f", "W"], ["m"]), helper.make_node("Add", ["m", "B"], ["out"])],
            "t", [helper.make_tensor_value_info("image", T.FLOAT, [1, 3, 224, 224]), helper.make_tensor_value_info("stage", T.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("out", T.FLOAT, [1, 5])], [W, B])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        onnx.save(m, str(d / "c1.onnx"))
        (d / "c1.json").write_text(json.dumps({"model": "c1-test", "stages": ["grasp", "pre_insert"]}))
        be, side = srv.load_backend(d, log=lambda *_: None)
        self.assertEqual(be.name, "onnx")
        svc = srv.Service(be, side, log=lambda *_: None)
        s, port = start(svc)
        try:
            ok, buf = cv2.imencode(".jpg", (np.random.rand(120, 160, 3) * 255).astype(np.uint8))
            r = cl.infer("pre_insert", buf.tobytes(), "127.0.0.1", port, timeout_s=5)
            self.assertEqual((r["dx_mm"], r["dy_mm"], r["dz_mm"], r["dyaw_deg"]), (1.0, -2.0, 0.5, 3.0))
            self.assertAlmostEqual(r["conf"], srv.conf_from_logvar(-9.0), 6)
            self.assertEqual(r["backend"], "onnx")
            self.assertEqual(r["model"], "c1-test:onnx")
        finally:
            s.shutdown()
            s.server_close()


class Pose(unittest.TestCase):
    def test_correction_pose(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy")
        import geometry as geo
        tcp = [0.5, 0.1, 0.2, 0.0, 0.0, 0.0, 1.0]
        p = cl.correction_pose(tcp, {"dx_mm": 10, "dy_mm": -1, "dz_mm": 0, "dyaw_deg": 0})
        self.assertAlmostEqual(p[0], 0.503, 6)  # clamped to 3 mm
        self.assertAlmostEqual(p[1], 0.099, 6)


if __name__ == "__main__":
    unittest.main()
