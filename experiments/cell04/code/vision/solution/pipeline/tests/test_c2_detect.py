"""c2_detect.py decode / NMS / letterbox and the /detect route of infer_server_c2.py (stub backend, localhost HTTP, no model).
Run: ~/venvs/cell/bin/python tests/test_c2_detect.py   (needs numpy + cv2; the ONNX path needs onnxruntime and is skipped here)"""
import base64
import http.client
import json
import pathlib
import sys
import threading
import unittest
from http.server import HTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jetson"))
try:
    import cv2
    import numpy as np
    import c2_detect as c2
    import infer_server_c2 as srv
    HAVE = True
except Exception as e:  # pragma: no cover
    HAVE, WHY = False, str(e)

CLS = c2.DEFAULT_CLASSES if HAVE else []


def row(cx, cy, w, h, obj, cls, p=1.0):
    r = np.zeros(5 + len(CLS))
    r[:5] = [cx, cy, w, h, obj]
    r[5 + cls] = p
    return r


@unittest.skipUnless(HAVE, "numpy / cv2 not importable here: use ~/venvs/cell/bin/python")
class Detect(unittest.TestCase):
    def test_letterbox_ratio_and_pad(self):
        img = np.full((480, 640, 3), 7, np.uint8)
        chw, r = c2.letterbox(img, 320)
        self.assertEqual(chw.shape, (3, 320, 320))
        self.assertAlmostEqual(r, 0.5)
        self.assertEqual(float(chw[0, 100, 100]), 7.0)
        self.assertEqual(float(chw[0, 300, 100]), 114.0)  # padded bottom

    def test_decode_nms_scale_and_clip(self):
        out = np.stack([row(100, 100, 40, 40, 0.9, 1), row(102, 100, 40, 40, 0.8, 1),  # same box twice -> NMS keeps one
                        row(200, 50, 20, 20, 0.9, 5), row(10, 10, 5, 5, 0.1, 0)])        # weak one dropped
        d = c2.decode(out[None], 0.5, (640, 480), CLS, conf=0.3)
        self.assertEqual([x["cls"] for x in d], ["sc_plug", "board"])  # sorted by score; 0.9 first (sc_plug 0.9 and board 0.9: stable by score)
        sc = [x for x in d if x["cls"] == "sc_plug"][0]
        self.assertEqual(sc["box_xyxy"], [160.0, 160.0, 240.0, 240.0])  # (100 +- 20) / 0.5
        far = c2.decode(row(1000, 1000, 100, 100, 1, 0)[None, None], 1.0, (640, 480), CLS)
        self.assertEqual(far[0]["box_xyxy"][2:], [640.0, 480.0])

    def test_http_route_stub(self):
        import infer_server as base
        svc = base.Service(base.Stub(), {"model": "stub", "stages": base.DEFAULT_STAGES}, log=lambda m: None)
        dsvc = c2.DetectService(c2.StubDetector(), {"classes": CLS}, log=lambda m: None)
        httpd = HTTPServer(("127.0.0.1", 0), srv.make_handler(svc, dsvc))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            port = httpd.server_address[1]
            ok, buf = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))
            body = json.dumps({"camera": "cam1", "jpeg_b64": base64.b64encode(buf.tobytes()).decode()})

            def call(method, path, b=None):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request(method, path, b, {"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, json.loads(r.read())
            st, js = call("POST", "/detect", body)
            self.assertEqual(st, 200)
            self.assertEqual((js["detections"], js["backend"], js["image_size"]), ([], "stub", [64, 48]))
            st, js = call("GET", "/health")
            self.assertEqual((st, js["c2"]["classes"]), (200, CLS))
            self.assertEqual(call("POST", "/detect", json.dumps({"camera": "cam9", "jpeg_b64": ""}))[0], 400)
            self.assertEqual(call("POST", "/detect", json.dumps({"camera": "cam1", "jpeg_b64": base64.b64encode(b"nope").decode()}))[0], 400)
            self.assertEqual(call("POST", "/infer", json.dumps({"stage": "grasp", "camera": "cam2", "jpeg_b64": base64.b64encode(buf.tobytes()).decode()}))[0], 200)
            self.assertEqual(call("POST", "/other", "{}")[0], 404)
        finally:
            httpd.shutdown()

    def test_compare_tolerances(self):
        import compare_onnx_engine as cmp
        self.assertTrue(cmp.within_c1([1.0, -2.0, 0.0, 3.0], [1.02, -2.0, 0.0, 3.0]))   # 0.02 <= 1 % of 3.0 = 0.03
        self.assertFalse(cmp.within_c1([1.0, -2.0, 0.0, 3.0], [1.1, -2.0, 0.0, 3.0]))
        d = {"cls": "board", "score": 0.9, "box_xyxy": [10, 10, 50, 50]}
        self.assertTrue(cmp.within_c2([d], [{**d, "box_xyxy": [10.5, 10, 50, 50]}], 640))
        self.assertFalse(cmp.within_c2([d], [{**d, "box_xyxy": [30, 10, 50, 50]}], 640))
        self.assertFalse(cmp.within_c2([d], [], 640))


if __name__ == "__main__":
    unittest.main()
