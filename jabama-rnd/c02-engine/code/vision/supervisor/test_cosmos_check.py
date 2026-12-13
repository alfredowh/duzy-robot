"""Offline tests of the Cosmos Reason client against a fake OpenAI server on localhost (http.server). No GPU, no network.

# pc1-test-ok: offline unit suite
    ~/venvs/cell/bin/python -m unittest discover -s code/vision/supervisor -t code/vision/supervisor   (from TASK-realization/)
"""
import http.server
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cosmos_check as cc  # noqa: E402


def jpeg(w=1280, h=960):
    im = np.random.RandomState(1).randint(0, 255, (h, w, 3)).astype(np.uint8)
    return cv2.imencode(".jpg", im)[1].tobytes()


class Fake(http.server.BaseHTTPRequestHandler):
    reply = {}
    delay = 0.0
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(body)
        time.sleep(Fake.delay)
        msg = Fake.reply
        out = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class Server:
    def __enter__(self):
        Fake.reply, Fake.delay, Fake.seen = {}, 0.0, []
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


class TestParse(unittest.TestCase):
    def test_last_json_after_reasoning_with_braces(self):
        t = 'Looking at {the holder}: the plug is there. Example {"decision": "abort"} is not mine.</think>\n<answer>\n{"decision": "OK", "reason": "plug in holder, path free", "confidence": 0.9}\n</answer>'
        r = cc.parse_answer(t)
        self.assertEqual((r["decision"], r["confidence"]), ("ok", 0.9))

    def test_plain_json_and_fenced(self):
        self.assertEqual(cc.parse_answer('```json\n{"decision":"retry","reason":"glare","confidence":0.4}\n```')["decision"], "retry")

    def test_unparsable_is_unsure_never_abort(self):
        for t in ("", "I cannot tell", "{broken json", '{"decision": "maybe"}', "<think>still thinking {\"decision\": \"abort\"}"):
            r = cc.parse_answer(t)
            self.assertEqual((r["decision"], r["confidence"]), ("unsure", 0.0), t)

    def test_confidence_clamped_and_defaulted(self):
        self.assertEqual(cc.parse_answer('{"decision":"ok","confidence":7}')["confidence"], 1.0)
        self.assertEqual(cc.parse_answer('{"decision":"ok","confidence":"high"}')["confidence"], 0.5)


class TestImages(unittest.TestCase):
    def test_downscale_max_768(self):
        im = cv2.imdecode(np.frombuffer(cc.downscale_jpeg(jpeg(1280, 960)), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(max(im.shape[:2]), 768)
        small = jpeg(320, 240)
        self.assertEqual(cc.downscale_jpeg(small), small)


class TestHolder(unittest.TestCase):
    def test_k0_majority_full_empty(self):
        for answers, state, decision in ((["... so FULL", "FULL", "EMPTY then FULL", "FULL", "EMPTY"], "FULL", "ok"),
                                         (["EMPTY", "EMPTY", "FULL", "EMPTY", "EMPTY"], "EMPTY", "abort"),
                                         (["FULL", "EMPTY", "EMPTY", "FULL", "EMPTY"], None, "unsure"), (["no idea", "FULL", "EMPTY", "x", "y"], None, "unsure")):
            it = iter(answers)
            r = cc.check("K0", {"cam1/x.jpg": jpeg(640, 400)}, post=lambda e, b, t: {"choices": [{"message": {"content": next(it)}}]})
            self.assertEqual((r["state"], r["decision"]), (state, decision))


class TestCheck(unittest.TestCase):
    def test_reasoning_before_json_in_content(self):
        with Server() as s, tempfile.TemporaryDirectory() as d:
            Fake.reply = {"content": '<think>\nThe plug is in the holder. Nothing near the board.\n</think>\n\n<answer>\n{"decision": "ok", "reason": "plug in holder", "confidence": 0.85}\n</answer>'}
            log = pathlib.Path(d) / "supervisor.jsonl"
            r = cc.check("K4", {"cam2/s7_verify.jpg": jpeg()}, {"note": "x"}, endpoint=s.url, log_path=log)  # K0 has its own FULL/EMPTY path
            self.assertEqual((r["decision"], r["confidence"]), ("ok", 0.85))
            self.assertIn("plug is in the holder", r["raw"])
            self.assertIsInstance(r["ms"], int)
            rec = json.loads(log.read_text().splitlines()[0])
            self.assertEqual((rec["checkpoint"], rec["images"]), ("K4", ["cam2/s7_verify.jpg"]))
            self.assertEqual(rec["answer"]["decision"], "ok")
            req = Fake.seen[0]
            self.assertEqual(req["model"], cc.DEFAULT_MODEL)
            user = req["messages"][1]["content"]
            self.assertEqual([c["type"] for c in user], ["text", "image_url", "text"])
            self.assertTrue(user[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_server_side_reasoning_parser_field(self):
        with Server() as s:
            Fake.reply = {"reasoning_content": "thinking {not json}", "content": '{"decision": "abort", "reason": "plug missing", "confidence": 0.7}'}
            r = cc.check("K3", {"a.jpg": jpeg(), "b.jpg": jpeg()}, {"gripper_width_mm": 12.5}, endpoint=s.url)
            self.assertEqual(r["decision"], "abort")
            self.assertIn("thinking", r["raw"])
            self.assertIn("gripper_width_mm = 12.5", json.dumps(Fake.seen[0]))

    def test_garbage_answer_is_unsure(self):
        with Server() as s:
            Fake.reply = {"content": "I think it looks fine."}
            r = cc.check("K4", {"a.jpg": jpeg()}, endpoint=s.url)
            self.assertEqual((r["decision"], r["confidence"]), ("unsure", 0.0))

    def test_timeout_returns_none_and_logs(self):
        with Server() as s, tempfile.TemporaryDirectory() as d:
            Fake.delay = 2.0
            log = pathlib.Path(d) / "supervisor.jsonl"
            t0 = time.monotonic()
            r = cc.check("K1", {"a.jpg": jpeg(), "g.jpg": jpeg()}, endpoint=s.url, timeout=0.5, log_path=log)
            self.assertIsNone(r)
            self.assertLess(time.monotonic() - t0, 1.5)
            self.assertIn("TimeoutError", json.loads(log.read_text().splitlines()[0])["error"])

    def test_unreachable_returns_none(self):
        self.assertIsNone(cc.check("K0", {"a.jpg": jpeg()}, endpoint="http://127.0.0.1:9/v1", timeout=2))

    def test_unknown_checkpoint(self):
        with self.assertRaises(ValueError):
            cc.check("K9", {})

    def test_every_checkpoint_has_a_prompt_with_the_cell(self):
        for k in cc.CHECKPOINTS:
            m = cc.build_messages(k, {"a.jpg": jpeg(320, 240)}, {})
            self.assertIn("SFP", m[0]["content"])
            self.assertIn("rotated by 180", m[0]["content"])
            self.assertIn("JSON", m[1]["content"][-1]["text"])

    def test_cli(self):
        with Server() as s, tempfile.TemporaryDirectory() as d:
            Fake.reply = {"content": '{"decision": "ok", "reason": "r", "confidence": 0.6}'}
            f = pathlib.Path(d) / "c1.jpg"
            f.write_bytes(jpeg(320, 240))
            self.assertEqual(cc.main(["K0", "--cam1", str(f), "--endpoint", s.url]), 0)
            self.assertEqual(cc.main(["K0", "--cam1", str(f), "--endpoint", "http://127.0.0.1:9/v1", "--timeout", "2"]), 2)


if __name__ == "__main__":
    unittest.main()
