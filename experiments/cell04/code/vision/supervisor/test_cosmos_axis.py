"""Offline tests of cosmos_axis.py (KIT-ADR-008 am.17): parsing, vote fusion, the request, unreachable server. No GPU, no network.

# pc1-test-ok: offline unit suite
    ~/venvs/sim/bin/python -m pytest code/vision/supervisor/test_cosmos_axis.py -q          (from TASK-realization/)
"""
import json
import pathlib
import sys
import urllib.error

import cv2
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cosmos_axis as ca  # noqa: E402


def jpeg(w=960, h=720):
    im = np.random.RandomState(2).randint(0, 255, (h, w, 3)).astype(np.uint8)
    return cv2.imencode(".jpg", im)[1].tobytes()


def answer(aligned, direction, mag, think="The plug looks slightly turned."):
    return f"{think}\n" + json.dumps({"aligned": aligned, "direction": direction, "magnitude": mag})


def test_parse_variants():
    assert ca.parse_axis(answer(False, "clockwise", "1-2")) == {"aligned": False, "direction": "clockwise", "magnitude_bin": "1-2"}
    assert ca.parse_axis(answer(False, "counter-clockwise", ">5"))["direction"] == "counterclockwise"
    assert ca.parse_axis(answer(False, "anticlockwise", "3-5"))["direction"] == "counterclockwise"
    assert ca.parse_axis(answer(True, "none", "0")) == {"aligned": True, "direction": "none", "magnitude_bin": "0"}
    assert ca.parse_axis('{"aligned": "true"}')["direction"] == "none"
    assert ca.parse_axis("no json here") == {"aligned": None, "direction": None, "magnitude_bin": None}
    assert ca.parse_axis('<think>{"aligned": false, "direction": "clockwise"}</think> {"aligned": true, "direction": "none"}')["aligned"] is True
    assert ca.parse_axis(answer(False, "sideways", "lots"))["direction"] is None


def test_fuse_majority_and_sign():
    cw = {"aligned": False, "direction": "clockwise", "magnitude_bin": "1-2"}
    ccw = {"aligned": False, "direction": "counterclockwise", "magnitude_bin": "1-2"}
    al = {"aligned": True, "direction": "none", "magnitude_bin": "0"}
    assert ca.fuse_votes([cw, cw, ccw])["sign"] == -1
    assert ca.fuse_votes([ccw, ccw, al])["sign"] == 1
    assert ca.fuse_votes([al, al, cw])["sign"] == 0
    f = ca.fuse_votes([cw, ccw, al])              # rotated 2:1, but no direction majority: unsure
    assert f["sign"] is None and f["aligned"] is False and f["direction"] is None


def test_axis_opinion_request_and_votes():
    seen = []
    replies = iter([answer(False, "clockwise", "1-2"), answer(False, "clockwise", "3-5"), answer(True, "none", "0")])

    def post(endpoint, body, timeout):
        seen.append(body)
        return {"choices": [{"message": {"content": next(replies)}}]}
    r = ca.axis_opinion(jpeg(), post=post)
    assert r["sign"] == -1 and r["direction"] == "clockwise" and len(r["votes"]) == 3
    b = seen[0]
    assert len(seen) == ca.VOTES and b["temperature"] == ca.TEMPERATURE and b["messages"][0]["role"] == "system"
    imgs = [c for c in b["messages"][1]["content"] if c["type"] == "image_url"]
    assert len(imgs) == 1
    assert "IN THIS IMAGE" in b["messages"][1]["content"][-1]["text"]


def test_axis_opinion_with_reference_sends_two_images():
    def post(endpoint, body, timeout):
        post.body = body
        return {"choices": [{"message": {"content": answer(True, "none", "0")}}]}
    r = ca.axis_opinion(jpeg(), reference=True, ref_jpeg=jpeg(1024, 768), post=post)
    assert r["sign"] == 0
    content = post.body["messages"][1]["content"]
    assert sum(c["type"] == "image_url" for c in content) == 2 and "IN IMAGE 2" in content[-1]["text"]


def test_crop_fixed_size_any_frame():
    for w, h in ((960, 720), (1024, 768)):
        c = cv2.imdecode(np.frombuffer(ca.crop_cam2(jpeg(w, h)), np.uint8), cv2.IMREAD_COLOR)
        assert (c.shape[1], c.shape[0]) == ca.CROP_OUT


@pytest.mark.parametrize("exc", [urllib.error.URLError("down"), TimeoutError("slow"), KeyError("choices")])
def test_unreachable_is_none_and_logged(tmp_path, exc):
    def post(endpoint, body, timeout):
        raise exc
    log = tmp_path / "sup.jsonl"
    assert ca.axis_opinion(jpeg(), post=post, log_path=log) is None
    assert "error" in json.loads(log.read_text().splitlines()[-1])
