#!/usr/bin/env python3
"""Cosmos Reason second opinion on the plug orientation (KIT-ADR-008 am.17 part b). It never decides alone: insert_planner.py fuses it
with the geometric estimate (adaptive/plug_axis.py) and only an agreement on the direction can allow a rotation.

One frame -> one question, asked VOTES (3) times at temperature 0.3 (like holder_state): a crop of cam2 around the plug and the holder
opening (same pixel size every time; full frames with leading prompts failed for holder_state), optionally preceded by the same crop of
the seated reference (aligned). The question is neutral: aligned or rotated / tilted, which way IN THE IMAGE, roughly how much.

    axis_opinion(jpeg_bytes) -> {"aligned": True|False|None, "direction": "clockwise"|"counterclockwise"|"none"|None,
                                 "magnitude_bin": "0"|"1-2"|"3-5"|">5"|None, "sign": -1|0|+1|None, "votes": [...], "raw": [...], "ms"}
    or None when the server is unreachable (the planner then runs on geometry alone and never rotates).

sign: the image direction mapped to the sign of plug_axis.analyse_cam2()["yaw_deg"] (ECC convention). In pixel coordinates (y down) a
clockwise turn on the screen makes the board line's angle grow and the plug axis' angle fall; yaw_deg = -board change, so clockwise -> -1,
counterclockwise -> +1, aligned -> 0. The cam2 mount is rotated 180 deg; the prompt asks in image terms only, so the mount does not
enter the mapping.

    python cosmos_axis.py FRAME.jpg [--reference] [--endpoint URL] [--model M]
"""
from __future__ import annotations

import base64
import collections
import datetime
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cosmos_check as cc  # noqa: E402

VOTES = 3
TEMPERATURE = 0.3
MAX_TOKENS = 700
TIMEOUT_S = 25.0                    # per vote; a single-image answer took 13 s when it reasoned at length
CROP_960 = (190, 470, 380, 620)     # y0, y1, x0, x1 in 960x720 cam2 pixels: holder block, opening rim, plug body, LC end
CROP_OUT = (480, 560)               # width, height of the crop sent (2x)
REF_CAM2 = HERE.parent / "adaptive" / "refs_seated" / "cam2" / "seated_at_approach1.jpg"
BINS = ("0", "1-2", "3-5", ">5")
DIRS = ("clockwise", "counterclockwise", "none")
SIGN = {"clockwise": -1, "counterclockwise": +1, "none": 0}

INTRO = ("The picture is a close-up from a camera on a robot gripper. At the top is a grey holder block (the opening); below it a small "
         "silver SFP transceiver plug comes out of the holder, with its label, and at the bottom the beige fibre connector end. ")
SYSTEM = ("You are an inspection assistant for a robot cell; you never control the robot. Keep the reasoning very short (at most three "
          "sentences) and always end with the JSON object asked for.")
QUESTION = ("Look at the plug's long axis (its two long side edges) and at the holder opening it sits in (the holder block's bottom rim "
            "and the board edge behind it). Is the plug aligned with the opening's axis, or is it rotated / tilted relative to it? If it is "
            "rotated, in which direction IN THIS IMAGE does the plug's top end turn: clockwise or counterclockwise? Roughly how many degrees: "
            "0, 1-2, 3-5, or more than 5? Describe only what you see, in at most three short sentences, then give the answer on the last line "
            'as ONE JSON object: {"aligned": true|false, "direction": "clockwise"|"counterclockwise"|"none", "magnitude": "0"|"1-2"|"3-5"|">5"}')
QUESTION_REF = ("Image 1 is the reference: the same view when the plug and the gripper are exactly aligned. Image 2 is the current view. "
                "Compare image 2 with image 1. " + QUESTION.replace("IN THIS IMAGE", "IN IMAGE 2"))


def crop_cam2(data: bytes, crop=CROP_960, size=CROP_OUT) -> bytes:
    """JPEG of the plug / opening region at a fixed pixel size (any input frame size: the crop is given in 960x720 pixels)"""
    import cv2
    import numpy as np
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("unreadable JPEG")
    h, w = im.shape[:2]
    s = w / 960.0
    y0, y1, x0, x1 = (int(round(v * s)) for v in crop)
    c = cv2.resize(im[y0:y1, x0:x1], size, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes()


def parse_axis(text: str) -> dict:
    """one answer -> {"aligned", "direction", "magnitude_bin"} (None fields when not given or unusable)"""
    text = text or ""
    tail = text.rsplit("</think>", 1)[-1]
    obj = cc.last_json_object(tail) or {}
    out = {"aligned": None, "direction": None, "magnitude_bin": None}
    al = obj.get("aligned")
    if isinstance(al, bool):
        out["aligned"] = al
    elif isinstance(al, str) and al.strip().lower() in ("true", "false"):
        out["aligned"] = al.strip().lower() == "true"
    d = str(obj.get("direction", "")).strip().lower().replace("-", "").replace(" ", "").replace("_", "")
    d = {"clockwise": "clockwise", "cw": "clockwise", "counterclockwise": "counterclockwise", "anticlockwise": "counterclockwise",
         "ccw": "counterclockwise", "none": "none", "": None}.get(d)
    out["direction"] = d
    m = str(obj.get("magnitude", "")).strip().replace(" ", "").replace("deg", "").replace("degrees", "")
    m = {"0": "0", "1-2": "1-2", "3-5": "3-5", ">5": ">5", "morethan5": ">5", "5+": ">5"}.get(m)
    out["magnitude_bin"] = m
    if out["aligned"] is True and out["direction"] is None:
        out["direction"] = "none"
    if out["direction"] == "none" and out["aligned"] is None:
        out["aligned"] = True
    return out


def fuse_votes(parsed: list) -> dict:
    """majority of the votes: aligned / direction / magnitude each need > half of the votes, else None (unsure)"""
    n = len(parsed)

    def maj(key):
        c = collections.Counter(p[key] for p in parsed if p[key] is not None).most_common(1)
        return c[0][0] if c and c[0][1] * 2 > n else None
    aligned, direction, mag = maj("aligned"), maj("direction"), maj("magnitude_bin")
    if aligned is True:
        direction = direction if direction == "none" else (direction or "none")
    sign = None
    if aligned is True and direction in (None, "none"):
        sign = 0
    elif aligned is False and direction in ("clockwise", "counterclockwise"):
        sign = SIGN[direction]
    return {"aligned": aligned, "direction": direction, "magnitude_bin": mag, "sign": sign}


def axis_opinion(jpeg: bytes, reference: bool = False, endpoint=None, model=None, timeout=TIMEOUT_S, votes=VOTES, log_path=None, post=None,
                 ref_jpeg: bytes | None = None):
    """the fused Cosmos opinion on one cam2 frame (module text) or None when unreachable"""
    endpoint = endpoint or cc.DEFAULT_ENDPOINT
    model = model or cc.DEFAULT_MODEL
    t0 = time.monotonic()
    rec = {"t": datetime.datetime.now().isoformat(timespec="milliseconds"), "checkpoint": "plug-axis", "endpoint": endpoint, "model": model,
           "reference": reference}
    try:
        def url(b):
            return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
        content = []
        if reference:
            ref = ref_jpeg if ref_jpeg is not None else REF_CAM2.read_bytes()
            content += [url(crop_cam2(ref))]
            q = INTRO + QUESTION_REF
        else:
            q = INTRO + QUESTION
        content += [url(crop_cam2(jpeg)), {"type": "text", "text": q}]
        body = {"model": model, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}
        texts, parsed = [], []
        for _ in range(votes):
            resp = cc._call_with_deadline(lambda: (post or cc._post)(endpoint, body, timeout), timeout)
            texts.append(resp["choices"][0]["message"].get("content") or "")
            parsed.append(parse_axis(texts[-1]))
        out = fuse_votes(parsed)
        out.update({"votes": parsed, "raw": [t.strip()[-400:] for t in texts], "ms": int((time.monotonic() - t0) * 1000)})
        rec["answer"] = out
        cc._log(log_path, rec)
        return out
    except (TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as e:
        rec.update({"error": f"{type(e).__name__}: {e}", "ms": int((time.monotonic() - t0) * 1000)})
        cc._log(log_path, rec)
        return None


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Cosmos Reason opinion on the plug axis of cam2 frames")
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--reference", action="store_true", help="send the seated reference crop first (image 1)")
    ap.add_argument("--endpoint", default=cc.DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=cc.DEFAULT_MODEL)
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    for f in a.frames:
        r = axis_opinion(pathlib.Path(f).read_bytes(), reference=a.reference, endpoint=a.endpoint, model=a.model, log_path=a.log)
        print(json.dumps({"frame": f, **(r or {"error": "no answer"})}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
