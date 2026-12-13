"""Cosmos Reason judges one candidate waypoint from its Isaac renders (KIT-ADR-008 am.20).

One request per candidate: the sim cam1 (fixed, top view), cam2 (wrist fisheye) and overview renders at the candidate pose, the
model nvidia/Cosmos-Reason1-7B (the base model, not the k0-holder LoRA) on the Brev L40S vLLM server, temperature 0.3, three votes
in one call (`n: 3`, OpenAI chat-completions sampling parameter served by vLLM; checked with nvidia-context7 /websites/vllm_ai_en_stable
and measured 2026-12-13: 3 choices, 2.5 s with three 640 px images). Transport, JSON extraction and downscaling are reused from
code/vision/supervisor/cosmos_check.py.

The prompt is NEUTRAL (the K0 lesson of cosmos_check.py: a prompt that describes the expected state gets "ok" on bad frames): it asks
for FACTS (what the gripper or plug touches or nearly touches, how big the gap is, whether the plug axis lines up with the target
axis, whether the cable looks strained or wrapped), and the decision is made here in code:
    vote good  = not (gap == "touching" with an object the waypoint is not meant to touch) and not (port waypoint and aligned is
                 False) and cable_bad is not True
    good       = at least 2 of 3 votes good;   veto (good False) = at least 2 of 3 votes bad;   otherwise None (unsure)
    confidence = the share of votes that agree with the outcome
Numeric gates stay hard and are applied before (candidates.py); Cosmos only chooses among the valid candidates and can veto.
Every request and every raw answer goes to the log (jsonl). Standard library + numpy/cv2 (downscale) only.
"""
from __future__ import annotations

import base64
import datetime
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
SUP = HERE.parent / "supervisor"
if str(SUP) not in sys.path:
    sys.path.insert(0, str(SUP))
import cosmos_check as cc  # noqa: E402

MODEL = "nvidia/Cosmos-Reason1-7B"
TEMPERATURE = 0.3
VOTES = 3
MAX_SIDE = 640
MAX_TOKENS = 450
TIMEOUT_S = 40.0
OBJECTS = ("none", "board", "holder", "plug", "nic", "port", "sc_adapter", "cable", "table", "other")
GAPS = ("large", "small", "touching")

SYSTEM = ("You inspect renders of a simulated robot cell. A white robot arm carries a black two-finger gripper. On a black task board "
          "stand two grey cable holders, a green network card (NIC) in a grey bracket with SFP ports, and a blue SC adapter. A small "
          "silver SFP plug may be in a holder or held between the fingers. You never control the robot; you only report what you see.")
INTRO = ("Image 1 is a fixed camera looking down at the board. Image 2 is a fisheye camera on the gripper (it is mounted upside down, "
         "edges are distorted). Image 3 is a side overview of the cell. The robot is at a candidate waypoint: {what}.")
QUESTION = (
    "Answer from the images only.\n"
    "1. Which object is closest to the gripper fingers, the gripper body or the held plug: none, board, holder, plug (a plug that is "
    "NOT held), nic, port, sc_adapter, cable, table or other?\n"
    "2. How large is that gap: large (clearly more than a finger width), small (less than a finger width) or touching (contact or "
    "overlap)?\n"
    "3. {axis_q}\n"
    "4. Is any cable visibly stretched tight or wrapped around the gripper? (true, false, or null if no cable is visible)\n"
    "Think briefly, then end with ONE JSON object and nothing after it: "
    '{{"closest": "<object>", "gap": "large|small|touching", "aligned": true|false|null, "cable_bad": true|false|null, '
    '"reason": "<one short sentence>"}}')
AXIS_PORT = ("The plug should line up with the opening of the target port (the upper SFP cage of the NIC). Does the long axis of the plug "
             "point straight into that opening? (true or false)")
AXIS_NONE = "No alignment is needed at this waypoint: answer null."


def build_messages(images: dict, what: str, port: bool):
    content = []
    for i, (name, jpeg) in enumerate(images.items(), 1):
        content.append({"type": "text", "text": f"Image {i}: {name}"})
        b64 = base64.b64encode(cc.downscale_jpeg(jpeg, MAX_SIDE)).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
    q = INTRO.format(what=what) + "\n" + QUESTION.format(axis_q=AXIS_PORT if port else AXIS_NONE)
    content.append({"type": "text", "text": q})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def _tri(v):
    if isinstance(v, bool) or v is None:
        return v
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else None


def parse_vote(text: str, port: bool = False, expected=()) -> dict:
    """one answer -> {closest, gap, aligned, cable_bad, reason, good}; good None when the answer has no usable JSON. A contact waypoint
    (grasp, pull-out, port) names the objects it is meant to touch in `expected`: touching one of them is not a fault. `aligned` counts
    only at a port waypoint."""
    text = text or ""
    tail = text.rsplit("</think>", 1)[-1]
    obj = cc.last_json_object(tail)
    if obj is None or ("<think>" in text and "</think>" not in text):
        return {"closest": None, "gap": None, "aligned": None, "cable_bad": None, "reason": "no usable JSON answer", "good": None}
    closest = str(obj.get("closest", "")).strip().lower() or None
    closest = closest if closest in OBJECTS else ("other" if closest else None)
    gap = str(obj.get("gap", "")).strip().lower()
    gap = gap if gap in GAPS else None
    v = {"closest": closest, "gap": gap, "aligned": _tri(obj.get("aligned")), "cable_bad": _tri(obj.get("cable_bad")),
         "reason": str(obj.get("reason", ""))[:240]}
    if gap is None:
        v["good"] = None
    else:
        touch_bad = gap == "touching" and closest not in tuple(expected)
        v["good"] = bool(not touch_bad and not (port and v["aligned"] is False) and v["cable_bad"] is not True)
    return v


def fuse(votes: list, need: int = 2) -> dict:
    """{good: True | False | None, confidence, reasons, n_good, n_bad}"""
    n_good = sum(1 for v in votes if v.get("good") is True)
    n_bad = sum(1 for v in votes if v.get("good") is False)
    n = max(1, len(votes))
    if n_good >= need:
        good, conf = True, n_good / n
    elif n_bad >= need:
        good, conf = False, n_bad / n
    else:
        good, conf = None, max(n_good, n_bad) / n
    reasons = [v["reason"] for v in votes if v.get("reason") and (good is None or v.get("good") is good)]
    return {"good": good, "confidence": round(conf, 2), "reasons": reasons[:3], "n_good": n_good, "n_bad": n_bad,
            "facts": [{k: v.get(k) for k in ("closest", "gap", "aligned", "cable_bad")} for v in votes]}


def judge(images: dict, what: str, port: bool = False, expected=(), endpoint=None, model=MODEL, votes=VOTES, timeout=TIMEOUT_S, log_path=None,
          post=None, tag="") -> dict | None:
    """the fused verdict, or None when the server is unreachable (the caller then decides on the numbers alone and says so)"""
    endpoint = endpoint or cc.DEFAULT_ENDPOINT
    t0 = time.monotonic()
    rec = {"t": datetime.datetime.now().isoformat(timespec="milliseconds"), "tag": tag, "endpoint": endpoint, "model": model,
           "images": list(images), "what": what, "port": port, "expected": list(expected), "temperature": TEMPERATURE, "votes": votes}
    try:
        msgs = build_messages(images, what, port)
        rec["prompt"] = [c["text"] for c in msgs[1]["content"] if c["type"] == "text"]
        body = {"model": model, "messages": msgs, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE, "n": votes}
        texts = []
        while len(texts) < votes:   # a server that ignores n returns one choice: ask again for the rest
            req = dict(body, n=votes - len(texts))
            resp = cc._call_with_deadline(lambda: (post or cc._post)(endpoint, req, timeout), timeout)
            texts += [(c["message"].get("content") or "") for c in resp["choices"]]
        texts = texts[:votes]
        parsed = [parse_vote(t, port, expected) for t in texts]
        out = fuse(parsed)
        out.update({"votes": parsed, "raw": [t.strip() for t in texts], "ms": int((time.monotonic() - t0) * 1000)})
        rec["answer"] = out
        cc._log(log_path, rec)
        return out
    except (TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as e:
        rec.update({"error": f"{type(e).__name__}: {e}", "ms": int((time.monotonic() - t0) * 1000)})
        cc._log(log_path, rec)
        return None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="judge one candidate from its renders")
    ap.add_argument("--cam1", required=True)
    ap.add_argument("--cam2", required=True)
    ap.add_argument("--overview", required=True)
    ap.add_argument("--what", default="the gripper carries the plug in free space")
    ap.add_argument("--port", action="store_true")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    imgs = {n: pathlib.Path(getattr(a, n)).read_bytes() for n in ("cam1", "cam2", "overview")}
    print(json.dumps(judge(imgs, a.what, a.port, log_path=a.log or None), indent=1)[:3000])
