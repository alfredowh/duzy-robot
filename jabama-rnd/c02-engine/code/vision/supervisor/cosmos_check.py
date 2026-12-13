#!/usr/bin/env python3
"""Cosmos Reason checkpoint supervisor client (KIT-ADR-008 amendment 3).

A VLM looks at the stills of a C02 checkpoint (K0..K4) and answers ok / retry / abort. It never commands motion; c02_run.py can only
become STRICTER because of it (an abort or retry is followed, an ok never overrides a failed numeric check, None / unsure = numeric checks decide).

The model is nvidia/Cosmos-Reason2-8B behind a vLLM OpenAI-compatible server on the Brev L40S (serve_cosmos_reason.sh), reached through
tunnel.sh at http://127.0.0.1:8000/v1. Frames leave the cell network only to our own instance.

    python3 cosmos_check.py K0 --cam1 f.jpg [--cam2 f.jpg] [--endpoint http://127.0.0.1:8000/v1]
    python3 cosmos_check.py K1 --cam2 cur.jpg --goal goal.jpg [--dx-px 3 --dy-px -2]
    python3 cosmos_check.py K2 --cam2 f.jpg --width-mm 12.5
    python3 cosmos_check.py K3 --cam1 a.jpg --cam2 b.jpg --width-mm 12.5
    python3 cosmos_check.py K4 --cam2 f.jpg

Standard library only, plus numpy + cv2 for the optional downscale (without them the JPEG is sent as it is).
"""
from __future__ import annotations

import argparse
import base64
import collections
import datetime
import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request

DEFAULT_ENDPOINT = os.environ.get("COSMOS_ENDPOINT", "http://127.0.0.1:8000/v1")
DEFAULT_MODEL = os.environ.get("COSMOS_MODEL", "nvidia/Cosmos-Reason1-7B")  # not gated on HF; Reason2-8B needs HF_TOKEN
# K0 only (holder_state): the LoRA adapter served next to the base model, e.g. COSMOS_HOLDER_MODEL=k0-holder-v1 (KIT-ADR-008 am.8).
# Default = the base model, so a box without the adapter keeps working; K1-K4 keep DEFAULT_MODEL.
HOLDER_MODEL = os.environ.get("COSMOS_HOLDER_MODEL", DEFAULT_MODEL)
MAX_SIDE_PX = 768
TIMEOUT_S = 10.0
MAX_TOKENS = 700          # the reasoning is asked to be short: the call has to finish inside TIMEOUT_S
DECISIONS = ("ok", "retry", "abort")
CHECKPOINTS = ("K0", "K1", "K2", "K3", "K4")

CELL = (
    "Scene: a small robot cell. A robot arm with a two-finger gripper handles one SFP transceiver plug (a small metal-and-plastic module "
    "with a pull tab). The plug normally rests in a grey holder. Its target is Port A, an SFP cage on a NIC bracket on the board. "
    "Two cameras: cam1 looks at the board from above (overview). cam2 is a fisheye camera mounted on the gripper, so it shows what "
    "is in front of the fingers; it is mounted rotated by 180 degrees, so the cam2 picture is upside down relative to the gripper "
    "(what is at the top of a cam2 image is physically at the bottom). Wide-angle distortion near the cam2 edges is normal."
)

FORMAT = (
    "Think briefly (at most five short sentences), then give the final answer as ONE JSON object and nothing after it: "
    '{"decision": "ok" | "retry" | "abort", "reason": "<one short sentence>", "confidence": <0.0 to 1.0>}. '
    "decision ok = the checkpoint condition clearly holds. retry = you cannot tell or the view is bad (blur, glare, occlusion) "
    "and one more look may help. abort = the condition is clearly violated and the robot must not continue. "
    "Never invent details you cannot see; if unsure, answer retry with a low confidence."
)

TASKS = {
    "K0": "Checkpoint K0, before the start. Images: cam1 (top view). Check: (1) the SFP plug sits in the grey holder; "
          "(2) the path is free: no hand, tool, cable or other foreign object between the holder and Port A or near the board.",
    "K1": "Checkpoint K1, the gripper is at the approach pose above the holder. Images: the current cam2 frame, then the GOAL cam2 frame "
          "(the same view when the gripper is exactly right). Check: the same plug and the same holder are visible in both; say in which "
          "direction the current view is offset from the goal (in image terms). ok = close enough to proceed to the grasp, "
          "retry = a visible offset that a correction should fix, abort = wrong or missing plug/holder or something in the way.",
    "K2": "Checkpoint K2, the gripper has just closed on the plug. Images: cam2. The gripper opening is given below. Check: the plug "
          "is between the two fingers, held, not dropped and not gripped by its tab or at a wrong angle.",
    "K3": "Checkpoint K3, after the plug was pulled out of its holder. Images: cam1 (top view) and cam2. Check: the holder socket is "
          "now empty AND the plug is held in the gripper.",
    "K4": "Checkpoint K4, after the insertion and the release. Images: cam2. Check: the plug is seated in Port A (fully inside the SFP "
          "cage, flush, not tilted, not half-out, not on the floor).",
}


# ------------------------------------------------------------------ images
def downscale_jpeg(data: bytes, max_side: int = MAX_SIDE_PX) -> bytes:
    """JPEG bytes with the longer side at most max_side px; unchanged when already small or when cv2 is not available"""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return data
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return data
    h, w = im.shape[:2]
    if max(h, w) <= max_side:
        return data
    s = max_side / float(max(h, w))
    im = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok else data


# ------------------------------------------------------------------ prompt and parse
def build_messages(checkpoint: str, images: dict, context: dict | None):
    """OpenAI chat messages: system prompt, then the user turn with each image preceded by its name, then the question"""
    ctx = dict(context or {})
    note = ctx.pop("note", None)
    content = []
    for i, (name, jpeg) in enumerate(images.items(), 1):
        content.append({"type": "text", "text": f"Image {i}: {name}"})
        b64 = base64.b64encode(downscale_jpeg(jpeg)).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
    q = TASKS[checkpoint]
    if ctx:
        q += " Measurements: " + "; ".join(f"{k} = {v}" for k, v in ctx.items()) + "."
    if note:
        q += " " + str(note)
    content.append({"type": "text", "text": q + "\n\n" + FORMAT})
    system = CELL + " You are an inspection assistant. You never control the robot; you only judge the picture."
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def last_json_object(text: str):
    """the last balanced {...} in text that parses as a JSON object, else None (reasoning text before it may contain braces)"""
    best, depth, start, in_str, esc = None, 0, None, False, False
    for i, ch in enumerate(text or ""):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                    if isinstance(obj, dict):
                        best = obj
                except ValueError:
                    pass
    return best


def parse_answer(text: str) -> dict:
    """{"decision", "reason", "confidence"}: decision "unsure" with confidence 0 when no usable JSON came back (never abort on a parse failure)"""
    unsure = {"decision": "unsure", "reason": "no usable JSON answer", "confidence": 0.0}
    text = text or ""
    if "<think>" in text and "</think>" not in text:
        return {**unsure, "reason": "the answer ended inside the reasoning"}
    tail = text.rsplit("</think>", 1)[-1]
    obj = last_json_object(tail)
    if obj is None:
        return unsure
    dec = str(obj.get("decision", "")).strip().lower()
    if dec not in DECISIONS:
        return {**unsure, "reason": f"unknown decision {obj.get('decision')!r}"}
    try:
        conf = float(obj.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    conf = min(1.0, max(0.0, conf)) if conf == conf else 0.0
    return {"decision": dec, "reason": str(obj.get("reason", ""))[:300], "confidence": conf}


# ------------------------------------------------------------------ transport
def _post(endpoint: str, body: dict, timeout: float):
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _call_with_deadline(fn, timeout):
    """run fn() in a thread and give up after timeout seconds of wall clock (the socket timeout alone is per read)"""
    box = {}

    def run():
        try:
            box["v"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["e"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"no answer within {timeout:g} s")
    if "e" in box:
        raise box["e"]
    return box["v"]


def _log(log_path, rec):
    if not log_path:
        return
    try:
        p = pathlib.Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass


def check(checkpoint: str, images: dict, context: dict | None = None, endpoint: str | None = None, model: str | None = None,
          timeout: float = TIMEOUT_S, log_path=None, post=None):
    """Ask the model about a checkpoint.

    checkpoint: "K0".."K4"; images: {file name: JPEG bytes} in the order the model sees them; context: measurements (gripper_width_mm, ...), "note" = free text.
    Returns {"decision": "ok"|"retry"|"abort"|"unsure", "reason", "confidence", "raw", "ms"} or None when the server is unreachable,
    errors, or does not answer within timeout (10 s): the caller then lets the numeric checks decide alone.
    "unsure" (confidence 0) means the answer could not be parsed. Every request and answer goes to log_path (supervisor.jsonl).
    post: injectable transport (endpoint, body, timeout) -> response dict, for tests.
    """
    if checkpoint not in TASKS:
        raise ValueError(f"unknown checkpoint {checkpoint!r}")
    if checkpoint == "K0" and images:  # K0: neutral FULL/EMPTY question on the holder crop (see holder_state)
        cam1 = next((v for k, v in images.items() if "cam1" in k), next(iter(images.values())))
        return holder_state(cam1, endpoint=endpoint, model=model, timeout=timeout, log_path=log_path, post=post)
    endpoint = endpoint or DEFAULT_ENDPOINT
    model = model or DEFAULT_MODEL
    t0 = time.monotonic()
    rec = {"t": datetime.datetime.now().isoformat(timespec="milliseconds"), "checkpoint": checkpoint, "endpoint": endpoint, "model": model,
           "images": list(images), "context": context or {}}
    try:
        msgs = build_messages(checkpoint, images, context)
        rec["prompt"] = [m["content"] if isinstance(m["content"], str) else [c["text"] for c in m["content"] if c["type"] == "text"] for m in msgs]
        body = {"model": model, "messages": msgs, "max_tokens": MAX_TOKENS, "temperature": 0.2}
        resp = _call_with_deadline(lambda: (post or _post)(endpoint, body, timeout), timeout)
        msg = resp["choices"][0]["message"]
        text = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        out = parse_answer(text)
        ms = int((time.monotonic() - t0) * 1000)
        out.update({"raw": ((reasoning + "\n" if reasoning else "") + text).strip(), "ms": ms})
        rec.update({"answer": out})
        _log(log_path, rec)
        return out
    except (TimeoutError, OSError, urllib.error.URLError, ValueError, KeyError, IndexError, TypeError) as e:
        rec.update({"error": f"{type(e).__name__}: {e}", "ms": int((time.monotonic() - t0) * 1000)})
        _log(log_path, rec)
        return None


# --- K0 by a neutral question on a crop (measured 2026-12-12 23:40) -------------------------------------------------------------
# The checkpoint prompt that described the expected state got "ok, plug seated" with confidence 1.0 on 3/3 cam1 frames,
# INCLUDING empty holders and a plug lying on the table (a leading prompt + the whole 1920x1200 frame). A neutral FULL/EMPTY
# question on a crop of the holder area answered 3/3 right (full -> FULL, plug on table -> EMPTY, cleared table -> EMPTY), 2-4 s.
# So the model only reports a FACT; the decision is made here in code.
HOLDER_CROP = (0.22, 0.62, 0.40, 0.82)  # cam1 fractions (y0, y1, x0, x1): board top with both holders, cam1 pose after KIT-ADR-011
HOLDER_REFS = pathlib.Path(__file__).resolve().parent / "refs"  # holder_full.jpg / holder_empty.jpg: crops of real cam1 frames 2026-12-12
HOLDER_FEWSHOT = ("Image 1 shows the holder area when the RIGHT grey holder is FULL: a silver SFP module with an orange/yellow fibre cable stands up out of it. "
                  "Image 2 shows the same area when the RIGHT holder is EMPTY: only the grey square holder itself, no module and no cable on it. "
                  "Image 3 is the current view. Compare image 3 with images 1 and 2, looking for the silver module and the cable above the right holder. "
                  "Answer on the last line with exactly one word: FULL or EMPTY.")
HOLDER_VOTES = 5
HOLDER_SUPERMAJORITY = 4  # 2026-12-13 00:40: a 2:1 EMPTY on a frame with the plug in; a state needs >= 4 of 5, else unsure
HOLDER_QUESTION = ("Look at the two grey cylindrical holders mounted at the top of the black board. "
                   "Describe exactly what is inside or on top of the RIGHT holder: is there a silver rectangular SFP transceiver module "
                   "(with a fibre cable attached) standing in it, or is the holder empty? Think step by step about what you actually see, "
                   "then answer on the last line with exactly one word: FULL or EMPTY.")


def crop_jpeg(data: bytes, frac=HOLDER_CROP) -> bytes:
    import cv2
    import numpy as np
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    y0, y1, x0, x1 = frac
    crop = im[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    # the same pixel size as the reference crops (cut from 1920x1200 frames): the Jetson stream gives 960x600 and a half-size crop
    # was read as EMPTY with the plug clearly in (2026-12-13 00:18)
    ref = HOLDER_REFS / "holder_full.jpg"
    if ref.exists():
        r = cv2.imread(str(ref))
        if r is not None and r.shape[:2] != crop.shape[:2]:
            crop = cv2.resize(crop, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


def last_word_full_empty(text: str):
    """the LAST occurrence of FULL or EMPTY in the answer (the model reasons first and may name both)"""
    import re
    hits = re.findall(r"\b(FULL|EMPTY)\b", text.upper())
    return hits[-1] if hits else None


def holder_state(cam1_jpeg: bytes, endpoint=None, model=None, timeout=TIMEOUT_S, log_path=None, post=None):
    """-> {"state": "FULL"|"EMPTY"|None, "decision": "ok"|"abort"|"unsure", "reason", "confidence", "raw", "ms"} or None (unreachable)"""
    endpoint = endpoint or DEFAULT_ENDPOINT
    model = model or HOLDER_MODEL
    t0 = time.monotonic()
    rec = {"t": datetime.datetime.now().isoformat(timespec="milliseconds"), "checkpoint": "K0-holder", "endpoint": endpoint, "model": model,
           "images": ["cam1 (holder crop)"]}
    try:
        def url(b):
            return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
        content = []
        if (HOLDER_REFS / "holder_full.jpg").exists() and (HOLDER_REFS / "holder_empty.jpg").exists():  # few-shot: full + empty references
            content += [url((HOLDER_REFS / "holder_full.jpg").read_bytes()), url((HOLDER_REFS / "holder_empty.jpg").read_bytes())]
            q = HOLDER_FEWSHOT
        else:
            q = HOLDER_QUESTION
        content += [url(crop_jpeg(cam1_jpeg)), {"type": "text", "text": q}]
        body = {"model": model, "max_tokens": 300, "temperature": 0.0, "messages": [{"role": "user", "content": content}]}
        votes, texts = [], []
        for _ in range(HOLDER_VOTES):  # 5 votes, a state needs a supermajority; each answer about 0.4-1 s on the L40S
            resp = _call_with_deadline(lambda: (post or _post)(endpoint, body, timeout), timeout)
            texts.append(resp["choices"][0]["message"].get("content") or "")
            votes.append(last_word_full_empty(texts[-1]))
        top = collections.Counter(v for v in votes if v).most_common(1)
        st = top[0][0] if top and top[0][1] >= HOLDER_SUPERMAJORITY else None
        out = {"state": st, "votes": votes, "decision": {"FULL": "ok", "EMPTY": "abort"}.get(st, "unsure"),
               "reason": f"model says the right holder is {st or 'unclear'} (votes {votes})", "confidence": (top[0][1] / len(votes)) if st else 0.0,
               "raw": texts[-1].strip(), "ms": int((time.monotonic() - t0) * 1000)}
        rec["answer"] = out
        _log(log_path, rec)
        return out
    except (TimeoutError, OSError, urllib.error.URLError, ValueError, KeyError, IndexError, TypeError) as e:
        rec.update({"error": f"{type(e).__name__}: {e}", "ms": int((time.monotonic() - t0) * 1000)})
        _log(log_path, rec)
        return None


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="manual test of one checkpoint against the Cosmos Reason server")
    ap.add_argument("checkpoint", choices=CHECKPOINTS)
    ap.add_argument("--cam1")
    ap.add_argument("--cam2")
    ap.add_argument("--goal", help="K1: the goal cam2 frame")
    ap.add_argument("--width-mm", type=float, help="K2/K3: gripper width")
    ap.add_argument("--dx-px", type=float)
    ap.add_argument("--dy-px", type=float)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S)
    ap.add_argument("--log", help="supervisor.jsonl to append to")
    a = ap.parse_args(argv)
    need = {"K0": ["cam1"], "K1": ["cam2", "goal"], "K2": ["cam2"], "K3": ["cam1", "cam2"], "K4": ["cam2"]}[a.checkpoint]
    for n in need:
        if not getattr(a, n):
            ap.error(f"{a.checkpoint} needs --{n}")
    images = {}
    for n, label in (("cam1", "cam1"), ("cam2", "cam2"), ("goal", "goal")):
        f = getattr(a, n)
        if f and (n in need or n == "cam2"):
            images[pathlib.Path(f).name if pathlib.Path(f).name else f] = pathlib.Path(f).read_bytes()
    ctx = {}
    if a.width_mm is not None:
        ctx["gripper_width_mm"] = a.width_mm
    if a.dx_px is not None and a.dy_px is not None:
        ctx["measured offset of the current cam2 frame vs the goal frame, px (dx, dy)"] = f"({a.dx_px}, {a.dy_px})"
    r = check(a.checkpoint, images, ctx, endpoint=a.endpoint, model=a.model, timeout=a.timeout, log_path=a.log)
    if r is None:
        print(json.dumps(None))
        print(f"no answer from {a.endpoint} (unreachable, error, or slower than {a.timeout:g} s)", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
