#!/usr/bin/env python3
"""Station-now second opinion from Cosmos Reason (read-only; frames go only to our own vLLM on the Brev L40S via the 127.0.0.1:8000 tunnel).

Three questions on the CURRENT cam1 frame, each asked VOTES times at temperature 0 and 0.6 (majority reported):
  holders  - a crop of the two grey holders (pixel box given, the new cam1 mount): FULL / EMPTY per holder (base model and the k0-holder-v1
             LoRA; the LoRA was trained on crops of the OLD mount, so its answer here is out of distribution and reported as such);
  moved    - the old reference frame and the current frame side by side: did the black board move relative to the robot base / table?
  clear    - is the work area around the board clear of hands, tools and loose objects?
It never commands anything. Usage:
  station_cosmos.py --old OLD.jpg --new NEW.jpg --holders x0,y0,x1,y1 [--extra NEW2.jpg] [--out answers.json]
"""
import argparse, base64, collections, json, pathlib, sys, time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cosmos_check as cc  # noqa: E402

VOTES = 3


def jpg(im, max_side=1024):
    s = max_side / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def url(b):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}


def ask(model, images, question, temperature, votes=VOTES, max_tokens=600):
    content = []
    for i, (name, b) in enumerate(images, 1):
        content += [{"type": "text", "text": f"Image {i}: {name}"}, url(b)]
    content.append({"type": "text", "text": question})
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95,
            "messages": [{"role": "system", "content": cc.CELL + " You are an inspection assistant. You never control the robot."},
                         {"role": "user", "content": content}]}
    out = []
    for _ in range(votes):
        t0 = time.monotonic()
        r = cc._post(cc.DEFAULT_ENDPOINT, body, 60.0)
        out.append({"text": (r["choices"][0]["message"].get("content") or "").strip(), "ms": int((time.monotonic() - t0) * 1000)})
    return out


def last_word(text, words):
    import re
    hits = re.findall(r"\b(" + "|".join(words) + r")\b", text.upper())
    return hits[-1] if hits else None


Q_HOLDERS = ("This is a close-up crop of the task board from above. Two grey 3D-printed holders stand on the black board (one in the upper "
             "part of the crop, one in the lower part). A full holder has a silver rectangular SFP transceiver or a white/grey SC fibre plug "
             "standing in it, usually with a fibre cable. Look at each holder and say what is inside it. "
             "On the last line answer exactly: UPPER=FULL or UPPER=EMPTY, then LOWER=FULL or LOWER=EMPTY.")
Q_MOVED = ("Image 1 is an older top view of the robot table; image 2 is the current view. The overhead camera was re-mounted between them, so "
           "the camera viewpoint, zoom and image rotation are different: do NOT judge by pixel position. Judge the black task board (with grey "
           "holders, a blue adapter and a green network card) against fixed things: the white table and its edges and the robot base. "
           "In image 1 the robot is at the top edge of the table (outside the image) and the board touches an aluminium rail at the far edge. "
           "In image 2 the robot base is at the left. Has the board been moved relative to the table and the robot? If yes, in which direction "
           "(toward or away from the robot, sideways) and roughly how far compared with the board's own length (about 25 cm)? "
           "Is the board rotated relative to the robot? Think briefly, then on the last line answer exactly MOVED or NOT_MOVED.")
Q_CLEAR = ("Image: the current top view of the robot table. Is the area on and around the black task board clear of hands, people, tools, "
           "loose cables or other foreign objects that could be hit by the robot arm moving to the board? Ignore the robot arm and gripper "
           "themselves, the camera post and things fixed to the board. Think briefly, then on the last line answer exactly CLEAR or NOT_CLEAR.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True); ap.add_argument("--new", required=True); ap.add_argument("--extra", default=None)
    ap.add_argument("--holders", required=True, help="x0,y0,x1,y1 in the NEW frame's pixels")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    old, new = cv2.imread(a.old), cv2.imread(a.new)
    x0, y0, x1, y1 = map(int, a.holders.split(","))
    crop = new[y0:y1, x0:x1]; crop = cv2.resize(crop, None, fx=512 / max(crop.shape[:2]), fy=512 / max(crop.shape[:2]), interpolation=cv2.INTER_CUBIC)
    res = {"endpoint": cc.DEFAULT_ENDPOINT, "old": a.old, "new": a.new, "holders_box": [x0, y0, x1, y1], "questions": {}}
    for model in ("nvidia/Cosmos-Reason1-7B", "k0-holder-v1"):
        for T in (0.0, 0.6):
            ans = ask(model, [("holder crop, current cam1", jpg(crop))], Q_HOLDERS, T)
            v = [(last_word(x["text"].replace("UPPER=", "UPPER ").replace("LOWER=", "LOWER "), ["FULL", "EMPTY"]), x["text"]) for x in ans]
            res["questions"][f"holders/{model}/T{T}"] = ans
    for T in (0.0, 0.6):
        ans = ask("nvidia/Cosmos-Reason1-7B", [("older reference", jpg(old)), ("current", jpg(new))], Q_MOVED, T)
        res["questions"][f"moved/T{T}"] = [dict(x, verdict=last_word(x["text"], ["NOT_MOVED", "MOVED"])) for x in ans]
        for name, path in (("new", a.new), ("extra", a.extra)):
            if path:
                ans = ask("nvidia/Cosmos-Reason1-7B", [("current", jpg(cv2.imread(path)))], Q_CLEAR, T)
                res["questions"][f"clear/{name}/T{T}"] = [dict(x, verdict=last_word(x["text"], ["NOT_CLEAR", "CLEAR"])) for x in ans]
    for k, v in res["questions"].items():
        print(f"== {k}")
        for x in v:
            print("   ", x.get("verdict", ""), x["ms"], "ms |", x["text"][-260:].replace("\n", " "))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
