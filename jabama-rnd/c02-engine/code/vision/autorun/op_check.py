#!/usr/bin/env python3
"""Per-operation checks of a pull-out round (KIT-ADR-008 amendment 5): every operation is analysed and ends in a decision.

Each check returns (and appends to <set>/ops.jsonl) one JSON object:
    {"op", "decision": "proceed"|"retry"|"abort", "checks": [{"name", "value", "expect", "ok", "severity"}], "evidence": [files], "ms", ...}

Operations (CLI sub-commands; exit code 0 proceed, 10 retry, 20 abort, 2 usage or internal error):
    grab             fresh cam1 + cam2 stills from the Jetson stream (waits for 2 new frames after standstill) + state + gripper
    after_approach   cam2 vs the goal frame: offset px -> mm (measured Jacobian or nominal 3 px/mm), view scale (frame taken at the
                     pose), plug between the open fingers (template NCC vs the goal frame); Cosmos FULL/EMPTY on the finger crop only
                     with --cosmos-fingers, as a warning (it answered EMPTY on 7/7 frames with the plug there)
    after_grasp_pull gripper width 10-14 mm + grip_detected; Cosmos holder_state on cam1 must be EMPTY; the numeric column test must
                     not see the plug standing in the holder
    after_put_back   cam1 at the hover pose (arm out of view): plug UPRIGHT in the holder (numeric column test, decisive);
                     Cosmos holder_state FULL reported as a warning only (see HOLDER_STATE_NOTE)
    before_round     the same checks as after_put_back, at the start of a set
    after_move       final joint error < 0.05 deg (replay summary.json or live state vs the taught pose); peak force within 1.5x the
                     median of the earlier rounds of the set (warning only)
    report           <set>/rounds.md from <set>/ops.jsonl

Decision rule (decide()): a failed HARD check -> abort; a failed SOFT check -> retry on attempt 1, abort on attempt >= 2;
an UNKNOWN hard check (ok None: Cosmos unreachable, view occluded) -> retry on attempt 1, abort on attempt >= 2;
WARN checks never change the decision; otherwise proceed.

Measured facts behind the choices (offline validation 2026-12-13 on the finished rounds, validate_ops.py):
- The Jetson stream frames are up to ~5 s old (cam1 grab 2.5 s at 0.67 fps): stills taken right at standstill showed the previous pose
  (0022 r1_2_lift_up cam1 shows the approach pose, 0022 r2_1_approach1 cam2 was taken during the descent). `grab` waits for 2 new frames.
- Cosmos holder_state (FULL/EMPTY) answered FULL on a plug LYING across the holder (0022 r2_0_hover, r3_0_hover) and EMPTY on an upright
  plug (0016 r1_0_home, 2239 r2_0_start); its 3 votes are mostly the same answer (temperature 0, same body). It is right on the lift_up
  frames (holder EMPTY), so it decides after_grasp_pull, not after_put_back. op_check jitters the crop per vote (+-6 px).
- The numeric column test separates upright / leaning / lying / empty on all arm-free cam1 frames (see validate_ops.py).
Standard library + numpy + cv2. Never commands motion: the only cell calls are state() and gripper_state().
"""
from __future__ import annotations

import argparse
import base64
import collections
import datetime
import json
import math
import os
import pathlib
import re
import statistics
import sys
import time
import urllib.request

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TASK_REALIZATION = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / "servo"), str(HERE.parent / "supervisor"), str(HERE.parent)]
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim)

REFS = HERE / "refs"
STREAM = backend.stream_url()
ENDPOINT = os.environ.get("COSMOS_ENDPOINT", "http://127.0.0.1:8000/v1")

EXIT = {"proceed": 0, "retry": 10, "abort": 20}
HARD, SOFT, WARN, INFO = "hard", "soft", "warn", "info"

# after_approach
OFFSET_MAX_MM = 3.0
NOMINAL_PX_PER_MM = 3.0      # UNCALIBRATED: no measured Jacobian at approach1; OFFLINE-CHECK.md measured 1.6-2.6 px/mm elsewhere
OFFSET_MIN_CONF = 0.5
PLUG_NCC_MIN = 0.80          # fresh approach frames 0.955-0.962; 0.829 after a robot put-back (plug re-seated slightly rotated, cam1 UPRIGHT, run 0313); descent 0.54-0.73; plug absent 0.62
SCALE_OK = (0.95, 1.05)       # ORB scale vs the goal: 0.99-1.0 at the pose; 0.62-0.81 on frames taken during the descent (stale stream)
GOAL_SIZE = (1024, 768)
PLUG_TEMPLATE = (250, 480, 470, 570)   # y0, y1, x0, x1 of the plug between the fingers in the 1024x768 goal frame
PLUG_SEARCH = (200, 500, 380, 660)
FINGER_CROP = (200, 490, 280, 740)     # cam2 crop for the Cosmos question, 1024x768 coordinates

# after_grasp_pull
# per backend (2026-12-13): the sim fingers and the OLD real fingers close on an SFP at 11.9-12.3 mm; the NEW real fingers at 30.5 mm (run
# grasp-real-1242, holding True, the plug centred between them)
GRIP_MIN_MM, GRIP_MAX_MM = (10.0, 14.0) if (os.environ.get("VISION_BACKEND") or "cell").strip().lower() == "sim" else (26.0, 34.0)

# holder column test (cam1 resized to 960x600)
CAM1_SIZE = (960, 600)
COL_ROI = (100, 185, 600, 700)          # y0, y1, x0, x1: the column directly above the right holder
COL_DIFF = 25                           # grey-level difference vs the empty background that counts as "something there"
COL_WIN = 12                            # px width of the plug strip
COL_STRIP_MIN = 0.8                     # upright: 0.98-0.99; leaning 0.23; lying 0.42; empty 0.0-0.04
COL_X = (638, 670)                      # REPORTED ONLY since F6 (strip_x of the whole column follows the LC top and the fibre: 647-651 with the fibre down the column, 664-666 with it looped away, 2026-12-13 02:55)
COL_BODY_ROWS = (0.4, 0.8)              # F6: fraction of COL_ROI rows that show the plug body (below the LC top, above the holder rim)
COL_BODY_X = (640, 662)                 # F6, decisive: body strip x of a plug standing in the holder: 644-648 fibre down, 652-656 fibre looped, 655-659 after the robot re-seats of 0310-0314 (real frames 2026-12-12/13); leaning 606-635, lying 606; a plug lying ABOVE the holder reads 665 (0303), so the bound stays midway at 662
COL_GXGY_MIN = 1.3                      # vertical structure: upright 2.1-2.4 with the fibre down the column, 1.48-1.56 with it looped away (2026-12-13, seated by hand); leaning/lying 0.6-0.9
COL_OCCLUDED = 0.35                     # mean changed fraction above this: the arm is in the column (arm-free frames 0.0-0.25)

# after_move
JOINT_ERR_MAX_DEG = 0.05
FORCE_RATIO_WARN = 1.5

HOLDER_STATE_NOTE = "Cosmos holder_state said FULL on a plug lying across the holder (0022 r2_0_hover): warning only here"


# ------------------------------------------------------------------ decision
def chk(name, value, expect, ok, severity=HARD, **extra):
    d = {"name": name, "value": value, "expect": expect, "ok": ok, "severity": severity}
    d.update(extra)
    return d


def decide(checks, attempt=1):
    """proceed / retry / abort from the checks (rule in the module docstring)"""
    retry = False
    for c in checks:
        sev, ok = c.get("severity", HARD), c.get("ok")
        if sev in (WARN, INFO) or ok is True:
            continue
        if sev == HARD and ok is False:
            return "abort"
        retry = True  # soft fail, or a hard / soft check that could not be evaluated
    if retry:
        return "retry" if attempt < 2 else "abort"
    return "proceed"


def result(op, checks, evidence, t0, attempt=1, **extra):
    r = {"op": op, "decision": decide(checks, attempt), "checks": checks, "evidence": [str(e) for e in evidence if e],
         "ms": int((time.monotonic() - t0) * 1000), "attempt": attempt,
         "t": datetime.datetime.now().isoformat(timespec="milliseconds"), "backend": backend.name()}
    r.update(extra)
    return r


def record(set_dir, res):
    """append the result to <set>/ops.jsonl (no-op without a set)"""
    if not set_dir:
        return
    p = pathlib.Path(set_dir)
    p.mkdir(parents=True, exist_ok=True)
    with open(p / "ops.jsonl", "a") as f:
        f.write(json.dumps(res, default=str) + "\n")


# ------------------------------------------------------------------ images
def read_bgr(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(path_or_bytes, np.uint8), cv2.IMREAD_COLOR)
    return cv2.imread(str(path_or_bytes), cv2.IMREAD_COLOR)


def to_jpeg(bgr, q=90):
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def shift(bgr, dx, dy):
    """the image moved by (dx, dy) px (edges replicated): a crop at fixed fractions then sees a slightly different window"""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(bgr, m, (bgr.shape[1], bgr.shape[0]), borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ Cosmos (fact questions; the decision is made here)
JITTER = ((0, 0), (-6, 4), (6, -4))


def cosmos_holder_state(cam1_bgr, log_path=None, timeout=10.0):
    """holder FULL/EMPTY by cosmos_check.holder_state, one vote per jittered image; -> {"state", "votes", "ms"} or None (unreachable)"""
    import cosmos_check as cc
    t0 = time.monotonic()
    votes, old = [], cc.HOLDER_VOTES
    cc.HOLDER_VOTES = 1
    try:
        for dx, dy in JITTER:
            r = cc.holder_state(to_jpeg(shift(cam1_bgr, dx, dy)), endpoint=ENDPOINT, timeout=timeout, log_path=log_path)
            if r is None:
                return None
            votes.append((r.get("votes") or [None])[0])  # one vote per call (holder_state's own supermajority needs 4 of 5)
    finally:
        cc.HOLDER_VOTES = old
    return {"state": majority(votes), "votes": votes, "ms": int((time.monotonic() - t0) * 1000)}


def majority(votes):
    top = collections.Counter(v for v in votes if v).most_common(1)
    return top[0][0] if top and top[0][1] * 2 > len(votes) else None


FINGERS_Q = ("Image 1 shows the space between the two black gripper fingers when an SFP module is there: a silver rectangular module "
             "stands in the grey holder between the fingers. Image 2 shows the same space when NO module is there: the holder is empty and "
             "nothing silver stands between the fingers. Image 3 is the current view. Compare image 3 with images 1 and 2, looking for the "
             "silver module between the fingers. Answer on the last line with exactly one word: FULL or EMPTY.")


def finger_crop(cam2_bgr):
    y0, y1, x0, x1 = FINGER_CROP
    return cv2.resize(cam2_bgr, GOAL_SIZE, interpolation=cv2.INTER_AREA)[y0:y1, x0:x1]


def cosmos_fingers(cam2_bgr, timeout=10.0):
    """plug between the fingers FULL/EMPTY with two reference crops (refs/fingers_full.jpg, refs/fingers_empty.jpg); None when unreachable
    or the references are missing"""
    import cosmos_check as cc
    full, empty = REFS / "fingers_full.jpg", REFS / "fingers_empty.jpg"
    if not (full.exists() and empty.exists()):
        return None
    t0 = time.monotonic()

    def url(b):
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
    votes = []
    try:
        for dx, dy in JITTER:
            content = [url(full.read_bytes()), url(empty.read_bytes()), url(to_jpeg(finger_crop(shift(cam2_bgr, dx, dy)))),
                       {"type": "text", "text": FINGERS_Q}]
            body = {"model": cc.DEFAULT_MODEL, "max_tokens": 300, "temperature": 0.0, "messages": [{"role": "user", "content": content}]}
            resp = cc._call_with_deadline(lambda: cc._post(ENDPOINT, body, timeout), timeout)
            votes.append(cc.last_word_full_empty(resp["choices"][0]["message"].get("content") or ""))
    except Exception:  # noqa: BLE001  unreachable / bad answer: advisory check -> unknown
        return None
    return {"state": majority(votes), "votes": votes, "ms": int((time.monotonic() - t0) * 1000)}


# ------------------------------------------------------------------ numeric image checks
def column_params():
    """the column test's ROI, thresholds and background of the selected backend (backend.cam1_params): cell = the constants above,
    unchanged; sim = refs/sim/roi_sim.json "holder_column" (BackendError when missing)"""
    return backend.cam1_params("holder_column", {"REFS_DIR": str(REFS), "BG": "holder_column_bg.png", "CAM1_SIZE": CAM1_SIZE, "COL_ROI": COL_ROI,
                                                 "COL_DIFF": COL_DIFF, "COL_WIN": COL_WIN, "COL_STRIP_MIN": COL_STRIP_MIN, "COL_X": COL_X,
                                                 "COL_GXGY_MIN": COL_GXGY_MIN, "COL_OCCLUDED": COL_OCCLUDED, "COL_BODY_ROWS": COL_BODY_ROWS,
                                                 "COL_BODY_X": COL_BODY_X})


def holder_column(cam1_bgr, bg_gray=None):
    """the column above the right holder: {"strip", "strip_x", "body_x", "changed", "gx_gy", "state": UPRIGHT|NOT_UPRIGHT|OCCLUDED|NO_REFERENCE}
    NO_REFERENCE: the backend has no column ROI / background (sim without refs/sim/roi_sim.json): unknown, like OCCLUDED (fail closed)
    F6: the position test uses body_x, the strip x over the plug-body rows (COL_BODY_ROWS) inside COL_BODY_X; strip_x of the whole column
    moved from 649 to 664 with the fibre route alone, the body rows moved 646 -> 654 and stay far from a leaning plug (606-635)."""
    try:
        P = column_params()
    except backend.BackendError as e:
        return {"state": "NO_REFERENCE", "error": str(e)}
    if bg_gray is None:
        bg_gray = cv2.imread(str(pathlib.Path(P["REFS_DIR"]) / P["BG"]), cv2.IMREAD_GRAYSCALE)
        if bg_gray is None:
            return {"state": "NO_REFERENCE", "error": f"missing background {pathlib.Path(P['REFS_DIR']) / P['BG']}"}
    g = cv2.cvtColor(cv2.resize(cam1_bgr, tuple(P["CAM1_SIZE"]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(float)
    y0, y1, x0, x1 = P["COL_ROI"]
    reg = g[y0:y1, x0:x1]
    d = np.abs(reg - bg_gray.astype(float)) > P["COL_DIFF"]
    prof = np.convolve(d.mean(axis=0), np.ones(P["COL_WIN"]) / P["COL_WIN"], "same")
    i = int(np.argmax(prof))
    gx = float(np.abs(cv2.Sobel(reg, cv2.CV_64F, 1, 0)).mean())
    gy = float(np.abs(cv2.Sobel(reg, cv2.CV_64F, 0, 1)).mean())
    r0, r1 = (int(round(f * d.shape[0])) for f in P.get("COL_BODY_ROWS", COL_BODY_ROWS))
    bprof = np.convolve(d[r0:r1].mean(axis=0), np.ones(P["COL_WIN"]) / P["COL_WIN"], "same")
    bx = x0 + int(np.argmax(bprof))
    body_x = P.get("COL_BODY_X", COL_BODY_X)
    out = {"strip": round(float(prof[i]), 3), "strip_x": x0 + i, "body_x": bx, "changed": round(float(d.mean()), 3),
           "gx_gy": round(gx / (gy + 1e-6), 2)}
    if out["changed"] > P["COL_OCCLUDED"]:
        out["state"] = "OCCLUDED"
    elif out["strip"] >= P["COL_STRIP_MIN"] and body_x[0] <= bx <= body_x[1] and out["gx_gy"] >= P["COL_GXGY_MIN"]:
        out["state"] = "UPRIGHT"
    else:
        out["state"] = "NOT_UPRIGHT"
    return out


# ------------------------------------------------------------------ cam1 mount (2026-12-13): which upright test applies
CAM1_MOUNT_NEW = "20261213-0539"        # cam1 re-mounted 2026-12-13; calibration configs/calibration/cell04_cam1_20261213-0539.json
WORLD_YAML = HERE.parents[1] / "sim" / "world" / "cell04_world.yaml"
CALIB_DIR = HERE.parents[2] / "configs" / "calibration"


def cam1_mount():
    """id of the current cam1 mount (the calibration it was fitted with), e.g. "20261213-0539". Order: env CAM1_MOUNT (override);
    the world model cameras.cam1 block (a "cell04_cam1_<id>" name, or a "YYYY-MM-DD HH:MM" calibration stamp, in its text); else the
    newest configs/calibration/cell04_cam1_<id>.json; else "unknown" (= the archived mount: the old column test)."""
    e = os.environ.get("CAM1_MOUNT")
    if e:
        return e.strip()
    try:
        txt = WORLD_YAML.read_text()
        blk = txt[txt.index("\ncameras:"):]
        blk = blk[blk.index("  cam1:"):]
        blk = blk.split("\n  cam2:")[0]
        m = re.search(r"cell04_cam1_(\d{8}-\d{4})", blk)
        if m:
            return m.group(1)
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})", blk)
        if m:
            return "".join(m.group(1, 2, 3)) + "-" + "".join(m.group(4, 5))
    except (OSError, ValueError):
        pass
    ids = sorted(m.group(1) for p in CALIB_DIR.glob("cell04_cam1_*.json") if (m := re.fullmatch(r"cell04_cam1_(\d{8}-\d{4})\.json", p.name)))
    return ids[-1] if ids else "unknown"


def new_mount():
    return cam1_mount() >= CAM1_MOUNT_NEW if re.fullmatch(r"\d{8}-\d{4}", cam1_mount()) else False


def upright_params():
    """the new-mount upright test's EMPTY reference and program: sim = refs/sim/roi_sim.json "holder_upright" (BackendError when missing);
    cell = refs/cam1_empty_holder_cell.jpg (written by a --capture-refs run; absent = UNSURE). OP_CHECK_PROGRAM overrides PROGRAM."""
    P = backend.cam1_params("holder_upright", {"REFS_DIR": str(REFS), "EMPTY_REF": "cam1_empty_holder_cell.jpg",
                                               "PROGRAM": "programs/pullplace-reference-world-1020"})
    if os.environ.get("OP_CHECK_PROGRAM"):
        P["PROGRAM"] = os.environ["OP_CHECK_PROGRAM"]
    return P


def holder_upright_new(cam1_bgr, empty_bgr=None):
    """upright_check on the new mount: {"state": UPRIGHT | NOT_UPRIGHT | UNSURE, "reason", numbers...}; fail closed to UNSURE"""
    import upright_check
    try:
        P = upright_params()
    except backend.BackendError as e:
        return {"state": "UNSURE", "reason": f"no holder_upright parameters: {e}"}
    if empty_bgr is None:
        empty_bgr = cv2.imread(str(pathlib.Path(P["REFS_DIR"]) / P["EMPTY_REF"]))
    try:
        return upright_check.check(cam1_bgr, empty_bgr, P["PROGRAM"])
    except Exception as e:  # noqa: BLE001  a broken world model / program must not crash the round: UNSURE (retry, then abort)
        return {"state": "UNSURE", "reason": f"upright_check failed: {type(e).__name__}: {e}"}


def holder_empty_new(cam1_bgr, empty_bgr=None):
    """after the pull on the new mount: upright_check.seat_occupancy (EMPTY | FULL | UNSURE); fail closed to UNSURE"""
    import upright_check
    try:
        P = upright_params()
    except backend.BackendError as e:
        return {"state": "UNSURE", "reason": f"no holder_upright parameters: {e}"}
    if empty_bgr is None:
        empty_bgr = cv2.imread(str(pathlib.Path(P["REFS_DIR"]) / P["EMPTY_REF"]))
    try:
        return upright_check.seat_occupancy(cam1_bgr, empty_bgr, P["PROGRAM"])
    except Exception as e:  # noqa: BLE001
        return {"state": "UNSURE", "reason": f"seat_occupancy failed: {type(e).__name__}: {e}"}


def plug_ncc(cam2_bgr, goal_bgr):
    """max normalised cross-correlation of the goal's plug patch inside the finger gap of the current frame"""
    c = cv2.cvtColor(cv2.resize(cam2_bgr, GOAL_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.cvtColor(cv2.resize(goal_bgr, GOAL_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ty0, ty1, tx0, tx1 = PLUG_TEMPLATE
    sy0, sy1, sx0, sx1 = PLUG_SEARCH
    r = cv2.matchTemplate(c[sy0:sy1, sx0:sx1], g[ty0:ty1, tx0:tx1], cv2.TM_CCOEFF_NORMED)
    return float(r.max())


def px_to_mm(dx, dy, jac=None):
    """offset px -> mm: measured inverse Jacobian of the pose when given, else the nominal px/mm"""
    if jac and jac.get("Jinv"):
        v = np.asarray(jac["Jinv"], float) @ np.array([dx, dy], float)
        return float(np.hypot(*v)), "measured"
    return float(math.hypot(dx, dy) / NOMINAL_PX_PER_MM), f"nominal {NOMINAL_PX_PER_MM:g} px/mm (UNCALIBRATED)"


# ------------------------------------------------------------------ operations
def after_approach(cam2_bgr, goal_bgr, attempt=1, jac=None, fingers=None, evidence=(), **extra):
    """fingers: callable(cam2_bgr) -> {"state"} | None, or None to skip the Cosmos advisory"""
    import offset
    t0 = time.monotonic()
    cur = cv2.resize(cam2_bgr, (goal_bgr.shape[1], goal_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    o = offset.estimate_offset(cur, goal_bgr)
    mm, src = px_to_mm(o["dx_px"], o["dy_px"], jac)
    usable = o["conf"] >= OFFSET_MIN_CONF and o["method"] != "none"
    checks = [chk("offset_mm", round(mm, 2), f"<= {OFFSET_MAX_MM} mm ({src})", (mm <= OFFSET_MAX_MM) if usable else None, SOFT,
                  dx_px=round(o["dx_px"], 1), dy_px=round(o["dy_px"], 1), rot_deg=round(o["rot_deg"], 2), conf=round(o["conf"], 2),
                  method=o["method"])]
    sc = o.get("scale", 1.0) if o.get("scale_src") == "orb" else None
    checks.append(chk("view_scale", None if sc is None else round(sc, 3), f"{SCALE_OK[0]}-{SCALE_OK[1]} (frame taken at the pose)",
                      None if sc is None else SCALE_OK[0] <= sc <= SCALE_OK[1], SOFT))
    ncc = plug_ncc(cam2_bgr, goal_bgr)
    checks.append(chk("plug_between_fingers_ncc", round(ncc, 3), f">= {PLUG_NCC_MIN}", ncc >= PLUG_NCC_MIN, SOFT))
    if fingers is not None:
        f = fingers(cam2_bgr)
        checks.append(chk("cosmos_plug_between_fingers", f and f["state"], "FULL", None if not f or not f["state"] else f["state"] == "FULL",
                          WARN, votes=f and f["votes"], cosmos_ms=f and f["ms"]))
    return result("after_approach", checks, evidence, t0, attempt, **extra)


def after_grasp_pull(gripper, cam1_bgr, attempt=1, holder=None, evidence=(), **extra):
    """gripper: gripper_state() dict; holder: callable(cam1_bgr) -> {"state", "votes", "ms"} | None"""
    t0 = time.monotonic()
    w = gripper.get("width") if gripper else None
    wmm = w * 1000.0 if isinstance(w, (int, float)) and math.isfinite(w) else None
    det = bool(gripper.get("grip_detected", gripper.get("holding"))) if gripper else None
    checks = [chk("grip_width_mm", None if wmm is None else round(wmm, 2), f"{GRIP_MIN_MM:g}-{GRIP_MAX_MM:g}",
                  None if wmm is None else GRIP_MIN_MM <= wmm <= GRIP_MAX_MM),
              chk("grip_detected", det, True, None if det is None else det)]
    if new_mount():
        # new cam1 mount: upright_check; after the pull the holder must be EMPTY: "no plug" -> ok, UPRIGHT or anything lying there -> not ok,
        # UNSURE -> no information (like OCCLUDED below)
        # the seat corridor, not the whole-box blob: at lift_up the gripper and the held plug reach into the box (M4b sim 12:43)
        up = holder_empty_new(cam1_bgr)
        col_ok = None if up["state"] == "UNSURE" else up["state"] == "EMPTY"
        checks.append(chk("holder_empty", up["state"], "EMPTY seat corridor (FULL = the plug still seated)",
                          col_ok, INFO if col_ok is None else HARD, mount=cam1_mount(), **{k: v for k, v in up.items() if k != "state"}))
    else:
        col = holder_column(cam1_bgr)
        # OCCLUDED (the held plug and the fingers hang in the column at lift_up of pullplace-reference-j6short, measured on 0020 / 0022):
        # no information, Cosmos then decides alone and stays HARD
        col_ok = None if col["state"] in ("OCCLUDED", "NO_REFERENCE") else col["state"] != "UPRIGHT"
        checks.append(chk("holder_column_not_upright", col["state"], "not UPRIGHT (UPRIGHT = the plug still stands in the holder)",
                          col_ok, INFO if col_ok is None else HARD, **{k: v for k, v in col.items() if k != "state"}))
    h = holder(cam1_bgr) if holder else None
    c_ok = None if not h or not h["state"] else h["state"] == "EMPTY"
    # KIT-ADR-008 am.7: the numeric checks decide; Cosmos is a second opinion (WARN) whenever the column test saw the holder and
    # the gripper holds the plug. 2026-12-13 00:58: Cosmos said FULL with the plug in the gripper (12.2 mm, grip_detected) and the
    # column test NOT_UPRIGHT, and the old HARD rule aborted a good round. Cosmos stays HARD only when the column is OCCLUDED.
    sev = WARN if col_ok is True else HARD
    checks.append(chk("cosmos_holder_state", h and h["state"], "EMPTY", c_ok, sev, votes=h and h["votes"], cosmos_ms=h and h["ms"]))
    return result("after_grasp_pull", checks, evidence, t0, attempt, **extra)


def holder_upright(op, cam1_bgr, attempt=1, holder=None, bg_gray=None, evidence=(), **extra):
    """after_put_back / before_round: plug standing upright in the holder (numeric, decisive) + Cosmos FULL (warning).
    New cam1 mount (cam1_mount() >= CAM1_MOUNT_NEW): check "holder_upright" = upright_check against the EMPTY reference of the backend;
    the archived mount keeps the column test (check "holder_column_upright")."""
    t0 = time.monotonic()
    if new_mount():
        up = holder_upright_new(cam1_bgr)
        ok = None if up["state"] == "UNSURE" else up["state"] == "UPRIGHT"
        checks = [chk("holder_upright", up["state"], "UPRIGHT", ok, HARD, mount=cam1_mount(), **{k: v for k, v in up.items() if k != "state"})]
    else:
        col = holder_column(cam1_bgr, bg_gray)
        ok = None if col["state"] in ("OCCLUDED", "NO_REFERENCE") else col["state"] == "UPRIGHT"
        checks = [chk("holder_column_upright", col["state"], "UPRIGHT", ok, HARD, **{k: v for k, v in col.items() if k != "state"})]
    if holder is not None:
        h = holder(cam1_bgr)
        checks.append(chk("cosmos_holder_state", h and h["state"], "FULL", None if not h or not h["state"] else h["state"] == "FULL",
                          WARN, votes=h and h["votes"], cosmos_ms=h and h["ms"], note=HOLDER_STATE_NOTE))
    return result(op, checks, evidence, t0, attempt, **extra)


def after_move(steps, history=None, attempt=1, evidence=(), **extra):
    """steps: [{"step", "final_error_deg", "force_n"}] (force_n = peak for a replay step, the force at rest for a live check);
    history: {step: [force_n of the earlier rounds of this set]}"""
    t0 = time.monotonic()
    checks = [] if steps else [chk("steps", 0, ">= 1 move step", None, HARD)]
    for s in steps:
        e = s.get("final_error_deg")
        checks.append(chk(f"{s['step']}:joint_error_deg", None if e is None else round(e, 4), f"< {JOINT_ERR_MAX_DEG}",
                          None if e is None else e < JOINT_ERR_MAX_DEG, HARD))
        f = s.get("force_n")
        prev = [x for x in (history or {}).get(s["step"], []) if isinstance(x, (int, float))]
        if f is None:
            continue
        if not prev:
            checks.append(chk(f"{s['step']}:force_n", round(f, 1), "no earlier round", True, INFO))
            continue
        med = statistics.median(prev)
        lim = FORCE_RATIO_WARN * med
        checks.append(chk(f"{s['step']}:force_n", round(f, 1), f"<= {FORCE_RATIO_WARN}x median {med:.1f} = {lim:.1f}", f <= lim, WARN,
                          n_prev=len(prev)))
    return result("after_move", checks, evidence, t0, attempt, steps=[s["step"] for s in steps], **extra)


# ------------------------------------------------------------------ inputs for after_move
def steps_from_summary(summary):
    """replay summary.json -> steps of the move kinds (final_error.max_joint_deg, max_force_n)"""
    out = []
    for s in summary.get("steps", []):
        if s.get("kind") in ("move_j", "move_l", "servo"):
            fe = s.get("final_error") or {}
            out.append({"step": s["step"], "final_error_deg": fe.get("max_joint_deg"), "force_n": s.get("max_force_n")})
    return out


def history_from_set(set_dir, exclude_round=None, source=None):
    """{step: [force_n]} from the earlier after_move records of the set (ops.jsonl), plus replay summaries r<k>-pull/summary.json"""
    hist = collections.defaultdict(list)
    p = pathlib.Path(set_dir) if set_dir else None
    if not p or not p.is_dir():
        return {}
    for sj in sorted(p.glob("r*-pull/summary.json")):
        m = re.match(r"r(\d+)-pull", sj.parent.name)
        if m and exclude_round is not None and int(m.group(1)) >= int(exclude_round):
            continue
        try:
            for s in steps_from_summary(json.loads(sj.read_text())):
                if s["force_n"] is not None:
                    hist["replay:" + s["step"]].append(s["force_n"])
        except (OSError, ValueError):
            pass
    ops = p / "ops.jsonl"
    if ops.exists():
        for line in ops.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("op") != "after_move" or r.get("source") != "live":
                continue
            if exclude_round is not None and r.get("round") is not None and int(r["round"]) >= int(exclude_round):
                continue
            for c in r.get("checks", []):
                if c["name"].endswith(":force_n") and isinstance(c.get("value"), (int, float)):
                    hist["live:" + c["name"][:-len(":force_n")]].append(c["value"])
    return dict(hist)


def taught_joints(program, pose):
    kp = json.loads((pathlib.Path(program) / "key_poses.json").read_text())
    for i in kp["items"]:
        if i.get("kind") == "pose" and i.get("name") == pose:
            return i["joints"]
    side = pathlib.Path(program) / "side_approach.json"
    if side.exists():
        for v in json.loads(side.read_text())["via"]:
            if v["name"] == pose:
                return v["joints"]
    raise KeyError(f"pose {pose} not in {program}")


def joint_error_deg(actual_rad, target_rad):
    # no wrap at 360 deg: J4/J6 have more than one turn of range, a wrist one turn off (cable wound) is an error
    return max(abs(math.degrees(a - t)) for a, t in zip(actual_rad[:6], target_rad[:6]))


def wrench_of(state):
    """estimated TCP wrench from state()['extras'] (teach_record.wrench_of)"""
    ex = state.get("extras") or {}
    return [ex.get(f"estimated_tcp_wrench_{i}", state.get(f"estimated_tcp_wrench_{i}")) for i in range(6)]


def force_norm(wrench):
    if not wrench or len(wrench) < 3 or any(v is None or not math.isfinite(v) for v in wrench[:3]):
        return None
    return math.sqrt(sum(v * v for v in wrench[:3]))


# ------------------------------------------------------------------ live inputs
def cell():
    from cell_api import Cell
    return backend.cell(timeout_s=10.0)


def gripper_state_retry(c, n=5):
    for _ in range(n):
        try:
            return c.gripper_state()
        except Exception as e:  # noqa: BLE001
            print("gripper_state retry:", e, file=sys.stderr)
            time.sleep(1)
    return None


def stream_frames():
    with urllib.request.urlopen(f"{STREAM}/stats.json", timeout=5) as r:
        s = json.loads(r.read().decode())
    return {cam: int(s[cam]["frames"]) for cam in ("cam1", "cam2")}, s


def grab(set_dir, tag, c=None, min_new=2, timeout_s=20.0):
    """fresh stills: the arm must stand still; wait until each camera has delivered min_new frames after that, then save
    <set>/camN/<tag>.jpg and one line in <set>/stills.jsonl. Returns the stills record (with "fresh": True/False)."""
    c = c or cell()
    s = c.state()
    if s.get("moving"):
        raise RuntimeError("the arm is moving: no grab")
    t0 = time.monotonic()
    f0, _ = stream_frames()
    while True:
        f, stats = stream_frames()
        fresh = all(f[k] >= f0[k] + min_new for k in f0)
        if fresh or time.monotonic() - t0 > timeout_s:
            break
        time.sleep(0.2)
    if not fresh:  # a frozen stream: never save an old frame under a new name
        raise TimeoutError(f"no fresh stream frames within {timeout_s:g} s (new frames {dict((k, f[k] - f0[k]) for k in f0)})")
    out = pathlib.Path(set_dir)
    rec = {"tag": tag, "t": time.strftime("%H:%M:%S"), "mode": s["mode"], "tcp_pose": s["tcp_pose"], "position": s["position"],
           "gripper": {k: v for k, v in (gripper_state_retry(c) or {}).items() if isinstance(v, (int, float, bool)) and v == v},
           "source": STREAM, "backend": backend.name(), "fresh": fresh, "wait_ms": int((time.monotonic() - t0) * 1000),
           "frames_new": {k: f[k] - f0[k] for k in f0}, "age_ms": {k: stats[k].get("age_ms") for k in f0}}
    for cam in ("cam1", "cam2"):
        (out / cam).mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{STREAM}/{cam}.jpg", timeout=5) as r:
            (out / cam / f"{tag}.jpg").write_bytes(r.read())
    if c.state().get("moving"):
        rec["moved_during_grab"] = True
    with open(out / "stills.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


# ------------------------------------------------------------------ rounds.md
def key_numbers(r):
    parts = []
    for c in r.get("checks", []):
        v = c.get("value")
        if isinstance(v, float):
            v = round(v, 2)
        mark = "" if c.get("ok") is True else (" FAIL" if c.get("ok") is False else " ?")
        if c.get("severity") in (WARN, INFO) and c.get("ok") is False:
            mark = " WARN"
        parts.append(f"{c['name']}={v}{mark}")
    return "; ".join(parts)


def write_rounds_md(set_dir):
    p = pathlib.Path(set_dir)
    rows = []
    if (p / "ops.jsonl").exists():
        for line in (p / "ops.jsonl").read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    lines = [f"# Rounds of {p.name}", "", "One row per operation check (KIT-ADR-008 am.5; source: ops.jsonl).", "",
             "| round | op | attempt | step | decision | key numbers | ms | evidence |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ev = ", ".join(pathlib.Path(e).name for e in r.get("evidence", []))
        lines.append(f"| {r.get('round', '')} | {r['op']} | {r.get('attempt', 1)} | {r.get('label', '')} | {r['decision']} | "
                     f"{key_numbers(r).replace('|', '/')} | {r.get('ms', '')} | {ev} |")
    n = collections.Counter(r["decision"] for r in rows)
    lines += ["", f"Totals: {dict(n)}"]
    (p / "rounds.md").write_text("\n".join(lines) + "\n")
    return p / "rounds.md"


# ------------------------------------------------------------------ CLI
def latest_tag_file(set_dir, cam, tag):
    return pathlib.Path(set_dir) / cam / f"{tag}.jpg"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="op", required=True)

    def common(sp):
        sp.add_argument("--set", required=True, help="the set folder (ops.jsonl, stills)")
        sp.add_argument("--round", type=int)
        sp.add_argument("--attempt", type=int, default=1)
        sp.add_argument("--label", default="", help="free text for rounds.md (pose or step)")
        sp.add_argument("--no-record", action="store_true")

    g = sub.add_parser("grab")
    common(g)
    g.add_argument("--tag", required=True)
    g.add_argument("--min-new", type=int, default=int(os.environ.get("FRESH_FRAMES", "2")))

    a = sub.add_parser("after_approach")
    common(a)
    a.add_argument("--cam2", required=True)
    a.add_argument("--goal-program", default="pullplace-reference", help="goals.PROGRAMS key whose approach1 frame is the goal")
    a.add_argument("--goal", help="goal frame file (overrides --goal-program)")
    a.add_argument("--cosmos-fingers", action="store_true", help="add the Cosmos FULL/EMPTY finger question as a warning "
                   "(measured 0/7 right offline, 2026-12-13: off by default)")

    gp = sub.add_parser("after_grasp_pull")
    common(gp)
    gp.add_argument("--cam1", required=True)
    gp.add_argument("--gripper-json", help="gripper_state as JSON (default: read it live from the cell)")
    gp.add_argument("--no-cosmos", action="store_true")

    for name in ("after_put_back", "before_round"):
        pb = sub.add_parser(name)
        common(pb)
        pb.add_argument("--cam1", required=True)
        pb.add_argument("--no-cosmos", action="store_true")

    m = sub.add_parser("after_move")
    common(m)
    m.add_argument("--summary", help="replay summary.json")
    m.add_argument("--pose", help="live: compare state() with this taught pose")
    m.add_argument("--program", help="live: program folder with key_poses.json")

    rp = sub.add_parser("report")
    rp.add_argument("--set", required=True)

    a_ = ap.parse_args(argv)
    if a_.op == "report":
        print(write_rounds_md(a_.set))
        return 0
    if a_.op == "grab":
        rec = grab(a_.set, a_.tag, min_new=a_.min_new)
        print(json.dumps({k: rec[k] for k in ("tag", "fresh", "wait_ms", "frames_new", "age_ms")} | {"gripper": rec["gripper"]}))
        if not rec["fresh"] or rec.get("moved_during_grab"):
            print(f"op_check grab {a_.tag}: NO FRESH FRAME (fresh {rec['fresh']}, moved {rec.get('moved_during_grab', False)})",
                  file=sys.stderr)
            return 20
        return 0

    log = str(pathlib.Path(a_.set) / "supervisor.jsonl")
    holder = None if getattr(a_, "no_cosmos", False) else (lambda im: cosmos_holder_state(im, log_path=log))
    extra = {"round": a_.round, "label": a_.label}
    if a_.op == "after_approach":
        import goals
        if a_.goal:
            goal = read_bgr(a_.goal)
            gpath = a_.goal
        else:
            goal, info = goals.load_goal(a_.goal_program, "grasp")
            gpath = info["path"]
        import jacobian
        jac = jacobian.load_jacobian("approach1")
        r = after_approach(read_bgr(a_.cam2), goal, a_.attempt, jac=jac, fingers=cosmos_fingers if a_.cosmos_fingers else None,
                           evidence=[a_.cam2, gpath], **extra)
    elif a_.op == "after_grasp_pull":
        gs = json.loads(a_.gripper_json) if a_.gripper_json else gripper_state_retry(cell())
        r = after_grasp_pull(gs or {}, read_bgr(a_.cam1), a_.attempt, holder=holder, evidence=[a_.cam1], **extra)
    elif a_.op in ("after_put_back", "before_round"):
        r = holder_upright(a_.op, read_bgr(a_.cam1), a_.attempt, holder=holder, evidence=[a_.cam1], **extra)
    elif a_.op == "after_move":
        if a_.summary:
            steps = steps_from_summary(json.loads(pathlib.Path(a_.summary).read_text()))
            hist = {k[len("replay:"):]: v for k, v in history_from_set(a_.set, a_.round).items() if k.startswith("replay:")}
            r = after_move(steps, hist, a_.attempt, evidence=[a_.summary], source="replay", **extra)
        elif a_.pose and a_.program:
            c = cell()
            s = c.state()
            err = joint_error_deg(s["position"], taught_joints(a_.program, a_.pose))
            steps = [{"step": a_.pose, "final_error_deg": err, "force_n": force_norm(wrench_of(s))}]
            hist = {k[len("live:"):]: v for k, v in history_from_set(a_.set, a_.round).items() if k.startswith("live:")}
            r = after_move(steps, hist, a_.attempt, source="live", mode=s.get("mode"), **extra)
            if s.get("mode") != "ready":
                r["checks"].append(chk("mode", s.get("mode"), "ready", False, HARD))
                r["decision"] = decide(r["checks"], a_.attempt)
        else:
            ap.error("after_move needs --summary or --pose with --program")
    else:
        ap.error(f"unknown op {a_.op}")
    if not a_.no_record:
        record(a_.set, r)
    print(json.dumps(r, default=str))
    print(f"{r['op']} round {a_.round} attempt {a_.attempt}: {r['decision'].upper()} ({r['ms']} ms) {key_numbers(r)}", file=sys.stderr)
    return EXIT[r["decision"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001  an internal error is never a silent proceed
        print(f"op_check ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        try:  # an error row, so rounds.md shows it
            av = sys.argv[1:]
            if "--set" in av and av[0] not in ("grab", "report"):
                record(av[av.index("--set") + 1], {"op": av[0], "decision": "abort", "checks": [chk("internal_error", f"{type(e).__name__}: {e}",
                       "no error", False)], "evidence": [], "ms": 0,
                       "round": av[av.index("--round") + 1] if "--round" in av else None,
                       "attempt": av[av.index("--attempt") + 1] if "--attempt" in av else 1,
                       "label": av[av.index("--label") + 1] if "--label" in av else ""})
        except Exception:  # noqa: BLE001
            pass
        sys.exit(2)
