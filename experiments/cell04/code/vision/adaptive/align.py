"""Vision alignment of the put-back, centre to centre (KIT-ADR-008 amendment 9), and the seat / release checks around it.

Cause: in cycle-pull-0038 the plug was put back blind to the taught pose, came out again with the gripper and the stiff cable, and fell beside
the holder. Now: the arm stops ABOVE the holder (pull_out, corrected), the cameras measure the plug tip against the holder opening, small FK
joint moves (correct.py through guard.py) bring the centres within 0.5 mm and the axes within 2 deg, only then the plug is pushed down, the seat
is checked before the gripper opens, and after the release a plug that came out with the gripper is re-grasped and pushed again.

Measurement at pull_out (cam2 rides the gripper; frames from stream_fresh, never older than the stop):
    d_scene = estimate_offset(cur, ref)              scene (holder, board; the top half of cam2) displacement vs the aligned reference
    d_plug  = template shift of the plug patch       the plug between the fingers (it moves with the gripper) vs the reference
    aligned when d_scene == d_plug: moving the tool by m shifts the scene by J @ m and the plug not at all, so
    move_mm = Jinv @ (d_plug - d_scene),   yaw = rot_deg(scene)  (image deg per tool deg 1.0, as the goal_image adapter)
J is the cam2 Jacobian AT PULL_OUT (local-only/vision/jacobians/pull_out.json, four +-2 mm test moves with the plug held, 25 mm above the
holder; rounds.py measures it on the first live put-back). No correction is made with an unmeasured J (servo/OFFLINE-CHECK.md: px/mm is
1.6-2.6 at some poses, not a constant).

References (local-only/vision/adaptive/refs/, captured on the arm by the main session; make_ref() writes them):
    cam2_pull_out_aligned.jpg   cam2 at pull_out holding the plug exactly above the opening (e.g. right after a successful grasp + pull_out,
                                before any put-back: the plug left the holder along this axis, so that view IS centre over centre)
    cam1_pull_out_aligned.jpg   cam1 at the same moment (cross-check: shift of the holder ROI content, advisory, px only)
Without cam2_pull_out_aligned.jpg the aligner is unavailable: the put-back goes to the pose the plug came out of (grasp corrected), with the
seat and release checks, and the round report says ALIGNMENT UNAVAILABLE.

Seat check before opening (closed gripper at the seat pose): the move reached the target (TCP within SEAT_TCP_MM of the planned seat), and
cam2 plug patch still between the fingers (NCC vs the reference >= PLUG_NCC_MIN, advisory when the reference is missing).
Release check (gripper open, slowly back at pull_out): cam2 finger crop nearest reference (autorun/refs/fingers_full.jpg / fingers_empty.jpg):
FULL = the plug came out with the gripper -> re-grasp and push again; cam1 holder numeric (solution/runtime/holder_numeric via seg_check, the
decider of am.7) FULL expected.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

from common import VISION, adaptive_dir, seated_dir

GOAL_SIZE = (1024, 768)
PLUG_TEMPLATE = (250, 480, 470, 570)   # y0, y1, x0, x1 in 1024x768 cam2 (op_check.py: the plug between the fingers)
PLUG_SEARCH = (200, 500, 380, 660)
FINGER_CROP = (200, 490, 280, 740)     # op_check.py FINGER_CROP (the crop of refs/fingers_*.jpg)
PLUG_NCC_MIN = 0.85
ALIGN_MM, ALIGN_DEG = 0.5, 2.0
SEAT_TCP_MM = 0.5
MIN_CONF = 0.5
REF_CAM2, REF_CAM1 = "cam2_pull_out_aligned.jpg", "cam1_pull_out_aligned.jpg"
SEATED = seated_dir()   # refs_seated (captured on the arm by the main session, plug in the holder, gripper open); refs_seated_sim in sim
SEATED_CAM2, SEATED_CAM1 = SEATED / "cam2" / "seated_at_pull_out.jpg", SEATED / "cam1" / "seated_at_pull_out.jpg"
SEAT_STRIP = (300, 480, 490, 600)   # y0, y1, x0, x1 (1024x768 cam2 at pull_out): the seated plug column between the open fingers
SEAT_STRIP_MAX = 45.0               # PROVISIONAL: mean abs grey diff vs the seated reference (+-12 px search); see the note in seated_strip()
FINGER_REFS = VISION / "autorun" / "refs"
RUNTIME = VISION / "solution" / "runtime"


def refs_dir(root=None):
    return adaptive_dir(root) / "refs"


def _resize(bgr):
    import cv2
    return cv2.resize(bgr, GOAL_SIZE, interpolation=cv2.INTER_AREA)


def plug_shift(cur_bgr, ref_bgr):
    """(dx_px, dy_px, ncc) of the reference plug patch found in the current frame (1024x768 pixels)"""
    import cv2
    c = cv2.cvtColor(_resize(cur_bgr), cv2.COLOR_BGR2GRAY)
    r = cv2.cvtColor(_resize(ref_bgr), cv2.COLOR_BGR2GRAY)
    ty0, ty1, tx0, tx1 = PLUG_TEMPLATE
    sy0, sy1, sx0, sx1 = PLUG_SEARCH
    res = cv2.matchTemplate(c[sy0:sy1, sx0:sx1], r[ty0:ty1, tx0:tx1], cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return float(sx0 + loc[0] - tx0), float(sy0 + loc[1] - ty0), float(mx)


HELD_FRAME = (960, 720)   # the pixel frame of the measured approach1 Jacobian (jacobians/approach1.json "pixel_frame")


def held_plug_shift(cur_bgr, ref_bgr, jac=None):
    """the plug between the fingers now vs a held-plug reference taken by the same gripper camera (S1: cam2 at approach1, fingers closed
    on the seated plug): subpixel phase correlation of the plug crop (PLUG_TEMPLATE, 1024x768) plus the integer template match as a
    cross-check; with a measured approach1 Jacobian (pixel frame 960x720) also mm: d = -Jinv @ px (the plug moving by d in the tool
    frame shifts its image by -J d, the sign convention of the scene Jacobian). The crop also holds background: at S3 (same pose as
    S1) the background is the same, at S2 it is not, so read S2 values together with the stills."""
    import cv2
    y0, y1, x0, x1 = PLUG_TEMPLATE

    def crop(im):
        return cv2.cvtColor(_resize(im), cv2.COLOR_BGR2GRAY).astype(np.float32)[y0:y1, x0:x1]
    a, b = crop(ref_bgr), crop(cur_bgr)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F))
    tx, ty, ncc = plug_shift(cur_bgr, ref_bgr)
    out = {"dx_px": round(float(dx), 2), "dy_px": round(float(dy), 2), "frame": "1024x768", "response": round(float(resp), 3),
           "template_px": [tx, ty], "plug_ncc": round(ncc, 3)}
    sx, sy = HELD_FRAME[0] / GOAL_SIZE[0], HELD_FRAME[1] / GOAL_SIZE[1]
    if jac and jac.get("Jinv") and list(jac.get("pixel_frame") or HELD_FRAME) == list(HELD_FRAME):
        d = -np.asarray(jac["Jinv"], float) @ np.array([dx * sx, dy * sy])
        out.update(dx_mm=round(float(d[0]), 3), dy_mm=round(float(d[1]), 3), shift_mm=round(float(np.hypot(*d)), 3),
                   mm_note="plug motion in the fingers, tool x / y: -Jinv(approach1) @ px (960x720)")
    else:
        out["mm_note"] = "no measured approach1 Jacobian in the 960x720 frame: px only"
    return out


def fingers_state(cam2_bgr):
    """'FULL' / 'EMPTY' by the nearest of the two finger-crop references (mean abs grey difference), with the distances"""
    import cv2
    y0, y1, x0, x1 = FINGER_CROP
    crop = cv2.cvtColor(_resize(cam2_bgr)[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(float)
    d = {}
    for k in ("full", "empty"):
        ref = cv2.imread(str(FINGER_REFS / f"fingers_{k}.jpg"), cv2.IMREAD_GRAYSCALE)
        if ref is None:
            return {"state": None, "error": f"missing {FINGER_REFS}/fingers_{k}.jpg"}
        ref = cv2.resize(ref, (crop.shape[1], crop.shape[0])).astype(float)
        d[k] = round(float(np.abs(crop - ref).mean()), 2)
    return {"state": "FULL" if d["full"] < d["empty"] else "EMPTY", "d_full": d["full"], "d_empty": d["empty"]}


def holder_numeric(cam1_bgr):
    """the numeric holder check of the main session (nearest reference, am.7): {'state': FULL|EMPTY, d_full, d_empty}"""
    if str(RUNTIME) not in sys.path:
        sys.path.insert(0, str(RUNTIME))
    try:
        import seg_check
        r = seg_check.holder_check(cam1_bgr)
    except Exception as e:  # noqa: BLE001
        return {"state": None, "error": f"{type(e).__name__}: {e}"}
    return {"state": "FULL" if r["d_full_min"] < r["d_empty"] else "EMPTY", "d_full": r["d_full_min"], "d_empty": r["d_empty"]}


class PutBackAligner:
    def __init__(self, root=None, jacobian=None):
        import cv2
        self.dir = refs_dir(root)
        self.held = cv2.imread(str(self.dir / REF_CAM2)) if (self.dir / REF_CAM2).is_file() else None
        self.ref2 = self.held if self.held is not None else (cv2.imread(str(SEATED_CAM2)) if SEATED_CAM2.is_file() else None)
        self.ref2_path = str(self.dir / REF_CAM2) if self.held is not None else str(SEATED_CAM2)
        self.ref1 = cv2.imread(str(self.dir / REF_CAM1)) if (self.dir / REF_CAM1).is_file() else (
            cv2.imread(str(SEATED_CAM1)) if SEATED_CAM1.is_file() else None)
        self.set_jacobian(jacobian)

    def set_jacobian(self, jac):
        if jac is None:
            from servo import jacobian as J
            jac = J.load_jacobian("pull_out")
        self.jac = jac if jac and jac.get("Jinv") else None

    @property
    def available(self):
        return self.ref2 is not None  # the seated scene reference is enough; the held reference adds the plug-in-hand offset

    @property
    def calibrated(self):
        return self.jac is not None

    def why_unavailable(self):
        if self.ref2 is None:
            return f"no cam2 reference {self.dir / REF_CAM2}"
        if self.jac is None:
            return "no measured cam2 Jacobian at pull_out"
        return None

    def measure(self, cam2_bgr, cam1_bgr=None):
        """-> dict(move: tool delta to apply, err_mm, err_deg, d_scene_px, d_plug_px, plug_ncc, conf, ok, cam1)"""
        from servo import offset as off
        out = {"ok": False}
        if self.ref2 is None or cam2_bgr is None:
            out["error"] = "no reference or no frame"
            return out
        o = off.estimate_offset(_resize(cam2_bgr), _resize(self.ref2))
        if self.held is not None:
            px, py, ncc = plug_shift(cam2_bgr, self.held)
        else:  # seated reference (gripper open, plug in the holder): the plug-in-hand offset is not measured, the plug is assumed centred
            px, py, ncc = 0.0, 0.0, 1.0
        e = np.array([px - o["dx_px"], py - o["dy_px"]])
        out.update(d_scene_px=[round(o["dx_px"], 2), round(o["dy_px"], 2)], d_plug_px=[round(px, 2), round(py, 2)], plug_ncc=round(ncc, 3),
                   rot_deg=round(o["rot_deg"], 3), conf=round(o["conf"], 3), method=o["method"], err_px=[round(float(v), 2) for v in e],
                   ref=self.ref2_path, plug_in_hand="measured" if self.held is not None else "not measured (seated reference): assumed centred")
        if o["method"] == "none" or o["conf"] < MIN_CONF:
            out["error"] = f"scene registration conf {o['conf']:.2f} < {MIN_CONF} ({o['method']})"
            return out
        if ncc < PLUG_NCC_MIN:
            out["error"] = f"plug patch NCC {ncc:.2f} < {PLUG_NCC_MIN}: the plug is not where the reference has it"
            return out
        yaw = -float(o["rot_deg"])
        if self.jac is None:
            out["error"] = "no measured cam2 Jacobian at pull_out: no correction"
            out["err_deg"] = abs(yaw)
            return out
        m = np.asarray(self.jac["Jinv"], float) @ e
        out["move"] = {"dx_mm": float(m[0]), "dy_mm": float(m[1]), "dz_mm": 0.0, "dyaw_deg": yaw}
        out["err_mm"], out["err_deg"] = float(np.hypot(*m)), abs(yaw)
        out["ok"] = True
        out["aligned"] = out["err_mm"] <= ALIGN_MM and out["err_deg"] <= ALIGN_DEG
        if cam1_bgr is not None and self.ref1 is not None:
            out["cam1"] = cam1_cross_check(cam1_bgr, self.ref1)
        return out


def cam1_cross_check(cam1_bgr, ref1_bgr):
    """advisory: shift (px, 1920x1200) of the holder ROI content (plug tip above the holder) vs the aligned cam1 reference"""
    import cv2
    if str(RUNTIME) not in sys.path:
        sys.path.insert(0, str(RUNTIME))
    import seg_check
    x0, y0, x1, y1 = seg_check.HOLDER_ROI
    g = lambda im: cv2.cvtColor(cv2.resize(im, seg_check.REF_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]  # noqa: E731
    a, b = g(ref1_bgr).astype(np.float32), g(cam1_bgr).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F))
    return {"dx_px": round(float(dx), 2), "dy_px": round(float(dy), 2), "response": round(float(resp), 3), "frame": "1920x1200 holder ROI"}


def seated_strip(cam2_bgr, ref_bgr=None):
    """after the release, back at pull_out with the gripper open: does the plug column between the fingers look like the seated reference?
    PROVISIONAL threshold: on the saved put-back frames the values were 37-61 with unknown labels and partly stale frames (2026-12-13), so a
    value above SEAT_STRIP_MAX triggers a re-grasp (safe: it re-pushes a seated plug) and the hover column test of op_check stays decisive."""
    import cv2
    if ref_bgr is None:
        ref_bgr = cv2.imread(str(SEATED_CAM2)) if SEATED_CAM2.is_file() else None
    if ref_bgr is None or cam2_bgr is None:
        return {"seated": None, "error": "no seated reference or frame"}
    g = cv2.cvtColor(_resize(cam2_bgr), cv2.COLOR_BGR2GRAY).astype(float)
    r = cv2.cvtColor(_resize(ref_bgr), cv2.COLOR_BGR2GRAY).astype(float)
    y0, y1, x0, x1 = SEAT_STRIP
    best = min(float(np.abs(g[y0 + dy:y1 + dy, x0 + dx:x1 + dx] - r[y0:y1, x0:x1]).mean())
               for dx in range(-12, 13, 3) for dy in range(-12, 13, 3))
    return {"seated": best <= SEAT_STRIP_MAX, "strip_diff": round(best, 1), "max": SEAT_STRIP_MAX}


def seat_check(tcp_after, tcp_seat_planned, cam2_bgr=None, ref2_bgr=None):
    """before opening: depth by the TCP stop (+ the plug still between the fingers when a reference exists)"""
    d = math.dist(tcp_after[:3], tcp_seat_planned[:3]) * 1000.0
    out = {"tcp_dev_mm": round(d, 3), "tcp_ok": d <= SEAT_TCP_MM}
    if cam2_bgr is not None and ref2_bgr is not None:
        _, _, ncc = plug_shift(cam2_bgr, ref2_bgr)
        out["plug_ncc"] = round(ncc, 3)
        out["plug_ok"] = ncc >= PLUG_NCC_MIN
    out["ok"] = out["tcp_ok"] and out.get("plug_ok", True)
    return out


def make_ref(cam2_path, cam1_path=None, root=None):
    """copy the frames of an aligned moment into the refs folder (main session, on the arm)"""
    import shutil
    d = refs_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cam2_path, d / REF_CAM2)
    if cam1_path:
        shutil.copyfile(cam1_path, d / REF_CAM1)
    (d / "refs.json").write_text(json.dumps({"cam2": str(cam2_path), "cam1": str(cam1_path)}, indent=1) + "\n")
    return d


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="write the put-back alignment references")
    ap.add_argument("--cam2", required=True)
    ap.add_argument("--cam1")
    a = ap.parse_args()
    print("refs written to", make_ref(a.cam2, a.cam1))
