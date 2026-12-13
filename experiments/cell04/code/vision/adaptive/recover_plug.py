#!/usr/bin/env python3
"""Recovery of a dropped plug (KIT-ADR-008 amendment 11): the robot finds the plug that fell after a failed put-back, picks it up and
hands it to the vision-aligned put-back when it holds it along the tool axis; otherwise it parks it, held, above the holder and reports.

    python recover_plug.py --locate FRAME.jpg [...]          cam1 locate on saved frames (prints pixel, base xy, yaw, surface)
    python recover_plug.py --eval-locate                     hit rate on the labelled real cam1 frames (recover_plug_labels.json)
    python rounds.py --recover-plug [--dry-run [--cam1 F]]   the whole recovery (live through cycle_adaptive.sh)

Sequence (Recovery.run):
  0. mode ready (recover() + enable(True) when not), gripper state: a held plug needs no recovery (rounds.py --resume putback does that).
  1. workspace check, move_j to the taught hover (pre_connector1): the arm leaves cam1's view of the table around the holder.
  2. LOCATE in cam1 (fresh stream frame): classical detection (detect_plug, below) -> pixel -> base xy on the plane of the surface it lies on
     (board top 12 mm above the table when the pixel is inside the board, else the table) -> xy, in-plane yaw (rectangle axis, the cable end
     gives the direction). Plug xy outside the guard box: reported, not chased.
  3. ABOVE: tool straight down, finger closing axis (tool x) across the plug, TCP at surface + 120 mm; joints from a numeric IK on the sim
     world FK anchored at the nearest taught pose (the FK is 1-11 mm off absolutely), swept TCP path checked (min z, box). No IK -> out of reach.
  4. REFINE with cam2 (gripper wide open, so the plug is seen between the fingers): plug pixel -> base xy on the plug-top plane through the
     rational lens model and the hand-eye (2 mm); move by the residual (FK relative steps, <= 15 mm) until |xy| < 1 mm and the yaw is within
     3 deg, at most 6 looks. From here the plug position is cam2-confirmed (the only state in which guard.check_pick_target lowers the floor).
  5. Footprint check: the open fingers at grasp height must not overlap the holders / ports of the world model, nor straddle the board edge.
  6. DESCEND: gripper narrow open (26 mm), one move to surface + 40 mm, then 1 mm FK steps at <= 5 mm/s (the joint speed of each step is
     derived from its largest joint change) to the grasp height TCP z = surface + PLUG_H / 2 + 6.8 mm. After every step a state() read:
     contact = joint error after the step > 0.05 deg, tracking error (target_position - position) > 0.05 deg, TCP z lagging > 0.5 mm, or a
     joint current rise above the baseline of the first 2 mm. Contact within 4 mm of the grasp height -> close; higher -> back up and re-look.
  7. GRASP: gripper_move(0, 30 N); success = width 10-14 mm and grip_detected. Failure: open narrow, back up 20 mm, re-look (step 4),
     at most 2 tries.
  8. LIFT: 20 mm slowly, then to the look height; the grip is checked after both.
  9. HAND-OVER gate: rounds.py's put-back (resume_putback, pull_out Jacobian) assumes the plug held as in the holder grasp, axis along the tool
     axis. A tool-down grasp of a lying plug holds it ACROSS the fingers, axis horizontal: orientation_check() says not axial, the put-back
     is NOT called and the plug is parked, held, at the taught lift_up (above the holder, where the rounds hold the plug with its cable).
     Re-orienting it needs a regrasp the cell cannot do yet (report: outcome held_parked). The hand-over runs only when the check is True.

Every target passes guard.py: check_pick_target (kind "pick") for each pose of the pick, check_target is not changed. No STOP on an abort:
the arm stands where it is (as in rounds.py); monitored_move_j stops the arm on a motion anomaly.

Frames: only the Jetson stream (through the caller's grab: op_check grab / autorun/stream_fresh) or the pose service; never cell_api image().

MEASURED vs ASSUMED (2026-12-13):
  cam1 pose  ONE source function cam1_pose() (CAM1_POSE_SOURCE, --cam1-pose): default "calib" = cell04_cameras.yaml (the current, lowered mount,
             463 mm above the table; conductor 2026-12-13). "board_quad" = a PnP of the board corners picked in the live stream frame (537 mm,
             reprojection 0.9 px). "override" = scene_config pose_override = the OLD 0.85 m mount, measured ~125 px off on today's frames: do not use.
  measured   calib vs the stream frames: the board corners reproject 12-77 px off (worst at the bottom right), the holders ~16-20 px; in the
             drop area beside the holder calib and board_quad agree within 4-12 mm.
  measured   cam1 (calib) vs cam2 + hand-eye on the same drop (3 drops: cycle-pull-0022, -0038, batch-pull-0017; cam2 at the failed put-back,
             cam1 at the next hover): 5-10 mm apart. Expected cam1 xy error: about 1 cm, up to 2 cm away from the holder (cm level); cam2
             (hand-eye 2 mm, fisheye) does the final centring.
  measured   locate on the 52 labelled cam1 frames of the 12-13 runs (--eval-locate): arm out of view (the recovery's case, frame at the hover)
             5/5 lying plugs found (3 distinct drops only: does not generalise), 0/11 false positives; arm in view 0/7 found, 5/29 false
             positives (fingers next to the cable). The plug standing in the holder is excluded (holder zone), a NIC card's SFP cages were a false
             positive until SEARCH_RADIUS (120 mm around the holder, a decision).
  measured   cam2 detection on real frames needs no cable (it is outside the view or washed out): gated by the cam1 estimate (60 mm).
  assumed    plug height lying flat 10 mm (8.5-12), the finger outline at grasp height (opening / 2 + 10 mm, +-12 mm along the plug), the contact
             thresholds (0.05 deg, current +30 % / 0.3 A, never measured on this arm), the grip window 10-14 mm also for a flat grasp (13.4 mm
             across: top of the window; a plug on its side reads ~8.5 mm and counts as a miss).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import correct  # noqa: E402
import guard  # noqa: E402
from cells import FakeCell, monitored_move_j  # noqa: E402

TABLE_Z = guard.TABLE_Z
BOARD_TOP_H = 0.012
PLUG_H = 0.010                      # ASSUMED: a flat SFP is 8.5-12 mm high
PLUG_LEN, PLUG_WID = 0.056, 0.0134
LOOK_H = 0.120                      # TCP above the surface at the cam2 look
SLOW_START_H = 0.040                # TCP above the surface where the 1 mm steps begin
GRASP_H = PLUG_H / 2 + guard.FINGERTIP_BELOW_TCP   # TCP above the surface at the grasp
STEP_MM = 1.0
MAX_MM_S = 5.0
CENTRE_MM, CENTRE_DEG = 1.0, 3.0
MAX_LOOKS = 6
CENTRE_STEP_MM = 15.0
GRIP_LOOK = (0.1, 20.0)             # wide open: the plug is seen between the fingers
GRIP_PRE = (0.026, 20.0)            # narrow open for the descent: 13.4 mm plug + 6.3 mm per side (cam2 + hand-eye about 3 mm)
GRIP_PICK = (0.0, 30.0)
GRIP_MIN_M, GRIP_MAX_M = 0.010, 0.014
MAX_TRIES = 2
BACKUP_MM = 20.0
CONTACT_LOW_MM = 4.0                # contact within this of the grasp height: close the gripper
TRACK_DEG, REACH_DEG, Z_LAG_MM = 0.05, 0.05, 0.5
CUR_REL, CUR_ABS, BASE_STEPS = 0.30, 0.30, 2
FINGER_HALF_SPAN = GRIP_PRE[0] / 2 + 0.010   # ASSUMED finger thickness 10 mm
FINGER_HALF_WIDTH = 0.012                     # ASSUMED finger width 24 mm along the plug
KEEPOUT = {"holder_sfp": 0.022, "holder_sc": 0.022, "port_a": 0.030, "port_b": 0.030}
SPEED = {"hover": 0.15, "above": 0.10, "centre": 0.05, "to_slow": 0.03, "backup": 0.02, "lift": 0.05, "park": 0.05}
STEP_SPEED_MIN, STEP_SPEED_MAX = 0.002, 0.05
ABOVE_MAX_JUMP = 0.50       # DECISION (2026-12-13): the hover -> above-the-plug move is ~0.4 m, more than guard's 0.25 m look limit; allowed
                            # only for this one move, with the swept-path check and the joint-turn limit below
MAX_ABOVE_DQ_DEG = 120.0    # no joint turns more than this on the move above the plug (yaw up to +-90 deg is mostly J6)
CALIB = C.TASK / "configs" / "calibration" / "cell04_cameras.yaml"
SCENE = C.VISION / "synth" / "scene_config.yaml"
LABELS = HERE / "recover_plug_labels.json"
RUNS = C.TASK / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs"

# board top corners in the 960x600 cam1 stream frame (picked on the live frame 2026-12-13 01:02, arm at home) and the same corners in the
# board frame (cell04_world.yaml `board`: centre of the bottom face; top face at z 12 mm). Image up = board -Y = base -x.
CAM1_QUAD = {"frame": [960, 600], "px": [[460, 185], [755, 186], [457, 553], [793, 550]],
             "board_xy": [[0.10625, -0.125], [-0.10625, -0.125], [0.10625, 0.125], [-0.10625, 0.125]],
             "source": "board top corners on the live stream frame 2026-12-13 01:02 (arm at home); board pose of cell04_world.yaml"}


class Abort(Exception):
    """the recovery stops; the arm stands where it is"""


def grip_ok(g):
    w = (g or {}).get("width")
    det = (g or {}).get("grip_detected", (g or {}).get("holding"))
    return bool(det) and isinstance(w, (int, float)) and math.isfinite(w) and GRIP_MIN_M <= w <= GRIP_MAX_M


def load_world():
    from world import World
    return World.load()


def _yaml(path):
    import yaml
    return yaml.safe_load(open(path))


# ---------------------------------------------------------------- cam1: pixel <-> base on a plane
CAM1_POSE_SOURCE = "calib"   # the ONE line to change when the calibration is re-solved (or pass --cam1-pose)


def cam1_pose(source=None, world=None):
    """THE cam1 pose source (one function, KIT-ADR-008 am.11; conductor 2026-12-13): -> (K at 960x600, T_base_cam 4x4, description).
      calib       configs/calibration/cell04_cameras.yaml cam1 (current mount, lowered 12-12 ~20:40; 0.46 m above the table) - DEFAULT
      board_quad  PnP of the board top corners picked in the current stream frame (CAM1_QUAD) with the world board pose, f scanned
      override    scene_config.yaml pose_override = the OLD mount (0.85 m): kept only for comparison, do not use"""
    import cv2
    source = source or CAM1_POSE_SOURCE
    if source == "calib":
        c = _yaml(CALIB)["cam1"]
        K = np.array(c["K"], float) * (960.0 / c["size"][0])
        K[2, 2] = 1.0
        T = C.T_from_pose(list(c["T_base_cam"]["xyz"]) + list(c["T_base_cam"]["quat_xyzw"]))
        return K, T, f"cell04_cameras.yaml cam1 ({c.get('intrinsics_source', 'nominal')})"
    w = world or load_world()
    Tbb = w.T("base", "board")
    if source == "board_quad":
        q = CAM1_QUAD
        img = np.array(q["px"], float) * (960.0 / q["frame"][0])
        obj = np.c_[np.array(q["board_xy"], float), np.zeros(4)]   # IPPE wants the plane at z = 0: the board TOP frame
        Ttop = Tbb.copy()
        Ttop[:3, 3] += Tbb[:3, 2] * BOARD_TOP_H
        best = None
        for f in np.arange(500.0, 1500.0, 5.0):
            K = np.array([[f, 0, 480.0], [0, f, 300.0], [0, 0, 1.0]])
            n, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
            for rv, tv in zip(rvs, tvs):
                R, _ = cv2.Rodrigues(rv)
                Tcb = np.eye(4)
                Tcb[:3, :3], Tcb[:3, 3] = R, tv.ravel()
                Tbc = Ttop @ C.inv(Tcb)
                if Tbc[2, 3] < TABLE_Z + 0.1:   # the mirrored IPPE solution puts the camera under the table
                    continue
                pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                e = float(np.abs(pr.reshape(-1, 2) - img).max())
                if best is None or e < best[0]:
                    best = (e, f, K, Tbc)
        e, f, K, Tbc = best
        return K, Tbc, q["source"] + f"; f {f:.0f} px at 960, reprojection {e:.2f} px"
    if source == "override":
        ov = _yaml(SCENE)["cameras"]["cam1"]["pose_override"]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.array(ov["rot_board_cam"], float), np.array(ov["xyz_board_cam_m"], float)
        f = 1365.188 / 2
        return np.array([[f, 0, 480.0], [0, f, 300.0], [0, 0, 1.0]]), Tbb @ T, "scene_config.yaml pose_override (OLD mount, 0.85 m)"
    raise ValueError(f"cam1 pose source {source!r}")


class Cam1Model:
    """pixel <-> base on a plane, with the pose from cam1_pose()"""

    def __init__(self, source=None, world=None):
        w = world or load_world()
        self.T_base_board = w.T("base", "board")
        self.size = (960, 600)
        self.K, self.T_base_cam, desc = cam1_pose(source, w)
        self.mode = source or CAM1_POSE_SOURCE
        self.source = f"{self.mode}: {desc}; cam1 {1000 * (self.T_base_cam[2, 3] - TABLE_Z):.0f} mm above the table"

    def _scale(self, frame_size):
        return 1.0 if frame_size is None else self.size[0] / float(frame_size[0])

    def ray(self, u, v, frame_size=None):
        s = self._scale(frame_size)
        d = self.T_base_cam[:3, :3] @ np.linalg.inv(self.K) @ np.array([u * s, v * s, 1.0])
        return self.T_base_cam[:3, 3].copy(), d / np.linalg.norm(d)

    def to_base(self, u, v, z, frame_size=None):
        o, d = self.ray(u, v, frame_size)
        t = (z - o[2]) / d[2]
        return o + t * d

    def project(self, p, frame_size=None):
        pc = C.inv(self.T_base_cam) @ np.r_[np.asarray(p, float)[:3], 1.0]
        uv = (self.K @ pc[:3])[:2] / pc[2]
        return uv / self._scale(frame_size)

    def on_board(self, xy, margin=0.0):
        """xy (base) inside the board top rectangle (margin > 0 shrinks it)"""
        b = C.inv(self.T_base_board) @ np.r_[xy[0], xy[1], TABLE_Z + BOARD_TOP_H, 1.0]
        return abs(b[0]) <= 0.10625 - margin and abs(b[1]) <= 0.125 - margin

    def locate(self, u, v, frame_size=None):
        """(xyz of the plug top centre in base, surface z, surface name): board top when the ray meets it inside the board, else table"""
        zb = TABLE_Z + BOARD_TOP_H
        p = self.to_base(u, v, zb + PLUG_H, frame_size)
        if self.on_board(p[:2]):
            return p, zb, "board"
        return self.to_base(u, v, TABLE_Z + PLUG_H, frame_size), TABLE_Z, "table"


# ---------------------------------------------------------------- cam2: rational lens + hand-eye
class Cam2Model:
    def __init__(self, calib=None):
        c = _yaml(calib or CALIB)["cam2"]
        self.size = tuple(c["size"])
        self.K0 = np.array(c["K"], float)
        self.D = np.array(c["D"], float)
        he = c["hand_eye"]["T_tcp_cam"]
        self.T_tcp_cam = C.T_from_pose(list(he["xyz"]) + list(he["quat_xyzw"]))

    def K(self, w):
        K = self.K0 * (w / self.size[0])
        K[2, 2] = 1.0
        return K

    def T_base_cam(self, tcp_pose):
        return C.T_from_pose(tcp_pose) @ self.T_tcp_cam

    def to_base(self, u, v, tcp_pose, z, width):
        import cv2
        n = cv2.undistortPoints(np.array([[[u, v]]], float), self.K(width), self.D).reshape(2)
        T = self.T_base_cam(tcp_pose)
        d = T[:3, :3] @ np.array([n[0], n[1], 1.0])
        o = T[:3, 3]
        if abs(d[2]) < 1e-9:
            return None
        t = (z - o[2]) / d[2]
        return o + t * d if t > 0 else None

    def project(self, p, tcp_pose, width=960):
        import cv2
        pc = C.inv(self.T_base_cam(tcp_pose)) @ np.r_[np.asarray(p, float)[:3], 1.0]
        uv, _ = cv2.projectPoints(pc[:3].reshape(1, 1, 3), np.zeros(3), np.zeros(3), self.K(width), self.D)
        return uv.reshape(2), float(pc[2])


# ---------------------------------------------------------------- the detector (classical; the C2 YOLOX failed on real frames)
# Plug = a grey metal rectangle: darker than the local background on the bright table (or brighter on the dark board), not orange, about
# 4:1 long, its size in the expected pixel range; the orange cable (R-G > 60) next to one end raises the score and gives the direction.
CABLE_REACH = 4.0
HOLDER_ZONE_PX = 40.0
SEARCH_RADIUS = 0.120   # DECISION (vision-servo 2026-12-13, for the main session to accept): a put-back drop lands near the holder;
                        # a candidate farther than this from holder_sfp is skipped (the NIC card's SFP cages + cable were a false positive)
MIN_FILL = 0.40
PARAMS = {
    # sizes in px at a 960 wide frame
    "cam1": {"L": (35, 180), "W": (9, 32), "bg_k": 61, "d_dark": 40, "v_min": 80, "d_bright": 45, "bg_dark_max": 110, "min_score": 1.05,
             "exclude_bottom": 0.0, "need_cable": True},
    "cam2": {"L": (40, 300), "W": (10, 80), "bg_k": 91, "d_dark": 35, "v_min": 100, "d_bright": 60, "bg_dark_max": 90, "min_score": 0.8,
             "exclude_bottom": 0.40, "need_cable": False},
}


def _odd(n):
    n = max(3, int(n))
    return n if n % 2 else n + 1


def plug_mask(bgr, cam="cam1"):
    import cv2
    P = PARAMS[cam]
    h, w = bgr.shape[:2]
    s = w / 960.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2]
    bg = cv2.medianBlur(V, _odd(P["bg_k"] * s))
    diff = bg.astype(np.int16) - V.astype(np.int16)
    B, G, R = (bgr[..., i].astype(np.int16) for i in range(3))
    orange = (R - G > 60) & (R > 150) & (R - B > 100)
    m = ((diff > P["d_dark"]) & (V >= P["v_min"])) | ((-diff > P["d_bright"]) & (bg < P["bg_dark_max"]))
    m &= ~orange
    if P["exclude_bottom"]:
        m[int(h * (1 - P["exclude_bottom"])):, :] = False
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((_odd(5 * s), _odd(5 * s)), np.uint8))
    return m, orange.astype(np.uint8) * 255


def detect_plug(bgr, cam="cam1"):
    """-> dict(ok, center_px, axis_img (unit vector, cable end -> tip when cable_end), angle_img_deg, length_px, width_px, fill, cable_end,
    score, candidates, reason). Pixel units of the given frame."""
    import cv2
    if bgr is None:
        return {"ok": False, "reason": "no frame", "candidates": []}
    P = PARAMS[cam]
    s = bgr.shape[1] / 960.0
    m, orange = plug_mask(bgr, cam)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    cands = []
    for i in range(1, n):
        if st[i, 4] < 0.5 * P["L"][0] * P["W"][0] * s * s:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.c_[xs, ys].astype(np.float32)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
        L, W = max(rw, rh), min(rw, rh)
        if W < 1:
            continue
        a = math.radians(ang if rw >= rh else ang + 90.0)
        ax = np.array([math.cos(a), math.sin(a)])
        fill = st[i, 4] / (L * W)
        why = []
        if not P["L"][0] * s <= L <= P["L"][1] * s:
            why.append(f"length {L:.0f} px")
        if not P["W"][0] * s <= W <= P["W"][1] * s:
            why.append(f"width {W:.0f} px")
        if L / W < 2.0:
            why.append(f"elongation {L / W:.1f}")
        if fill < MIN_FILL:
            why.append(f"fill {fill:.2f}")
        # orange beyond each end: the boot (about 20 mm, bright, not in the mask) sits between the metal body and the cable, so the strip
        # runs from the end out to CABLE_REACH widths along the axis, +-1.5 widths across it
        ends = []
        hh, ww = orange.shape
        for sgn in (1, -1):
            cnt = 0
            for t in np.linspace(0.3, CABLE_REACH, 12):
                for o in np.linspace(-1.5, 1.5, 7):
                    q = np.array([cx, cy]) + sgn * ax * (L / 2 + t * W) + np.array([-ax[1], ax[0]]) * o * W
                    xi, yi = int(round(q[0])), int(round(q[1]))
                    cnt += int(0 <= xi < ww and 0 <= yi < hh and orange[yi, xi] > 0)
            ends.append(cnt)
        cable = max(ends) >= 3
        # direction: from the cable end towards the tip
        if cable:
            ax = -ax if ends[0] > ends[1] else ax
        score = fill + 0.5 * min(L / W, 6.0) / 6.0 + (0.8 if cable else 0.0)
        if P.get("need_cable") and not cable:
            why.append("no orange cable at either end")
        tip = np.array([cx, cy]) + ax * L / 2
        cands.append({"center_px": [float(cx), float(cy)], "tip_px": [float(tip[0]), float(tip[1])], "axis_img": [float(ax[0]), float(ax[1])],
                      "angle_img_deg": float(math.degrees(math.atan2(ax[1], ax[0]))), "length_px": float(L), "width_px": float(W),
                      "fill": round(float(fill), 3), "cable_end": bool(cable), "score": round(float(score), 3), "rejected": why})
    good = sorted([c for c in cands if not c["rejected"]], key=lambda c: -c["score"])
    out = {"ok": False, "candidates": (good + [c for c in cands if c["rejected"]])[:8], "frame_size": [bgr.shape[1], bgr.shape[0]]}
    if not good:
        out["reason"] = "no plug-shaped region"
        return out
    b = good[0]
    if b["score"] < P["min_score"]:
        out["reason"] = f"best score {b['score']} < {P['min_score']}"
        return out
    out.update({k: v for k, v in b.items() if k != "rejected"}, ok=True, reason="ok")
    return out


def yaw_from_axis(p0, p1):
    """base-frame yaw (deg) of the plug axis p0 -> p1"""
    return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


def _centre_from(c, to_base):
    """plug body centre in base from a candidate: with a known cable end, the metal tip (the clean end away from the cable) minus half the
    module length along the axis (the boot and the bail merge into the region on the cable side); without, the region centre"""
    ax = np.array(c["axis_img"])
    p0 = to_base(*(np.array(c["center_px"]) - ax * c["length_px"] / 2))
    p1 = to_base(*np.array(c["tip_px"]))
    if p0 is None or p1 is None:
        return None
    a = (p1 - p0)[:2]
    n = float(np.linalg.norm(a))
    if n < 1e-6:
        return None
    a = a / n
    centre = p1[:2] - a * PLUG_LEN / 2 if c["cable_end"] else (p0[:2] + p1[:2]) / 2
    return {"xy": [float(v) for v in centre], "yaw_deg": math.degrees(math.atan2(a[1], a[0])), "region_mm": n * 1000,
            "tip_xy": [float(p1[0]), float(p1[1])]}


def in_holder_zone(c, model, world, taught):
    """is the candidate the plug STANDING in its holder (pixel segment holder -> top of the standing plug, HOLDER_ZONE_PX; the calib cam1 pose
    puts that segment 20-35 px right of the real standing plug, measured 2026-12-13, hence the width)?"""
    try:
        h = world.point("holder_sfp")
    except Exception:  # noqa: BLE001
        return False
    a1 = taught[C.LOOK]["tcp_pose"]
    top = np.array(a1[:3]) - C.rot_from_quat(a1[3:7])[:, 2] * 0.050   # the boot of the standing plug, above the grasp point
    fs = c.get("frame_size")
    u0, u1 = model.project(h, fs), model.project(top, fs)
    p = np.array(c["center_px"])
    d = u1 - u0
    t = float(np.clip((p - u0) @ d / max(float(d @ d), 1e-9), 0, 1))
    return float(np.linalg.norm(p - (u0 + t * d))) <= HOLDER_ZONE_PX


def locate_cam1(bgr, model, world=None, taught=None):
    """detect + map: dict(ok, xy, z_top, surface_z, surface, yaw_deg, directed, det, reason). The plug standing in the holder is skipped."""
    det = detect_plug(bgr, "cam1")
    world = world or load_world()
    taught = taught or C.taught_poses()
    good = [c for c in det["candidates"] if not c["rejected"] and c["score"] >= PARAMS["cam1"]["min_score"]]
    skipped = []
    for c in good:
        c["frame_size"] = det["frame_size"]
        if in_holder_zone(c, model, world, taught):
            skipped.append({"center_px": c["center_px"], "why": "the plug standing in the holder"})
            continue
        _, zs, name = model.locate(*c["center_px"], det["frame_size"])
        z = zs + PLUG_H
        m = _centre_from(c, lambda u, v: model.to_base(u, v, z, det["frame_size"]))
        if m is None:
            continue
        try:
            dh = math.dist(m["xy"], world.point("holder_sfp")[:2])
        except Exception:  # noqa: BLE001
            dh = 0.0
        if dh > SEARCH_RADIUS:
            skipped.append({"center_px": c["center_px"], "why": f"{dh * 1000:.0f} mm from the holder (search radius {SEARCH_RADIUS * 1000:.0f} mm)"})
            continue
        if not 30 <= m["region_mm"] <= 115:
            skipped.append({"center_px": c["center_px"], "why": f"region {m['region_mm']:.0f} mm long, not a plug"})
            continue
        if model.on_board(m["xy"]) != (name == "board"):   # the centre moved across the board edge: take the surface under the centre
            zs, name = (TABLE_Z + BOARD_TOP_H, "board") if model.on_board(m["xy"]) else (TABLE_Z, "table")
        det.update({k: v for k, v in c.items() if k != "rejected"}, ok=True, reason="ok")
        return {"ok": True, "xy": m["xy"], "z_top": float(zs + PLUG_H), "surface_z": float(zs), "surface": name, "yaw_deg": m["yaw_deg"],
                "directed": c["cable_end"], "length_mm": m["region_mm"], "tip_xy": m["tip_xy"], "skipped": skipped, "det": det, "reason": "ok"}
    det["ok"] = False
    return {"ok": False, "reason": det.get("reason") if not good else "only the plug in the holder or non-plug regions", "skipped": skipped,
            "det": det}


CAM2_GATE = 0.060   # a cam2 candidate must lie within this of the expected (cam1 or previous cam2) plug xy


def locate_cam2(bgr, model, tcp_pose, z_top, expect_xy=None, expect_yaw=None, gate=CAM2_GATE):
    """cam2 (fisheye, hand-eye 2 mm): the plug candidate nearest the expected xy (within gate) on the plug-top plane. In cam2 the orange cable
    is often out of the frame or washed out, so the cable is not required; the tip end then comes from expect_yaw (cable -> tip, from cam1)."""
    det = detect_plug(bgr, "cam2")
    if bgr is None:
        return {"ok": False, "reason": "no frame", "det": det}
    w = det["frame_size"][0]
    best = None
    for c in det["candidates"]:
        if c["rejected"] or c["score"] < PARAMS["cam2"]["min_score"]:
            continue
        c = dict(c)
        if not c["cable_end"] and expect_yaw is not None:
            ax = np.array(c["axis_img"])
            q0 = model.to_base(*(np.array(c["center_px"]) - ax * c["length_px"] / 2), tcp_pose, z_top, w)
            q1 = model.to_base(*(np.array(c["center_px"]) + ax * c["length_px"] / 2), tcp_pose, z_top, w)
            if q0 is not None and q1 is not None:
                yaw = math.degrees(math.atan2(q1[1] - q0[1], q1[0] - q0[0]))
                if abs(wrap180(yaw - expect_yaw)) > 90:
                    ax = -ax
                c["axis_img"] = [float(ax[0]), float(ax[1])]
                c["tip_px"] = [float(v) for v in np.array(c["center_px"]) + ax * c["length_px"] / 2]
                c["cable_end"] = True        # direction known (from cam1), so the tip-anchored centre applies
                c["direction_from"] = "cam1 yaw"
        m = _centre_from(c, lambda u, v: model.to_base(u, v, tcp_pose, z_top, w))
        if m is None or not 30 <= m["region_mm"] <= 115:
            continue
        d = math.dist(m["xy"], expect_xy) if expect_xy is not None else 0.0
        if expect_xy is not None and d > gate:
            continue
        if best is None or d < best[0]:
            best = (d, c, m)
    if best is None:
        return {"ok": False, "reason": f"no plug candidate{' within %.0f mm of the expected position' % (gate * 1000) if expect_xy is not None else ''}",
                "det": det}
    d, c, m = best
    det.update({k: v for k, v in c.items() if k != "rejected"}, ok=True, reason="ok")
    return {"ok": True, "xy": m["xy"], "yaw_deg": m["yaw_deg"], "directed": True, "length_mm": m["region_mm"], "from_expected_mm": d * 1000,
            "det": det, "reason": "ok"}


# ---------------------------------------------------------------- geometry
def wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def axis_diff_deg(a, b):
    """difference of two undirected axes, in (-90, 90]"""
    d = wrap180(a - b)
    if d > 90:
        d -= 180
    elif d <= -90:
        d += 180
    return d


def pick_rotation(plug_yaw_deg, ref_R):
    """tool z straight down, tool x (finger closing axis, the camera x axis of cam2) across the plug; of the two choices the one nearer ref_R"""
    psi = math.radians(plug_yaw_deg)
    c = np.array([-math.sin(psi), math.cos(psi), 0.0])
    if float(c @ ref_R[:, 0]) < 0:
        c = -c
    z = np.array([0.0, 0.0, -1.0])
    R = np.eye(3)
    R[:, 0], R[:, 1], R[:, 2] = c, np.cross(z, c), z
    return R


def pose_of(R, xyz):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return C.pose_from_T(T)


def anchor_of(fk, taught, q):
    """the correction real = A @ FK of the taught pose nearest q (joint space)"""
    best = min(taught.values(), key=lambda v: float(np.abs(np.array(v["joints"], float) - np.asarray(q, float)).max()))
    return C.T_from_pose(best["tcp_pose"]) @ C.inv(fk(np.array(best["joints"], float)))


def ik_real(fk, T_goal_real, q_seed, A, iters=60):
    """joints with A @ FK(q) = T_goal_real; -> (q, err_mm, err_deg)"""
    T_goal_fk = C.inv(A) @ T_goal_real
    D = C.inv(fk(np.asarray(q_seed, float))) @ T_goal_fk
    q, e_mm, e_deg, _ = correct.solve_relative(fk, q_seed, D, iters=iters)
    q = wrap_to(q, q_seed)
    return [float(v) for v in q], e_mm, e_deg


def wrap_to(q, ref):
    """each joint moved by whole turns to the value nearest ref (the same pose; near J5 = 0 the solver can spin J4 / J6 by 2 pi)"""
    q, ref = np.asarray(q, float), np.asarray(ref, float)
    return ref + (q - ref + math.pi) % (2 * math.pi) - math.pi


def swept_ok(fk, A, q0, q1, z_min, n=25, box=None):
    """the TCP along the joint-space line q0 -> q1 stays above z_min and inside the box in x / y; -> (ok, details)"""
    box = box or guard.WORKSPACE_BOX
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    zs, bad = [], []
    for t in np.linspace(0, 1, n):
        p = (A @ fk(q0 + (q1 - q0) * t))[:3, 3]
        zs.append(float(p[2]))
        if p[2] < z_min or not (box["x"][0] <= p[0] <= box["x"][1] and box["y"][0] <= p[1] <= box["y"][1]):
            bad.append([round(float(t), 2), [round(float(v) * 1000, 1) for v in p]])
    return not bad, {"z_min_mm": round(min(zs) * 1000, 1), "bad": bad[:5]}


class PathBlocked(Exception):
    """safe_move_to found no safe path from the current pose: nothing was sent"""


SAFE_LIFT_Z = TABLE_Z + BOARD_TOP_H + LOOK_H     # the look height over the board top: the lift before an untaught-start move
SAFE_LIFT_MM_S, SAFE_LIFT_MAX_SPEED = 20.0, 0.05


def _path_check(fk, taught, q_now, tcp_now, q_goal, tcp_goal):
    """the current pose through guard.check_target (box, finite) and the joint segment through swept_ok -> (ok, evidence)"""
    g = guard.check_target(list(tcp_now), None, "look")
    ok_sw, sw = swept_ok(fk, anchor_of(fk, taught, q_now), q_now, q_goal, z_min=min(tcp_now[2], tcp_goal[2]) - 0.005)
    return g.ok and ok_sw, {"current_guard_ok": g.ok, "current_guard": g.reasons, "swept_ok": ok_sw, "swept": sw,
                            "from_mm": C.mm(list(tcp_now)[:3])}


def safe_move_to(cell, fk, taught, q_goal, tcp_goal, move, label, speed, log=print, clear=None):
    """a move to a taught pose from a pose that was not taught (after a failure, above a lying plug, wrist turned): the current pose
    through guard.check_target and the joint path through swept_ok first; on a fail a vertical lift to the look height (its own target
    and path checked the same way), then the check again; still failing -> PathBlocked with no motion. move(label, q, speed) sends a
    move and raises on failure. -> evidence dict"""
    ev = {"label": label, "checks": []}
    for attempt in (1, 2):
        s = cell.state()
        q0, tcp0 = s["position"][:6], s["tcp_pose"]
        ok, e = _path_check(fk, taught, q0, tcp0, q_goal, tcp_goal)
        ev["checks"].append({"attempt": attempt, "ok": ok, **e})
        log(f"  path check {label} (attempt {attempt}): {'OK' if ok else 'BLOCKED'} current guard {e['current_guard'] or 'OK'}, "
            f"swept z_min {e['swept']['z_min_mm']} mm bad {e['swept']['bad'][:2]}")
        if ok:
            if clear is not None:
                clear(label)
            move(label, q_goal, speed)
            ev["moved"] = True
            return ev
        if attempt == 2:
            break
        T = C.T_from_pose(tcp0)
        if T[2, 3] >= SAFE_LIFT_Z - 0.001:
            ev["lift"] = "already at or above the look height: no lift possible"
            break
        T[2, 3] = SAFE_LIFT_Z
        D = C.inv(C.T_from_pose(tcp0)) @ T
        q1, e_mm, e_deg, _ = correct.solve_relative(fk, q0, D, iters=12)
        q1 = [float(v) for v in wrap_to(q1, q0)]
        tcp1 = C.pose_from_T(T)
        g = guard.check_target(tcp1, None, "look")
        ok_sw, sw = swept_ok(fk, anchor_of(fk, taught, q0), q0, q1, z_min=tcp0[2] - 0.002)
        d_mm = (SAFE_LIFT_Z - tcp0[2]) * 1000
        dq = math.radians(float(np.abs(np.degrees(np.array(q1) - np.array(q0))).max()))
        sp = float(min(SAFE_LIFT_MAX_SPEED, max(0.002, dq * SAFE_LIFT_MM_S / max(d_mm, 1e-3))))
        ev["lift"] = {"to_z_mm": round(SAFE_LIFT_Z * 1000, 1), "ik_err_mm": round(e_mm, 3), "guard": g.reasons, "swept": sw, "speed": sp}
        if e_mm > 0.2 or e_deg > 0.2 or not g.ok or not ok_sw:
            log(f"  path check {label}: the vertical lift is not safe either ({ev['lift']}): no motion")
            break
        if clear is not None:
            clear(f"{label}: vertical lift")
        move(f"{label}: vertical lift to the look height", q1, sp)
    raise PathBlocked(f"{label}: no safe path from the current pose ({ev['checks'][-1]['current_guard'] or ''} swept "
                      f"{ev['checks'][-1]['swept']['bad'][:2]}; lift {ev.get('lift')})")


def footprint_clear(xy, plug_yaw_deg, cam1, world, surface_z):
    """the open fingers at grasp height (rectangle: FINGER_HALF_SPAN across the plug, FINGER_HALF_WIDTH along it) against the holders and
    ports of the world model (KEEPOUT radius) and the board edge (all four corners on the plug's surface). -> (ok, reasons)"""
    psi = math.radians(plug_yaw_deg)
    a = np.array([math.cos(psi), math.sin(psi)])
    c = np.array([-a[1], a[0]])
    x = np.asarray(xy[:2], float)
    reasons = []
    for name, r in KEEPOUT.items():
        try:
            p = world.point(name)[:2]
        except Exception:  # noqa: BLE001
            continue
        d = p - x
        da, dc = abs(float(d @ a)), abs(float(d @ c))
        ex, ey = max(0.0, da - FINGER_HALF_WIDTH), max(0.0, dc - FINGER_HALF_SPAN)
        dist = math.hypot(ex, ey)
        if dist < r:
            reasons.append(f"fingers {dist * 1000:.0f} mm from {name} (keep-out {r * 1000:.0f} mm)")
    on = [cam1.on_board(x + sa * FINGER_HALF_WIDTH * a + sc * FINGER_HALF_SPAN * c) for sa in (-1, 1) for sc in (-1, 1)]
    want = surface_z > TABLE_Z + 0.001
    if any(o != want for o in on):
        reasons.append("the finger outline straddles the board edge (part on the board top, part on the table)")
    return not reasons, reasons


# ---------------------------------------------------------------- contact
class ContactMonitor:
    """after every descent step: joint error after the move, tracking error (target_position - position), TCP z lag, joint current rise over
    the baseline of the first BASE_STEPS steps (the first mm of the slow descent). Missing state fields disable their signal (logged)."""

    def __init__(self, base_steps=BASE_STEPS):
        self.base_steps, self.base, self.n, self.notes = base_steps, None, 0, []

    def check(self, move_res, state, z_cmd):
        reasons, ev = [], {}
        je = move_res.get("joint_err_deg")
        ev["joint_err_deg"] = je
        if isinstance(je, (int, float)) and je > REACH_DEG:
            reasons.append(f"step not reached: joint error {je:.3f} deg > {REACH_DEG}")
        tp, pos = state.get("target_position"), state.get("position")
        if tp is not None and pos is not None:
            te = max(abs(math.degrees(a - b)) for a, b in zip(tp[:6], pos[:6]))
            ev["tracking_deg"] = round(te, 4)
            if te > TRACK_DEG:
                reasons.append(f"tracking error {te:.3f} deg > {TRACK_DEG}")
        elif "no target_position" not in self.notes:
            self.notes.append("no target_position")
        z = (state.get("tcp_pose") or [None] * 3)[2]
        if z is not None:
            lag = (z - z_cmd) * 1000
            ev["z_lag_mm"] = round(lag, 3)
            if lag > Z_LAG_MM:
                reasons.append(f"TCP {lag:.2f} mm above the commanded step")
        cur = state.get("current")
        if cur:
            a = [abs(float(v)) for v in cur[:6]]
            ev["current"] = [round(v, 3) for v in a]
            if self.n < self.base_steps:
                self.base = a if self.base is None else [max(x, y) for x, y in zip(self.base, a)]
            elif self.base is not None:
                rise = [(v - b, max(CUR_ABS, CUR_REL * b)) for v, b in zip(a, self.base)]
                hit = [i for i, (r, lim) in enumerate(rise) if r > lim]
                if hit:
                    reasons.append("current rise on J" + ",".join(str(i + 1) for i in hit) + f" over the baseline {self.base}")
        elif "no current" not in self.notes:
            self.notes.append("no current")
        self.n += 1
        return reasons, ev


# ---------------------------------------------------------------- hand-over gate
def orientation_check(pick_kind, cam2_bgr=None, held_ref=None):
    """is the plug held along the tool axis as in the holder grasp (the put-back alignment needs it)?"""
    if pick_kind == "flat_tool_down":
        return {"axial": False, "reason": "a tool-down grasp of a lying plug holds its axis horizontal, across the fingers; the put-back needs it "
                                          "along the tool axis as in the holder grasp (re-orientation needs a regrasp the cell cannot do yet)"}
    if held_ref is None or cam2_bgr is None:
        return {"axial": False, "reason": "no held-plug cam2 reference (refs/cam2_pull_out_aligned.jpg) or no frame: orientation not verifiable"}
    import align
    _, _, ncc = align.plug_shift(cam2_bgr, held_ref)
    return {"axial": ncc >= align.PLUG_NCC_MIN, "ncc": round(ncc, 3), "reason": f"plug patch NCC {ncc:.2f} vs the held reference"}


# ---------------------------------------------------------------- the recovery
class Recovery:
    def __init__(self, cell, grab, cfg=None, log=print, fk=None, taught=None, sleep=time.sleep, cam1=None, cam2=None, world=None,
                 clear=None):
        self.cell, self.grab, self.cfg, self.log, self.sleep = cell, grab, dict(cfg or {}), log, sleep
        self.fk = fk or correct.default_fk()
        self.T = taught or C.taught_poses(self.cfg.get("program", C.PROGRAM))
        self.world = world or load_world()
        self.cam1 = cam1 or Cam1Model(self.cfg.get("cam1_pose"), world=self.world)
        self.cam2 = cam2 or Cam2Model()
        self.clear = clear or (lambda seg: None)
        self.dry = bool(self.cfg.get("dry_run"))
        self.rec = {"steps": [], "moves": [], "grip": [], "looks": [], "descent": [], "guard": [], "cam1_model": self.cam1.source,
                    "dry_run": self.dry}
        self.plug = None   # dict(xy, yaw_deg, surface_z, z_top, confirmed)

    # ------------------------------------------------ records
    def step(self, name, **ev):
        self.rec["steps"].append({"step": name, **ev})
        self.log(f"  recover {name}: {json.dumps(ev, default=str)[:300]}")

    def gripper(self, label, wf):
        r = self.cell.gripper_move(*wf)
        self.sleep(0.5 if not self.dry else 0)
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": label, "cmd": list(wf), "width": g.get("width"), "grip_detected": g.get("grip_detected"), "r": str(r)})
        self.log(f"  recover gripper {label}: width {g.get('width')} detected {g.get('grip_detected')}")
        return g

    # ------------------------------------------------ motion
    def _move(self, label, q, speed, target_pose=None, gres=None):
        if gres is not None:
            self.rec["guard"].append({"label": label, "ok": gres.ok, "reasons": gres.reasons, "details": gres.details})
            if not gres.ok:
                if not self.dry:
                    guard.report_reject(gres, "pick", source=f"recover_plug {label}", log=self.log)
                raise Abort(f"{label}: guard reject: {'; '.join(gres.reasons)}")
        r = monitored_move_j(self.cell, q, speed, sleep=self.sleep)
        self.rec["moves"].append({"label": label, "speed": speed, "q_target": [float(v) for v in q], "target_tcp": target_pose,
                                  **{k: r.get(k) for k in ("ok", "reason", "joint_err_deg", "secs", "tcp_after")}})
        self.log(f"  recover move_j {label} at {speed:.4f} rad/s: {r.get('reason')} ({r.get('secs')} s)")
        if not r["ok"]:
            raise Abort(f"{label}: {r['reason']}")
        return r

    def state(self):
        return self.cell.state()

    def plan_to(self, T_goal, q_from, label):
        """IK from q_from to the real pose T_goal (anchor: the taught pose nearest q_from); -> q"""
        A = anchor_of(self.fk, self.T, q_from)
        q, e_mm, e_deg = ik_real(self.fk, T_goal, q_from, A)
        if e_mm > 0.2 or e_deg > 0.2:
            raise Abort(f"{label}: out of reach (IK off by {e_mm:.2f} mm / {e_deg:.2f} deg)")
        return q, A

    def plan_relative(self, T_goal, label):
        """small move from where the arm is: D = inv(T_now) @ T_goal solved on the FK around the current joints (the FK used relatively)"""
        s = self.state()
        q0 = s["position"][:6]
        D = C.inv(C.T_from_pose(s["tcp_pose"])) @ T_goal
        q, e_mm, e_deg, _ = correct.solve_relative(self.fk, q0, D, iters=12)
        if e_mm > 0.2 or e_deg > 0.2:
            raise Abort(f"{label}: no joint solution for the step (off by {e_mm:.2f} mm / {e_deg:.2f} deg)")
        dq = np.degrees(np.asarray(q) - np.asarray(q0))
        return [float(v) for v in q], dq, s

    def pick_guard(self, pose, current, speed_mm_s=None, max_jump=guard.PICK_MAX_JUMP):
        p = self.plug
        return guard.check_pick_target(pose, p["xy"], "pick", cam2_confirmed=p.get("confirmed", False), surface_z=p["surface_z"],
                                       current_pose=current, speed_mm_s=speed_mm_s, max_jump_m=max_jump)

    def step_speed(self, dq_deg, d_mm, mm_s=MAX_MM_S):
        """joint speed (rad/s) so that the TCP moves d_mm at <= mm_s (largest joint change sets the time)"""
        dq = math.radians(float(np.abs(dq_deg).max()))
        if d_mm <= 1e-6 or dq <= 1e-9:
            return STEP_SPEED_MIN
        return float(min(STEP_SPEED_MAX, max(STEP_SPEED_MIN, dq * mm_s / d_mm)))

    def move_rel(self, label, T_goal, speed=None, mm_s=None, max_jump=0.030):
        """a small relative move through check_pick_target; speed from mm_s when given (and passed to the guard)"""
        q, dq, s = self.plan_relative(T_goal, label)
        d_mm = float(np.linalg.norm(T_goal[:3, 3] - np.array(s["tcp_pose"][:3])) * 1000)
        sp = self.step_speed(dq, d_mm, mm_s) if mm_s else speed
        mm_s_cmd = mm_s if mm_s else None
        g = self.pick_guard(C.pose_from_T(T_goal), s["tcp_pose"], mm_s_cmd, max_jump)
        return self._move(label, q, sp, C.pose_from_T(T_goal), g), d_mm, sp

    # ------------------------------------------------ stages
    def ensure_ready(self):
        s = self.state()
        if s.get("mode") != "ready":
            self.log(f"  recover: mode {s.get('mode')}: recover() {self.cell.recover()}")
            self.sleep(1.0)
            self.log(f"  recover: enable(True) {self.cell.enable(True)}")
            self.sleep(1.0)
            s = self.state()
            if s.get("mode") != "ready":
                raise Abort(f"still not ready after recover() + enable(True): mode {s.get('mode')}")

    def locate(self):
        import cv2
        f = self.grab("rec_cam1_locate")
        img = f.get("cam1_bgr")
        if img is None and f.get("cam1"):
            img = cv2.imread(f["cam1"])
        if img is None:
            raise Abort("no cam1 frame for the locate")
        L = locate_cam1(img, self.cam1, self.world, self.T)
        self.rec["locate"] = {k: v for k, v in L.items() if k != "det"} | {"det": {k: v for k, v in L["det"].items() if k != "candidates"},
                                                                         "cam1": f.get("cam1")}
        if not L["ok"]:
            raise Abort(f"plug not found in cam1 ({L['reason']}): not chased")
        self.step("locate_cam1", xy_mm=C.mm(L["xy"] + [0]), yaw_deg=round(L["yaw_deg"], 1), surface=L["surface"],
                  px=[round(v, 1) for v in L["det"]["center_px"]], score=L["det"]["score"], cable=L["directed"])
        box = guard.WORKSPACE_BOX
        if not (box["x"][0] <= L["xy"][0] <= box["x"][1] and box["y"][0] <= L["xy"][1] <= box["y"][1]):
            raise Abort(f"plug at ({L['xy'][0] * 1000:.0f}, {L['xy'][1] * 1000:.0f}) mm outside the workspace box: reported, not chased")
        self.plug = {"xy": L["xy"], "yaw_deg": L["yaw_deg"], "surface_z": L["surface_z"], "z_top": L["z_top"], "confirmed": False,
                     "surface": L["surface"]}
        return L

    def ref_R(self):
        return C.rot_from_quat(self.T[C.LOOK]["tcp_pose"][3:7])

    def target_T(self, xy, h):
        R = pick_rotation(self.plug["yaw_deg"], self.ref_R())
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, [xy[0], xy[1], self.plug["surface_z"] + h]
        return T

    def go_above(self):
        """hover (or wherever the arm is) -> surface + LOOK_H above the plug, tool down, fingers across the plug (IK, swept path checked)"""
        T = self.target_T(self.plug["xy"], LOOK_H)
        s = self.state()
        seed = self.T[C.LOOK]["joints"]
        q, A = self.plan_to(T, seed, "above the plug")
        q = [float(v) for v in wrap_to(q, s["position"][:6])]
        ok, sw = swept_ok(self.fk, A, s["position"][:6], q,
                          z_min=min(s["tcp_pose"][2], T[2, 3]) - 0.005)
        self.step("plan_above", target_mm=C.mm(T[:3, 3]), swept=sw, dq_deg=[round(v, 1) for v in np.degrees(np.array(q) - np.array(s["position"][:6]))])
        if not ok:
            raise Abort(f"path to above the plug leaves the box or dips: {sw}")
        q = [float(v) for v in wrap_to(q, s["position"][:6])]
        dq = np.degrees(np.array(q) - np.array(s["position"][:6]))
        if float(np.abs(dq).max()) > MAX_ABOVE_DQ_DEG:
            raise Abort(f"above the plug: joint J{int(np.abs(dq).argmax()) + 1} would turn {dq[np.abs(dq).argmax()]:.0f} deg (limit {MAX_ABOVE_DQ_DEG})")
        g = self.pick_guard(C.pose_from_T(T), s["tcp_pose"], None, ABOVE_MAX_JUMP)
        self.clear("recover: above the plug")
        self._move("above the plug", q, SPEED["above"], C.pose_from_T(T), g)

    def centre(self):
        """cam2 looks + relative steps until the TCP is over the plug within CENTRE_MM and the fingers across it within CENTRE_DEG"""
        for i in range(MAX_LOOKS):
            f = self.grab(f"rec_cam2_centre_{i}")
            s = self.state()
            L = locate_cam2(f.get("cam2_bgr"), self.cam2, s["tcp_pose"], self.plug["z_top"], self.plug["xy"], self.plug["yaw_deg"],
                            CAM2_GATE if i == 0 else 0.020)
            look = {"i": i, "tcp": C.mm(s["tcp_pose"]), "cam2": f.get("cam2"), **{k: v for k, v in L.items() if k != "det"},
                    "det": {k: v for k, v in L.get("det", {}).items() if k != "candidates"}}
            self.rec["looks"].append(look)
            if not L["ok"]:
                raise Abort(f"cam2 does not see the plug under the gripper ({L['reason']})")
            if not 30 <= L["length_mm"] <= 115:
                raise Abort(f"cam2 object {L['length_mm']:.0f} mm long, not a plug with its boot ({PLUG_LEN * 1000:.0f} mm module)")
            res = np.array(L["xy"]) - np.array(s["tcp_pose"][:2])
            d_yaw = axis_diff_deg(L["yaw_deg"], self.plug["yaw_deg"])
            n = float(np.linalg.norm(res) * 1000)
            self.plug.update(xy=L["xy"], yaw_deg=self.plug["yaw_deg"] + d_yaw)
            self.log(f"  recover look {i}: plug at {C.mm(L['xy'] + [0])[:2]} mm, residual {n:.2f} mm, axis {d_yaw:+.1f} deg")
            if n <= CENTRE_MM and abs(d_yaw) <= CENTRE_DEG:
                self.plug["confirmed"] = True
                self.step("cam2_confirmed", xy_mm=C.mm(self.plug["xy"] + [0])[:2], yaw_deg=round(self.plug["yaw_deg"], 1), looks=i + 1)
                return
            if n > CENTRE_STEP_MM:
                res = res * (CENTRE_STEP_MM / n)
            cur = np.array(s["tcp_pose"][:2]) + res
            self.move_rel(f"centre step {i + 1}", self.target_T(cur, LOOK_H), speed=SPEED["centre"], max_jump=0.030)
        raise Abort(f"not centred under {CENTRE_MM} mm / {CENTRE_DEG} deg after {MAX_LOOKS} looks")

    def descend(self):
        """-> ("grasp_height" | "contact_low" | "contact_high", z_tcp)"""
        xy = self.plug["xy"]
        zs = self.plug["surface_z"]
        self.move_rel("descend to surface + 40 mm", self.target_T(xy, SLOW_START_H), speed=SPEED["to_slow"], max_jump=0.12)
        mon = ContactMonitor()
        z_goal = zs + GRASP_H
        z = zs + SLOW_START_H
        i = 0
        while z > z_goal + 1e-6:
            z = max(z_goal, z - STEP_MM / 1000)
            i += 1
            T = self.target_T(xy, z - zs)
            r, d_mm, sp = self.move_rel(f"descent step {i}", T, mm_s=MAX_MM_S, max_jump=0.005)
            self.sleep(0.2 if not self.dry else 0)
            st = self.state()
            reasons, ev = mon.check(r, st, z)
            v = d_mm / r["secs"] if r.get("secs") else None
            self.rec["descent"].append({"i": i, "z_cmd_mm": round(z * 1000, 2), "speed_rad_s": round(sp, 4), "mm_s": round(v, 2) if v else None,
                                        **ev, "contact": reasons})
            if reasons:
                above = (st["tcp_pose"][2] - z_goal) * 1000
                kind = "contact_low" if above <= CONTACT_LOW_MM else "contact_high"
                self.step("contact", i=i, kind=kind, tcp_z_above_grasp_mm=round(above, 2), reasons=reasons, monitor_notes=mon.notes)
                return kind, st["tcp_pose"][2]
        self.step("grasp_height", steps=i, monitor_notes=mon.notes)
        return "grasp_height", z

    def backup(self, label):
        s = self.state()
        T = C.T_from_pose(s["tcp_pose"])
        T[2, 3] += BACKUP_MM / 1000
        self.move_rel(label, T, mm_s=MAX_MM_S * 2, max_jump=0.025)

    def lift(self):
        s = self.state()
        T = C.T_from_pose(s["tcp_pose"])
        T[2, 3] += 0.020
        self.move_rel("lift 20 mm", T, mm_s=10.0, max_jump=0.025)
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": "after lift 20 mm", "width": g.get("width"), "grip_detected": g.get("grip_detected")})
        if not grip_ok(g):
            raise Abort(f"plug lost in the first 20 mm of the lift (width {g.get('width')})")
        self.move_rel("lift to the look height", self.target_T(self.plug["xy"], LOOK_H), speed=SPEED["lift"], max_jump=0.12)
        g = self.cell.gripper_state()
        self.rec["grip"].append({"label": "at the look height", "width": g.get("width"), "grip_detected": g.get("grip_detected")})
        if not grip_ok(g):
            raise Abort(f"plug lost during the lift (width {g.get('width')})")

    def park(self):
        """the plug held across the fingers: to the taught lift_up (above the holder, where the rounds hold the plug with its cable)"""
        try:  # the same path check as every untaught-start move (current pose guard + swept path, a vertical lift first when needed)
            self.rec["park_path"] = safe_move_to(self.cell, self.fk, self.T, self.T[C.LIFT]["joints"], self.T[C.LIFT]["tcp_pose"],
                                                 lambda lb, q, sp: self._move(lb, q, sp, self.T[C.LIFT]["tcp_pose"]),
                                                 "park at lift_up (plug held)", SPEED["park"], log=self.log, clear=self.clear)
        except PathBlocked as e:
            raise Abort(f"path to lift_up leaves the box or dips: {e}; the plug stays held where the arm is")

    # ------------------------------------------------ the whole thing
    def run(self):
        self.log("=== RECOVER PLUG (KIT-ADR-008 am.11) === cam1 model: " + self.cam1.source)
        try:
            self._run()
        except Abort as e:
            self.rec.setdefault("outcome", "aborted")
            if self.rec["outcome"] not in ("not_found", "out_of_box", "out_of_reach"):
                self.rec["outcome"] = "aborted"
            self.rec["reason"] = str(e)
            self.log(f"RECOVER ABORTED: {e} (the arm stands where it is)")
        return self.rec

    def _run(self):
        self.ensure_ready()
        g = self.cell.gripper_state()
        if grip_ok(g):
            self.rec["outcome"], self.rec["reason"] = "held", "the plug is held: nothing to recover (rounds.py --resume putback)"
            return
        try:  # an untaught start (security review 2026-12-13): path-checked, a vertical lift first when needed, else no motion
            self.rec["hover_path"] = safe_move_to(self.cell, self.fk, self.T, self.T[C.HOVER]["joints"], self.T[C.HOVER]["tcp_pose"],
                                                  lambda lb, q, sp: self._move(lb, q, sp), "hover", SPEED["hover"], log=self.log,
                                                  clear=self.clear)
        except PathBlocked as e:
            raise Abort(f"hover: {e}")
        self.gripper("open wide (look)", GRIP_LOOK)
        try:
            self.locate()
        except Abort as e:
            self.rec["outcome"] = "out_of_box" if "outside the workspace box" in str(e) else "not_found"
            raise
        try:
            self.go_above()
        except Abort as e:
            if "out of reach" in str(e):
                self.rec["outcome"] = "out_of_reach"
            raise
        held = False
        for t in range(1, MAX_TRIES + 1):
            self.rec["tries"] = t
            self.centre()
            ok, why = footprint_clear(self.plug["xy"], self.plug["yaw_deg"], self.cam1, self.world, self.plug["surface_z"])
            self.step("footprint", ok=ok, reasons=why)
            if not ok:
                raise Abort("fingers would touch: " + "; ".join(why) + ": not picked")
            self.gripper("open narrow (descent)", GRIP_PRE)
            kind, z = self.descend()
            if kind == "contact_high":
                self.backup(f"back up {BACKUP_MM:.0f} mm after a high contact (try {t})")
            else:
                g = self.gripper(f"close (try {t})", GRIP_PICK)
                self.step("grasp", try_=t, width_mm=round((g.get("width") or 0) * 1000, 2), grip_detected=g.get("grip_detected"), ok=grip_ok(g))
                if grip_ok(g):
                    held = True
                    break
                self.gripper(f"open narrow after a failed grasp (try {t})", GRIP_PRE)
                self.backup(f"back up {BACKUP_MM:.0f} mm after a failed grasp (try {t})")
            if t < MAX_TRIES:
                self.plug["confirmed"] = False
                self.gripper("open wide (re-look)", GRIP_LOOK)
                self.move_rel("back to the look height (re-look)", self.target_T(self.plug["xy"], LOOK_H), speed=SPEED["lift"], max_jump=0.12)
        if not held:
            raise Abort(f"not held after {MAX_TRIES} tries")
        self.lift()
        f = self.grab("rec_cam2_held")
        oc = self.cfg.get("orientation_check", orientation_check)("flat_tool_down", f.get("cam2_bgr"), self.cfg.get("held_ref"))
        self.rec["orientation"] = oc
        self.step("orientation", **oc)
        if oc.get("axial") and self.cfg.get("handover"):
            self.log("  recover: plug held along the tool axis: hand-over to the vision-aligned put-back")
            h = self.cfg["handover"]()
            self.rec["handover"] = {"outcome": h.get("outcome"), "reason": h.get("reason")}
            if h.get("outcome") == "success":
                self.rec["outcome"], self.rec["reason"] = "put_back", "picked up and put back (vision-aligned)"
            else:
                self.rec["outcome"], self.rec["reason"] = "aborted", f"hand-over put-back failed: {h.get('reason')}"
            return
        self.park()
        self.rec["outcome"] = "held_parked"
        self.rec["reason"] = ("picked up and held at lift_up above the holder; NOT put back: " + oc["reason"])


# ---------------------------------------------------------------- dry-run / test fakes
class SensorFakeCell(FakeCell):
    """FakeCell + target_position and current in state(), a narrow gripper opening, and an optional contact: a step whose TCP goes below
    contact_z stalls (joints stay, target_position = commanded, current spike)"""

    def __init__(self, *a, contact_z=None, close_widths=None, **k):
        super().__init__(*a, **k)
        self.contact_z, self.target = contact_z, None
        self.close_widths = list(close_widths or [])
        self.spike = False

    def state(self):
        s = super().state()
        s["target_position"] = [float(v) for v in (self.target if self.target is not None else self.q)]
        s["current"] = [1.0 + (2.0 if self.spike and i in (1, 2) else 0.0) for i in range(6)]
        return s

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        if self.contact_z is not None and self.tcp(joints)[2] < self.contact_z:
            self.events.append(("move_j stalled", [float(v) for v in joints], speed))
            self.target, self.spike = np.array(joints, float), True
            return "ok"
        self.target, self.spike = None, False
        return super().move_j(joints, speed, acceleration)

    def gripper_move(self, width, force):
        self.events.append(("gripper_move", width, force))
        if width > 0.02:
            self.width, self.detect = width, False
        else:
            w = self.close_widths.pop(0) if self.close_widths else self.close_width
            self.width, self.detect = (w, True) if w is not None else (0.0, False)
        return {"ok": True}


class SynthFrames:
    """dry-run / tests: cam1 from a file (a real frame), cam2 rendered at the fake arm's TCP from a plug at true_xy / true_yaw (white table,
    grey plug, orange cable at its cable end, the gripper body at the bottom); nothing is saved"""

    def __init__(self, cell, cam1_path, cam2_model, true_xy, true_yaw_deg, z_top, size=(960, 720)):
        self.cell, self.cam1, self.m2, self.size = cell, cam1_path, cam2_model, size
        self.xy, self.yaw, self.z = np.array(true_xy, float), float(true_yaw_deg), float(z_top)

    def render_cam2(self, tcp):
        import cv2
        w, h = self.size
        img = np.full((h, w, 3), 250, np.uint8)
        a = np.array([math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))])
        c = np.array([-a[1], a[0]])
        pts = []
        for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = self.xy + sa * a * PLUG_LEN / 2 + sc * c * PLUG_WID / 2
            uv, depth = self.m2.project([p[0], p[1], self.z], tcp, w)
            if depth <= 0:
                return img
            pts.append(uv)
        cv2.fillPoly(img, [np.round(np.array(pts)).astype(np.int32)], (150, 160, 165))
        tail = [self.m2.project([*(self.xy - a * (PLUG_LEN / 2 + d)), self.z - 0.004], tcp, w)[0] for d in (0.004, 0.08)]
        cv2.line(img, tuple(int(v) for v in tail[0]), tuple(int(v) for v in tail[1]), (30, 120, 250), 6)
        cv2.rectangle(img, (int(w * 0.15), int(h * 0.62)), (int(w * 0.85), h), (60, 60, 60), -1)
        return img

    def grab(self, tag):
        import cv2
        s = self.cell.state()
        out = {"tag": tag, "tcp_pose": s["tcp_pose"], "cam1": str(self.cam1) if self.cam1 else None,
               "cam1_bgr": cv2.imread(str(self.cam1)) if self.cam1 else None, "cam2": None}
        out["cam2_bgr"] = self.render_cam2(s["tcp_pose"])
        return out


# ---------------------------------------------------------------- offline evaluation of the locate
def eval_locate(labels_path=LABELS, model=None, log=print):
    """hit rate on the labelled real cam1 frames: positive = a lying plug is visible (label px given), negative = none on the table"""
    import cv2
    L = json.loads(pathlib.Path(labels_path).read_text())
    model = model or Cam1Model()
    tp = fn = fp = tn = 0
    rows = []
    for it in L["frames"]:
        p = (C.TASK / it["path"]) if not pathlib.Path(it["path"]).is_absolute() else pathlib.Path(it["path"])
        img = cv2.imread(str(p))
        if img is None:
            rows.append({**it, "result": "missing"})
            continue
        r = locate_cam1(img, model)
        px = model.project([*r["xy"], r["z_top"]], r["det"]["frame_size"]).tolist() if r["ok"] else None
        if it["plug"]:
            hit = r["ok"] and math.dist(px, it["px"]) <= it.get("tol_px", 20)
            tp, fn = tp + hit, fn + (not hit)
            res = "TP" if hit else ("FN (wrong place)" if r["ok"] else "FN")
        else:
            fp, tn = fp + bool(r["ok"]), tn + (not r["ok"])
            res = "FP" if r["ok"] else "TN"
        rows.append({"path": it["path"], "plug": it["plug"], "result": res, "px": px,
                     "xy_mm": C.mm(r["xy"] + [0])[:2] if r["ok"] else None, "yaw_deg": round(r["yaw_deg"], 1) if r["ok"] else None,
                     "surface": r.get("surface"), "note": it.get("note", ""), "arm_in_view": it.get("arm_in_view", False)})
        log(f"  {res:16s} {it['path'][-60:]:60s} {rows[-1]['px'] and [round(v) for v in rows[-1]['px']]} {rows[-1]['xy_mm']}")
    summ = {"rows": rows}
    for name, sel in (("all", lambda r: True), ("arm_out_of_view", lambda r: not r["arm_in_view"]), ("arm_in_view", lambda r: r["arm_in_view"])):
        rr = [r for r in rows if sel(r) and r["result"] != "missing"]
        pos = [r for r in rr if r["plug"]]
        neg = [r for r in rr if not r["plug"]]
        hits = sum(r["result"] == "TP" for r in pos)
        fps = sum(r["result"] == "FP" for r in neg)
        summ[name] = {"positives": len(pos), "hits": hits, "negatives": len(neg), "false_positives": fps}
        log(f"locate [{name}]: {hits}/{len(pos)} hits on frames with a visible lying plug, {fps}/{len(neg)} false positives on frames without")
    summ.update(summ["arm_out_of_view"])
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--locate", nargs="*", default=None, help="cam1 frames: print the detection and the base xy")
    ap.add_argument("--eval-locate", action="store_true", help="hit rate on recover_plug_labels.json")
    ap.add_argument("--cam1-pose", choices=("calib", "board_quad", "override"), default=None, help="cam1 pose source (default CAM1_POSE_SOURCE)")
    ap.add_argument("--overlay", default=None, help="--locate: folder for overlay images")
    a = ap.parse_args(argv)
    model = Cam1Model(a.cam1_pose)
    print(f"cam1 model: {model.source}")
    if a.eval_locate:
        s = eval_locate(model=model)
        return 0 if s["hits"] == s["positives"] and s["false_positives"] == 0 else 1   # the recovery's case: arm out of view
    import cv2
    for p in a.locate or []:
        img = cv2.imread(p)
        r = locate_cam1(img, model)
        if r["ok"]:
            print(f"{p}: plug px {[round(v, 1) for v in r['det']['center_px']]} -> base ({r['xy'][0] * 1000:.1f}, {r['xy'][1] * 1000:.1f}) mm on the "
                  f"{r['surface']}, yaw {r['yaw_deg']:.1f} deg ({'directed by the cable' if r['directed'] else 'axis only'}), length "
                  f"{r['length_mm']:.0f} mm, score {r['det']['score']}")
        else:
            print(f"{p}: NOT FOUND ({r['reason']}); candidates {[(c['center_px'], c['rejected']) for c in r['det'].get('candidates', [])[:4]]}")
        if a.overlay and img is not None:
            o = pathlib.Path(a.overlay)
            o.mkdir(parents=True, exist_ok=True)
            m, _ = plug_mask(img, "cam1")
            vis = img.copy()
            vis[m > 0] = (0.5 * vis[m > 0] + [0, 0, 127]).astype(np.uint8)
            for c in r["det"].get("candidates", []):
                cv2.circle(vis, tuple(int(v) for v in c["center_px"]), 4, (255, 0, 0) if c["rejected"] else (0, 255, 0), 2)
            if r["ok"]:
                cc = np.array(r["det"]["center_px"])
                ax = np.array(r["det"]["axis_img"]) * r["det"]["length_px"] / 2
                cv2.arrowedLine(vis, tuple((cc - ax).astype(int)), tuple((cc + ax).astype(int)), (0, 255, 0), 2)
            cv2.imwrite(str(o / (pathlib.Path(p).parent.parent.name + "_" + pathlib.Path(p).name)), vis)
    return 0


if __name__ == "__main__":
    sys.exit(main())
