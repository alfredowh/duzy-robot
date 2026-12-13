#!/usr/bin/env python3
"""Is the work area under the arm free of people / foreign objects? cam1, fresh frame from the stream (stream_fresh).
Exit 0 clear, 2 not clear, 3 no fresh frame or no reference.

Measure (F5, 2026-12-13 03:10, replaces the raw grey difference and the raw skin count):
- diff: mean absolute grey residual in ROI after a least-squares gain + offset fit of the frame to the reference (exposure-invariant).
- skin: pixels in SKIN_ROI that are skin-coloured both as captured and after a per-channel median gain to the reference
  (white-balance correction), and that CHANGED against the reference (any channel > SKIN_CHANGE after that correction). The yellow wall sits at hue 26-27, right at the skin bound of 25, so a
  small white-balance or exposure drift turned the whole wall into "skin" with the old raw count.
Why: the old raw measure flipped to NOT CLEAR on a clean frame under a pure exposure change (gain 0.8 or 1.2: diff 17.5 / 18.4) or a
small white-balance change (red x1.1: skin 127639). A live round (adaptive-0254/0258, 02:55) was stopped at grasp1 by NOT CLEAR
(diff 28.2, skin 41249) with no person in view.
Measured on 73 clean real cam1 frames (runs 2026-12-13 + refs/ws_cases), against the home and the approach1 reference, each also
under gain 0.7/1.0/1.3 x white balance (red, blue) +-15 % (1314 judgements):
  clean frames            diff 1.9-6.8, skin 0-2643 as captured; diff <= 8.6, skin <= 4128 perturbed; 0 NOT CLEAR
  hand / arm on the board diff 29.9-39.8, skin 10581-83262 (0104 r1_1_approach1_i0: 36.1 / 32677; 0033 r1_3_put_back: 30.2 / 19779);
                          NOT CLEAR in every perturbation
  hand reaching in at the left edge, outside ROI (ws_cases/hand_left_0043): diff 6.3, skin 18006; under a white-balance shift skin
                          can drop to 2264 (CLEAR): such a hand is outside the board ROI
  the 02:56 grasp1 frame without a person (ws_cases/clear_grasp1_0256_noperson): diff 2.8 / skin 1026 vs approach1, 5.9 / 1487 vs home
Thresholds: diff > 12 or skin > 8000 -> NOT CLEAR.
Reference per backend (KIT-ADR-015 am.1) and per taught pose (F5): refs/cam1_clear_<backend>_<pose>.jpg for --pose; a pose without its
own file falls back to the home reference (refs/cam1_clear_<backend>.jpg, cell: refs/cam1_clear.jpg) with the warning
"fallback home ref". Pose aliases share a reference (grasp1 and pull_out use approach1: the arm stands in the same place for cam1).
WORKSPACE_REF overrides everything.
Usage: workspace_clear.py [--pose NAME] [--image FILE] [--save FILE | --save-dir DIR] [--backend cell|sim] [--write-ref]
--save-dir DIR saves the judged frame as DIR/ws_<pose>_<HHMMSS>.jpg (evidence for every verdict).
--write-ref: sim: save a fresh cam1 frame of an EMPTY work area as refs/cam1_clear_sim[_<pose>].jpg; cell: only with --pose in PORT_POSES
(refs/cam1_clear_cell_<pose>.jpg, taken by the first --insert-aim-only run with the arm at that port pose; home and the round's poses
stay measured references, never written by this script)."""
import argparse, os, pathlib, sys, time
import cv2, numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent))  # code/vision, appended (no shadowing)
import backend  # noqa: E402  (KIT-ADR-015 am.1: per-backend reference refs/cam1_clear_<backend>.jpg; cell falls back to cam1_clear.jpg)

REFS = HERE / "refs"
REF = backend.ref_image("cam1_clear")
ROI = (300, 570, 430, 820)          # y0, y1, x0, x1 at 960x600: board below the holders (the arm is above them)
SKIN_ROI = (150, 590, 300, 900)
DIFF_MAX, SKIN_MAX = 12.0, 8000
SKIN_CHANGE = 40                    # grey levels (any channel) a skin pixel must differ from the reference to count
HOME = "home"
# taught poses whose cam1 view of the board matches another pose's reference (measured on 0254: grasp1 frame vs approach1 ref 2.8)
# pull_out has its own reference since 2026-12-13 (station-now cam1 view: pull_out, 25 mm above approach1, read diff 12.7-14.0 against the
# approach1 reference in sim runs adaptive-sim-1010 S2 / S3; the alias held for the old side view only)
POSE_ALIAS = {"grasp1": "approach1", "approach": "approach1", "pre_connector1": "hover"}
# the port poses of the insert stage (KIT-ADR-008 am.14): the arm itself stands in the board region there, so a pose reference is required
# (coordinator 2026-12-13: no skip at the port, KIT-ADR-012); the cell's are captured on the arm by the first --insert-aim-only run
PORT_POSES = ("lin_pre_insert", "lin_at_port2", "insert", "lin_insert_deep", "lin_retreat")


def params():
    """ROIs and thresholds of the selected backend (backend.cam1_params): cell = the constants above, unchanged; sim = refs/sim/roi_sim.json
    "workspace_clear" (the sim arm casts a hard shadow over the left board half at approach1: its ROI is the right board half)"""
    return backend.cam1_params("workspace_clear", {"ROI": ROI, "SKIN_ROI": SKIN_ROI, "DIFF_MAX": DIFF_MAX, "SKIN_MAX": SKIN_MAX,
                                                   "SKIN_CHANGE": SKIN_CHANGE})


def ref_for_pose(pose=None, refs=REFS):
    """-> (path, pose the reference belongs to, fallback: bool). WORKSPACE_REF wins; then refs/cam1_clear_<backend>_<pose>.jpg (pose
    through POSE_ALIAS); else the home reference of the backend (fallback True when a pose other than home was asked for)."""
    home = backend.ref_image("cam1_clear", refs)
    if os.environ.get("WORKSPACE_REF"):
        return home, "WORKSPACE_REF", False
    if not pose or pose == HOME:
        return home, HOME, False
    key = POSE_ALIAS.get(pose, pose)
    p = pathlib.Path(refs) / f"cam1_clear_{backend.name()}_{key}.jpg"
    if p.is_file():
        return p, key, False
    return home, HOME, True


def _skin(hsv):
    return (hsv[..., 0] < 25) & (hsv[..., 1] > 60) & (hsv[..., 1] < 200) & (hsv[..., 2] > 70)


def measure(img, ref=None):
    """{diff, skin, clear, diff_raw, skin_raw}; ref: BGR image (default: REF read from disk)"""
    P = params()
    if ref is None:
        ref = cv2.imread(str(REF))
    im = cv2.resize(img, (960, 600)).astype(np.float32)
    rf = cv2.resize(ref, (960, 600)).astype(np.float32)
    y0, y1, x0, x1 = P["ROI"]
    gray = lambda a: cv2.cvtColor(np.clip(a[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64).ravel()
    gi, gr = gray(im), gray(rf)
    diff_raw = float(np.abs(gi - gr).mean())
    A = np.stack([gi, np.ones_like(gi)], 1)
    coef, *_ = np.linalg.lstsq(A, gr, rcond=None)
    d = float(np.abs(A @ coef - gr).mean())
    y0, y1, x0, x1 = P["SKIN_ROI"]
    ims, rfs = im[y0:y1, x0:x1], rf[y0:y1, x0:x1]
    gain = np.median(rfs.reshape(-1, 3), 0) / np.maximum(np.median(ims.reshape(-1, 3), 0), 1.0)
    imn = np.clip(ims * gain, 0, 255).astype(np.uint8)
    changed = np.abs(imn.astype(np.int16) - rfs.astype(np.int16)).max(-1) > P.get("SKIN_CHANGE", SKIN_CHANGE)
    raw = _skin(cv2.cvtColor(ims.astype(np.uint8), cv2.COLOR_BGR2HSV))
    skin = int((_skin(cv2.cvtColor(imn, cv2.COLOR_BGR2HSV)) & raw & changed).sum())  # skin before AND after the colour correction
    skin_raw = int(raw.sum())
    return {"diff": round(d, 1), "skin": skin, "clear": d <= P["DIFF_MAX"] and skin <= P["SKIN_MAX"],
            "diff_raw": round(diff_raw, 1), "skin_raw": skin_raw}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image"); ap.add_argument("--save")
    ap.add_argument("--save-dir", help="save the judged frame as DIR/ws_<pose>_<HHMMSS>.jpg")
    ap.add_argument("--pose", "--ref-pose", dest="pose", default=None,
                    help="taught pose the arm stands at (home, hover, approach1, grasp1, pull_out, lift_up, ...): its reference is used")
    ap.add_argument("--write-ref", action="store_true", help="sim only: a fresh cam1 frame becomes refs/cam1_clear_sim[_<pose>].jpg")
    ap.add_argument("--capture-refs", action="store_true", help="cell, with --write-ref: the NEW cam1 mount's first run (rounds.py --capture-refs, a "
                    "person at the pedal): any pose including home; an existing reference is archived to refs/oldmount/ first")
    backend.add_cli(ap)
    a = ap.parse_args()
    global REF
    backend.apply_cli(a)
    if a.write_ref:
        if not backend.is_sim() and a.capture_refs:   # the new-mount bootstrap (coordinator 2026-12-13): explicit flag only
            import shutil
            import stream_fresh
            data, meta = stream_fresh.fresh_jpeg("cam1")
            out = backend.ref_image("cam1_clear") if not a.pose or a.pose == HOME else REFS / f"cam1_clear_cell_{POSE_ALIAS.get(a.pose, a.pose)}.jpg"
            if out.is_file():
                (REFS / "oldmount").mkdir(exist_ok=True)
                shutil.copy2(out, REFS / "oldmount" / f"{out.stem}_{time.strftime('%Y%m%d-%H%M%S')}{out.suffix}")
            out.write_bytes(data)
            print(f"wrote {out} ({meta}; --capture-refs: the new mount's reference, the work area must be free in this frame)"); return 0
        if not backend.is_sim():
            if a.pose not in PORT_POSES:  # cell: only the port poses, never home or the round's poses (measured references)
                print(f"REFUSED: --write-ref on the cell only with --pose in {', '.join(PORT_POSES)} (or --capture-refs)"); return 2
            import stream_fresh
            data, meta = stream_fresh.fresh_jpeg("cam1")
            out = REFS / f"cam1_clear_cell_{a.pose}.jpg"
            out.write_bytes(data)
            print(f"wrote {out} ({meta}): the work area must be free of people and foreign objects in this frame"); return 0
        import stream_fresh
        data, meta = stream_fresh.fresh_jpeg("cam1")
        out = backend.ref_image("cam1_clear") if not a.pose or a.pose == HOME else REFS / f"cam1_clear_sim_{POSE_ALIAS.get(a.pose, a.pose)}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(data)
        print(f"wrote {out} ({meta})"); return 0
    REF, ref_pose, fallback = ref_for_pose(a.pose)
    if fallback:
        print(f"WARNING: fallback home ref: no reference for pose {a.pose} (backend {backend.name()}), using {REF.name}", file=sys.stderr)
    if not REF.is_file():  # fail closed: no reference of this backend, no clear verdict
        print(f"NO REFERENCE for backend {backend.name()}: {REF}"); return 3
    data = None
    if a.image:
        img = cv2.imread(a.image); meta = {}
    else:
        import stream_fresh
        try:
            data, meta = stream_fresh.fresh_jpeg("cam1")
        except Exception as e:  # noqa: BLE001
            print(f"NO FRESH FRAME: {e}"); return 3
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    saved = None
    if a.save or a.save_dir:
        saved = pathlib.Path(a.save) if a.save else pathlib.Path(a.save_dir) / f"ws_{a.pose or HOME}_{time.strftime('%H%M%S')}.jpg"
        saved.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:
            saved.write_bytes(data)
        else:
            cv2.imwrite(str(saved), img)
    m = measure(img, cv2.imread(str(REF))); m.update(meta)
    m.update(backend=backend.name(), pose=a.pose or HOME, ref=REF.name, ref_fallback=fallback)
    if saved:
        m["saved"] = str(saved)
    print(("CLEAR " if m["clear"] else "NOT CLEAR: person or object in the work area ") + str(m))
    return 0 if m["clear"] else 2


if __name__ == "__main__":
    sys.exit(main())
