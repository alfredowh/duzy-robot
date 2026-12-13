#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "cell-api[images] @ git+https://github.com/corentinplumet/cell-api@v0.4.0",  # the release the cells run
#     "numpy",
#     "opencv-python",
#     "torch",
# ]
# ///
"""Wrist-camera alignment on the real cell. Alignment only: this tool never inserts.

Procedure:
  1. At start the jaws open to --open-width (2 cm) and free drive turns on.
  2. Put the connector between the jaws. Click "Close jaws".
  3. Guide the arm by hand until the connector is about 15 mm above its port, roughly on its axis
     (the model was trained at 12-18 mm, within a few mm and degrees). Keep the port in the
     orange box of the live view.
  4. Click "Predict" to see the correction without motion, "One step" to move once, or "Auto align"
     to repeat until the predicted correction is below the tolerance. Free drive turns off first.
  5. The arm then holds the aligned pose. "Free drive" gives the arm back to you.

STOP (button or space bar) stops the arm at any time. Keep a person at the emergency stop.
Each step is limited (--max-step-mm, --max-step-deg) and the total motion from the pose at the
first step is limited (--max-total-mm, --max-total-deg). Images, predictions and poses go to the
output folder.

Example:
  python cable-sim/real/align.py --plug SC      # ROBOT_IP and ROBOT_TOKEN come from .env
"""
import json
import threading
import time

import cv2
import numpy as np

from real_common import (Gui, Live, action_of, add_cell_args, apply_relative, connect, fmt, hint,
                         load_grip, make_model, matrix_to_pose, out_dir, parser, predict)


def main():
    p = parser(__doc__)
    add_cell_args(p)
    p.add_argument("--gain", type=float, default=None, help="default 0.8, or 0.5 with --classic")
    p.add_argument("--max-step-mm", type=float, default=3.0)
    p.add_argument("--max-step-deg", type=float, default=2.0)
    p.add_argument("--tol-mm", type=float, default=0.20)
    p.add_argument("--tol-deg", type=float, default=None, help="default 0.22, or 0.6 with --classic")
    p.add_argument("--max-iter", type=int, default=None, help="default 8, or 12 with --classic")
    p.add_argument("--max-total-mm", type=float, default=5.0)
    p.add_argument("--max-total-deg", type=float, default=4.0)
    p.add_argument("--translation-only", action="store_true", help="ignore the predicted rotation")
    args = p.parse_args()

    out = out_dir(args, "align")
    (out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    grip = load_grip(args.plug)
    model = make_model(args)
    # The classical servo measures rotation and height less precisely than lateral position, and
    # a gain of 0.8 can make it oscillate along the camera ray. It stops on lateral error.
    if args.tol_deg is None:
        args.tol_deg = 0.6 if args.classic else 0.22
    if args.gain is None:
        args.gain = 0.5 if args.classic else 0.8
    if args.max_iter is None:
        args.max_iter = 12 if args.classic else 8
    cell = connect(args)
    live = Live(cell, args.camera)
    abort = threading.Event()

    def stop():
        abort.set()
        cell.stop()

    gui = Gui(f"align {args.plug} ({model.kind}, {model.device})", live, model, stop, args.script, args.headless, out / "gui.png")
    if hasattr(model, "overlay"):
        gui.overlay = model.overlay
    log = open(out / "steps.jsonl", "a")
    session = {"start": None, "step": 0, "last": None}

    def freedrive_on():
        return (live.state or {}).get("mode") == "freedrive"

    def set_freedrive(on):
        gui.log(str(cell.freedrive(on)))
        time.sleep(0.3)

    def open_jaws():
        r = cell.gripper_move(args.open_width, args.force)
        gui.log(f"jaws open: {r}")

    def close_jaws():
        r = cell.gripper_move(0.0, args.force)
        gui.log(f"jaws closed: {r}")
        if isinstance(r, dict) and not r.get("holding", True):
            gui.log("WARNING: the gripper does not report a held part")

    def prepare():
        open_jaws()
        set_freedrive(True)
        gui.status = "Put the connector between the jaws, then 'Close jaws'."

    def observe():
        if freedrive_on():
            set_freedrive(False)
        t = time.monotonic()
        time.sleep(args.settle)
        tcp = live.tcp()
        frames = live.fresh_frames(args.frames, after=t + args.settle)
        hint(model, tcp, grip)
        mean, all_preds = predict(model, frames)
        if args.translation_only:
            mean[3:] = 0
        return tcp, frames, mean, all_preds

    def record(kind, tcp, frames, mean, all_preds, extra=None):
        i = session["step"]
        session["step"] += 1
        cv2.imwrite(str(out / f"{i:03d}_{kind}.png"), frames[0])
        row = dict(i=i, kind=kind, time=time.time(), tcp_pose=matrix_to_pose(tcp),
                   prediction=mean.tolist(), predictions=all_preds.tolist(), **(extra or {}))
        log.write(json.dumps(row) + "\n")
        log.flush()

    def check(a):
        d, r = np.linalg.norm(a[:3]), np.linalg.norm(a[3:])
        if not np.isfinite(a).all() or d > 12 or r > 10 or abs(a[2]) > 3:
            raise RuntimeError(f"prediction outside the training range: {fmt(a)}. "
                               "Move to about 15 mm above the port, on its axis.")
        return d, r

    def do_predict():
        tcp, frames, a, preds = observe()
        d, r = check(a)
        spread = preds.std(0)[:2].max() if len(preds) > 1 else 0
        record("predict", tcp, frames, a, preds)
        gui.status = f"prediction: {fmt(a)}  (|t| {d:.2f} mm, |r| {r:.2f} deg, frame spread {spread:.2f} mm)"
        gui.log(gui.status)

    def one_step():
        """Return True when the predicted correction is below tolerance."""
        if abort.is_set():
            raise RuntimeError("stopped")
        tcp, frames, a, preds = observe()
        d, r = check(a)
        if session["start"] is None:
            session["start"] = tcp
        if args.classic:
            # rx, ry come from the robot pose and are exact: hold them to 0.15 deg. rz comes from the image.
            done = (np.linalg.norm(a[:2]) < args.tol_mm and abs(a[2]) < 3 * args.tol_mm
                    and np.linalg.norm(a[3:5]) < 0.15 and abs(a[5]) < args.tol_deg)
        else:
            done = d < args.tol_mm and r < args.tol_deg
        if done:
            record("converged", tcp, frames, a, preds)
            gui.status = f"ALIGNED (prediction below tolerance): {fmt(a)}"
            gui.log(gui.status)
            return True
        gain = min(args.gain, args.max_step_mm / max(d, 1e-6), args.max_step_deg / max(r, 1e-6))
        target = apply_relative(tcp, grip, a, gain)
        # Total motion from the first observed pose, in the action frame.
        total = action_of(np.linalg.inv(session["start"] @ np.linalg.inv(grip)) @ target @ np.linalg.inv(grip))
        if np.linalg.norm(total[:3]) > args.max_total_mm or np.linalg.norm(total[3:]) > args.max_total_deg:
            raise RuntimeError(f"total correction limit: the next pose is {fmt(total)} from the start. "
                               "Re-position by hand and try again, or raise --max-total-*.")
        record("step", tcp, frames, a, preds, dict(gain=gain, target_pose=matrix_to_pose(target)))
        gui.log(f"step {session['step']}: {fmt(a)} gain {gain:.2f}")
        live.move_tcp(target, speed=args.speed)
        return False

    def do_step():
        abort.clear()
        one_step()

    def do_auto():
        abort.clear()
        for _ in range(args.max_iter):
            if one_step():
                return
        tcp, frames, a, preds = observe()
        record("final", tcp, frames, a, preds)
        gui.status = f"NOT converged after {args.max_iter} steps: {fmt(a)}"
        gui.log(gui.status)

    def do_reset():
        session["start"] = None
        gui.log("Motion limit reference cleared: the next step starts a new alignment.")

    def do_freedrive():
        set_freedrive(not freedrive_on())
        session["start"] = None

    gui.add("c", "Close jaws", close_jaws)
    gui.add("o", "Open jaws (drops part)", open_jaws, confirm=True)
    gui.add("f", "Free drive on/off", do_freedrive)
    gui.add("p", "Predict (no motion)", do_predict)
    gui.add("s", "One step", do_step)
    gui.add("a", "Auto align", do_auto)
    gui.add("n", "New alignment start", do_reset)
    gui.log(f"output: {out}")
    gui.run_action("prepare", prepare)
    try:
        gui.loop()
    finally:
        log.close()
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
