#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "cell-api[images] @ git+https://github.com/corentinplumet/cell-api@v0.4.0",  # the release the cells run
#     "numpy",
#     "opencv-python",
# ]
# ///
"""Teach the classical wrist servo on the real cell: one reference per plug. No training.

Procedure (GUI):
  1. At start the jaws open to --open-width (2 cm) and free drive turns on.
  2. Put the connector between the jaws. Click "Close jaws".
  3. Guide the connector by hand into the entry of its port, about --entry-mm deep (default 3 mm),
     so that the socket walls align it. Do not push it to the latch. Release the arm.
  4. Click "Record entry". Free drive turns off.
  5. Click "Lift to 15 mm". The arm moves straight up (base +Z) to the aligned pose A.
  6. Click "Teach". The arm makes small moves around A (+-1 mm in x, y, z, +-1 deg in rx, ry and +-2 deg in rz) and
     records images. The tool fits the reference and saves it in the output folder:
     classic.json, reference.png, reference_patches.png (green: port patches, magenta: plug patch,
     red: pixels that move with the hand).
  7. Click "Verify". The arm visits random offsets around A and compares the classical estimate with
     the known true action. Then use the folder with align.py --classic DIR.

Do this once per plug. The reference does not depend on the board position, because the camera
moves with the hand. Teach again after a change to the camera mount, the jaws or the light.
"""
import json
import threading
import time

import cv2
import numpy as np

from classic_servo import ClassicModel, DEFAULT_ROI, save, teach
from real_common import (Live, action_of, add_cell_args, apply_relative, connect, fmt, load_grip,
                         matrix_to_pose, out_dir, parser, Gui)


def probe_offsets(mm=1.0, deg=2.0):
    rows = []
    for k, mag in ((0, mm), (1, mm), (2, mm), (3, deg / 2), (4, deg / 2), (5, deg)):
        for s in (1, -1):
            q = np.zeros(6)
            q[k] = s * mag
            rows.append(q)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):  # diagonals check linearity and cross-talk
        rows.append(np.array([sx * mm, sy * mm, 0, 0, 0, 0]))
    return rows


def lift_pose(entry, grip, mm, axis="base"):
    """Pose A: up from the entry by mm along base +Z, or along the plug axis (+Z of V)."""
    if axis == "plug":
        return apply_relative(entry, grip, [0, 0, mm, 0, 0, 0])
    A = entry.copy()
    A[2, 3] += mm / 1000
    return A


class _Box:
    """Stand-in model for the GUI before a reference exists."""
    kind, device = "classic", "cpu"

    def __init__(self, roi):
        self.crop = roi


def main():
    p = parser(__doc__)
    add_cell_args(p)
    p.add_argument("--entry-mm", type=float, default=3.0)
    p.add_argument("--height-mm", type=float, default=15.0)
    p.add_argument("--roi", type=int, nargs=4, default=DEFAULT_ROI, help="x y w h in the 1024 x 768 frame")
    p.add_argument("--plug-box", type=int, nargs=4, help="x y w h of the plug tip (default: automatic)")
    p.add_argument("--lift-axis", choices=("base", "plug"), default="base",
                   help="lift from the entry along base +Z (sockets vertical) or the plug axis")
    p.add_argument("--probe-mm", type=float, default=1.0)
    p.add_argument("--probe-deg", type=float, default=2.0)
    p.add_argument("--grasp-gain", type=float, default=0.8,
                   help="plug tip shift in mm per mm of plug patch motion, relative to the port (sim: see test_classic.py)")
    args = p.parse_args()
    args.sim_mode = "entry"
    out = out_dir(args, "teach")
    (out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    grip = load_grip(args.plug)
    cell = connect(args)
    live = Live(cell, args.camera)
    abort = threading.Event()

    def stop():
        abort.set()
        cell.stop()

    holder = {"model": _Box(tuple(args.roi))}
    gui = Gui(f"teach classic {args.plug}", live, holder["model"], stop, args.script, args.headless, out / "gui.png")
    st = {"entry": None, "A": None}

    def is_free():
        return (live.state or {}).get("mode") == "freedrive"

    def freedrive(on):
        gui.log(str(cell.freedrive(on)))
        time.sleep(0.3)

    def mean_tcp(n=5):
        ps = []
        for _ in range(n):
            ps.append(live.tcp())
            time.sleep(0.05)
        m = ps[-1].copy()
        m[:3, 3] = np.mean([q[:3, 3] for q in ps], 0)
        return m

    def grab():
        """Mean of --frames fresh frames, to reduce noise."""
        t = time.monotonic()
        time.sleep(args.settle)
        frames = live.fresh_frames(args.frames, after=t + args.settle)
        return np.mean(frames, 0).round().astype(np.uint8), mean_tcp()

    def prepare():
        gui.log(f"jaws: {cell.gripper_move(args.open_width, args.force)}")
        freedrive(True)
        gui.status = "Put the connector between the jaws, then 'Close jaws'."

    def close_jaws():
        gui.log(f"jaws closed: {cell.gripper_move(0.0, args.force)}")
        gui.status = f"Guide the connector {args.entry_mm:g} mm into the port entry, then 'Record entry'."

    def record_entry():
        if is_free():
            freedrive(False)
        time.sleep(0.5)
        st["entry"] = mean_tcp(10)
        gui.status = "Entry recorded. Click 'Lift to 15 mm'."

    def lift():
        if is_free():
            freedrive(False)
        A = lift_pose(st["entry"], grip, args.entry_mm + args.height_mm, args.lift_axis)
        live.move_tcp(A, speed=min(args.speed, 0.003))
        st["A"] = A
        (out / "A.json").write_text(json.dumps(matrix_to_pose(A)))
        gui.status = "At A. Click 'Teach'."

    def do_teach():
        abort.clear()
        A = st["A"]
        live.move_tcp(A, speed=args.speed)
        ref, _ = grab()
        probes = []
        for q in probe_offsets(args.probe_mm, args.probe_deg):
            if abort.is_set():
                raise RuntimeError("stopped")
            live.move_tcp(apply_relative(A, grip, q), speed=args.speed)
            img, _ = grab()
            probes.append((q, img))
            cv2.imwrite(str(out / f"probe_{len(probes):02d}.png"), img)
            gui.log(f"probe {fmt(q)}")
        live.move_tcp(A, speed=args.speed)
        data, ref_bgr, hand = teach(ref, probes, roi=args.roi, plug_box=args.plug_box,
                                    grasp_gain=args.grasp_gain,
                                    axis_A=(A @ np.linalg.inv(grip))[:3, 2], log=gui.log)
        save(out, data, ref_bgr, hand)
        model = ClassicModel(out)
        holder["model"] = model
        gui.model = model
        gui.overlay = model.overlay
        gui.status = f"Reference saved in {out}. Click 'Verify'."
        gui.log(gui.status)

    def verify():
        abort.clear()
        model, A = holder["model"], st["A"]
        if not isinstance(model, ClassicModel):
            raise RuntimeError("teach first")
        rng = np.random.default_rng()
        errs = []
        rows = open(out / "verify.jsonl", "a")
        for i in range(6):
            if abort.is_set():
                raise RuntimeError("stopped")
            q = np.r_[rng.uniform(-2, 2, 2), rng.uniform(-1.5, 1.5), 0, 0, rng.uniform(-2, 2)]
            live.move_tcp(apply_relative(A, grip, q), speed=args.speed)
            img, tcp = grab()
            model.hint = (tcp, grip)
            pred = model(img)
            true = action_of(np.linalg.inv(tcp @ np.linalg.inv(grip)) @ A @ np.linalg.inv(grip))
            e = pred - true
            errs.append(e)
            rows.write(json.dumps(dict(cmd=q.tolist(), true=true.tolist(), pred=pred.tolist())) + "\n")
            cv2.imwrite(str(out / f"verify_{i}.png"), img)
            gui.log(f"true {fmt(true)}")
            gui.log(f"err  {fmt(e)}")
        rows.close()
        live.move_tcp(A, speed=args.speed)
        E = np.array(errs)
        gui.status = (f"verify: lateral error rms {np.sqrt(np.mean(np.sum(E[:, :2] ** 2, 1))):.3f} mm, "
                      f"z rms {np.sqrt(np.mean(E[:, 2] ** 2)):.3f} mm, rz rms {np.sqrt(np.mean(E[:, 5] ** 2)):.2f} deg")
        gui.log(gui.status)

    gui.add("c", "Close jaws", close_jaws)
    gui.add("o", "Open jaws (drops part)", lambda: gui.log(str(cell.gripper_move(args.open_width, args.force))), confirm=True)
    gui.add("f", "Free drive on", lambda: freedrive(True))
    gui.add("e", "Record entry", record_entry)
    gui.add("l", "Lift to 15 mm", lift, enabled=lambda: st["entry"] is not None)
    gui.add("t", "Teach", do_teach, enabled=lambda: st["A"] is not None)
    gui.add("v", "Verify", verify, enabled=lambda: isinstance(holder["model"], ClassicModel))
    gui.log(f"output: {out}")
    gui.run_action("prepare", prepare)
    try:
        gui.loop()
    finally:
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
