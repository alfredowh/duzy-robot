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
"""Measure the static bias of a wrist model on the real cell, with known ground truth. No insertion.

Capture procedure (GUI):
  1. At start the jaws open to --open-width (2 cm) and free drive turns on.
  2. Put the connector between the jaws. Click "Close jaws".
  3. Guide the connector by hand into the entry of its port, about --entry-mm deep (default 3 mm),
     so that the socket walls align it. Do not push it to the latch. Release the arm.
  4. Click "Record entry". Free drive turns off and the TCP pose is recorded.
  5. Click "Lift to 15 mm". The arm moves straight up (+Z of the robot base, the socket axis) by
     entry + 15 mm. This pose A is the aligned reference: there the correct action is zero.
  6. Click "Run sweep". The arm visits known offsets around A (+-0.25, +-0.5, +-1 mm along the
     model's X and Y, and optional rotations) and takes --frames images at each.
  7. Optional: put a dark object, a cable or your hand near the board edges in the view, then click
     "Distractor capture". Remove it and click "Clean capture". The difference shows how much the
     background moves the prediction (the simulation bias came from a dark strip at the board edge).
  8. Click "Evaluate" (also done after the sweep). Results: summary.json, rows.csv, plot.png.

The ground truth needs no grasp model: for any measured TCP the true action is inv(V) @ V_A with
V = TCP @ inv(grip), at unchanged tip height. The only assumption is that the socket walls
centred the connector at the entry, so the accuracy of A is limited by the entry clearance.

Offline evaluation of a saved run, optionally with other weights:
  python cable-sim/real/bias_check.py --evaluate cable-sim/real/runs/bias_SC_... [--weights DIR]
"""
import csv
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from real_common import (DEFAULT_WEIGHTS, Gui, Live, Model, action_of, add_cell_args, apply_relative,
                         connect, fmt, hint, load_grip, make_model, matrix_to_pose, out_dir, parser,
                         pose_to_matrix, predict)

AXES = ["x", "y", "z", "rx", "ry", "rz"]


def default_offsets(rot_deg):
    zero = [0.0] * 6
    rows = [("zero", zero)]
    for axis in (0, 1):
        for mag in (0.25, 0.5, 1.0):
            for sign in (1, -1):
                d = [0.0] * 6
                d[axis] = sign * mag
                rows.append((f"{AXES[axis]}{sign * mag:+g}", d))
        rows.append(("zero", zero))
    if rot_deg:
        for axis in (3, 4, 5):
            for sign in (1, -1):
                d = [0.0] * 6
                d[axis] = sign * rot_deg
                rows.append((f"{AXES[axis]}{sign * rot_deg:+g}", d))
        rows.append(("zero", zero))
    return rows


def true_action_level(tcp, aligned, grip):
    """True action toward A at unchanged tip height (the label convention), sockets along base +Z."""
    v, va = tcp @ np.linalg.inv(grip), aligned @ np.linalg.inv(grip)
    va = va.copy()
    va[2, 3] = v[2, 3]  # keep the current tip height: the label does not command depth
    return action_of(np.linalg.inv(v) @ va)


# ----------------------------------------------------------------------------- evaluation
def evaluate(folder, weights=None, plug=None, device="auto"):
    folder = Path(folder)
    rows = list(csv.DictReader((folder / "rows.csv").open()))
    if not rows:
        raise SystemExit("No rows recorded")
    meta = json.loads((folder / "meta.json").read_text())
    plug = plug or meta["plug"]
    if weights:  # re-predict the saved frames with other weights
        model = Model(plug, weights, device)
        for r in rows:
            preds = np.array([model(cv2.imread(str(folder / f))) for f in r["frames"].split(";")])
            for k, a in enumerate(AXES):
                r[f"pred_{a}"] = preds.mean(0)[k]
                r[f"std_{a}"] = preds.std(0)[k]
    get = lambda r, p: np.array([float(r[f"{p}_{a}"]) for a in AXES])
    sweep = [r for r in rows if r["tag"] == "sweep"]
    S = {"folder": str(folder), "plug": plug, "weights": str(weights or meta["weights"]), "n_rows": len(rows)}
    zero = [r for r in sweep if r["name"] == "zero"]
    if zero:
        P = np.array([get(r, "pred") for r in zero])
        T = np.array([get(r, "true") for r in zero])
        S["aligned_prediction_mean"] = P.mean(0).round(4).tolist()
        S["aligned_prediction_std"] = P.std(0).round(4).tolist()
        S["aligned_true_mean"] = T.mean(0).round(4).tolist()
        S["aligned_error_mm"] = (P - T).mean(0)[:3].round(4).tolist()
    fits = {}
    for k, a in enumerate(AXES[:2]):
        rs = [r for r in sweep if r["name"] == "zero" or r["name"].startswith(a + "+") or r["name"].startswith(a + "-")]
        if len(rs) < 3:
            continue
        t = np.array([float(r[f"true_{a}"]) for r in rs])
        p = np.array([float(r[f"pred_{a}"]) for r in rs])
        other = AXES[1 - k]
        q = np.array([float(r[f"pred_{other}"]) for r in rs])
        slope, intercept = np.polyfit(t, p, 1)
        # The servo stops where the prediction is zero: the true action left there is -b/s.
        fits[a] = dict(slope=round(slope, 4), intercept_mm=round(intercept, 4),
                       residual_after_servo_mm=round(-intercept / slope, 4) if abs(slope) > 1e-3 else None,
                       crosstalk_slope=round(np.polyfit(t, q, 1)[0], 4),
                       rms_error_mm=round(float(np.sqrt(np.mean((p - t) ** 2))), 4))
    S["fits"] = fits
    rot = [r for r in sweep if r["name"][:2] in ("rx", "ry", "rz")]
    if rot:
        S["rotation_rows"] = [dict(name=r["name"], true=get(r, "true").round(3).tolist(),
                                   pred=get(r, "pred").round(3).tolist()) for r in rot]
    clean = [get(r, "pred") for r in rows if r["tag"] == "clean"]
    dist = [get(r, "pred") for r in rows if r["tag"] == "distractor"]
    if clean and dist:
        S["distractor_shift"] = (np.mean(dist, 0) - np.mean(clean, 0)).round(4).tolist()
    # Guidance thresholds: the alignment tolerance is 0.2 mm.
    verdict = []
    for a, f in fits.items():
        res = f["residual_after_servo_mm"]
        if res is None or abs(res) > 0.2:
            verdict.append(f"{a}: expected residual after servo {res} mm (> 0.2 mm)")
        if not 0.7 <= f["slope"] <= 1.3:
            verdict.append(f"{a}: slope {f['slope']} outside 0.7-1.3 (model does not track motion)")
        if abs(f["crosstalk_slope"]) > 0.3:
            verdict.append(f"{a}: cross-talk {f['crosstalk_slope']}")
    if "distractor_shift" in S and np.linalg.norm(S["distractor_shift"][:2]) > 0.15:
        verdict.append(f"distractor moves the prediction by {S['distractor_shift'][:2]} mm")
    S["verdict"] = "PASS" if fits and not verdict else ("WARN: " + "; ".join(verdict) if verdict else "INCOMPLETE")
    tag = "" if not weights else "_" + Path(weights).name
    (folder / f"summary{tag}.json").write_text(json.dumps(S, indent=2))
    plot(folder, sweep, get, tag)
    return S


def plot(folder, sweep, get, tag):
    """Predicted against true action along X and Y, drawn with OpenCV (no matplotlib needed)."""
    size, pad, lim = 360, 40, 1.5
    img = np.full((size + 2 * pad, 2 * size + 3 * pad, 3), 255, np.uint8)
    for k, a in enumerate(("x", "y")):
        ox = pad + k * (size + pad)
        to = lambda u, v: (int(ox + (u + lim) / (2 * lim) * size), int(pad + (lim - v) / (2 * lim) * size))
        cv2.rectangle(img, to(-lim, lim), to(lim, -lim), (0, 0, 0), 1)
        cv2.line(img, to(-lim, -lim), to(lim, lim), (180, 180, 180), 1)
        cv2.line(img, to(-lim, 0), to(lim, 0), (220, 220, 220), 1)
        cv2.line(img, to(0, -lim), to(0, lim), (220, 220, 220), 1)
        for r in sweep:
            t, p = get(r, "true"), get(r, "pred")
            k2 = AXES.index(a)
            cv2.circle(img, to(np.clip(t[k2], -lim, lim), np.clip(p[k2], -lim, lim)), 4, (200, 80, 0), -1)
        cv2.putText(img, f"{a}: predicted vs true action (mm)", (ox, pad - 12), 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(folder / f"plot{tag}.png"), img)


def summary_text(S):
    lines = [f"verdict: {S['verdict']}"]
    if "aligned_prediction_mean" in S:
        lines.append("at A: prediction " + fmt(np.array(S["aligned_prediction_mean"])))
    for a, f in S.get("fits", {}).items():
        lines.append(f"{a}: slope {f['slope']}, intercept {f['intercept_mm']} mm, residual after servo "
                     f"{f['residual_after_servo_mm']} mm, cross-talk {f['crosstalk_slope']}, rms {f['rms_error_mm']} mm")
    if "distractor_shift" in S:
        lines.append("distractor shift: " + fmt(np.array(S["distractor_shift"])))
    return lines


# ----------------------------------------------------------------------------- capture
def main():
    if "--evaluate" in sys.argv:
        p = parser("Evaluate a saved bias_check run.")
        p.add_argument("--evaluate", type=Path, required=True)
        p.add_argument("--weights", type=Path)
        p.add_argument("--plug", choices=("SFP", "SC"))
        p.add_argument("--device", default="auto")
        a = p.parse_args()
        S = evaluate(a.evaluate, a.weights, a.plug, a.device)
        print("\n".join(summary_text(S)))
        print(json.dumps(S, indent=2))
        return

    p = parser(__doc__)
    add_cell_args(p)
    p.add_argument("--entry-mm", type=float, default=3.0, help="depth of the connector in the port entry")
    p.add_argument("--height-mm", type=float, default=15.0, help="height of pose A above the entry")
    p.add_argument("--rot-deg", type=float, default=1.0, help="rotation offsets in the sweep (0: none)")
    args = p.parse_args()
    args.sim_mode = "entry"

    out = out_dir(args, "bias")
    grip = load_grip(args.plug)
    model = make_model(args)
    (out / "meta.json").write_text(json.dumps(dict(vars(args), weights=str(args.weights), kind=model.kind,
                                                   grip=grip.tolist()), default=str, indent=2))
    cell = connect(args)
    live = Live(cell, args.camera)
    abort = threading.Event()

    def stop():
        abort.set()
        cell.stop()

    gui = Gui(f"bias check {args.plug} ({model.kind}, {model.device})", live, model, stop, args.script, args.headless, out / "gui.png")
    if hasattr(model, "overlay"):
        gui.overlay = model.overlay
    st = {"entry": None, "A": None, "n": 0}
    fields = (["i", "tag", "name"] + [f"cmd_{a}" for a in AXES] + [f"true_{a}" for a in AXES]
              + [f"pred_{a}" for a in AXES] + [f"std_{a}" for a in AXES] + ["tcp_pose", "frames", "time"])
    new = not (out / "rows.csv").exists()
    csv_file = (out / "rows.csv").open("a", newline="")
    writer = csv.DictWriter(csv_file, fields)
    if new:
        writer.writeheader()

    def freedrive(on):
        gui.log(str(cell.freedrive(on)))
        time.sleep(0.3)

    def is_free():
        return (live.state or {}).get("mode") == "freedrive"

    def mean_tcp(n=5):
        ps = []
        for _ in range(n):
            ps.append(live.tcp())
            time.sleep(0.05)
        m = ps[-1].copy()
        m[:3, 3] = np.mean([q[:3, 3] for q in ps], 0)
        return m

    def capture(tag, name, cmd):
        t = time.monotonic()
        time.sleep(args.settle)
        tcp = mean_tcp()
        frames = live.fresh_frames(args.frames, after=t + args.settle)
        hint(model, tcp, grip)
        mean, preds = predict(model, frames)
        true = true_action_level(tcp, st["A"], grip) if st["A"] is not None else np.full(6, np.nan)
        i = st["n"]
        st["n"] += 1
        names = []
        for j, f in enumerate(frames):
            names.append(f"{i:03d}_{tag}_{name}_{j}.png")
            cv2.imwrite(str(out / names[-1]), f)
        row = dict(i=i, tag=tag, name=name, tcp_pose=json.dumps(matrix_to_pose(tcp)), frames=";".join(names),
                   time=time.time())
        for k, a in enumerate(AXES):
            row.update({f"cmd_{a}": cmd[k], f"true_{a}": true[k], f"pred_{a}": mean[k], f"std_{a}": preds.std(0)[k]})
        writer.writerow(row)
        csv_file.flush()
        gui.log(f"{tag} {name}: true {fmt(true)}")
        gui.log(f"{' ' * len(tag)} {' ' * len(name)}  pred {fmt(mean)}")
        return mean, true

    def prepare():
        gui.log(f"jaws: {cell.gripper_move(args.open_width, args.force)}")
        freedrive(True)
        gui.status = "Put the connector between the jaws, then 'Close jaws'."

    def close_jaws():
        r = cell.gripper_move(0.0, args.force)
        gui.log(f"jaws closed: {r}")
        gui.status = f"Guide the connector {args.entry_mm:g} mm into the port entry (not latched), then 'Record entry'."

    def open_jaws():
        gui.log(f"jaws: {cell.gripper_move(args.open_width, args.force)}")

    def record_entry():
        if is_free():
            freedrive(False)
        time.sleep(0.5)
        st["entry"] = mean_tcp(10)
        st["A"] = None
        (out / "entry.json").write_text(json.dumps(matrix_to_pose(st["entry"])))
        gui.status = "Entry recorded. Click 'Lift to 15 mm'."
        gui.log(f"entry TCP {np.round(st['entry'][:3, 3] * 1000, 2)} mm")

    def lift():
        if st["entry"] is None:
            raise RuntimeError("record the entry first")
        if is_free():
            freedrive(False)
        A = st["entry"].copy()
        A[2, 3] += (args.entry_mm + args.height_mm) / 1000  # straight up along base +Z (socket axis)
        live.move_tcp(A, speed=min(args.speed, 0.003))
        st["A"] = A
        (out / "A.json").write_text(json.dumps(matrix_to_pose(A)))
        capture("sweep", "zero", [0.0] * 6)
        gui.status = "At A. Click 'Run sweep' (or captures)."

    def go_A():
        if st["A"] is None:
            raise RuntimeError("no pose A yet")
        if is_free():
            freedrive(False)
        live.move_tcp(st["A"], speed=args.speed)

    def sweep():
        abort.clear()
        go_A()
        for name, d in default_offsets(args.rot_deg):
            if abort.is_set():
                raise RuntimeError("stopped")
            live.move_tcp(apply_relative(st["A"], grip, d), speed=args.speed)
            capture("sweep", name, d)
        go_A()
        do_eval()

    def tagged(tag):
        def f():
            go_A()
            capture(tag, "zero", [0.0] * 6)
        return f

    def do_eval():
        csv_file.flush()
        S = evaluate(out)
        for line in summary_text(S):
            gui.log(line)
        gui.status = S["verdict"][:140]

    gui.add("c", "Close jaws", close_jaws)
    gui.add("o", "Open jaws (drops part)", open_jaws, confirm=True)
    gui.add("f", "Free drive on", lambda: freedrive(True))
    gui.add("e", "Record entry", record_entry)
    gui.add("l", "Lift to 15 mm", lift, enabled=lambda: st["entry"] is not None)
    gui.add("w", "Run sweep", sweep, enabled=lambda: st["A"] is not None)
    gui.add("d", "Distractor capture", tagged("distractor"), enabled=lambda: st["A"] is not None)
    gui.add("k", "Clean capture", tagged("clean"), enabled=lambda: st["A"] is not None)
    gui.add("g", "Go to A", go_A, enabled=lambda: st["A"] is not None)
    gui.add("v", "Evaluate", do_eval)
    gui.log(f"output: {out}")
    gui.run_action("prepare", prepare)
    try:
        gui.loop()
    finally:
        csv_file.close()
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
