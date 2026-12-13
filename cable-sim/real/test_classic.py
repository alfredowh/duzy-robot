"""Offline closed-loop test of the classical wrist servo on the rendered stand-in (sim_cell.py).

Teaches at the entry -> lift pose like teach_classic.py, then aligns from random start poses, with
and without a grasp error. Reports the true tip error from the simulation. Sends nothing to a cell.

  python cable-sim/real/test_classic.py --plug SC --trials 10
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from classic_servo import ClassicModel, save, teach  # noqa: E402
from gripper_frames import CONTROLLER_FROM_REPAIRED_TCP, REPAIRED_TCP_FROM_CONTROLLER  # noqa: E402
from real_common import apply_relative, load_grip, matrix_to_pose, pose_to_matrix  # noqa: E402
from sim_cell import SimCell  # noqa: E402
from teach_classic import lift_pose, probe_offsets  # noqa: E402


def tcp(cell):
    return pose_to_matrix(cell.state()["tcp_pose"]) @ CONTROLLER_FROM_REPAIRED_TCP


def move(cell, m):
    cell.move_l(matrix_to_pose(m @ REPAIRED_TCP_FROM_CONTROLLER))


def frame(cell):
    return cell.image_array("cam2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plug", choices=("SFP", "SC"), required=True)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--lift-axis", choices=("base", "plug"), default="plug")
    p.add_argument("--no-tilt", action="store_true", help="solve rx, ry from the image, not the robot pose")
    p.add_argument("--tilt", type=float, default=1.0, help="max start tilt rx, ry (deg)")
    p.add_argument("--plug-box", type=int, nargs=4)
    p.add_argument("--ridge", type=float)
    p.add_argument("--gain", type=float, default=0.5)
    p.add_argument("--tol-z", type=float, default=0.6)
    p.add_argument("--patches", type=int, default=12)
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--tol-deg", type=float, default=0.6)
    p.add_argument("--out", type=Path, default=HERE / "runs" / "test_classic")
    p.add_argument("--grasp-error", type=float, nargs=6, default=[0.4, -0.3, 0.3, 1.0, -1.0, 1.5],
                   help="plug-in-hand error for the second half of the trials (mm, deg)")
    a = p.parse_args()
    grip = load_grip(a.plug)
    out = a.out / a.plug
    import io, contextlib
    quiet = contextlib.redirect_stdout(io.StringIO())

    # ---- teach with the nominal grasp
    with quiet:
        cell = SimCell(a.plug, mode="entry")
    entry = tcp(cell)
    A = lift_pose(entry, grip, 18.0, a.lift_axis)
    with quiet:
        move(cell, A)
    print("taught pose A, true tip:", np.round(cell.truth()[0], 3), flush=True)
    ref = frame(cell)
    probes = []
    for q in probe_offsets():
        with quiet:
            move(cell, apply_relative(A, grip, q))
        probes.append((q, frame(cell)))
    data, ref_bgr, hand = teach(ref, probes, grasp_gain=None, plug_box=a.plug_box, n_patches=a.patches, size=a.size, axis_A=(A @ np.linalg.inv(grip))[:3, 2])
    save(out, data, ref_bgr, hand)

    # ---- grasp gain: plug patch shift for a known grasp change, at A
    model = ClassicModel(out, grasp_gain=1.0, use_grasp=True)
    gains = []
    for g in ([1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]):
        with quiet:
            c = SimCell(a.plug, mode="entry", grasp=g)
            # Same TCP as A: the plug is displaced by g in the hand.
            c.T = A.copy()
        model(frame(c))
        gains.append(model.last["grasp_mm"][g.index(1)])
    print(f"grasp patch: measured {np.round(gains, 3)} mm for 1 mm grasp change", flush=True)
    data["grasp_gain"] = float(1 / np.mean(gains)) if min(gains) > 0.2 else None
    save(out, data, ref_bgr, hand)
    print("grasp gain:", data["grasp_gain"], flush=True)

    # ---- closed loop
    rng = np.random.default_rng(a.seed)
    rows = []
    for t in range(a.trials):
        start = [*rng.uniform(-2.5, 2.5, 2), rng.uniform(13, 17), *rng.uniform(-a.tilt, a.tilt, 2), rng.uniform(-3, 3)]
        grasp = a.grasp_error if t >= a.trials // 2 else None
        for use_grasp in ((False, True) if grasp and data["grasp_gain"] else (False,)):
            with quiet:
                c = SimCell(a.plug, start=start, grasp=grasp)
            model = ClassicModel(out, use_grasp=use_grasp, use_tilt=not a.no_tilt, ridge=a.ridge)
            t0 = time.time()
            status = "not converged"
            for i in range(12):
                try:
                    model.hint = (tcp(c), grip)
                    act = model(frame(c))
                except RuntimeError as e:
                    status = f"error: {e}"
                    break
                d, r = np.linalg.norm(act[:3]), np.linalg.norm(act[3:])
                if (np.linalg.norm(act[:2]) < 0.2 and abs(act[2]) < a.tol_z and np.linalg.norm(act[3:5]) < 0.15
                        and abs(act[5]) < a.tol_deg):
                    status = f"converged in {i} steps"
                    break
                gain = min(a.gain, 3 / max(d, 1e-6), 2 / max(r, 1e-6))
                with quiet:
                    move(c, apply_relative(tcp(c), grip, act, gain))
            xyz, tilt = c.truth()
            row = dict(trial=t, start=np.round(start, 2).tolist(), grasp=grasp, use_grasp=use_grasp,
                       status=status, lateral_mm=round(float(np.hypot(*xyz[:2])), 3),
                       x=round(float(xyz[0]), 3), y=round(float(xyz[1]), 3), height=round(float(xyz[2]), 2),
                       tilt_deg=round(float(tilt), 2), s_per_step=round((time.time() - t0) / (i + 1), 2))
            rows.append(row)
            print(json.dumps(row), flush=True)
    (out / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for label, sel in (("nominal grasp", [r for r in rows if not r["grasp"]]),
                       ("grasp error, compensated", [r for r in rows if r["grasp"] and r["use_grasp"]]),
                       ("grasp error, not compensated", [r for r in rows if r["grasp"] and not r["use_grasp"]])):
        if sel:
            lat = np.array([r["lateral_mm"] for r in sel])
            print(f"{a.plug} {label}: {len(sel)} trials, lateral median {np.median(lat):.3f} mm, "
                  f"max {lat.max():.3f} mm, below 0.5 mm: {(lat < 0.5).sum()}/{len(sel)}")


if __name__ == "__main__":
    main()
