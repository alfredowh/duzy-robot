#!/usr/bin/env python3
"""Retarget a taught program (replay.py format) to a moved task board (KIT-ADR-008, KIT-ADR-011 am. 2). Moves nothing.

    ~/venvs/sim/bin/python retarget_program.py programs/pullplace-reference --shift shift.json --out programs/pullplace-retargeted-<tag>
    ~/venvs/sim/bin/python retarget_program.py programs/pullplace-reference --dx-mm 20 --dy-mm -10 --dyaw-deg 3 --out ...

Every pose or sample whose anchor (from code/sim/world/trajectories/pullplace_ref.json) is fixed on the board (board, port_a,
sfp_grip_parked, any holder_* / port_*) is moved by the base-frame rigid shift D (about base z): tcp_new = D @ tcp_old, and its
joints by differential IK on the world model's FK, FK(q_new) = D @ FK(q_old), seeded at q_old (the FK's ~15 mm absolute error
cancels). Poses anchored to base (start, home, transit) keep their joints. The output folder is a program replay.py plays
(key_poses.json, trajectory.json, stages.json, README.md, retarget.json). Refuses (exit 3) when an IK residual is above 0.5 mm,
a joint leaves the UF850 limits, or a shifted pose's |J5| falls below 10 deg (wrist singularity) where the original was above.
"""
from __future__ import annotations

import argparse, json, math, pathlib, shutil, sys, time

import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "sim" / "world"))
import world as W  # noqa: E402

REF = ROOT / "code" / "sim" / "world" / "trajectories" / "pullplace_ref.json"
LIM = np.array([(-2 * math.pi, 2 * math.pi), (-2.3038, 2.3038), (-4.2237, 0.0611), (-2 * math.pi, 2 * math.pi), (-2.1642, 2.1642), (-2 * math.pi, 2 * math.pi)])


TRANSIT = {"pre_connector1", "lift_up", "align_j6"}   # free-space poses: orientation residual up to 3 deg; contact poses 1.5 deg


def on_board(anchor):
    return anchor is not None and anchor != "base"


def shift_matrix(dx, dy, dyaw_deg, pivot=(0.0, 0.0)):
    """Rotation dyaw about the vertical through pivot (base xy), then translation (dx, dy)."""
    c, s = math.cos(math.radians(dyaw_deg)), math.sin(math.radians(dyaw_deg))
    R = np.array([[c, -s], [s, c]]); p = np.array(pivot)
    D = np.eye(4); D[:2, :2] = R; D[:2, 3] = p - R @ p + [dx, dy]
    return D


def ik(w, T, seed, q_ref=None, reg=0.002):
    """Returns (q, position residual mm, orientation residual deg)."""
    """Pose IK with a small pull toward q_ref (the original joints): near J5 = 0 the wrist (J4, J6) is free and the
    pose alone would let the solution jump branches."""
    q_ref = seed if q_ref is None else q_ref
    wts = np.full(6, reg)
    if abs(math.degrees(q_ref[4])) < 10:   # near the wrist singularity: hold J4, accept a small orientation residual
        wts[3] = 0.05   # swept 2026-12-12: 20 mm or 2 deg shift -> dq <= 10 deg, orientation residual <= 0.72 deg
    def res(q):
        F = w.fk_tcp(q); Re = F[:3, :3].T @ T[:3, :3]
        return np.r_[(F[:3, 3] - T[:3, 3]) * 10, np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / 2, wts * (q - q_ref)]
    r = least_squares(res, seed, bounds=(LIM[:, 0], LIM[:, 1]), xtol=1e-12, ftol=1e-12)
    F = w.fk_tcp(r.x); Re = F[:3, :3].T @ T[:3, :3]
    rot = math.degrees(math.acos(np.clip((np.trace(Re) - 1) / 2, -1, 1)))
    return r.x, float(np.linalg.norm(F[:3, 3] - T[:3, 3]) * 1000), rot


def move_q(w, D, q_old, seed):
    target = D @ w.fk_tcp(q_old)
    return ik(w, target, seed, q_ref=q_old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program"); ap.add_argument("--out", required=True)
    ap.add_argument("--shift", help="board_shift.py JSON output (its D)")
    ap.add_argument("--dx-mm", type=float, default=0.0); ap.add_argument("--dy-mm", type=float, default=0.0); ap.add_argument("--dyaw-deg", type=float, default=0.0)
    a = ap.parse_args()
    src = (ROOT / a.program) if not pathlib.Path(a.program).is_absolute() else pathlib.Path(a.program)
    out = (ROOT / a.out) if not pathlib.Path(a.out).is_absolute() else pathlib.Path(a.out)
    w = W.World.load()
    ref = json.loads(REF.read_text())
    board = W.T_from_pose7(ref["anchors"]["board"]["T_base_anchor_pose7"])
    if a.shift:
        D = np.array(json.loads(pathlib.Path(a.shift).read_text())["D"]); how = f"board_shift {a.shift}"
    else:   # manual: rotate about the board centre
        D = shift_matrix(a.dx_mm / 1000, a.dy_mm / 1000, a.dyaw_deg, pivot=board[:2, 3]); how = f"manual dx {a.dx_mm} mm dy {a.dy_mm} mm dyaw {a.dyaw_deg} deg about the board centre"
    # anchors: key poses by sample_index, samples by nearest original time
    kp_anchor = {k["sample_index"]: k.get("anchor") for k in ref["key_poses"] if k.get("kind") == "pose"}
    t_ref = np.array([s["t_orig_s"] for s in ref["trajectory"]["samples"]]); a_ref = [s["anchor"] for s in ref["trajectory"]["samples"]]

    kp = json.loads((src / "key_poses.json").read_text()); tr = json.loads((src / "trajectory.json").read_text())
    problems, report = [], []
    for it in kp["items"]:
        if it["kind"] != "pose":
            continue
        anc = kp_anchor.get(it["sample_index"])
        if anc is None:   # fall back to the nearest trajectory anchor in time
            anc = a_ref[int(np.argmin(abs(t_ref - it["t_s"])))]
        it["anchor"] = anc
        if not on_board(anc):
            report.append(f"{it['name']:18s} {anc:16s} kept"); continue
        q_old = np.array(it["joints"]); q, err, rot = move_q(w, D, q_old, q_old)
        Tn = D @ W.T_from_pose7(it["tcp_pose"])
        j5o, j5n = math.degrees(q_old[4]), math.degrees(q[4])
        if err > 0.5 or rot > (3.0 if it["name"] in TRANSIT else 1.5):
            problems.append(f"{it['name']}: IK residual {err:.2f} mm {rot:.2f} deg")
        if abs(j5n) < 10 <= abs(j5o):
            problems.append(f"{it['name']}: J5 {j5n:.1f} deg (was {j5o:.1f})")
        dq = np.degrees(q - q_old)
        report.append(f"{it['name']:18s} {anc:16s} tcp {np.round(np.array(it['tcp_pose'][:3]) * 1000, 1).tolist()} -> {np.round(Tn[:3, 3] * 1000, 1).tolist()} mm, "
                      f"dq max {np.abs(dq).max():.2f} deg, ik {err:.3f} mm {rot:.2f} deg")
        it["joints_original"] = it["joints"]; it["tcp_pose_original"] = it["tcp_pose"]
        it["joints"] = q.tolist(); it["tcp_pose"] = W.pose7_from_T(Tn)
    t0 = time.time(); seed = None; n_sh = 0; worst = worst_rot = worst_dq = 0.0
    for s in tr["samples"]:
        anc = a_ref[int(np.argmin(abs(t_ref - s["t_s"])))]
        if not on_board(anc):
            seed = None; continue
        q_old = np.array(s["position"]); q, err, rot = move_q(w, D, q_old, q_old)
        worst = max(worst, err); worst_rot = max(worst_rot, rot); worst_dq = max(worst_dq, float(np.abs(np.degrees(q - q_old)).max())); n_sh += 1
        s["position_original"] = s["position"]; s["position"] = q.tolist()
        if s.get("tcp_pose"):
            s["tcp_pose"] = W.pose7_from_T(D @ W.T_from_pose7(s["tcp_pose"]))
    if worst > 0.5 or worst_rot > 3.0:
        problems.append(f"trajectory: worst IK residual {worst:.2f} mm {worst_rot:.2f} deg")
    print("\n".join(report)); print(f"trajectory: {n_sh}/{len(tr['samples'])} samples moved, worst IK {worst:.3f} mm {worst_rot:.2f} deg, worst joint change {worst_dq:.1f} deg, {time.time() - t0:.1f} s")
    if problems:
        print("REFUSED:\n  " + "\n  ".join(problems)); return 3
    out.mkdir(parents=True, exist_ok=False)
    for f in ("stages.json", "narration-BB.md"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    kp["note"] = (kp.get("note", "") + f" | retargeted {time.strftime('%Y-%m-%dT%H:%M:%S')}: {how}").strip(" |")
    (out / "key_poses.json").write_text(json.dumps(kp, indent=1)); (out / "trajectory.json").write_text(json.dumps(tr))
    yaw = math.degrees(math.atan2(D[1, 0], D[0, 0]))
    meta = dict(source=str(src.relative_to(ROOT)), D=D.tolist(), dyaw_deg=yaw, shift_how=how, anchors_moved=sorted({i.get("anchor") for i in kp["items"] if on_board(i.get("anchor"))}),
                written=time.strftime("%Y-%m-%dT%H:%M:%S"), report=report)
    (out / "retarget.json").write_text(json.dumps(meta, indent=1))
    (out / "README.md").write_text(f"# {out.name}\n\n`{meta['source']}` retargeted to a moved task board by `code/vision/retarget/retarget_program.py` "
                                   f"(KIT-ADR-008, KIT-ADR-011 am. 2).\n\nShift: {how}; translation {np.round(D[:2, 3] * 1000, 1).tolist()} mm, yaw {yaw:.2f} deg.\n"
                                   f"Poses anchored to the board moved, base-anchored poses kept. Play with `code/cell/tools/replay.py {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} --dry-run` first;"
                                   f" the fine alignment at the port stays with the cam2 servo (code/vision/servo).\n\n```\n" + "\n".join(report) + "\n```\n")
    print("wrote", out); return 0


if __name__ == "__main__":
    sys.exit(main())
