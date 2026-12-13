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

board_ref.json (KIT-ADR-012 am., team 2026-12-13): the output declares the board it is retargeted for, D applied to the source program's board
(its board_ref.json, or the OLD run-5 board when it has none), with the sha256 and last commit of cell04_world.yaml; the board-reference gate
(code/vision/board_ref.py) refuses any motion from a program whose board is more than 10 mm / 2 deg from the world board. --to-world takes D
from the source program's board to the world board of cell04_world.yaml (the station NOW). The check result is printed after writing.
"""
from __future__ import annotations

import argparse, json, math, pathlib, shutil, sys, time

import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "sim" / "world"))
import world as W  # noqa: E402
sys.path.insert(0, str(ROOT / "code" / "vision"))
import board_ref  # noqa: E402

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


def board_matrix(xy, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    B = np.eye(4); B[:2, :2] = [[c, -s], [s, c]]; B[:2, 3] = xy
    return B


def board_after(D, src_board):
    """(xy, yaw_deg) of the source program's board moved by D (the base-frame rigid shift about z)"""
    B = D @ board_matrix(src_board["xy"], src_board["yaw_deg"])
    return [float(B[0, 3]), float(B[1, 3])], math.degrees(math.atan2(B[1, 0], B[0, 0]))


def to_world_shift(src_board, world_board):
    """D that moves the source program's board onto the world board"""
    return board_matrix(world_board["xy"], world_board["yaw_deg"]) @ np.linalg.inv(board_matrix(src_board["xy"], src_board["yaw_deg"]))


def ik(w, T, seed, q_ref=None, reg=0.002, j4_hold=0.05):
    """Returns (q, position residual mm, orientation residual deg)."""
    """Pose IK with a small pull toward q_ref (the original joints): near J5 = 0 the wrist (J4, J6) is free and the
    pose alone would let the solution jump branches."""
    q_ref = seed if q_ref is None else q_ref
    wts = np.full(6, reg)
    if abs(math.degrees(q_ref[4])) < 10:   # near the wrist singularity: hold J4, accept a small orientation residual
        wts[3] = j4_hold   # swept 2026-12-12: 20 mm or 2 deg shift -> dq <= 10 deg, orientation residual <= 0.72 deg
    def res(q):
        F = w.fk_tcp(q); Re = F[:3, :3].T @ T[:3, :3]
        return np.r_[(F[:3, 3] - T[:3, 3]) * 10, np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / 2, wts * (q - q_ref)]
    r = least_squares(res, seed, bounds=(LIM[:, 0], LIM[:, 1]), xtol=1e-12, ftol=1e-12)
    F = w.fk_tcp(r.x); Re = F[:3, :3].T @ T[:3, :3]
    rot = math.degrees(math.acos(np.clip((np.trace(Re) - 1) / 2, -1, 1)))
    return r.x, float(np.linalg.norm(F[:3, 3] - T[:3, 3]) * 1000), rot


TRAJ_MAX_MM, TRAJ_MAX_DEG, TRAJ_MAX_STEP_DEG = 0.5, 3.0, 5.0
# --anchor-groups: the grasp-side poses follow the SFP holder, the insert-side poses the port (the put-back reuses the holder-group names)
HOLDER_GROUP = frozenset({"pre_connector1", "approach1", "grasp1", "pull_out", "lift_up"})
PORT_GROUP = frozenset({"align_j6", "lin_pre_insert", "lin_at_port2", "insert", "lin_insert_final", "lin_insert_deep", "lin_retreat_up", "lin_regrasp",
                        "lin_press_1", "lin_press_2", "lin_press_3", "lin_release", "lin_retreat_up2"})


def retarget_trajectory(w, D, samples, moved_flags, ik_fn=None):
    """dense samples (dicts with "position", optional "tcp_pose"), in place: FK(q_new) = D @ FK(q_old). Continuity: the first moved sample of a run
    is seeded at its old joints; every next one at the previous NEW solution plus the old step (the taught motion continued), so the solver
    cannot jump wrist branches sample to sample near J5 = 0; the small regularisation pull stays at the sample's taught joints (a pull at the
    continued guess let the free J4 / J6 split drift by hundreds of degrees over the wrist trade). A sample is bad when its IK residual exceeds TRAJ_MAX_MM / TRAJ_MAX_DEG
    or its step from the previous new sample exceeds TRAJ_MAX_STEP_DEG + the old step. -> stats with bad_spans [[t_first, t_last], ...]."""
    ik_fn = ik_fn or (lambda T, seed, ref: ik(w, T, seed, q_ref=ref))
    out = {"moved": 0, "worst_mm": 0.0, "worst_deg": 0.0, "worst_dq_deg": 0.0, "worst_step_deg": 0.0, "bad_spans": []}
    prev_old = prev_new = None
    span = None
    Ds = D if isinstance(D, (list, tuple)) else [D] * len(samples)
    for s, mv, D in zip(samples, moved_flags, Ds):
        if not mv:
            prev_old = prev_new = None
            continue
        q_old = np.array(s["position"], float)
        guess = _in_limits(q_old if prev_new is None else prev_new + (q_old - prev_old))
        q, err, rot = ik_fn(D @ w.fk_tcp(q_old), guess, q_old)   # seed: continuity; pull: the taught joints (no drift of the free wrist split)
        step = 0.0 if prev_new is None else float(np.max(np.abs(np.degrees((q - prev_new) - (q_old - prev_old)))))
        bad = err > TRAJ_MAX_MM or rot > TRAJ_MAX_DEG or step > TRAJ_MAX_STEP_DEG
        t = round(float(s.get("t_s", 0.0)), 2)
        if bad:
            span = span or [t, t]; span[1] = t
        elif span:
            out["bad_spans"].append(span); span = None
        out["moved"] += 1
        out["worst_mm"] = max(out["worst_mm"], err); out["worst_deg"] = max(out["worst_deg"], rot); out["worst_step_deg"] = max(out["worst_step_deg"], step)
        out["worst_dq_deg"] = max(out["worst_dq_deg"], float(np.abs(np.degrees(q - q_old)).max()))
        s["position_original"] = s["position"]; s["position"] = q.tolist()
        if s.get("tcp_pose"):
            s["tcp_pose"] = W.pose7_from_T(D @ W.T_from_pose7(s["tcp_pose"]))
        prev_old, prev_new = q_old, q
    if span:
        out["bad_spans"].append(span)
    return out


# side approach vias (side_approach.json, KIT-ADR-004 am.6 / am.7): the free-space reorient vias at x ~450 mm keep their taught joints (as the
# station-now re-plan 0554 did: moved, they leave the guard box); every other via is board-relative and moves with D
VIA_J4_HOLD = 0.3   # near J5 = 0 a via holds J4 at its seed: the designed J4 / J6 counter-turn per segment (KIT-ADR-004 am.7) is kept
                    # (63 / 66 / 44 deg for the 64 / 64 / 44 deg design); with the dense-trajectory weight 0.05 it moved to 21 / 125 / 43 deg
                    # (cable-wind limit 120 deg)
# the wrist-trade vias (w0*) are free-space waypoints at TCP z 180-230 mm next to lift_up with J5 ~ 0: holding the designed J4 split leaves a
# residual against the rigidly moved via (j6short -> station-now: 0.4-1.2 mm, 1.4-3.7 deg); the guard box and the swept check decide their safety
VIA_TRADE_MAX_MM, VIA_TRADE_MAX_DEG = 2.0, 5.0
FREE_SPACE_VIAS = frozenset({"side_w1_retreat", "side_w1a_reorient", "side_w1b_reorient", "side_w2_reorient"})


def _in_limits(q, eps=1e-6):
    """a seed inside the UF850 limits (least_squares refuses a start outside its bounds)"""
    return np.clip(np.asarray(q, float), LIM[:, 0] + eps, LIM[:, 1] - eps)


def _nearest_turn(q, q0):
    q, q0 = np.asarray(q, float), np.asarray(q0, float)
    return q0 + (q - q0 + math.pi) % (2 * math.pi) - math.pi


def swept(w, qa, qb, n=40, box=None):
    """joint-linear segment qa -> qb on the world FK: the TCP stays inside the guard box and never below min(end z) - 5 mm (as rounds.py
    plan_segments and replan_board.py; the runtime re-checks with the anchored FK before any motion)"""
    import guard
    box = box or guard.WORKSPACE_BOX
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    zmin = min(w.fk_tcp(qa)[2, 3], w.fk_tcp(qb)[2, 3]) - 0.005
    bad, zs = [], []
    for t in np.linspace(0, 1, n):
        p = w.fk_tcp(qa + (qb - qa) * t)[:3, 3]; zs.append(p[2])
        if p[2] < zmin or p[2] < box["z"][0] or not (box["x"][0] <= p[0] <= box["x"][1] and box["y"][0] <= p[1] <= box["y"][1]):
            bad.append([round(float(t), 2), [round(float(v) * 1000, 1) for v in p]])
    return {"ok": not bad, "tcp_z_min_mm": round(min(zs) * 1000, 1), "bad": bad[:4], "dq_max_deg": round(float(np.max(np.abs(np.degrees(qb - qa)))), 1)}


def retarget_side_vias(w, D, side, poses, ik_fn=None, D_of=None):
    """side: the side_approach.json dict (changed in place); poses: {name: (q_old, q_new)} of the retargeted key poses (lift_up, lin_pre_insert).
    A board-relative via moves FK(q_new) = D @ FK(q_old), seeded at its taught joints plus the joint change of its anchor pose (lift_up for the
    wrist trades w0*, lin_pre_insert for the rest: keeps the designed J4 / J6 counter-turn); a free-space via keeps its joints and must stay
    inside the guard box. Then the chain lift_up -> vias -> lin_pre_insert passes the swept check. -> (report lines, problems)"""
    import guard
    report, problems = [], []
    for v in side.get("via", []):
        q0 = np.array(v["joints"], float)
        if v["name"] in FREE_SPACE_VIAS:
            g = guard.check_target(W.pose7_from_T(w.fk_tcp(q0)), None, "look")
            v["retarget"] = {"moved": False, "why": "free space: taught joints kept", "guard_ok": g.ok}
            report.append(f"{v['name']:24s} via   kept (free space), guard {'ok' if g.ok else 'FAIL: ' + '; '.join(g.reasons)}")
            if not g.ok:
                problems.append(f"{v['name']}: kept free-space via outside the guard box: {'; '.join(g.reasons)}")
            continue
        an = "lift_up" if "_w0" in v["name"] else "lin_pre_insert"
        Dv = D_of(an) if D_of else D   # a via moves with its anchor pose's transform (--anchor-groups: holder or port)
        qa_old, qa_new = poses[an]
        seed = _in_limits(q0 + (np.asarray(qa_new, float) - np.asarray(qa_old, float)))
        Tn = Dv @ w.fk_tcp(q0)
        q, err, rot = ik_fn(Tn, seed, seed) if ik_fn is not None else ik(w, Tn, seed, q_ref=seed, j4_hold=VIA_J4_HOLD)
        q = _nearest_turn(q, q0)
        g = guard.check_target(W.pose7_from_T(Tn), None, "look")
        v["retarget"] = {"moved": True, "old_joints": q0.tolist(), "anchor": an, "ik_err_mm": round(err, 3), "ik_err_deg": round(rot, 3), "guard_ok": g.ok}
        v["joints"] = [float(x) for x in q]; v["tcp_fk_mm"] = [round(float(x) * 1000, 1) for x in w.fk_tcp(q)[:3, 3]]
        report.append(f"{v['name']:24s} via   moved ({an}), ik {err:.3f} mm {rot:.2f} deg, guard {'ok' if g.ok else 'FAIL'}")
        tol = (VIA_TRADE_MAX_MM, VIA_TRADE_MAX_DEG) if "_w0" in v["name"] else (0.5, 3.0)
        if err > tol[0] or rot > tol[1]:
            problems.append(f"{v['name']}: IK residual {err:.2f} mm {rot:.2f} deg (> {tol[0]} mm / {tol[1]} deg)")
        if not g.ok:
            problems.append(f"{v['name']}: moved via outside the guard box: {'; '.join(g.reasons)}")
    chain = [("lift_up", poses["lift_up"][1])] + [(v["name"], v["joints"]) for v in side.get("via", [])] + [("lin_pre_insert", poses["lin_pre_insert"][1])]
    for (na, qa), (nb, qb) in zip(chain, chain[1:]):
        sw = swept(w, qa, qb)
        report.append(f"  swept {na} -> {nb}: {'ok' if sw['ok'] else 'FAIL ' + str(sw['bad'])}, z min {sw['tcp_z_min_mm']} mm, dq max {sw['dq_max_deg']} deg")
        if not sw["ok"]:
            problems.append(f"swept {na} -> {nb}: {sw['bad']}")
    return report, problems


def move_q(w, D, q_old, seed):
    target = D @ w.fk_tcp(q_old)
    return ik(w, target, seed, q_ref=q_old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program"); ap.add_argument("--out", required=True)
    ap.add_argument("--shift", help="board_shift.py JSON output (its D)")
    ap.add_argument("--to-world", action="store_true", help="D from the source program's board (board_ref.json, else the OLD run-5 board) "
                                                            "to the world board of cell04_world.yaml")
    ap.add_argument("--world", default=None, help="--to-world: the world yaml whose board is the target (default code/sim/world/cell04_world.yaml; "
                    "board_find.py relocate passes cell04_world.proposed.yaml before --apply; the board gate then refuses the program until the "
                    "proposal is applied)")
    ap.add_argument("--allow-trajectory-gaps", action="store_true", help="write the program even when a dense-trajectory span cannot be solved "
                    "continuously; board_ref.json then marks trajectory.json NOT for replay (replay.py refuses it)")
    ap.add_argument("--anchor-groups", action="store_true", help="move the holder group with holder_sfp and the port group with port_a (old "
                    "world -> world yaml) instead of one board transform (coordinator 2026-12-13: the holder was corrected ON the board)")
    ap.add_argument("--old-world", default=None, help="--anchor-groups: the cell04_world.yaml the source program matches (j6short: 0b6e299^)")
    ap.add_argument("--dx-mm", type=float, default=0.0); ap.add_argument("--dy-mm", type=float, default=0.0); ap.add_argument("--dyaw-deg", type=float, default=0.0)
    a = ap.parse_args()
    src = (ROOT / a.program) if not pathlib.Path(a.program).is_absolute() else pathlib.Path(a.program)
    out = (ROOT / a.out) if not pathlib.Path(a.out).is_absolute() else pathlib.Path(a.out)
    w = W.World.load()
    ref = json.loads(REF.read_text())
    board = W.T_from_pose7(ref["anchors"]["board"]["T_base_anchor_pose7"])
    src_board = board_ref.program_board(src)
    if a.to_world:
        wb = board_ref.world_board(a.world)
        D = to_world_shift(src_board, wb); how = f"--to-world: source board {src_board['xy']} {src_board['yaw_deg']:.2f} deg -> world board {wb['xy']} {wb['yaw_deg']:.2f} deg"
    elif a.shift:
        D = np.array(json.loads(pathlib.Path(a.shift).read_text())["D"]); how = f"board_shift {a.shift}"
    else:   # manual: rotate about the board centre
        D = shift_matrix(a.dx_mm / 1000, a.dy_mm / 1000, a.dyaw_deg, pivot=board[:2, 3]); how = f"manual dx {a.dx_mm} mm dy {a.dy_mm} mm dyaw {a.dyaw_deg} deg about the board centre"
    D_groups = {"board": D}
    if a.anchor_groups:   # per-feature transforms: the holder group follows holder_sfp, the port group port_a (old yaml -> world yaml)
        if not a.old_world:
            print("REFUSED: --anchor-groups needs --old-world <the yaml the source program matches>"); return 3
        wo = W.World.load(a.old_world)
        for g, frame in (("holder", "holder_sfp"), ("port", "port_a")):
            D_groups[g] = w.T("base", frame) @ np.linalg.inv(wo.T("base", frame))
        how += (f"; --anchor-groups (old world {a.old_world}): holder group {sorted(HOLDER_GROUP)} by holder_sfp "
                f"{np.round(D_groups['holder'][:2, 3] * 1000, 2).tolist()} mm, port group by port_a {np.round(D_groups['port'][:2, 3] * 1000, 2).tolist()} mm")

    def D_of(name):
        if a.anchor_groups and name in HOLDER_GROUP:
            return D_groups["holder"]
        if a.anchor_groups and name in PORT_GROUP:
            return D_groups["port"]
        return D

    def D_of_anchor(anchor):
        if a.anchor_groups and anchor in ("sfp_grip_parked", "holder_sfp"):
            return D_groups["holder"]
        if a.anchor_groups and anchor == "port_a":
            return D_groups["port"]
        return D
    # anchors: key poses by sample_index, samples by nearest original time
    kp_anchor = {k["sample_index"]: k.get("anchor") for k in ref["key_poses"] if k.get("kind") == "pose"}
    t_ref = np.array([s["t_orig_s"] for s in ref["trajectory"]["samples"]]); a_ref = [s["anchor"] for s in ref["trajectory"]["samples"]]

    kp = json.loads((src / "key_poses.json").read_text()); tr = json.loads((src / "trajectory.json").read_text())
    problems, report = [], []
    moved_poses = {}
    for it in kp["items"]:
        if it["kind"] != "pose":
            continue
        anc = kp_anchor.get(it["sample_index"])
        if anc is None:   # fall back to the nearest trajectory anchor in time
            anc = a_ref[int(np.argmin(abs(t_ref - it["t_s"])))]
        it["anchor"] = anc
        if not on_board(anc):
            report.append(f"{it['name']:18s} {anc:16s} kept"); continue
        Dk = D_of(it["name"])
        q_old = np.array(it["joints"]); q, err, rot = move_q(w, Dk, q_old, q_old)
        Tn = Dk @ W.T_from_pose7(it["tcp_pose"])
        j5o, j5n = math.degrees(q_old[4]), math.degrees(q[4])
        if err > 0.5 or rot > (3.0 if it["name"] in TRANSIT else 1.5):
            problems.append(f"{it['name']}: IK residual {err:.2f} mm {rot:.2f} deg")
        if abs(j5n) < 10 <= abs(j5o):
            problems.append(f"{it['name']}: J5 {j5n:.1f} deg (was {j5o:.1f})")
        dq = np.degrees(q - q_old)
        report.append(f"{it['name']:18s} {anc:16s} tcp {np.round(np.array(it['tcp_pose'][:3]) * 1000, 1).tolist()} -> {np.round(Tn[:3, 3] * 1000, 1).tolist()} mm, "
                      f"dq max {np.abs(dq).max():.2f} deg, ik {err:.3f} mm {rot:.2f} deg")
        moved_poses[it["name"]] = (list(q_old), q.tolist())
        it["joints_original"] = it["joints"]; it["tcp_pose_original"] = it["tcp_pose"]
        it["joints"] = q.tolist(); it["tcp_pose"] = W.pose7_from_T(Tn)
    t0 = time.time()
    anc_s = [a_ref[int(np.argmin(abs(t_ref - s["t_s"])))] for s in tr["samples"]]
    st = retarget_trajectory(w, [D_of_anchor(x) for x in anc_s], tr["samples"], [on_board(x) for x in anc_s])
    worst, worst_rot, worst_dq, n_sh = st["worst_mm"], st["worst_deg"], st["worst_dq_deg"], st["moved"]
    traj_bad = st["bad_spans"]
    print("\n".join(report)); print(f"trajectory: {n_sh}/{len(tr['samples'])} samples moved (continuity seed), worst IK {worst:.3f} mm {worst_rot:.2f} deg, "
                                    f"worst step {st['worst_step_deg']:.2f} deg/sample, worst joint change {worst_dq:.1f} deg, {time.time() - t0:.1f} s; "
                                    f"failing spans {traj_bad or 'none'}")
    side = None
    if (src / "side_approach.json").exists():
        side = json.loads((src / "side_approach.json").read_text())
        for n in ("lift_up", "lin_pre_insert"):
            if n not in moved_poses:   # a base-anchored pose (not moved): its joints are its own old and new
                it = next(i for i in kp["items"] if i.get("name") == n and i["kind"] == "pose")
                moved_poses[n] = (it["joints"], it["joints"])
        rep_v, prob_v = retarget_side_vias(w, D, side, moved_poses, D_of=D_of)
        print("\n".join(rep_v)); problems += prob_v
    if traj_bad and not a.allow_trajectory_gaps:
        problems.append(f"trajectory: {len(traj_bad)} span(s) not solvable continuously (IK > {TRAJ_MAX_MM} mm / {TRAJ_MAX_DEG} deg or a step > "
                        f"{TRAJ_MAX_STEP_DEG} deg/sample): {traj_bad} (--allow-trajectory-gaps writes the program with trajectory.json marked NOT "
                        f"for replay; the adaptive carry uses the key poses and the side vias)")
    if problems:
        print("REFUSED:\n  " + "\n  ".join(problems)); return 3
    out.mkdir(parents=True, exist_ok=False)
    for f in ("stages.json", "narration-BB.md"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    kp["note"] = (kp.get("note", "") + f" | retargeted {time.strftime('%Y-%m-%dT%H:%M:%S')}: {how}").strip(" |")
    (out / "key_poses.json").write_text(json.dumps(kp, indent=1)); (out / "trajectory.json").write_text(json.dumps(tr))
    if side is not None:
        side["note"] = (f"RETARGETED by retarget_program.py {time.strftime('%Y-%m-%dT%H:%M:%S')}: {how}; board-relative vias moved with D, the free-space "
                        f"vias {sorted(FREE_SPACE_VIAS)} kept. Source note: " + side.get("note", ""))
        (out / "side_approach.json").write_text(json.dumps(side, indent=1) + "\n")
    yaw = math.degrees(math.atan2(D[1, 0], D[0, 0]))
    meta = dict(source=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src), D=D.tolist(), dyaw_deg=yaw, shift_how=how, anchors_moved=sorted({i.get("anchor") for i in kp["items"] if on_board(i.get("anchor"))}),
                written=time.strftime("%Y-%m-%dT%H:%M:%S"), report=report)
    (out / "retarget.json").write_text(json.dumps(meta, indent=1))
    nxy, nyaw = board_after(D, src_board)
    rec = board_ref.board_ref_record(nxy, nyaw, f"retarget_program.py from {meta['source']} (board {src_board['xy']} {src_board['yaw_deg']:.2f} deg): {how}",
                                     **({"world_yaml": pathlib.Path(a.world).resolve()} if a.world else {}))
    rec["trajectory_for_replay"] = not traj_bad
    if traj_bad:
        rec["trajectory_gaps_t_s"] = traj_bad
        rec["trajectory_note"] = ("trajectory.json is NOT for replay: these spans could not be solved continuously (--allow-trajectory-gaps); "
                                  "replay.py refuses this program; the adaptive carry (rounds.py) uses the key poses and side_approach.json")
    meta["trajectory"] = {"for_replay": not traj_bad, "gaps_t_s": traj_bad, **{k: v for k, v in st.items() if k != "bad_spans"}}
    (out / "retarget.json").write_text(json.dumps(meta, indent=1))
    (out / "board_ref.json").write_text(json.dumps(rec, indent=1) + "\n")
    ok_b, info_b = board_ref.check_program_board(out)   # against the CURRENT world (a program for a proposed world is refused here)
    print(f"board_ref.json: board ({nxy[0]:.4f}, {nxy[1]:.4f}, {nyaw:.2f} deg); board check "
          + ("PASS: " + f"{info_b['d_mm']:.1f} mm / {abs(info_b['dyaw_deg']):.2f} deg from the world board" if ok_b else "FAIL: " + info_b["reason"]))
    (out / "README.md").write_text(f"# {out.name}\n\n`{meta['source']}` retargeted to a moved task board by `code/vision/retarget/retarget_program.py` "
                                   f"(KIT-ADR-008, KIT-ADR-011 am. 2).\n\nShift: {how}; translation {np.round(D[:2, 3] * 1000, 1).tolist()} mm, yaw {yaw:.2f} deg.\n"
                                   f"Poses anchored to the board moved, base-anchored poses kept. Play with `code/cell/tools/replay.py {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} --dry-run` first;"
                                   f" the fine alignment at the port stays with the cam2 servo (code/vision/servo).\n\n```\n" + "\n".join(report) + "\n```\n")
    print("wrote", out); return 0


if __name__ == "__main__":
    sys.exit(main())
