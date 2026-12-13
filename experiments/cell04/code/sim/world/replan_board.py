#!/usr/bin/env python3
"""Re-plan a taught program for a moved task board (KIT-ADR-008 am.19): every board-relative pose by the full rigid transform
    T_new = D @ T_old,   D = T_base_board_new @ inv(T_base_board_old)      (base frame, 6 DOF)
then joints by numeric IK on the sim-world FK (seeded with the taught joints: same configuration family, J6-short), and checks:
guard.check_target (box, finite), a swept check of every joint segment (TCP above min(end z) - 5 mm and inside the box, as rounds.py),
the J5 wrist-singularity margin along every segment, and the joint change per segment. Writes a NEW program folder (refuses an existing one).

The board transform is an INPUT, one of:
    --board-old x,y,z,roll,pitch,yaw --board-new x,y,z,roll,pitch,yaw     (m, deg; base frame; old default = cell04_world.yaml board)
    --delta dx,dy,dz,droll,dpitch,dyaw[,px,py]                            (m, deg; rotation about the vertical through the pivot px, py)
Free-space poses whose moved target leaves the guard box keep their taught joints (listed as KEPT); a board-contact pose outside the box
is an error. Run with ~/venvs/sim/bin/python or ~/venvs/ml/bin/python (numpy, scipy, yaml).
    replan_board.py --src programs/pullplace-reference-j6short --out programs/pullplace-reference-board-HHMM (--delta ... | --board-new ...)
"""
import argparse, json, math, pathlib, shutil, sys, time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(ROOT / "code" / "vision"))
from world import World, T_from_pose7, pose7_from_T, fk_flange  # noqa: E402
import guard  # noqa: E402

# poses that may keep their taught joints when the moved target leaves the guard box (free space, not board contact)
FREE_SPACE = {"start", "home", "lin_retreat", "side_w1_retreat", "side_w1a_reorient", "side_w1b_reorient", "side_w2_reorient", "pre_connector1"}
NOT_BOARD = {"start", "home"}           # never moved: the home pose is robot-relative
J5_MIN_DEG = 2.0
# --port-board-old/--port-board-new: a SECOND transform for the port group (the NIC may sit on the board differently from when it was taught)
PORT_GROUP = {"align_j6", "lin_pre_insert", "lin_at_port2", "insert", "lin_insert_final", "lin_insert_deep", "lin_retreat_up", "lin_regrasp",
              "lin_press_1", "lin_press_2", "lin_press_3", "lin_release", "lin_retreat_up2", "side_v_above_pre_insert"}                        # the taught approach1 / lift_up stand at J5 -2.2 deg: flag anything closer to 0


def T6(x, y, z, r, p, yw):
    M = np.eye(4); M[:3, :3] = Rot.from_euler("xyz", [r, p, yw], degrees=True).as_matrix(); M[:3, 3] = [x, y, z]; return M


def board_old_default():
    b = yaml.safe_load((ROOT / "code/sim/world/cell04_world.yaml").read_text())["frames"]["board"]
    return T_from_pose7(b["xyz"] + b["quat_xyzw"])


def ik(w, T_goal, q0, it=400, seed=None):
    q = np.array(q0 if seed is None else seed, float)
    for _ in range(it):
        T = w.fk_tcp(q); ep = T_goal[:3, 3] - T[:3, 3]
        Re = T_goal[:3, :3] @ T[:3, :3].T
        ang = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / 2
        if np.linalg.norm(ep) < 1e-6 and np.linalg.norm(ang) < 1e-6:
            break
        J = np.zeros((6, 6)); d = 1e-6
        for j in range(6):
            qd = q.copy(); qd[j] += d; Td = w.fk_tcp(qd); Rd = Td[:3, :3] @ T[:3, :3].T
            J[:3, j] = (Td[:3, 3] - T[:3, 3]) / d; J[3:, j] = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]) / 2 / d
        q += J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), np.r_[ep, ang])
    q = np.asarray(q0, float) + (q - np.asarray(q0, float) + math.pi) % (2 * math.pi) - math.pi   # nearest turn to the seed (no J4/J6 spin)
    T = w.fk_tcp(q)
    return q, float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3]) * 1000), float(np.degrees(np.arccos(np.clip((np.trace(T_goal[:3, :3] @ T[:3, :3].T) - 1) / 2, -1, 1))))


def swept(w, qa, qb, A, n=40, box=None):
    box = box or guard.WORKSPACE_BOX
    qa, qb = np.asarray(qa), np.asarray(qb)
    za = (A @ w.fk_tcp(qa))[2, 3]; zb = (A @ w.fk_tcp(qb))[2, 3]; zmin_allowed = min(za, zb) - 0.005
    zs, j5, bad, flz = [], [], [], []
    for t in np.linspace(0, 1, n):
        q = qa + (qb - qa) * t
        p = (A @ w.fk_tcp(q))[:3, 3]; zs.append(p[2]); j5.append(abs(math.degrees(q[4]))); flz.append((A @ fk_flange(q))[2, 3])
        if p[2] < zmin_allowed or p[2] < box["z"][0] or not (box["x"][0] <= p[0] <= box["x"][1] and box["y"][0] <= p[1] <= box["y"][1]):
            bad.append([round(float(t), 2), [round(float(v) * 1000, 1) for v in p]])
    return {"ok": not bad, "tcp_z_min_mm": round(min(zs) * 1000, 1), "j5_min_abs_deg": round(min(j5), 2), "bad": bad[:4],
            "dq_max_deg": round(float(np.max(np.abs(np.degrees(qb - qa)))), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="programs/pullplace-reference-j6short"); ap.add_argument("--out", required=True)
    ap.add_argument("--board-old"); ap.add_argument("--board-new"); ap.add_argument("--delta")
    ap.add_argument("--port-board-old"); ap.add_argument("--port-board-new")
    ap.add_argument("--source-note", default=""); ap.add_argument("--force-dir", action="store_true", help="never used for an existing program")
    a = ap.parse_args()
    src, out = ROOT / a.src, ROOT / a.out
    if out.exists():
        sys.exit(f"refused: {out} exists (never overwrite a program)")
    Told = T6(*map(float, a.board_old.split(","))) if a.board_old else board_old_default()
    if a.delta:
        v = list(map(float, a.delta.split(","))) + [0.0, 0.0]
        px, py = v[6], v[7]
        P = np.eye(4); P[:2, 3] = [px, py]
        D = T6(v[0], v[1], v[2], 0, 0, 0) @ P @ T6(0, 0, 0, v[3], v[4], v[5]) @ np.linalg.inv(P)
        Tnew = D @ Told
    elif a.board_new:
        Tnew = T6(*map(float, a.board_new.split(","))); D = Tnew @ np.linalg.inv(Told)
    else:
        sys.exit("give --delta or --board-new")
    Dport = D
    if a.port_board_old or a.port_board_new:
        Dport = T6(*map(float, a.port_board_new.split(","))) @ np.linalg.inv(T6(*map(float, a.port_board_old.split(","))))
    w = World(yaml.safe_load((ROOT / "code/sim/world/cell04_world.yaml").read_text()))
    kp = json.loads((src / "key_poses.json").read_text())
    side = json.loads((src / "side_approach.json").read_text()) if (src / "side_approach.json").exists() else None
    rows, poses = [], []
    for it in kp["items"]:
        if not it.get("tcp_pose") or not it.get("joints"):
            continue
        name = it.get("name") or ("gripper@" + str(it.get("sample_index")))
        q0 = np.array(it["joints"][:6]); Tc = T_from_pose7(it["tcp_pose"][:7]); Tf = w.fk_tcp(q0)
        if not it.get("name") and poses and np.allclose(poses[-1][3].get("replan", {}).get("old_joints", poses[-1][1]), q0, atol=1e-4):
            # a gripper event recorded at the previous pose: the same joints as that pose's result
            prev = poses[-1][3]
            it["replan"] = {"moved": prev["replan"].get("moved", False), "same_as": poses[-1][0]}
            it["tcp_pose"], it["joints"] = list(prev["tcp_pose"]), list(prev["joints"])
            poses.append((name, np.array(prev["joints"]), poses[-1][2], it)); continue
        A = Tc @ np.linalg.inv(Tf)                       # controller-vs-FK anchor of this pose (FK 1-13 mm off the controller)
        if name in NOT_BOARD:
            it["replan"] = {"moved": False, "why": "robot-relative home"}; poses.append((name, q0, A, it)); continue
        Tc_new = (Dport if name in PORT_GROUP else D) @ Tc
        g = guard.check_target(pose7_from_T(Tc_new), None, "look")
        if not g.ok and name in FREE_SPACE:
            it["replan"] = {"moved": False, "why": "KEPT: moved target outside the guard box: " + "; ".join(g.reasons)}
            rows.append((name, it["tcp_pose"][:3], it["tcp_pose"][:3], q0, q0, 0, 0, "KEPT (free space, box)")); poses.append((name, q0, A, it)); continue
        qn, e_mm, e_deg = ik(w, np.linalg.inv(A) @ Tc_new, q0)
        Ttcp_check = A @ w.fk_tcp(qn)
        rows.append((name, it["tcp_pose"][:3], pose7_from_T(Tc_new)[:3], q0, qn, e_mm, e_deg, "ok" if g.ok else "GUARD: " + "; ".join(g.reasons)))
        it["replan"] = {"moved": True, "old_tcp_pose": it["tcp_pose"], "old_joints": list(q0), "ik_err_mm": round(e_mm, 3), "ik_err_deg": round(e_deg, 3),
                        "guard_ok": g.ok, "guard": g.reasons}
        it["tcp_pose"] = pose7_from_T(Tc_new); it["joints"] = [float(v) for v in qn]
        poses.append((name, qn, A, it))
    # side approach vias (FK-anchored: a via has no taught tcp_pose; anchor of lift_up for the wrist trades, lin_pre_insert for the rest)
    anchors = {n: A for n, _, A, _ in poses}
    if side:
        for v in side["via"]:
            q0 = np.array(v["joints"]); A = anchors.get("lift_up") if "w0" in v["name"] else anchors.get("lin_pre_insert")
            Tc = A @ w.fk_tcp(q0); Tc_new = (Dport if v["name"] in PORT_GROUP else D) @ Tc
            g = guard.check_target(pose7_from_T(Tc_new), None, "look")
            if not g.ok and v["name"] in FREE_SPACE:
                v["replan"] = {"moved": False, "why": "KEPT: moved target outside the guard box: " + "; ".join(g.reasons)}
                rows.append((v["name"], Tc[:3, 3], Tc[:3, 3], q0, q0, 0, 0, "KEPT (free space, box)")); continue
            # seed = the taught via plus the joint change of its anchor pose: near J5 = 0 the J4 / J6 split is free, and the seed keeps
            # the designed counter-turn (KIT-ADR-004 am.7) instead of letting the solver pick another split
            an = "lift_up" if "w0" in v["name"] else "lin_pre_insert"
            it_an = [x for n, _, _, x in poses if n == an][0]
            seed = q0 + (np.array(it_an["joints"]) - np.array(it_an["replan"]["old_joints"]))
            qn, e_mm, e_deg = ik(w, np.linalg.inv(A) @ Tc_new, seed, seed=seed)
            qn = q0 + (qn - q0 + math.pi) % (2 * math.pi) - math.pi
            rows.append((v["name"], Tc[:3, 3], Tc_new[:3, 3], q0, qn, e_mm, e_deg, "ok" if g.ok else "GUARD: " + "; ".join(g.reasons)))
            v["replan"] = {"moved": True, "old_joints": list(q0), "ik_err_mm": round(e_mm, 3), "guard_ok": g.ok}
            v["joints"] = [float(x) for x in qn]; v["tcp_fk_mm"] = [round(float(x) * 1000, 1) for x in (w.fk_tcp(qn)[:3, 3])]
    # segments: the program order of the poses (consecutive distinct joint sets), then the side approach lift_up -> vias -> lin_pre_insert
    seq = []
    for n, q, A, _ in poses:
        if not seq or np.max(np.abs(np.asarray(seq[-1][1]) - q)) > 1e-9:
            seq.append((n, q, A))
    segs = [(seq[i][0], seq[i + 1][0], seq[i][1], seq[i + 1][1], seq[i][2]) for i in range(len(seq) - 1)]
    if side:
        chain = [("lift_up", dict((n, q) for n, q, _, _ in poses)["lift_up"])] + [(v["name"], np.array(v["joints"])) for v in side["via"]] + \
                [("lin_pre_insert", dict((n, q) for n, q, _, _ in poses)["lin_pre_insert"])]
        segs += [("side:" + chain[i][0], chain[i + 1][0], chain[i][1], chain[i + 1][1], anchors["lin_pre_insert"]) for i in range(len(chain) - 1)]
    seg_rows = []
    for a_, b_, qa, qb, A in segs:
        s = swept(w, qa, qb, A); seg_rows.append({"from": a_, "to": b_, **s})
    # write
    out.mkdir(parents=True)
    for f in ("stages.json", "README.md", "narration-BB.md"):
        if (src / f).exists():
            shutil.copy2(src / f, out / ("SOURCE-" + f if f.endswith(".md") else f))
    kp["note"] = (f"RE-PLANNED for the moved task board by code/sim/world/replan_board.py {time.strftime('%Y-%m-%dT%H:%M:%S')} from {a.src}. "
                  f"D = T_board_new inv(T_board_old) (base): {np.round(D, 6).tolist()}. {a.source_note} Previous note: {kp.get('note', '')}")
    kp["replan"] = {"src": a.src, "D": D.tolist(), "D_port_group": Dport.tolist(), "port_group": sorted(PORT_GROUP), "T_board_old": Told.tolist(), "T_board_new": Tnew.tolist(), "source": a.source_note,
                    "segments": seg_rows}
    (out / "key_poses.json").write_text(json.dumps(kp, indent=1))
    if side:
        side["note"] = "RE-PLANNED (replan_board.py, D as in key_poses.json replan). " + side.get("note", "")
        (out / "side_approach.json").write_text(json.dumps(side, indent=1))
    # report
    e = Rot.from_matrix(Tnew[:3, :3]).as_euler("xyz", degrees=True); eo = Rot.from_matrix(Told[:3, :3]).as_euler("xyz", degrees=True)
    lines = [f"board old  xyz mm {np.round(Told[:3, 3] * 1000, 1).tolist()} rpy deg {np.round(eo, 2).tolist()}",
             f"board new  xyz mm {np.round(Tnew[:3, 3] * 1000, 1).tolist()} rpy deg {np.round(e, 2).tolist()}",
             "", "| pose | old TCP mm | new TCP mm | delta mm | J5 old/new deg | max dq deg | IK err mm/deg | guard |", "|---|---|---|---|---|---|---|---|"]
    for n, po, pn, q0, qn, em, ed, st in rows:
        po, pn = np.asarray(po) * 1000, np.asarray(pn) * 1000
        lines.append(f"| {n} | {np.round(po, 1).tolist()} | {np.round(pn, 1).tolist()} | {np.round(pn - po, 1).tolist()} | "
                     f"{math.degrees(q0[4]):.1f} / {math.degrees(qn[4]):.1f} | {np.max(np.abs(np.degrees(np.asarray(qn) - q0))):.1f} | {em:.3f} / {ed:.3f} | {st} |")
    lines += ["", "| segment | swept ok | TCP z min mm | min abs J5 deg | max joint step deg | bad samples |", "|---|---|---|---|---|---|"]
    for s in seg_rows:
        flag = "" if s["j5_min_abs_deg"] >= J5_MIN_DEG else " (J5 < %.0f)" % J5_MIN_DEG
        lines.append(f"| {s['from']} -> {s['to']} | {s['ok']} | {s['tcp_z_min_mm']} | {s['j5_min_abs_deg']}{flag} | {s['dq_max_deg']} | {s['bad']} |")
    (out / "REPLAN.md").write_text("# Re-plan for the moved board\n\n" + a.source_note + "\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
