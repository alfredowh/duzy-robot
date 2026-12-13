#!/usr/bin/env python3
"""Build an SC-into-Port-B program (KIT-ADR-016 M5) in the pose schema of the SFP programs, so rounds.py --plug sc runs it unchanged.

Two sources:
  from-world   SIM ONLY. Poses computed from the world frames of code/sim/world/cell04_world.yaml: the grasp at sc_grip_parked (+ the holders'
               station-now +10 mm board x, which holder_sc carries and sc_grip_parked does not), the seat at port_b. Marked sim_only in
               board_ref.json: board_ref.check_program_board refuses it on any backend but the sim (live cell refused before any motion).
  from-teach   A freedrive teach by BB on the CURRENT board (teach_record.py): SC grasp, close, lift, above Port B, seated, open. The grasp is
               the last pose before the close event, the seat the last pose before the open event, lift the first pose after the grasp,
               above the last pose between lift and seat; derived poses (pull_out, entry, retreat) are computed along the taught axes.

SC geometry (source: Michal's cable-sim, local-only/team-export/cable-sim):
  build_scene.py:182-183  SC_plug_connector Tip (11.65, 0, 0) mm, Grip (-12, 0, 0) mm -> grip to tip 23.65 mm along the plug axis
  insert_plugs.py:256     SC insert depth 0.014 m below the SCSocketMouth (SFP 0.040); :323 seated window 12-17 mm (SFP 37-46)
  build_scene.py:117      the adapter seat 34.5 x 9.25 mm in the port x / y: the plug's thin side (10.1 mm, CAD bbox 57.4 x 25.0 x 10.1) lies
                          along the port y = board y, so the jaws (tool x, trajplan/geometry.py JAW) close along board y
  SCSocketMouth z = board +z (fit_world.py:58): a vertical, top-down insert
Program depth (rounds/insert_stage: |insert -> lin_insert_deep|): tip 4 mm above the mouth -> tip 14 mm in = 18 mm.

Gates run on every build: IK residual, joint continuity (no joint turns more than 120 deg between consecutive poses, KIT-ADR-004 am.7), J5 margin
(|J5| >= 10 deg off the wrist singularity, reported), J6 short turn (each J6 step <= 180 deg; the nearest turn is taken), guard.check_target on
every pose (workspace box), swept joint segments (retarget_program.swept), board_ref PASS. Moves nothing.

  ~/venvs/sim/bin/python code/vision/retarget/sc_program.py from-world --out programs/scportb-world-HHMM-sim
  ~/venvs/sim/bin/python code/vision/retarget/sc_program.py from-teach <teach run dir> --out programs/scportb-world-HHMM
"""
from __future__ import annotations

import argparse, json, math, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "sim" / "world"))
sys.path.insert(0, str(ROOT / "code" / "vision"))
sys.path.insert(0, str(ROOT / "code" / "vision" / "retarget"))
import world as W  # noqa: E402
import board_ref  # noqa: E402
import guard  # noqa: E402
import retarget_program as RP  # noqa: E402

SEED_PROGRAM = ROOT / "programs" / "pullplace-reference-world-1020"   # SFP program on the same board: seeds, start / home, hover
GRIP_TO_TIP_M = 0.02365        # Michal build_scene.py:182-183
GRIP_RAISE_M = 0.009           # grip 9 mm above Michal's Grip: at his Grip the jaws reach 5.6 mm into the holder_sc clamp box (trajplan scene)
SEAT_DEPTH_M = 0.014           # Michal insert_plugs.py:256 (tip below the SCSocketMouth)
ENTRY_ABOVE_M = 0.004          # Michal insert_plugs.py:250 (entry = tip 4 mm above the mouth)
LOOK_ABOVE_M = 0.070           # Michal insert_plugs.py:249 (rim + 70 mm before the entry)
PULL_UP_M, LIFT_UP_M = 0.025, 0.150
GRIP_FRAME_SHIFT_BOARD_X = 0.010   # holders_now: holder_sc got +10 mm board x, sc_grip_parked (Michal's Grip) not yet
CLOSE = (0.0, 40.0)            # KIT-ADR-008 am.11: at most 40 N
OPEN_START = (0.1, 20.0)
RELEASE = (0.025, 20.0)        # 25 mm open > 10.1 mm SC body + 2 x 7 mm
MAX_IK_MM, MAX_IK_DEG = 1.0, 1.5
MAX_STEP_DEG, J5_MARGIN_DEG, J6_MAX_STEP_DEG = 120.0, 10.0, 180.0
HOLDER_GROUP = ("pre_connector1", "approach1", "grasp1", "pull_out", "lift_up")
PORT_GROUP = ("lin_pre_insert", "lin_at_port2", "insert", "lin_insert_final", "lin_insert_deep", "lin_retreat_up", "lin_retreat")



def _q(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    return [float(v) for v in q]


def T_of(p):
    return W.make_T(p[:3], p[3:7])


def pose_of(T):
    return [float(v) for v in T[:3, 3]] + _q(T[:3, :3])


def rot_deg(Ra, Rb):
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def load_items(prog):
    return json.loads((pathlib.Path(prog) / "key_poses.json").read_text())["items"]


def seed_poses(prog=SEED_PROGRAM):
    return {i["name"]: i for i in load_items(prog) if i.get("kind") == "pose"}


def vertical_R(w, jaw_sign=1.0):
    """tool z = -board z, tool x (jaw axis) = jaw_sign * board y (the jaws are symmetric: both signs grip the same; the sign sets J6)"""
    Rb = w.T("base", "board")[:3, :3]
    bx, by, bz = Rb[:, 0], Rb[:, 1], Rb[:, 2]
    return np.c_[jaw_sign * by, jaw_sign * bx, -bz]


def up(T, dz):
    """translate straight up in base z"""
    T = T.copy(); T[2, 3] += dz
    return T


# ---------------------------------------------------------------- pose sets
# The parked SC plug lies at 45 deg in its clamp: Michal build_scene.py:152-155 ParkedSC (172, 22, 35) mm, SC_plug_connector rotateXYZ
# (90, 45, 90) -> the plug axis (model +x, towards the tip) is board (0, +0.707, -0.707), the thin 10.1 mm side (model z) is board x.
# Check: sc_grip_parked - the sim's ParkedSC origin = (0, -8.5, +8.5) mm = -12 mm (Grip, build_scene.py:183) along that axis.
PLUG_AXIS_BOARD = np.array([0.0, math.sqrt(0.5), -math.sqrt(0.5)])
PLUG_THIN_BOARD = np.array([1.0, 0.0, 0.0])


def world_targets(w, seeds, jaw_sign=1.0, grasp_tilt_deg=0.0, seat_sign=1.0, grasp_axis="vertical"):
    """(ordered [(name, T, anchor)], vias [(name, T)], notes) from the world frames (sim only).
    grasp_axis plug: the tool z along the parked plug's axis (45 deg), the jaws (tool x) across its thin side (board x); pull_out backs out
    25 mm along that axis (the holder axis). vertical: the first draft (tool straight down; the plug would be carried tilted 45 deg).
    The seat: tool z straight down, the jaws (= the plug's thin side) along board y = the 9.25 mm side of the adapter seat."""
    Rb = w.T("base", "board")[:3, :3]
    gp = w.T("base", "board") @ W.make_T([GRIP_FRAME_SHIFT_BOARD_X, 0, 0], [0, 0, 0, 1]) @ w.T("board", "sc_grip_parked")
    if grasp_axis == "plug":
        z = Rb @ PLUG_AXIS_BOARD
        x = jaw_sign * (Rb @ PLUG_THIN_BOARD)
        R = np.c_[x, np.cross(z, x), z]
        gpos = gp[:3, 3] - z * GRIP_RAISE_M          # 9 mm towards the boot along the axis (jaws clear of the clamp)
    else:
        R = vertical_R(w, jaw_sign)
        gpos = gp[:3, 3] + np.array([0, 0, GRIP_RAISE_M])
    c, s_ = math.cos(math.radians(grasp_tilt_deg)), math.sin(math.radians(grasp_tilt_deg))
    Rt = R @ np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])   # tilt about the jaw axis (tool x)
    grasp = np.eye(4); grasp[:3, :3] = Rt; grasp[:3, 3] = gpos
    Rs = np.c_[seat_sign * Rb[:, 1], seat_sign * Rb[:, 0], -Rb[:, 2]]
    mouth = w.T("base", "port_b")[:3, 3]
    def at_port(tip_above):
        T = np.eye(4); T[:3, :3] = Rs; T[:3, 3] = mouth + np.array([0, 0, tip_above + GRIP_TO_TIP_M + GRIP_RAISE_M]); return T
    def back(T, d):
        T = T.copy(); T[:3, 3] -= T[:3, 2] * d; return T
    pull = back(grasp, PULL_UP_M)
    hover = up(back(grasp, 0.060), float(T_of(seeds["pre_connector1"]["tcp_pose"])[2, 3]) - float(back(grasp, 0.060)[2, 3]))
    deep = at_port(-SEAT_DEPTH_M)
    out = [("start", T_of(seeds["start"]["tcp_pose"]), "base"),
           ("pre_connector1", hover, "holder_sc"),
           ("approach1", grasp, "holder_sc"), ("grasp1", grasp, "holder_sc"),
           ("pull_out", pull, "holder_sc"), ("lift_up", up(pull, LIFT_UP_M - PULL_UP_M), "holder_sc"),
           ("lin_pre_insert", at_port(LOOK_ABOVE_M), "port_b"), ("lin_at_port2", at_port(0.010), "port_b"),
           ("insert", at_port(ENTRY_ABOVE_M), "port_b"), ("lin_insert_final", at_port(0.0), "port_b"),
           ("lin_insert_deep", deep, "port_b"), ("lin_retreat_up", up(deep, 0.025), "port_b"),
           ("lin_retreat", up(deep, LIFT_UP_M), "port_b"), ("home", T_of(seeds["home"]["tcp_pose"]), "base")]
    lift, pre = out[5][1], out[6][1]
    via = lift.copy(); via[:3, 3] = (lift[:3, 3] + pre[:3, 3]) / 2; via[2, 3] = max(lift[2, 3], pre[2, 3])
    notes = {"grasp_axis": grasp_axis, "grasp_tcp_mm": [round(v * 1000, 1) for v in grasp[:3, 3]],
             "port_b_mouth_mm": [round(v * 1000, 1) for v in mouth], "seat_tcp_mm": [round(v * 1000, 1) for v in deep[:3, 3]],
             "grasp_source": f"sc_grip_parked (Michal ParkedSC/Grip, confidence LOW) + 10 mm board x (holders_now) + {GRIP_RAISE_M * 1000:.0f} mm "
                             + ("towards the boot along the plug axis (45 deg)" if grasp_axis == "plug" else "up"),
             "seat_source": f"port_b (Michal SCSocketMouth, medium) + grip-to-tip {(GRIP_TO_TIP_M + GRIP_RAISE_M) * 1000:.2f} mm - seat depth {SEAT_DEPTH_M * 1000} mm"}
    return out, [("sc_via_carry", via)], notes


def teach_targets(w, run, seeds):
    """(ordered targets, vias, notes, taught joints {name: q}, gripper events) from a teach run of BB (current board)"""
    items = load_items(run)
    poses = [i for i in items if i.get("kind") == "pose"]
    grips = [i for i in items if i.get("kind") == "gripper"]
    def before(ev):
        c = [p for p in poses if p["t_s"] <= ev["t_s"] + 1e-6]
        if not c:
            raise SystemExit(f"teach: no pose before the gripper event at t {ev['t_s']:.1f} s")
        return c[-1]
    def width(e):
        v = e.get("asked_width_m")
        return None if v is None else float(v)
    # teach_record.py: `c` / `o` store op close / open without a width; `g <mm> [N]` stores op move with the asked width
    closes = [e for e in grips if e.get("op") == "close" or (width(e) is not None and width(e) < 0.005)]
    opens = [e for e in grips if e.get("op") == "open" or (width(e) is not None and width(e) >= 0.015)]
    if not closes:
        raise SystemExit("teach: no close event (gripper_move < 5 mm): mark the grasp, close the gripper, then go on")
    close = closes[0]
    opens_after = [e for e in opens if e["t_s"] > close["t_s"]]
    if not opens_after:
        raise SystemExit("teach: no open event after the close: mark the seated pose, open the gripper")
    rel = opens_after[0]
    g, s = before(close), before(rel)
    after_g = [p for p in poses if g["t_s"] < p["t_s"] < s["t_s"]]
    if len(after_g) < 2:
        raise SystemExit(f"teach: need lift and above-Port-B poses between {g['name']} and {s['name']}, found {[p['name'] for p in after_g]}")
    lift, above = after_g[0], after_g[-1]
    Tg, Ts = T_of(g["tcp_pose"]), T_of(s["tcp_pose"])
    ax = Ts[:3, 2]   # tool z = the insert direction (into the port)
    def back(T, d):
        T = T.copy(); T[:3, 3] -= ax * d; return T
    depth = SEAT_DEPTH_M + ENTRY_ABOVE_M
    out = [("start", T_of(seeds["start"]["tcp_pose"]), "base"),
           ("pre_connector1", up(Tg, LIFT_UP_M + 0.10), "holder_sc"),
           ("approach1", Tg, "holder_sc"), ("grasp1", Tg, "holder_sc"),
           ("pull_out", up(Tg, PULL_UP_M), "holder_sc"), ("lift_up", T_of(lift["tcp_pose"]), "holder_sc"),
           ("lin_pre_insert", T_of(above["tcp_pose"]), "port_b"), ("lin_at_port2", back(Ts, depth + 0.006), "port_b"),
           ("insert", back(Ts, depth), "port_b"), ("lin_insert_final", back(Ts, SEAT_DEPTH_M), "port_b"),
           ("lin_insert_deep", Ts, "port_b"), ("lin_retreat_up", back(Ts, 0.025), "port_b"),
           ("lin_retreat", up(Ts, LIFT_UP_M), "port_b"), ("home", T_of(seeds["home"]["tcp_pose"]), "base")]
    taught = {"grasp1": g["joints"], "approach1": g["joints"], "lift_up": lift["joints"], "lin_pre_insert": above["joints"],
              "lin_insert_deep": s["joints"]}
    cw = min(float(close.get("asked_force_n") or CLOSE[1]), CLOSE[1])          # KIT-ADR-008 am.11: never above 40 N
    rw = width(rel)
    events = {"close": (width(close) if width(close) is not None else CLOSE[0], cw),
              # a full `o` open at the seat is replaced by the partial release of the SFP program (the jaws stay clear of the adapter walls)
              "release": (rw if rw is not None and rw <= 0.04 else RELEASE[0], float(rel.get("asked_force_n") or RELEASE[1]))}
    notes = {"grasp": g["name"], "lift": lift["name"], "above": above["name"], "seated": s["name"],
             "grasp_tcp_mm": [round(v * 1000, 1) for v in Tg[:3, 3]], "seat_tcp_mm": [round(v * 1000, 1) for v in Ts[:3, 3]],
             "close_measured_width_m": close.get("measured_width_m"), "close_grip_detected": close.get("grip_detected"),
             "depth_note": f"entry = seated - {depth * 1000:.0f} mm along the taught tool z (seat depth {SEAT_DEPTH_M * 1000} mm Michal + 4 mm entry)"}
    via = T_of(lift["tcp_pose"]).copy(); Ta = T_of(above["tcp_pose"])
    via[:3, 3] = (via[:3, 3] + Ta[:3, 3]) / 2; via[2, 3] = max(T_of(lift["tcp_pose"])[2, 3], Ta[2, 3])
    return out, [("sc_via_carry", via)], notes, taught, events


# ---------------------------------------------------------------- IK + gates
def solve(w, targets, seeds, taught=None):
    taught = taught or {}
    res, q_prev = [], np.array(seeds["start"]["joints"][:6], float)
    for name, T, anchor in targets:
        if name in taught:
            q, e_mm, e_deg = np.array(taught[name][:6], float), 0.0, 0.0
            F = w.fk_tcp(q); e_mm = float(np.linalg.norm(F[:3, 3] - T[:3, 3]) * 1000)
        elif name in ("start", "home"):
            q = np.array(seeds[name]["joints"][:6], float); e_mm = e_deg = 0.0
        else:
            ref = seeds.get(name, {}).get("joints")
            best = None
            cand = [q_prev] + ([np.array(ref[:6], float)] if ref else [])
            cand += [c + np.r_[0, 0, 0, 0, 0, d] for c in list(cand) for d in (math.pi, -math.pi)]
            for s0 in cand:
                s0 = RP._in_limits(s0)
                qq, em, ed = RP.ik(w, T, s0, q_ref=q_prev)
                qq = RP._in_limits(RP._nearest_turn(qq, q_prev))
                score = em + ed + 0.01 * float(np.abs(np.degrees(qq - q_prev)).max())
                if best is None or score < best[0]:
                    best = (score, qq, em, ed)
            _, q, e_mm, e_deg = best
        res.append({"name": name, "anchor": anchor, "q": q, "T": T, "ik_mm": e_mm, "ik_deg": e_deg})
        q_prev = q
    # second pass, backwards: a pose whose forward IK failed is re-solved from the next pose's solution (a hover above a vertical grasp
    # is found from the grasp branch, not from home)
    for k in range(len(res) - 2, 0, -1):
        r, nxt = res[k], res[k + 1]
        if r["name"] in taught or r["name"] in ("start", "home") or (r["ik_mm"] <= MAX_IK_MM and r["ik_deg"] <= MAX_IK_DEG):
            continue
        qq, em, ed = RP.ik(w, r["T"], RP._in_limits(nxt["q"]), q_ref=nxt["q"])
        qq = RP._in_limits(RP._nearest_turn(qq, nxt["q"]))
        if em + ed < r["ik_mm"] + r["ik_deg"]:
            r.update(q=qq, ik_mm=em, ik_deg=ed)
    return res


def gates(w, sol, vias_q):
    rep, ok = [], True
    prev = None
    for r in sol:
        q = r["q"]; F = w.fk_tcp(q); p = pose_of(F)
        g = guard.check_target(p, None, "look")
        j5 = math.degrees(q[4])
        line = {"name": r["name"], "tcp_mm": [round(v * 1000, 1) for v in p[:3]], "ik_mm": round(r["ik_mm"], 3), "ik_deg": round(r["ik_deg"], 3),
                "guard_ok": g.ok, "guard": g.reasons, "j5_deg": round(j5, 1), "j5_margin_ok": abs(j5) >= J5_MARGIN_DEG}
        if r["name"] not in ("start", "home") and (r["ik_mm"] > MAX_IK_MM or r["ik_deg"] > MAX_IK_DEG):
            line["ik_fail"] = True; ok = False
        if not g.ok:
            ok = False
        if prev is not None:
            dq = np.degrees(q - prev)
            line["dq_max_deg"] = round(float(np.abs(dq).max()), 1)
            line["j6_step_deg"] = round(float(dq[5]), 1)
            line["continuity_ok"] = line["dq_max_deg"] <= MAX_STEP_DEG
            line["j6_short_ok"] = abs(dq[5]) <= J6_MAX_STEP_DEG
            sw = RP.swept(w, prev, q)
            line["swept_ok"], line["swept_z_min_mm"] = sw["ok"], sw["tcp_z_min_mm"]
            ok = ok and line["continuity_ok"] and line["j6_short_ok"] and sw["ok"]
        rep.append(line)
        prev = q
    return ok, rep


MIN_CLEAR_M = 0.003
CONTACT_EXCLUDE = {"approach1": ("plug_sc_parked",), "grasp1": ("plug_sc_parked",), "pull_out": ("plug_sc_parked",)}


def collision_gate(chain, n=15):
    """trajplan scene (code/vision/trajplan/geometry.py: board, NIC, SC adapter, holders, parked plugs from the USD bounds) vs the WSG housing
    and jaws at every pose and along every joint segment; the parked SC plug is excluded where the jaws hold it. The carried SC plug is not
    modelled (the scene's carried-plug box is the SFP's). -> (ok, [line]) or (None, reason) when the scene cannot be built"""
    try:
        sys.path.insert(0, str(ROOT / "code" / "vision" / "trajplan"))
        from geometry import Scene
        sc = Scene()
    except Exception as e:  # noqa: BLE001
        return None, [f"trajplan scene unavailable: {type(e).__name__}: {e}"]
    out, ok, prev = [], True, None
    for name, q in chain:
        q = np.asarray(q, float)
        excl = CONTACT_EXCLUDE.get(name, ())
        width = 0.012 if name in ("grasp1", "pull_out") else 0.1 if name == "approach1" else 0.025
        qs = [q] if prev is None else [prev[1] + (q - prev[1]) * t for t in np.linspace(0, 1, n)[1:]]
        best = (1e9, "", "")
        for qq in qs:
            cl = sc.clearance(qq, width, exclude=tuple(set(excl) | set(CONTACT_EXCLUDE.get(prev[0], ()) if prev else ())))
            g = min(cl, key=lambda k: cl[k][0])
            if cl[g][0] < best[0]:
                best = (cl[g][0], g, cl[g][1])
        good = best[0] >= MIN_CLEAR_M
        ok &= good
        out.append({"to": name, "clear_mm": round(best[0] * 1000, 1), "obj": best[1], "part": best[2], "ok": good})
        prev = (name, q)
    return ok, out


def carry_via(w, sol, via_T):
    lift = next(r for r in sol if r["name"] == "lift_up")
    q, em, ed = RP.ik(w, via_T, RP._in_limits(lift["q"]), q_ref=lift["q"])
    return RP._in_limits(RP._nearest_turn(q, lift["q"])), em, ed


def build(w, targets, vias, notes, seeds, taught):
    sol = solve(w, targets, seeds, taught)
    via = carry_via(w, sol, vias[0][1])
    ok, rep = gates(w, sol, via)
    if via[1] > MAX_IK_MM or via[2] > 3.0:
        ok = False; notes["via_ik_fail"] = [via[1], via[2]]
    names = [r["name"] for r in sol]
    k = names.index("lift_up") + 1
    chain = [(r["name"], r["q"]) for r in sol[:k]] + [("sc_via_carry", via[0])] + [(r["name"], r["q"]) for r in sol[k:]]
    cok, crep = collision_gate(chain)
    notes["collision_gate"] = {"ok": cok, "segments": crep}
    if cok is False:
        ok = False
    j6 = float(sum(abs(g.get("j6_step_deg", 0.0)) for g in rep))
    return sol, via, ok, rep, j6, notes


# ---------------------------------------------------------------- write
def write(out, w, sol, via, events, how, sim_only, notes, gate_ok, gate_rep, source):
    out.mkdir(parents=True, exist_ok=True)
    items, t = [], 0.0
    def pose_item(r):
        F = w.fk_tcp(r["q"])
        return {"kind": "pose", "name": r["name"], "t_s": t, "joints": [float(v) for v in r["q"]], "tcp_pose": pose_of(F),
                "tcp_target": pose_of(r["T"]), "anchor": r["anchor"], "gripper_width_m": None}
    def grip_item(r, wf, why):
        return {"kind": "gripper", "op": "move", "asked_width_m": wf[0], "asked_force_n": wf[1], "t_s": t, "joints": [float(v) for v in r["q"]],
                "tcp_pose": pose_of(w.fk_tcp(r["q"])), "note": why}
    for r in sol:
        t += 1.0
        items.append(pose_item(r))
        if r["name"] == "start":
            items.append(grip_item(r, OPEN_START, "open before the approach (as the SFP program)"))
        if r["name"] == "grasp1":
            items.append(grip_item(r, events["close"], "close on the SC body (force <= 40 N, KIT-ADR-008 am.11)"))
        if r["name"] == "lin_insert_deep":
            items.append(grip_item(r, events["release"], "release in Port B (partial open as the SFP program)"))
    (out / "key_poses.json").write_text(json.dumps({"run_id": out.name, "items": items, "frames": [], "note": how}, indent=1))
    vq, vem, ved = via
    (out / "side_approach.json").write_text(json.dumps({"note": f"{how}; carry via lift_up -> above the midpoint -> lin_pre_insert (IK {vem:.3f} mm "
                                                                 f"{ved:.2f} deg)", "via": [{"name": "sc_via_carry", "joints": [float(v) for v in vq],
                                                                 "tcp_fk_mm": [round(v * 1000, 1) for v in w.fk_tcp(vq)[:3, 3]]}]}, indent=1))
    (out / "stages.json").write_text(json.dumps({"name": "SC (holder_sc -> Port B)", "plug": "sc", "grasp": "approach1", "pull_out_end": "lift_up",
                                                 "pre_insert": "lin_at_port2", "insert": "insert"}, indent=1))
    wb = board_ref.world_board()
    rec = board_ref.board_ref_record(wb["xy"], wb["yaw_deg"], how)
    rec.update({"trajectory_for_replay": False, "plug": "sc", "sim_only": bool(sim_only), "source": source, "gates_ok": gate_ok,
                "trajectory_note": "no dense trajectory: key poses only (rounds.py uses the key poses and side_approach.json)"})
    if sim_only:
        rec["sim_only_reason"] = "grasp and seat computed from the world model, not taught: refused on the real cell (board_ref.check_program_board)"
    (out / "board_ref.json").write_text(json.dumps(rec, indent=1))
    (out / "build.json").write_text(json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "how": how, "notes": notes, "gates_ok": gate_ok,
                                                "gates": gate_rep, "events": events}, indent=1, default=float))
    lines = [f"# {out.name}", "", ("**SIM ONLY**: the grasp and the seat are computed from the world model, not taught. board_ref.json "
             "`sim_only: true`; every live entry point refuses it (board_ref.check_program_board). " if sim_only else "") +
             f"Built by `code/vision/retarget/sc_program.py` ({how}). Run with `rounds.py --plug sc --program programs/{out.name}`.", "",
             "| pose | anchor | TCP mm | IK mm / deg | J5 deg | max dq deg | J6 step | guard | swept |", "|---|---|---|---|---|---|---|---|---|"]
    for g in gate_rep:
        lines.append(f"| {g['name']} | {next(r['anchor'] for r in sol if r['name'] == g['name'])} | {g['tcp_mm']} | {g['ik_mm']} / {g['ik_deg']} | "
                     f"{g['j5_deg']}{'' if g['j5_margin_ok'] else ' (<10)'} | {g.get('dq_max_deg', '-')} | {g.get('j6_step_deg', '-')} | "
                     f"{'OK' if g['guard_ok'] else 'REJECT'} | {g.get('swept_ok', '-')} |")
    lines += ["", f"Gripper: close {events['close'][0] * 1000:.0f} mm {events['close'][1]:.0f} N at grasp1; release {events['release'][0] * 1000:.0f} mm "
              f"{events['release'][1]:.0f} N at lin_insert_deep; open {OPEN_START[0] * 1000:.0f} mm at start.",
              f"Insert depth (insert -> lin_insert_deep) {np.linalg.norm(sol[[r['name'] for r in sol].index('insert')]['T'][:3, 3] - sol[[r['name'] for r in sol].index('lin_insert_deep')]['T'][:3, 3]) * 1000:.1f} mm: "
              "SC seat 14 mm below the mouth (Michal insert_plugs.py:256, seated window 12-17 mm :323) + 4 mm entry.", "",
              "Notes: " + json.dumps(notes), "", f"Gates: {'PASS' if gate_ok else 'FAIL'} (build.json)."]
    (out / "README.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("from-world"); a1.add_argument("--out", required=True)
    a1.add_argument("--grasp-axis", choices=("plug", "vertical"), default="vertical", help="vertical (default, the reviewed draft) | plug: along the 45 deg axis of the parked plug in Michal's model")
    a1.add_argument("--grasp-tilt-deg", type=float, default=0.0, help="tilt the holder-side poses about the jaw axis (J5 margin)")
    a2 = sub.add_parser("from-teach"); a2.add_argument("run"); a2.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    w = W.World.load()
    seeds = seed_poses()
    out = pathlib.Path(a.out); out = out if out.is_absolute() else ROOT / out
    if a.cmd == "from-world":
        taught, events, sim_only = {}, {"close": CLOSE, "release": RELEASE}, True
        how, source = "from-world: grasp at sc_grip_parked (+10 mm board x), seat at port_b, vertical top-down; SIM ONLY", "world"
        tries = []
        for js in (1.0, -1.0):
          for ss in (1.0, -1.0):
            targets, vias, notes = world_targets(w, seeds, js, a.grasp_tilt_deg, ss, a.grasp_axis)
            notes["grasp_tilt_deg"] = a.grasp_tilt_deg
            notes["jaw_sign"], notes["seat_sign"] = js, ss
            tries.append(build(w, targets, vias, notes, seeds, taught))
        # the passing build with the least total J6 travel
        tries.sort(key=lambda b: (not b[2], b[4]))
        sol, via, ok, rep, _, notes = tries[0]
        for b in tries:
            print(f"  jaw sign {b[5]['jaw_sign']:+.0f} seat sign {b[5]['seat_sign']:+.0f}: gates {'PASS' if b[2] else 'FAIL'}, J6 travel {b[4]:.0f} deg")
    else:
        run = pathlib.Path(a.run)
        targets, vias, notes, taught, events = teach_targets(w, run, seeds)
        sim_only, how, source = False, f"from-teach {run.name}: taught grasp / lift / above / seated, derived pull_out / entry / retreat", str(run)
        sol, via, ok, rep, _, notes = build(w, targets, vias, notes, seeds, taught)
    write(out, w, sol, via, events, how, sim_only, notes, ok, rep, source)
    bok, binfo = board_ref.check_program_board(out)
    for g in rep:
        print(f"  {g['name']:17s} tcp {g['tcp_mm']} ik {g['ik_mm']:.3f} mm {g['ik_deg']:.2f} deg J5 {g['j5_deg']:6.1f} dq {g.get('dq_max_deg', '-')} "
              f"J6 {g.get('j6_step_deg', '-')} guard {'OK' if g['guard_ok'] else g['guard']} swept {g.get('swept_ok', '-')}")
    print(f"  via sc_via_carry ik {via[1]:.3f} mm {via[2]:.2f} deg")
    cg = notes.get("collision_gate", {})
    for c in cg.get("segments", []):
        print(f"  collision -> {c['to'] if isinstance(c, dict) else c}: " + (f"min {c['clear_mm']} mm ({c['obj']} / {c['part']}) {'OK' if c['ok'] else 'REJECT'}" if isinstance(c, dict) else ""))
    print(f"  collision gate: {cg.get('ok')}")
    print(f"gates {'PASS' if ok else 'FAIL'}; board_ref {'PASS' if bok else 'REFUSED'}: {binfo['reason']}; wrote {out}")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
