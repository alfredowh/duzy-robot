#!/usr/bin/env python3
"""Insertion planner from image analysis (KIT-ADR-008 am.17): fuse the geometric plug-axis estimate (plug_axis.py), the ECC goal-image
estimate (translation), Cosmos Reason's opinion (supervisor/cosmos_axis.py) and the measured yaw response (am.15 J3) into an ordered plan

    1. rotate by -angle about the tool axis   only if |angle| > ROTATE_MIN_DEG and geometry and Cosmos agree on the direction
    2. centre                                 the ECC translation (it registers the scene: holder, board), geometry as a cross-check
    3. straight push along the axis           the taught axis (am.14 add. 3) / the reverse of the pull (am.16)

each step with its evidence and a decision, and an overall decision PROCEED / ROTATE_FIRST / UNSURE (re-look) / ABORT. The planner never
moves anything; the numeric checks still gate every motion (guard, column test, seat). It is called by rounds.py after look 0 at approach1
and at pull_out before the push (integration diff for rounds.py: _analysis/2026-12-12-trajectory-automation/
2026-12-13-insert-planner-rounds.diff, applied by the owner of rounds.py; the plan is logged to insert_plan.jsonl of the run folder).

The angle (`angle_deg`) is the geometric yaw of plug_axis.analyse_cam2: how far the tool is turned about its axis from the aligned view,
measured on the board front edge under the holder (the opening's rim line). Sign and gain from the logged runs 0254 / 0259 (the only
runs that commanded a yaw): angle = +0.85 x the commanded tool yaw (8 looks), so the correction is a tool yaw of -angle / 0.85. That
offline gain is EVIDENCE only: a rotation is executed only through the measured 3x3 response of am.15 (J3, jacobian.correction3 with
the image rotation -angle, cross terms included), because am.16 requires the measured response before any yaw correction is re-enabled.

Decision table (rotation step):
    |angle| <= ROTATE_MIN_DEG                           -> no rotation, PROCEED
    geometry unusable (ok False or conf < GEOM_MIN_CONF) -> no rotation; UNSURE (re-look)
    |angle| > ABORT_DEG                                 -> ABORT (beyond what a correction is trusted for; look at the cell)
    Cosmos direction == geometry direction              -> ROTATE_FIRST (executed only with a measured J3; else logged, translation only)
    Cosmos direction opposite                           -> UNSURE: no rotation, re-look
    Cosmos "aligned" / unsure / unreachable             -> policy NO_CONFIRMATION (named, OPEN for the owner): no rotation;
                                                           PROCEED when |angle| <= ACCEPT_DEG (the am.15 accept limit), else UNSURE
cam1 (put-back / before the grasp): a plug LYING out of the holder -> ABORT.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[2]
ANALYSIS = TASK / "_analysis" / "2026-12-12-trajectory-automation"

ROTATE_MIN_DEG = 0.5        # am.17 brief: rotate only above this
ACCEPT_DEG = 1.0            # am.15: converge on 1.0 deg
ABORT_DEG = 5.0             # Cosmos bin ">5" / a lean the holder cannot explain: do not correct blindly
GEOM_MIN_CONF = 0.5
CENTRE_MM = 0.5             # am.9 / am.15 centre limit
LOG_GAIN = 0.85             # geometric yaw per commanded tool yaw deg, runs 0254 / 0259 (evidence only, see the module text)

PROCEED, ROTATE_FIRST, UNSURE, ABORT = "PROCEED", "ROTATE_FIRST", "UNSURE", "ABORT"


def _sign(v, dead=0.0):
    return 0 if v is None or abs(v) <= dead else (1 if v > 0 else -1)


def _dir_word(s):
    return {-1: "clockwise", 1: "counterclockwise", 0: "aligned", None: "unknown"}[s]


def rotation_command(angle_deg, response=None):
    """tool move that cancels the angle: through the measured J3 when it is there and well conditioned -> (cmd, source, executable)"""
    sys.path.insert(0, str(HERE.parent))
    from servo import jacobian as jac
    ok, why = jac.yaw_response_ok(response) if response else (False, "no measured yaw response (J3) at this pose")
    if ok:
        dx, dy, dyaw = jac.correction3([0.0, 0.0, -float(angle_deg)], response["J3inv"])
        return {"dx_mm": dx, "dy_mm": dy, "dyaw_deg": dyaw}, "measured J3 (correction3 of image rotation -angle)", True, None
    return ({"dx_mm": 0.0, "dy_mm": 0.0, "dyaw_deg": -float(angle_deg) / LOG_GAIN},
            f"offline log gain {LOG_GAIN} (runs 0254/0259), NOT executable: {why}", False, why)


def plan(geom, ecc=None, cosmos=None, response=None, cam1=None, where="approach1", allow_rotate=True):
    """-> {"decision", "angle_deg", "steps": [...], "lines": [...], "policy"}

    geom: plug_axis.analyse_cam2(); ecc: the estimator answer or look residual {dx_mm, dy_mm, dyaw_deg} (translation used, yaw logged);
    cosmos: cosmos_axis.axis_opinion() or None; response: the pose's Jacobian dict (J3 / J3inv) or None; cam1: plug_axis.analyse_cam1()
    or None; allow_rotate False = log the rotation plan, never execute it (the put-back default of am.16)."""
    steps, lines = [], []
    g_ok = bool(geom and geom.get("ok") and geom.get("yaw_deg") is not None and geom.get("conf", 0) >= GEOM_MIN_CONF)
    angle = geom.get("yaw_deg") if geom else None
    ev_geom = {"angle_deg": angle, "lean_deg": geom and geom.get("lean_deg"), "conf": geom and geom.get("conf"),
               "centre_offset_mm": geom and geom.get("centre_offset_mm"), "notes": geom and geom.get("notes")}
    c_sign = cosmos.get("sign") if cosmos else None
    ev_cos = None if cosmos is None else {k: cosmos.get(k) for k in ("aligned", "direction", "magnitude_bin", "sign")}
    policy = None

    # step 0: cam1 sanity (a plug lying out of the holder is not a plan problem)
    if cam1 and cam1.get("state") == "LYING":
        steps.append({"step": "check", "decision": ABORT, "why": f"cam1: plug lying out of the holder (long axis {cam1.get('lying_angle_deg')} deg)",
                      "evidence": {"cam1": cam1}})
        return _finish(ABORT, angle, steps, where, None)

    # step 1: rotate
    rot = {"step": "rotate", "evidence": {"geometry": ev_geom, "cosmos": ev_cos, "ecc_yaw_deg": ecc and ecc.get("dyaw_deg")}, "execute": False}
    if not g_ok:
        rot.update(decision=UNSURE, why="geometry unusable: " + ("; ".join((geom or {}).get("notes") or []) or f"conf {geom and geom.get('conf')}"))
    elif abs(angle) <= ROTATE_MIN_DEG:
        rot.update(decision=PROCEED, why=f"|angle| {abs(angle):.2f} <= {ROTATE_MIN_DEG} deg: no rotation")
    elif abs(angle) > ABORT_DEG:
        rot.update(decision=ABORT, why=f"|angle| {abs(angle):.2f} > {ABORT_DEG} deg: not corrected blindly")
    else:
        g_sign = _sign(angle)
        if c_sign is not None and c_sign == g_sign:
            cmd, src, executable, why_not = rotation_command(angle, response)
            rot.update(decision=ROTATE_FIRST, command=cmd, command_source=src,
                       execute=bool(executable and allow_rotate),
                       why=f"geometry {angle:+.2f} deg ({_dir_word(g_sign)}) and Cosmos ({cosmos.get('direction')}, {cosmos.get('magnitude_bin')}) agree")
            if not executable:
                rot["why"] += f"; NOT executed: {why_not}; translation only"
            elif not allow_rotate:
                rot["why"] += "; NOT executed: rotation disabled at this place (am.16 put-back default); logged"
        elif c_sign is not None and c_sign == -g_sign:
            rot.update(decision=UNSURE, why=f"geometry {angle:+.2f} deg ({_dir_word(g_sign)}) and Cosmos ({cosmos.get('direction')}) disagree: "
                                            "no rotation, re-look")
        else:
            policy = "NO_CONFIRMATION"
            what = "unreachable" if cosmos is None else ("says aligned" if c_sign == 0 else "unsure")
            d = PROCEED if abs(angle) <= ACCEPT_DEG else UNSURE
            rot.update(decision=d, why=f"geometry {angle:+.2f} deg, Cosmos {what}: no rotation (policy NO_CONFIRMATION, open); "
                                       + ("within the accept limit" if d == PROCEED else f"> {ACCEPT_DEG} deg: re-look"))
    steps.append(rot)

    # step 2: centre (ECC translation decides; geometry is a cross-check)
    cen = {"step": "centre", "evidence": {"ecc": ecc and {k: ecc.get(k) for k in ("dx_mm", "dy_mm")}, "geometry_mm": ev_geom["centre_offset_mm"]}}
    if ecc is None and where == "pull_out":
        cen.update(decision=PROCEED, why="no centring at the put-back: the straight reverse of the pull at the grasp total (am.16)")
    elif ecc and ecc.get("dx_mm") is not None:
        n = math.hypot(float(ecc["dx_mm"]), float(ecc["dy_mm"]))
        cen.update(command={"dx_mm": float(ecc["dx_mm"]), "dy_mm": float(ecc["dy_mm"])}, residual_mm=n,
                   decision=PROCEED, why=f"ECC residual {n:.2f} mm " + ("(within " if n <= CENTRE_MM else "(correct, limit ") + f"{CENTRE_MM} mm)")
    else:
        cen.update(decision=UNSURE, why="no ECC translation: re-look")
    steps.append(cen)

    # step 3: push straight along the axis
    steps.append({"step": "push", "decision": PROCEED, "why": "straight along the taught axis after rotate/centre; guard, seat and column checks gate it",
                  "evidence": {}})

    order = [ABORT, UNSURE, ROTATE_FIRST, PROCEED]
    dec = min((s["decision"] for s in steps), key=order.index)
    return _finish(dec, angle, steps, where, policy)


def _finish(dec, angle, steps, where, policy):
    out = {"decision": dec, "angle_deg": angle, "where": where, "policy": policy, "steps": steps}
    out["lines"] = plan_lines(out)
    return out


def plan_lines(p):
    """report.md style lines"""
    a = p.get("angle_deg")
    out = [f"- insert plan at {p['where']}: {p['decision']} (angle {'-' if a is None else f'{a:+.2f}'} deg"
           + (f", policy {p['policy']}" if p.get("policy") else "") + ")"]
    for i, s in enumerate(p["steps"], 1):
        cmd = s.get("command")
        c = ""
        if cmd:
            c = " cmd (" + ", ".join(f"{k} {v:+.2f}" for k, v in cmd.items()) + ")"
            if s.get("step") == "rotate":
                c += f" [{s.get('command_source')}] execute {s.get('execute')}"
        out.append(f"  - {i}. {s['step']}: {s['decision']}{c}: {s.get('why', '')}")
    return out


def compact_cosmos(c):
    if c is None:
        return "no answer"
    v = "".join({True: "A", False: "R", None: "?"}[x["aligned"]] for x in c.get("votes", []))
    return f"{c.get('direction') or 'unsure'} {c.get('magnitude_bin') or ''} ({v})".strip()


# ------------------------------------------------------------------ offline replay on the saved runs
def replay(out_md=None, cosmos_cache=None, ask_cosmos=True, log=print):
    """the planner on every real approach1 look of today: geometry, the logged ECC look, Cosmos (cached), the plan"""
    import cv2
    import numpy as np
    import plug_axis as PA
    sys.path.insert(0, str(HERE.parent / "supervisor"))
    import cosmos_axis as CA
    jac = PA.load_jac("approach1")
    cache_p = pathlib.Path(cosmos_cache or (ANALYSIS / "2026-12-13-insert-planner-cosmos.json"))
    cache = json.loads(cache_p.read_text()) if cache_p.is_file() else {}
    rows = []
    for run, rnd, look, f in PA.approach1_frames():
        key = f"{run}/r{rnd}_i{look}"
        g = PA.analyse_cam2(cv2.imread(f), jac=jac, label=key)
        ecc_l = PA.logged_look_yaw(PA.RUNS / run).get((rnd, look))
        ecc = None if not ecc_l else {"dx_mm": ecc_l[0], "dy_mm": ecc_l[1], "dyaw_deg": ecc_l[2]}
        if key not in cache and ask_cosmos:
            cache[key] = CA.axis_opinion(pathlib.Path(f).read_bytes())
            cache_p.write_text(json.dumps(cache, indent=1, default=float))
            log(f"cosmos {key}: {compact_cosmos(cache[key])}")
        c = cache.get(key)
        p = plan(g, ecc=ecc, cosmos=c, response=jac, where="approach1")
        rows.append({"key": key, "run": run, "frame": f"r{rnd}_1_approach1_i{look}", "geom": g, "ecc": ecc, "cosmos": c, "plan": p})
    if out_md:
        write_replay(rows, out_md)
    return rows


def agreement(rows):
    """Cosmos vs geometry: on frames with |geom| > ROTATE_MIN_DEG the direction; on frames with |geom| <= ROTATE_MIN_DEG 'aligned'"""
    rot = [(r["geom"]["yaw_deg"], r["cosmos"]) for r in rows if r["geom"].get("yaw_deg") is not None and r["cosmos"]]
    big = [(a, c) for a, c in rot if abs(a) > ROTATE_MIN_DEG]
    small = [(a, c) for a, c in rot if abs(a) <= ROTATE_MIN_DEG]
    d_ok = sum(1 for a, c in big if c.get("sign") == _sign(a))
    a_ok = sum(1 for a, c in small if c.get("sign") == 0)
    return {"rotated_n": len(big), "rotated_direction_agree": d_ok, "aligned_n": len(small), "aligned_agree": a_ok,
            "answered": len(rot), "all": len(rows), "overall": (d_ok + a_ok) / len(rot) if rot else None}


def write_replay(rows, out_md):
    import numpy as np
    fm = lambda v: "-" if v is None else f"{v:+.2f}"  # noqa: E731
    L = ["| run | frame | geom angle (deg) | lean (deg) | ECC yaw (deg) | Cosmos | plan |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        g, p = r["geom"], r["plan"]
        rot = next((st for st in p["steps"] if st["decision"] == p["decision"]), {})   # the step that set the decision
        L.append(f"| {r['run'][20:]} | {r['frame']} | {fm(g.get('yaw_deg'))} | {fm(g.get('lean_deg'))} | {fm(r['ecc'] and r['ecc']['dyaw_deg'])} | "
                 f"{compact_cosmos(r['cosmos'])} | {p['decision']}" + (f" ({rot.get('step')}: {rot.get('why', '')[:90]})" if p["decision"] != PROCEED else "") + " |")
    pairs = np.array([(r["geom"]["yaw_deg"], r["ecc"]["dyaw_deg"]) for r in rows if r["ecc"] and r["geom"].get("yaw_deg") is not None])
    ag = agreement(rows)
    dec = {}
    for r in rows:
        dec[r["plan"]["decision"]] = dec.get(r["plan"]["decision"], 0) + 1
    stats = {"frames": len(rows), "decisions": dec, "cosmos_agreement": ag}
    if len(pairs) >= 3:
        g, x = pairs[:, 0], pairs[:, 1]
        stats["geom_vs_ecc"] = {"n": int(len(pairs)), "corr": float(np.corrcoef(g, x)[0, 1]), "slope": float(np.polyfit(x, g, 1)[0]),
                                "mean_abs_diff_deg": float(np.mean(np.abs(g - x)))}
    pathlib.Path(out_md).with_suffix(".table.md").write_text("\n".join(L) + "\n\n```json\n" + json.dumps(stats, indent=1) + "\n```\n")
    return stats


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", action="store_true", help="plan every real approach1 look of today (Cosmos answers cached)")
    ap.add_argument("--no-cosmos", action="store_true", help="replay with the cached Cosmos answers only")
    ap.add_argument("--out", default=str(ANALYSIS / "2026-12-13-insert-planner-replay.md"))
    ap.add_argument("frames", nargs="*", help="plan single cam2 frames (geometry + Cosmos, no ECC)")
    a = ap.parse_args(argv)
    if a.replay:
        rows = replay(out_md=a.out, ask_cosmos=not a.no_cosmos)
        print(json.dumps(agreement(rows)))
        return 0
    import cv2
    import plug_axis as PA
    sys.path.insert(0, str(HERE.parent / "supervisor"))
    import cosmos_axis as CA
    for f in a.frames:
        g = PA.analyse_cam2(cv2.imread(f), jac=PA.load_jac("approach1"), label=f)
        c = None if a.no_cosmos else CA.axis_opinion(pathlib.Path(f).read_bytes())
        p = plan(g, cosmos=c, response=PA.load_jac("approach1"))
        print("\n".join(p["lines"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
