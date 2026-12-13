#!/usr/bin/env python3
"""The fastest trajectory search in the station-now world: numeric gates first, Isaac renders, Cosmos Reason decides (KIT-ADR-008 am.20).

    ~/venvs/sim/bin/python code/vision/trajplan/search.py [--src programs/pullplace-reference-world-1020] [--out programs/...-<HHMM>-cosmos]
                                                          [--no-render] [--no-cosmos] [--work local-only/trajplan/<HHMM>]

1. Coarse pass: per free keypoint the taught pose and up to 7 offsets (candidates.COARSE: +-15 mm in x / y, +15 mm z, +-8 deg about
   the tool axis); every candidate through the hard gates (candidates.check). Contact keypoints: the taught pose only.
2. One Isaac render batch on the Brev L40S (render.py: a second headless sim_server, the shared sim untouched) of every numerically
   valid candidate, plus two calibration controls (a deliberate NIC collision = negative, a clear free-space pose = positive).
3. Per keypoint in path order: the gates again against the joints chosen so far, then Cosmos (cosmos_judge.judge, 3 votes) on the
   valid candidates in numeric-score order; EARLY STOP at the first candidate with >= 2 of 3 good votes and a fine margin (clearance
   >= MARGIN_FINE_M, or no worse than the taught pose where that is closer).
4. Fine pass only for keypoints without such a pick: half-step offsets around the best valid, not vetoed candidate, one more render
   batch, Cosmos again.
5. Final chain check with every choice in place (a choice that now fails a gate falls back to the taught pose), then the new program
   (a copy of the source with the chosen joints and TCP poses, board_ref.json with the current world sha) and trajplan_report.md.

A keypoint whose every candidate Cosmos vetoed keeps its taught pose (numerically valid) and is listed as VETOED in the report: the
numbers allow it, the model does not like it, the person decides. Without renders or Cosmos (--no-render / --no-cosmos, server down)
the choice is the best numeric candidate and the report says that Cosmos did not decide.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import candidates as C  # noqa: E402
from geometry import Scene  # noqa: E402
from world import pose7_from_T  # noqa: E402

TASK = HERE.parents[2]
MARGIN_FINE_M = 0.015
MAX_PER_KP = 7
WHAT = {
    "pre_connector1": ("the open gripper hovers above the board before the grasp; the SFP plug stands in its holder", ()),
    "approach1": ("the open gripper is lowered around the SFP plug standing in its holder, ready to close", ("plug", "holder")),
    "pull_out": ("the gripper holds the SFP plug and has just pulled it up out of its holder", ("holder", "plug")),
    "lin_at_port2": ("the gripper holds the SFP plug in front of Port A (the upper SFP cage of the NIC) for the insertion", ("nic", "port")),
    "insert": ("the gripper pushes the SFP plug into Port A", ("nic", "port")),
    "lin_insert_final": ("the gripper pushes the SFP plug into Port A", ("nic", "port")),
    "lin_insert_deep": ("the SFP plug is fully pushed into Port A", ("nic", "port")),
}
CARRY_WHAT = ("the gripper carries the SFP plug through free space from its holder towards Port A on the NIC", ())
PORT_KPS = ("lin_at_port2", "insert", "lin_insert_final", "lin_insert_deep")


def what_of(name):
    return WHAT.get(name, CARRY_WHAT)


def margin_ok(c: C.Candidate, base: C.Baseline) -> bool:
    d = min(c.metrics.get("clear_mm", 0), c.metrics.get("seg_clear_mm", 0)) / 1000.0
    return d >= min(MARGIN_FINE_M, base.point_clear[c.kp] - 0.001)


# ---------------------------------------------------------------- controls
def negative_control(scene: Scene, kps: list):
    """lift_up pushed towards the NIC card until the plug overlaps it by >= 5 mm (gate-failing by construction)"""
    kp = next(k for k in kps if k.name == "lift_up")
    nic = scene.obstacles["nic"][2]
    target = (nic.T @ np.r_[nic.center, 1])[:3]
    plug = scene.plug_box(kp.q)
    p0 = (plug.T @ np.r_[plug.center, 1])[:3]
    u = (target - p0) / np.linalg.norm(target - p0)
    for s in np.arange(0.01, 0.25, 0.005):
        off = (u[0] * s * 1000, u[1] * s * 1000, u[2] * s * 1000, 0.0)
        T, q, e_mm, e_deg = C.solve(scene, kp, off)
        d = scene.clearance(q, kp.width, True)["nic"][0]
        if d < -0.005:
            c = C.Candidate(kp.name, "control:negative", tuple(round(v, 1) for v in off), q, T)
            c.metrics.update({"clear_mm": round(d * 1000, 1), "clear_obj": "nic"})
            return c
    return None


def positive_control(kps: list):
    kp = next(k for k in kps if k.name == "side_w1_retreat")
    c = C.Candidate(kp.name, "control:positive", (0, 0, 0, 0), kp.q, kp.T)
    return c


# ---------------------------------------------------------------- render order
def stills_for(kps: list, per_kp: dict, controls=()) -> list:
    """the replay order of a render batch: hover candidates (open), approach1 (open), the grasp closes (pass), pull_out, then the
    carried candidates; controls after the carried ones (the plug is held)"""
    out = []
    for kp in kps:
        for c in per_kp.get(kp.name, []):
            out.append({"cid": c.cid, "joints": c.q, "width": kp.width})
        if kp.name == "approach1":
            out.append({"cid": None, "label": "grasp1 close", "joints": kp.q, "width": C.WIDTH_HELD})
        if kp.name == "lift_up":
            for c in controls:
                out.append({"cid": c.cid, "joints": c.q, "width": C.WIDTH_HELD})
            out.append({"cid": None, "label": "lift_up back", "joints": kp.q, "width": C.WIDTH_HELD})
    return out


# ---------------------------------------------------------------- the search
def judge_candidate(c, kps_by_name, images, judge_fn, verdicts, log):
    kp = kps_by_name[c.kp]
    what, expected = what_of(c.kp)
    t0 = time.monotonic()
    v = judge_fn(images, what, c.kp in PORT_KPS, expected, c) if images is not None else None
    verdicts[c.cid] = {"verdict": v, "s": round(time.monotonic() - t0, 2), "rendered": images is not None}
    log(f"  cosmos {c.cid} {c.offset}: " + ("no render" if images is None else "unreachable" if v is None else
        f"good={v['good']} {v['n_good']}/{v['n_bad']} conf {v['confidence']} - {(v.get('reasons') or [''])[0][:90]}"))
    return v


def decide(kp, cands, base, imgs, judge_fn, verdicts, kps_by_name, log):
    """early stop on good + fine margin; returns (pick | None, fallback list)"""
    good_low, unsure = None, []
    for c in cands:
        v = verdicts[c.cid]["verdict"] if c.cid in verdicts else judge_candidate(c, kps_by_name, imgs(c.cid), judge_fn, verdicts, log)
        if v is not None and v["good"] is True:
            if margin_ok(c, base):
                return c, "cosmos good, margin fine (early stop)"
            good_low = good_low or c
        elif v is None or v["good"] is None:
            unsure.append(c)
    if good_low is not None:
        return None, ("good_low", good_low)
    return None, ("unsure", unsure[0]) if unsure else ("vetoed", None)


def search(scene: Scene, kps: list, render_fn, judge_fn, log=print, fine=True) -> dict:
    """render_fn(stills, tag) -> {"images": {cid: images | None}, "contacts": {cid: [...]}, "meta": {...}};
    judge_fn(images, what, port, expected, candidate) -> verdict | None"""
    T0 = time.monotonic()
    kbn = {k.name: k for k in kps}
    base = C.baseline(scene, kps)
    timing = {}
    t = time.monotonic()
    coarse = {}
    all_cands = {}
    for kp in kps:
        cs = C.make_candidates(scene, kp, tag="c")
        for c in cs:
            C.check(scene, c, kps, {}, base)
            all_cands[c.cid] = c
        valid = sorted([c for c in cs if c.ok], key=lambda c: -c.score)[:MAX_PER_KP]
        coarse[kp.name] = valid
    timing["numeric_coarse_s"] = round(time.monotonic() - t, 2)
    controls = [c for c in (negative_control(scene, kps), positive_control(kps)) if c is not None]
    for c in controls:
        all_cands[c.cid] = c
        if c.cid == "control:positive":
            C.check(scene, c, kps, {}, base)
    t = time.monotonic()
    r1 = render_fn(stills_for(kps, coarse, controls), "coarse")
    timing["render_coarse_s"] = round(time.monotonic() - t, 1)
    images = dict(r1.get("images", {}))
    contacts = dict(r1.get("contacts", {}))
    verdicts = {}
    t = time.monotonic()
    for c in controls:
        judge_candidate(c, kbn, images.get(c.cid), judge_fn, verdicts, log)
    chosen, picks, why, pending = {}, {}, {}, []
    for kp in kps:
        cands = []
        for c in coarse[kp.name]:
            C.check(scene, c, kps, chosen, base)
            if c.ok and not contacts.get(c.cid):
                cands.append(c)
        cands.sort(key=lambda c: -c.score)
        log(f"{kp.name}: {len(cands)} valid of {sum(1 for x in all_cands.values() if x.kp == kp.name and x.cid.startswith(kp.name + ':c'))}")
        pick, fb = decide(kp, cands, base, lambda cid: images.get(cid), judge_fn, verdicts, kbn, log)
        if pick is None and fine and kp.free and cands:
            pending.append((kp, cands, fb))
            pick = fb[1] if fb[1] is not None else cands[0]
            why[kp.name] = f"provisional ({fb[0]}), fine pass pending"
        elif pick is None:
            pick = fb[1] if fb[1] is not None else (cands[0] if cands else None)
            why[kp.name] = {"good_low": "cosmos good, margin below the fine margin", "unsure": "cosmos unsure / not reached: best numeric",
                            "vetoed": "VETOED: cosmos rejected every valid candidate; taught pose kept"}[fb[0]]
            if fb[0] == "vetoed" or pick is None:
                pick = next((c for c in all_cands.values() if c.kp == kp.name and c.offset == (0, 0, 0, 0)), None)
        else:
            why[kp.name] = fb
        picks[kp.name] = pick
        if pick is not None:
            chosen[kp.name] = pick.q
    timing["cosmos_coarse_s"] = round(time.monotonic() - t, 1)
    # fine pass
    if pending:
        t = time.monotonic()
        fine_c = {}
        for kp, cands, fb in pending:
            center = fb[1] if fb[1] is not None else cands[0]
            offs = C.fine_offsets(center.offset)
            fc = C.make_candidates(scene, kp, offsets=offs, tag="f")
            ok = []
            for c in fc:
                C.check(scene, c, kps, chosen, base)
                all_cands[c.cid] = c
                if c.ok:
                    ok.append(c)
            fine_c[kp.name] = sorted(ok, key=lambda c: -c.score)[:MAX_PER_KP]
        timing["numeric_fine_s"] = round(time.monotonic() - t, 2)
        t = time.monotonic()
        r2 = render_fn(stills_for(kps, {**{k: [picks[k]] for k in picks if picks[k] is not None and picks[k].q is not None}, **fine_c}),
                       "fine")
        timing["render_fine_s"] = round(time.monotonic() - t, 1)
        images.update({k: v for k, v in r2.get("images", {}).items() if k.split(":")[1].startswith("f")})
        contacts.update(r2.get("contacts", {}))
        t = time.monotonic()
        for kp, cands, fb in pending:
            fc = [c for c in fine_c.get(kp.name, []) if not contacts.get(c.cid)]
            pick, fb2 = decide(kp, fc, base, lambda cid: images.get(cid), judge_fn, verdicts, kbn, log)
            if pick is not None:
                why[kp.name] = "fine pass: cosmos good, margin fine"
            else:
                order = [fb2, fb]
                gl = [x[1] for x in order if x[0] == "good_low" and x[1] is not None]
                un = [x[1] for x in order if x[0] == "unsure" and x[1] is not None]
                k = ("good_low", max(gl, key=lambda c: c.score)) if gl else ("unsure", max(un, key=lambda c: c.score)) if un else None
                if k is not None:
                    pick = k[1]
                    why[kp.name] = "cosmos good, margin below the fine margin" if k[0] == "good_low" else "cosmos unsure / not reached: best numeric"
                else:
                    pick = next((c for c in all_cands.values() if c.kp == kp.name and c.offset == (0, 0, 0, 0)), None)
                    why[kp.name] = "VETOED: cosmos rejected every valid candidate (coarse and fine); taught pose kept"
            picks[kp.name] = pick
            chosen[kp.name] = pick.q
        timing["cosmos_fine_s"] = round(time.monotonic() - t, 1)
    # final chain check with every choice in place
    for _ in range(3):
        changed = False
        for kp in kps:
            c = picks[kp.name]
            C.check(scene, c, kps, chosen, base)
            if not c.ok and c.offset != (0, 0, 0, 0):
                nom = next(x for x in all_cands.values() if x.kp == kp.name and x.offset == (0, 0, 0, 0))
                log(f"final check: {c.cid} fails {c.failed()} with its neighbours: taught pose instead")
                why[kp.name] = f"final chain check failed {c.failed()}: taught pose"
                picks[kp.name], chosen[kp.name] = nom, nom.q
                changed = True
        if not changed:
            break
    final = {kp.name: C.check(scene, picks[kp.name], kps, chosen, base).ok for kp in kps}
    chain = []
    for i in range(len(kps) - 1):
        s = C.segment(scene, chosen[kps[i].name], chosen[kps[i + 1].name], kps[i], kps[i + 1])
        chain.append({"from": kps[i].name, "to": kps[i + 1].name, "clear_mm": round(s["clear_m"] * 1000, 1), "obj": s["clear_obj"],
                      "j5_min": round(s["j5_min_deg"], 2), "step_max": round(s["step_max_deg"], 1), "swept_bad": s["swept_bad"]})
    timing["total_s"] = round(time.monotonic() - T0, 1)
    timing["cosmos_calls"] = sum(1 for v in verdicts.values() if v["rendered"])
    timing["cosmos_call_s_mean"] = round(float(np.mean([v["s"] for v in verdicts.values() if v["rendered"]] or [0])), 2)
    return {"picks": picks, "why": why, "chosen": chosen, "final_ok": final, "chain": chain, "verdicts": verdicts, "contacts": contacts,
            "all": all_cands, "coarse": coarse, "controls": [c.cid for c in controls], "baseline": base, "timing": timing,
            "render_meta": {"coarse": r1.get("meta"), "fine": (r2.get("meta") if pending else None)}}


# ---------------------------------------------------------------- output
def kps_fk(q):
    from world import World
    return World.load().fk_tcp(q)[:3, 3]


def write_program(src, out, kps, res, stamp):
    src, out = C.program_dir(src), C.program_dir(out)
    if out.exists():
        raise SystemExit(f"refused: {out} exists (never overwrite a program)")
    out.mkdir(parents=True)
    kp_json = json.loads((src / "key_poses.json").read_text())
    side = json.loads((src / "side_approach.json").read_text())
    picks = res["picks"]
    moved = {n: c for n, c in picks.items() if c is not None and c.offset != (0, 0, 0, 0)}
    prev_old = None
    for it in kp_json["items"]:
        n = it.get("name")
        if n in moved and it.get("kind") == "pose":
            c = moved[n]
            prev_old = list(it["joints"][:6])
            it["trajplan"] = {"old_joints": prev_old, "old_tcp_pose": it["tcp_pose"], "offset_mm_deg": list(c.offset), "cid": c.cid}
            it["joints"] = [float(v) for v in c.q] + list(it["joints"][6:])
            it["tcp_pose"] = pose7_from_T(c.T)
        elif not n and prev_old is not None and it.get("joints") and np.allclose(it["joints"][:6], prev_old, atol=1e-6):
            last = [x for x in kp_json["items"] if x.get("trajplan")][-1]
            it["joints"], it["tcp_pose"] = list(last["joints"]), list(last["tcp_pose"])
        elif n:
            prev_old = None
    for v in side["via"]:
        if v["name"] in moved:
            c = moved[v["name"]]
            v["trajplan"] = {"old_joints": v["joints"], "offset_mm_deg": list(c.offset), "cid": c.cid}
            v["joints"] = [float(x) for x in c.q]
            v["tcp_fk_mm"] = [round(float(x) * 1000, 1) for x in kps_fk(c.q)]
    note = (f"TRAJPLAN {stamp} (KIT-ADR-008 am.20, code/vision/trajplan/search.py) from {src.relative_to(TASK)}: free-space keypoints "
            f"chosen by numeric gates + Cosmos Reason on Isaac renders; moved: {sorted(moved) or 'none'}. ")
    kp_json["note"] = note + kp_json.get("note", "")
    side["note"] = note + side.get("note", "")
    (out / "key_poses.json").write_text(json.dumps(kp_json, indent=1))
    (out / "side_approach.json").write_text(json.dumps(side, indent=1))
    for f in ("stages.json", "narration-BB.md", "retarget.json", "retarget.log"):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    br = json.loads((src / "board_ref.json").read_text())
    wy = TASK / "code/sim/world/cell04_world.yaml"
    br["world_yaml_sha256"] = hashlib.sha256(wy.read_bytes()).hexdigest()
    try:
        br["world_commit"] = subprocess.run(["git", "-C", str(TASK), "log", "-1", "--format=%h", "--", str(wy)], capture_output=True,
                                            text=True, timeout=20).stdout.strip() or br.get("world_commit")
    except (OSError, subprocess.SubprocessError):
        pass
    br["how"] = note + br.get("how", "")
    br["trajectory_for_replay"] = False
    (out / "board_ref.json").write_text(json.dumps(br, indent=1))
    return out


def report_md(res, src, out, stamp, render_info) -> str:
    L = [f"# Trajectory search {stamp} (KIT-ADR-008 am.20)", "",
         f"Source program `{src}`, output `{out}`. World `code/sim/world/cell04_world.yaml` (station-now board (0.523, 0.007) m, yaw -89.4 deg).",
         "Numeric gates are hard (candidates.py); Cosmos Reason (nvidia/Cosmos-Reason1-7B on the Brev L40S, 3 votes, T 0.3) decides among the "
         "valid candidates and can veto (cosmos_judge.py). Raw answers: `cosmos_raw.jsonl`. Candidate table: `candidates.json`.", "",
         "## Timing", "", "| step | s |", "|---|---|"]
    for k, v in res["timing"].items():
        L.append(f"| {k} | {v} |")
    if render_info:
        L += ["", "Render batches: " + "; ".join(f"{k}: {json.dumps(v)}" for k, v in render_info.items() if v)]
    L += ["", "## Calibration controls", "", "| control | numeric | rendered | Cosmos | reasons |", "|---|---|---|---|---|"]
    for cid in res["controls"]:
        c = res["all"][cid]
        v = res["verdicts"].get(cid, {})
        vv = v.get("verdict")
        verdict = "-" if vv is None else f"{vv['good']} ({vv['n_good']}/{vv['n_bad']})"
        reasons = "" if vv is None else "; ".join(vv.get("reasons", []))[:200].replace("|", "/")
        L.append(f"| {cid} | clear {c.metrics.get('clear_mm')} mm ({c.metrics.get('clear_obj', '')}) | {v.get('rendered')} | {verdict} | {reasons} |")
    neg = res["verdicts"].get("control:negative", {}).get("verdict")
    if neg is not None and neg.get("good") is not False:
        L += ["", "**WARNING: Cosmos did not veto the negative control (a pose that collides with the NIC). Its verdicts below carry no "
              "evidence on contact; the choice is in effect the numeric ranking.**"]
    res["cosmos_calibrated"] = neg is not None and neg.get("good") is False
    L += ["", "## Per keypoint", ""]
    for name, c in res["picks"].items():
        L += [f"### {name}", "", f"Choice: `{c.cid if c else None}` offset {list(c.offset) if c else None} - {res['why'].get(name)}; "
              f"final chain check {'ok' if res['final_ok'].get(name) else 'FAILED'}", "",
              "| candidate | offset dx,dy,dz mm, dyaw deg | gates | clear mm (obj) | seg clear mm | wind deg | J5 deg | PhysX contact | Cosmos good/bad | Cosmos reason |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for x in [x for x in res["all"].values() if x.kp == name and not x.cid.startswith("control")]:
            v = res["verdicts"].get(x.cid, {}).get("verdict")
            gates = "ok" if x.ok else "FAIL " + ",".join(x.failed())
            cv = "-" if x.cid not in res["verdicts"] else ("no answer" if v is None else f"{v['good']} {v['n_good']}/{v['n_bad']}")
            rs = "" if v is None else (v.get("reasons") or [""])[0][:120].replace("|", "/")
            mark = " **chosen**" if c is not None and x.cid == c.cid else ""
            L.append(f"| {x.cid}{mark} | {list(x.offset)} | {gates} | {x.metrics.get('clear_mm')} ({x.metrics.get('clear_obj', '')}) | "
                     f"{x.metrics.get('seg_clear_mm')} | {x.metrics.get('wind_deg', '')} | {x.metrics.get('j5_deg')} | "
                     f"{'; '.join(res['contacts'].get(x.cid, [])) or '-'} | {cv} | {rs} |")
        L.append("")
    L += ["## Chosen chain (joint-linear segments)", "", "| from | to | clear mm (obj) | min abs J5 deg | max joint step deg | swept bad |",
          "|---|---|---|---|---|---|"]
    for s in res["chain"]:
        L.append(f"| {s['from']} | {s['to']} | {s['clear_mm']} ({s['obj']}) | {s['j5_min']} | {s['step_max']} | {s['swept_bad']} |")
    b = res["baseline"]
    L += ["", f"Tool wind grasp -> lin_pre_insert: taught {b.wind_deg:.1f} deg, chosen "
          f"{C.wind(res['_scene'], res['_kps'], res['chosen']):.1f} deg (gate: <= max(120, taught) + 0.5)."]
    return "\n".join(L) + "\n"


def cand_json(res):
    return {"picks": {k: (v.cid if v else None) for k, v in res["picks"].items()}, "why": res["why"],
            "candidates": [c.row() for c in res["all"].values()], "verdicts": {k: {**v, "verdict": v["verdict"] and
                                                                                 {kk: vv for kk, vv in v["verdict"].items() if kk != "raw"}}
                                                                              for k, v in res["verdicts"].items()},
            "contacts": res["contacts"], "chain": res["chain"], "timing": res["timing"], "final_ok": res["final_ok"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=C.PROGRAM)
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-cosmos", action="store_true")
    ap.add_argument("--no-fine", action="store_true")
    a = ap.parse_args(argv)
    stamp = datetime.datetime.now().strftime("%H%M")
    out = a.out or f"programs/pullplace-reference-world-{stamp}-cosmos"
    work = pathlib.Path(a.work or TASK / "local-only" / "trajplan" / datetime.datetime.now().strftime("%Y%m%d-%H%M"))
    work.mkdir(parents=True, exist_ok=True)
    raw_log = work / "cosmos_raw.jsonl"
    logf = open(work / "search.log", "a")

    def log(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    import render
    import cosmos_judge
    render_info = {}

    def render_fn(stills, tag):
        if a.no_render:
            return {"images": {}, "contacts": {}, "meta": {"skipped": True}}
        prog, kmap = render.build_program(stills, name=f"trajplan_{tag}")
        r = render.run_remote(prog, work / tag, tag=f"{work.name}-{tag}", log=log)
        render_info[tag] = {"rc": r["rc"], "seconds": r["seconds"], "stills": len(kmap), "samples": len(prog["samples"])}
        log(f"render {tag}: rc {r['rc']} in {r['seconds']} s, {len(kmap)} stills")
        if r["rc"] != 0:
            raise SystemExit(f"render {tag} failed (rc {r['rc']}): see {work / tag / 'run.log'}; no program written")
        imgs = {cid: render.images(work / tag, k) for k, cid in kmap.items()}
        return {"images": imgs, "contacts": render.contacts_by_candidate(r["report"], kmap), "meta": render_info[tag]}

    def judge_fn(images, what, port, expected, cand):
        if a.no_cosmos:
            return None
        return cosmos_judge.judge(images, what, port, expected, log_path=raw_log, tag=cand.cid)

    scene = Scene()
    kps = C.load_keypoints(scene, a.src)
    res = search(scene, kps, render_fn, judge_fn, log=log, fine=not a.no_fine)
    res["_scene"], res["_kps"] = scene, kps
    outp = write_program(a.src, out, kps, res, stamp)
    (outp / "candidates.json").write_text(json.dumps(cand_json(res), indent=1, default=str))
    (outp / "trajplan_report.md").write_text(report_md(res, a.src, out, stamp, render_info))
    if raw_log.exists():
        shutil.copy2(raw_log, outp / "cosmos_raw.jsonl")
    log(f"program {outp}")
    log(json.dumps(res["timing"]))
    for k, v in res["picks"].items():
        log(f"  {k:24s} {v.cid if v else None:32s} {res['why'].get(k)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
