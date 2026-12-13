#!/usr/bin/env python3
"""Joint sequences for the Isaac Sim replay (C12): writes code/sim/brev/programs/*.json.

  run5_recorded.json   the recorded reference trajectory (trajectories/pullplace_ref.json, 10 Hz, standstills cut)
  run5_direct.json     the same through lift_up -> align_j6 -> lin_pre_insert (the path that hit the NIC bracket on 2026-12-12
                       22:20, pedal STOP): the control case for the clearance check
  run5_side.json       the stage program through the key poses, with the side approach of
                       programs/pullplace-reference/side_approach.json in place of lift_up -> align_j6 -> lin_pre_insert;
                       joint-linear segments at most STEP_RAD per sample (move_l segments are short, so the joint
                       line is close to the straight TCP line; the sweep check reports the TCP).

Each file: {"name", "rate_hz", "samples": [{"k", "joints_rad", "gripper_width_m", "label"}]}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF = ROOT / "programs/pullplace-reference"
OUT = HERE / "programs"
STEP_RAD = np.radians(1.0)
HOLD = 5  # samples held at each key pose / gripper event


def recorded():
    t = json.load(open(ROOT / "code/sim/world/trajectories/pullplace_ref.json"))["trajectory"]
    s = [{"k": i, "joints_rad": x["joints_rad"], "gripper_width_m": x["gripper_width_m"], "label": x["stage_to"]}
         for i, x in enumerate(t["samples"])]
    return {"name": "run5_recorded", "rate_hz": t["rate_hz"], "samples": s}


def side(direct=False, ref=None, prog_name=None):
    ref = Path(ref) if ref else REF
    items = json.load(open(ref / "key_poses.json"))["items"]
    via = json.load(open(ref / "side_approach.json"))["via"]
    seq = []  # (label, joints or None, width)
    width = 0.11
    skip = set() if direct else {"align_j6"}
    for it in items:
        if it["kind"] == "gripper":
            width = float(it.get("measured_width_m") or it.get("asked_width_m") or width)
            seq.append((f"gripper {it.get('op')} {width * 1000:.0f} mm", None, width))
            continue
        name = it["name"]
        if name in skip:
            continue
        seq.append((name, np.array(it["joints"]), width))
        if name == "lift_up" and not direct:
            for v in via:
                seq.append((v["name"], np.array(v["joints"]), width))
    samples, q_prev = [], None
    for label, q, w in seq:
        if q is None:  # gripper event: hold the pose, change the width
            samples += [{"joints_rad": list(map(float, q_prev)), "gripper_width_m": w, "label": label}] * HOLD
            continue
        if q_prev is not None:
            n = max(1, int(np.ceil(np.abs(q - q_prev).max() / STEP_RAD)))
            for i in range(1, n + 1):
                qi = q_prev + (q - q_prev) * i / n
                samples.append({"joints_rad": list(map(float, qi)), "gripper_width_m": w, "label": f"-> {label}"})
        samples += [{"joints_rad": list(map(float, q)), "gripper_width_m": w, "label": label}] * HOLD
        q_prev = q
    for i, s in enumerate(samples):
        s = dict(s)
        s["k"] = i
        samples[i] = s
    return {"name": prog_name or ("run5_direct" if direct else "run5_side"), "rate_hz": 10.0, "samples": samples}


if __name__ == "__main__":
    import sys
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) > 1:  # make_sim_programs.py PROGRAM_DIR NAME: the side-approach program of another (retargeted) program
        p = side(ref=sys.argv[1], prog_name=sys.argv[2])
        json.dump(p, open(OUT / f"{p['name']}.json", "w"))
        print(p["name"], len(p["samples"]), "samples")
        raise SystemExit(0)
    for p in (recorded(), side(), side(direct=True)):
        json.dump(p, open(OUT / f"{p['name']}.json", "w"))
        print(p["name"], len(p["samples"]), "samples")
