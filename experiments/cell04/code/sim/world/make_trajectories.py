#!/usr/bin/env python3
"""Convert the reference program (pullplace-reference, run 5) into the world frame: trajectories/pullplace_ref.json.

Every key pose and every trajectory sample keeps its joints and its TCP in base, and gets its TCP expressed
relative to the frame its stage acts on (its anchor): the SFP plug's grip point in the holder for the grasp and
pull-out, port A for the insertion, the board for the transfers, base for the robot-fixed home and retreat.
A detected pose of that frame then re-targets the stage: T_base_tcp_new = T_base_anchor_detected @ T_anchor_tcp
(World.retarget). Joints for a re-targeted pose need IK (or cell_api move_l / servo_pose with the TCP pose).

The dense trajectory is time-compressed for playback: standstills are cut to at most HOLD_S (teaching pauses
while BB spoke), the original time is kept in t_orig_s.

    ~/venvs/sim/bin/python code/sim/world/make_trajectories.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world import T_from_pose7, World, fk_flange, inv, pose7_from_T  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF = ROOT / "programs/pullplace-reference"
OUT = HERE / "trajectories"
RATE_HZ = 10.0
HOLD_S = 1.0

# stage anchor by key pose name (the anchor applies from the previous key pose up to this one)
ANCHOR = {
    "start": "base", "pre_connector1": "board",
    "approach1": "sfp_grip_parked", "grasp1": "sfp_grip_parked", "pull_out": "sfp_grip_parked",
    "lift_up": "board", "align_j6": "board",
    "lin_pre_insert": "port_a", "lin_at_port2": "port_a", "insert": "port_a", "lin_insert_final": "port_a",
    "lin_insert_deep": "port_a", "lin_retreat_up": "port_a", "lin_regrasp": "port_a", "lin_press_1": "port_a",
    "lin_press_2": "port_a", "lin_press_3": "port_a", "lin_release": "port_a", "lin_retreat_up2": "port_a",
    "lin_retreat": "base", "home": "base",
}


def main():
    w = World.load()
    kp = json.load(open(REF / "key_poses.json"))
    items = kp["items"]
    poses = [it for it in items if it["kind"] == "pose"]

    key = []
    for it in items:
        T = T_from_pose7(it["tcp_pose"])
        e = {"kind": it["kind"], "t_s": it["t_s"], "sample_index": it.get("sample_index"), "joints_rad": it["joints"],
             "tcp_base": it["tcp_pose"]}
        if it["kind"] == "pose":
            a = ANCHOR.get(it["name"], "board")
            e.update(name=it["name"], anchor=a, tcp_in_anchor=pose7_from_T(inv(w.T("base", a)) @ T),
                     gripper_width_m=it.get("gripper_width_m"))
            e["fk_tcp_err_mm"] = round(float(np.linalg.norm(w.fk_tcp(it["joints"])[:3, 3] - T[:3, 3])) * 1000, 2)
        else:
            e.update(op=it.get("op"), asked_width_m=it.get("asked_width_m"), asked_force_n=it.get("asked_force_n"),
                     measured_width_m=it.get("measured_width_m"), grip_detected=it.get("grip_detected"))
        key.append(e)

    # anchor of each sample: the anchor of the next key pose (the stage moving towards it)
    bounds = [(p["sample_index"], ANCHOR.get(p["name"], "board"), p["name"]) for p in poses]
    rows = list(csv.DictReader(open(REF / "trajectory.csv")))
    t = np.array([float(r["t_s"]) for r in rows])
    q = np.array([[float(r[f"pos{i}_rad"]) for i in range(1, 7)] for r in rows])
    tcp = np.array([[float(r[k]) for k in ("tcp_x", "tcp_y", "tcp_z", "tcp_qx", "tcp_qy", "tcp_qz", "tcp_qw")] for r in rows])
    wraw = np.array([float(r["gripper_width_m"]) if r["gripper_width_m"] not in ("", "nan") else np.nan for r in rows])
    for i in range(1, len(wraw)):  # hold the last known width over gaps
        if np.isnan(wraw[i]):
            wraw[i] = wraw[i - 1]
    width = np.clip(np.nan_to_num(wraw, nan=0.11), 0.0, 0.110)

    # resample to RATE_HZ (zero-order for the gripper, linear for joints), then cut standstills
    tr = np.arange(t[0], t[-1], 1.0 / RATE_HZ)
    qr = np.stack([np.interp(tr, t, q[:, j]) for j in range(6)], 1)
    from scipy.spatial.transform import Rotation as Rot, Slerp
    pr = np.stack([np.interp(tr, t, tcp[:, j]) for j in range(3)], 1)
    rr = Slerp(t, Rot.from_quat(tcp[:, 3:7]))(tr).as_quat()
    idx = np.searchsorted(t, tr, side="right") - 1
    wr = width[idx]
    keep, t_play, still = [], [], 0.0
    tp = 0.0
    for i in range(len(tr)):
        moving = i == 0 or np.abs(qr[i] - qr[i - 1]).max() > 2e-4 or wr[i] != wr[i - 1]
        still = 0.0 if moving else still + 1.0 / RATE_HZ
        if moving or still <= HOLD_S:
            keep.append(i)
            t_play.append(tp)
            tp += 1.0 / RATE_HZ
    samples = []
    for i, tpl in zip(keep, t_play):
        si = int(np.searchsorted(t, tr[i]))
        nxt = next(((n, a) for s, a, n in bounds if s is not None and s >= si), (poses[-1]["name"], "base"))
        T = fk_flange(qr[i]) @ w.tcp_offset  # TCP from the joints actually played (consistent with the animation)
        Tm = T_from_pose7(np.r_[pr[i], rr[i]])  # controller TCP interpolated at the same instant as the joints
        samples.append({"t_play_s": round(tpl, 2), "t_orig_s": round(float(tr[i]), 3), "joints_rad": [round(float(v), 6) for v in qr[i]],
                        "gripper_width_m": round(float(wr[i]), 5), "stage_to": nxt[0], "anchor": nxt[1],
                        "tcp_base_fk": pose7_from_T(T), "tcp_base_ctrl": [float(v) for v in Tm[:3, 3]],
                        "tcp_in_anchor": pose7_from_T(inv(w.T("base", nxt[1])) @ Tm)})

    anchors = {a: {"T_base_anchor_pose7": pose7_from_T(w.T("base", a)), "source": w.frames[a].get("source"),
                   "confidence": w.frames[a].get("confidence")} for a in sorted(set(ANCHOR.values()))}
    out = {
        "schema": "cell04-trajectory/1",
        "program": "programs/pullplace-reference (teach run 2026-12-12-16-teach-run5, KIT-ADR-004 am.4)",
        "task": "SFP end: out of its holder, into port A (NIC upper cage); C02 (KIT-ADR-006)",
        "world": "code/sim/world/cell04_world.yaml",
        "frames_note": "pose7 = [x, y, z, qx, qy, qz, qw], metres; tcp_in_anchor = inv(T_base_anchor) @ T_base_tcp",
        "retarget": "T_base_tcp_new = T_base_anchor_detected @ T(tcp_in_anchor); see world.World.retarget",
        "anchors": anchors,
        "key_poses": key,
        "trajectory": {"rate_hz": RATE_HZ, "hold_s": HOLD_S, "n": len(samples), "duration_play_s": round(t_play[-1], 1),
                       "duration_orig_s": round(float(t[-1] - t[0]), 1), "samples": samples},
    }
    OUT.mkdir(exist_ok=True)
    json.dump(out, open(OUT / "pullplace_ref.json", "w"), indent=0)
    print(f"key poses {len(key)}, samples {len(samples)} ({out['trajectory']['duration_play_s']} s played of "
          f"{out['trajectory']['duration_orig_s']} s recorded) -> {OUT / 'pullplace_ref.json'}")


if __name__ == "__main__":
    main()
