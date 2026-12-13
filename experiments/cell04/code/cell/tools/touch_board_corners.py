#!/usr/bin/env python3
"""Board-corner touch: measure the task board's pose in the robot base by putting the TCP on board corners (C12 follow-up).

Why: two estimates of the board in base disagree (cell04_world.yaml from taught contacts: yaw -82.7 deg; calib's cam1 + PnP of
the board outline: yaw -90.9 deg, and a 4.6 deg tilt that cannot be physical). A TCP on 2 corners settles x, y, yaw (and z).

Safety and procedure (conductor's spec, 2026-12-13):
  - DRY RUN by default: computes and prints the plan, moves nothing, needs no cell. --sim drives SimCell (127.0.0.1:5561).
    --cell drives the real cell and needs --yes; it is to be used only after BB's go through the conductor.
  - Each corner is checked against BOTH estimates; a corner whose two predictions differ by more than --max-disagree-mm (25)
    is refused (not visited).
  - Gripper CLOSED by default (--gripper-width 0): the TCP is the closed fingertips (organisers' tool.yaml: TCP = flange face
    to the closed fingertips), so the touch point is physical; open jaws (100 mm) hang over the SFP holder and its plug at the
    near NIC-side corner (sim path check: -4 mm on the box hulls). Per corner: move_l to 100 mm above (0.05 m/s), move_l to 30 mm above (0.02 m/s), move_l to 15 mm above at
    <= 5 mm/s, then STOP and wait. The last 15 mm only in steps the person at the cell asks for (BB reads a ruler): each step
    <= 2 mm at 2 mm/s, never below the board top - 1 mm. The TCP pose at contact is recorded as the measurement.
  - KIT-ADR-012 guard on every target: inside the cell box, z >= table + 10 mm, each move_l <= 0.25 m from the TCP.
  - Images only at standstill (cam1 + cam2 at 15 mm above and at contact), through cell_api image().

    ~/venvs/cell/bin/python code/cell/tools/touch_board_corners.py                      # dry run: plan + checks
    ~/venvs/cell/bin/python code/cell/tools/touch_board_corners.py --sim                # rehearse on SimCell
    ~/venvs/cell/bin/python code/cell/tools/touch_board_corners.py --cell --yes         # REAL arm, only on BB's go
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

TASK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TASK / "code/sim/world"))
from world import World, fk_flange, inv, make_T  # noqa: E402

W, H, TOP = 0.2125, 0.25, 0.012
CORNERS = {  # board frame (Michal's /World): x NIC->SC rail, y holders->foot, top face z = 12 mm
    "near_nic": (-W / 2, -H / 2, TOP), "near_sc": (W / 2, -H / 2, TOP),
    "far_nic": (-W / 2, H / 2, TOP), "far_sc": (W / 2, H / 2, TOP),
}
KP = json.load(open(TASK / "programs/pullplace-reference/key_poses.json"))
POSES = {i["name"]: i for i in KP["items"] if i["kind"] == "pose"}
# Tool orientation: pointing down, tilted 30 deg towards base +x (searched over tilt 0-45 deg x azimuth): J5 about 59 deg at
# both near corners (far from the J5 = 0 wrist singularity that spun J4/J6 on 2026-12-12 14:55; approach1's own orientation gives
# J5 = 3.5 deg there) and at most 17.5 deg of joint change between the corners.
_TILT_DEG, _AZ_DEG = 30.0, 0.0
_Rz = R.from_euler("z", _AZ_DEG, degrees=True)
_R_TOOL = _Rz * R.from_euler("y", _TILT_DEG, degrees=True) * _Rz.inv() * R.from_euler("z", 90, degrees=True) * \
    R.from_matrix(np.diag([1.0, -1.0, -1.0]))
Q_TOOL = [float(v) for v in _R_TOOL.as_quat()]
SPEEDS = {"via": 0.05, "above30": 0.02, "above15": 0.005, "step": 0.002}


def board_from_cam1(frame_path):
    """Board in base from calib's cam1 extrinsic and a PnP of the board outline in a cam1 frame (960x600)."""
    import cv2
    import yaml
    sys.path.insert(0, str(TASK / "code/sim/brev"))
    from board_corners import board_corners
    win = {"near": ("h", range(480, 740, 3), (170, 210), -1), "far": ("h", range(530, 740, 3), (535, 575), +1),
           "x_pos": ("v", range(260, 530, 3), (440, 485), -1), "x_neg": ("v", range(260, 530, 3), (735, 805), +1)}
    C, _ = board_corners(cv2.imread(str(frame_path)), win)
    cal = yaml.safe_load(open(TASK / "configs/calibration/cell04_cameras.yaml"))["cam1"]
    K = np.array(cal["K"], float)
    K[:2] *= 960.0 / cal["size"][0]
    O, I = np.array(list(C.keys())), np.array(list(C.values()))
    ok, rv, tv = cv2.solvePnP(O, I, K, None, flags=cv2.SOLVEPNP_IPPE)
    Tcb = np.eye(4)
    Tcb[:3, :3] = cv2.Rodrigues(rv)[0]
    Tcb[:3, 3] = tv.ravel()
    return World.load().T("base", "cam1") @ Tcb


def plan(args):
    w = World.load()
    T_w = w.T("base", "board")
    T_c = board_from_cam1(args.cam1_frame)
    table_z = float(w.T("base", "table")[2, 3])
    out = {"written": dt.datetime.now().isoformat(timespec="seconds"), "mode": args.mode, "table_z_base_m": table_z,
           "cam1_frame": str(args.cam1_frame), "tool_quat_xyzw": Q_TOOL, "gripper_width_m": args.gripper_width, "speeds_m_s": SPEEDS,
           "max_disagree_mm": args.max_disagree_mm, "corners": {}}
    for name in args.corners:
        p = np.r_[CORNERS[name], 1.0]
        a, b = (T_w @ p)[:3], (T_c @ p)[:3]
        d = float(np.linalg.norm(a - b) * 1000)
        e = {"world_estimate_m": a.round(4).tolist(), "cam1_estimate_m": b.round(4).tolist(), "disagree_mm": round(d, 1)}
        if d > args.max_disagree_mm:
            e["status"] = f"REFUSED: the two estimates differ by {d:.1f} mm > {args.max_disagree_mm} mm"
        else:
            target = (a + b) / 2  # midpoint of the two estimates; the person corrects the rest by eye and ruler
            e["status"] = "planned"
            e["target_m"] = target.round(4).tolist()
            e["waypoints"] = [{"name": f"{name}_above100", "z_above_top_m": 0.100, "speed": SPEEDS["via"]},
                              {"name": f"{name}_above30", "z_above_top_m": 0.030, "speed": SPEEDS["above30"]},
                              {"name": f"{name}_above15", "z_above_top_m": 0.015, "speed": SPEEDS["above15"]}]
            for wp in e["waypoints"]:
                wp["pose"] = [*np.r_[target[:2], target[2] + wp["z_above_top_m"]].round(4).tolist(), *Q_TOOL]
            e["floor_z_m"] = round(float(target[2] - 0.001), 4)
        out["corners"][name] = e
    # duration estimate: 0.25 m transfers at 0.05, 70 mm at 0.02, 15 mm at 0.005, + 15 mm of steps at 0.002 + 30 s per corner
    n = sum(1 for e in out["corners"].values() if e["status"] == "planned")
    out["expected_duration_s"] = round(n * (0.25 / 0.05 + 0.07 / 0.02 + 0.015 / 0.005 + 0.015 / 0.002 + 30) + 20, 0)
    return out


def guard(T_pose7, cur7, table_z):
    p, c = np.array(T_pose7[:3]), np.array(cur7[:3])
    if p[2] < table_z + 0.010:
        raise SystemExit(f"guard KIT-ADR-012: z {p[2]:.4f} below table + 10 mm")
    if not (0.10 < p[0] < 0.95 and -0.60 < p[1] < 0.60 and p[2] < 0.80):
        raise SystemExit(f"guard KIT-ADR-012: {p.round(3).tolist()} outside the cell box")
    if np.linalg.norm(p - c) > 0.25:
        raise SystemExit(f"guard KIT-ADR-012: target {np.linalg.norm(p - c):.3f} m from the TCP (max 0.25)")


def run(args, P):
    from cell_api import Cell
    if args.mode == "sim":
        cell = Cell("127.0.0.1", "sim-world-test", port=5561)
    else:
        cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], timeout_s=8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def note(*a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        log.append(f"{time.strftime('%H:%M:%S')} {line}")

    def stills(tag):
        for cam in ("cam1", "cam2"):
            try:
                (out / f"{tag}_{cam}.jpg").write_bytes(cell.image(cam))
            except Exception as e:  # noqa: BLE001
                note("image", cam, "failed:", e)

    cell.gripper_move(args.gripper_width, 20)
    results = {}
    for name, e in P["corners"].items():
        if e["status"] != "planned":
            note(name, e["status"])
            continue
        for wp in e["waypoints"]:
            cur = cell.state()["tcp_pose"]
            if np.linalg.norm(np.array(wp["pose"][:3]) - np.array(cur[:3])) > 0.25:  # long transfer: a via 150 mm above
                via = [*cur[:2], max(cur[2], wp["pose"][2] + 0.15), *cur[3:]]
                guard(via, cur, P["table_z_base_m"])
                note(name, "via up", np.round(via[:3], 3))
                cell.move_l(via, speed=SPEEDS["via"])
                cur = cell.state()["tcp_pose"]
                mid = [*wp["pose"][:2], via[2], *wp["pose"][3:]]
                for _ in range(4):  # in 0.25 m legs
                    d = np.array(mid[:3]) - np.array(cur[:3])
                    if np.linalg.norm(d) <= 0.25:
                        break
                    leg = [*(np.array(cur[:3]) + d / np.linalg.norm(d) * 0.24), *mid[3:]]
                    guard(leg, cur, P["table_z_base_m"])
                    cell.move_l(leg, speed=SPEEDS["via"])
                    cur = cell.state()["tcp_pose"]
                guard(mid, cur, P["table_z_base_m"])
                cell.move_l(mid, speed=SPEEDS["via"])
                cur = cell.state()["tcp_pose"]
            guard(wp["pose"], cur, P["table_z_base_m"])
            note(name, wp["name"], "speed", wp["speed"], "->", np.round(wp["pose"][:3], 4))
            cell.move_l(wp["pose"], speed=wp["speed"])
        time.sleep(0.5)
        stills(f"{name}_above15")
        # the last 15 mm: only on the person's word
        z = e["waypoints"][-1]["pose"][2]
        while True:
            if args.mode == "sim":
                ans = "t" if z - e["floor_z_m"] < 0.003 else "2"  # rehearsal: step down to the floor
            else:
                ans = input(f"[{name}] TCP {z * 1000:.1f} mm base z. Step down mm (<= 2), 't' = touching (record), "
                            "'q' = abort this corner: ").strip().lower()
            if ans == "q":
                note(name, "aborted by the person")
                break
            if ans == "t":
                st = cell.state()
                results[name] = {"tcp_pose_at_touch": st["tcp_pose"], "joints": st["position"][:6],
                                 "predicted_world": e["world_estimate_m"], "predicted_cam1": e["cam1_estimate_m"]}
                stills(f"{name}_touch")
                note(name, "TOUCH recorded at", np.round(st["tcp_pose"][:3], 4))
                break
            try:
                step = min(2.0, max(0.1, float(ans))) / 1000
            except ValueError:
                continue
            nz = max(z - step, e["floor_z_m"])
            pose = [*e["waypoints"][-1]["pose"][:2], nz, *Q_TOOL]
            guard(pose, cell.state()["tcp_pose"], P["table_z_base_m"])
            cell.move_l(pose, speed=SPEEDS["step"])
            z = nz
        # back up to 30 mm above
        up = [*e["waypoints"][-1]["pose"][:2], e["waypoints"][1]["pose"][2], *Q_TOOL]
        cell.move_l(up, speed=SPEEDS["above30"])
    json.dump({"plan": P, "results": results, "log": log}, open(out / "touch_result.json", "w"), indent=1)
    note("results ->", out / "touch_result.json")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sim", dest="mode", action="store_const", const="sim")
    g.add_argument("--cell", dest="mode", action="store_const", const="cell")
    ap.set_defaults(mode="dry-run")
    ap.add_argument("--yes", action="store_true", help="required with --cell")
    ap.add_argument("--corners", nargs="+", default=["near_nic", "near_sc", "far_nic", "far_sc"], choices=list(CORNERS))
    ap.add_argument("--max-disagree-mm", type=float, default=25.0)
    ap.add_argument("--gripper-width", type=float, default=0.0, help="m; 0 = closed fingertips (the TCP), 0.1 = open")
    # STALE default (old cam1 mount, before the 2026-12-13 ~05:00 re-mount): pass a fresh frame of the CURRENT cam1, and re-tune the
    # edge windows of board_from_cam1() for it, before planning any motion (calib, conductor 2026-12-13)
    ap.add_argument("--cam1-frame", default=str(TASK / "_tasks/2026-12-12-c03-kitting/07-sim/part-1/runs/"
                                                "2026-12-13-06-sim-vs-real-cameras/real_cam1.jpg"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P = plan(a)
    print(json.dumps(P, indent=1))
    if a.mode == "dry-run":
        return 0
    if a.mode == "cell" and not a.yes:
        raise SystemExit("--cell moves the REAL arm: add --yes, only after BB's go (someone at the E-stop)")
    a.out = a.out or str(TASK / f"_tasks/2026-12-12-c03-kitting/07-sim/part-1/runs/{time.strftime('%Y-%m-%d')}-touch-{a.mode}")
    run(a, P)
    return 0


if __name__ == "__main__":
    sys.exit(main())
