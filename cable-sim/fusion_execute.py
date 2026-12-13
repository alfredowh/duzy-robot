"""Closed-loop look-and-correct on the cell with the fused networks, ONE CONFIRMED STEP AT A TIME.

Someone must stand at the e-stop. Every motion is printed first and runs only after Enter ("s" skips it, "q" quits).
Ctrl-C stops the arm (cell.stop()). Straight-line tool moves only (move_l), slow, each correction capped.

    set -a; . ~/.config/forgis/cell.env; set +a          # CELL_HOST, CELL_TOKEN (never in the repo)
    PYTHONPATH=<repo>/Hackathon-NvidiaxForgis-CellsAPI .venv/bin/python fusion_execute.py --plug SFP --target port \
        --mode insert --weights fusion_runs/<run>/results --save ~/ws/exec_sfp

Start with the plug (insert) or the open gripper (pick) roughly 20-40 mm in front of the target, pointing at it.
insert: look -> correct (coarse, then fine at 12 mm) until aligned -> slide in along the socket axis to the seated depth ->
        open the gripper -> back out.
pick:   the same alignment of the open gripper to where the plug would be held -> slide down to the grasp -> close ->
        check the width -> pull out along the socket axis.
With --seated-tcp (a record of this target) every look also prints the TRUE offset.
"""
import argparse
import json
import os
import pathlib
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

import fusion_controller as fc
from fusion_dryrun import connect, truth
from fusion_model import Estimator

HERE = pathlib.Path(__file__).resolve().parent
KEYS = ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")


def pose_of(T):
    return [*map(float, T[:3, 3]), *map(float, Rot.from_matrix(T[:3, :3]).as_quat())]


def ask(msg):
    r = input(f"{msg}  [Enter = do it, s = skip, q = quit] ").strip().lower()
    if r == "q":
        raise SystemExit("quit")
    return r != "s"


def wait_ready(cell):
    st = cell.state()
    if st.get("mode") != "ready":
        raise SystemExit(f"arm mode is {st.get('mode')!r}, not 'ready' (freedrive off? e-stop released? cell.recover()?)")
    return st


def move(cell, T, speed, what):
    X = fc.T_from_pose(cell.state()["tcp_pose"])
    D = np.linalg.inv(X) @ T
    print(f"   {what}: tool move {np.round(D[:3, 3] * 1000, 2).tolist()} mm, "
          f"{np.round(np.degrees(Rot.from_matrix(D[:3, :3]).as_rotvec()), 2).tolist()} deg at {speed * 1000:.0f} mm/s")
    if not ask("   move?"):
        return False
    wait_ready(cell)
    print("  ", cell.move_l(pose_of(T), speed=speed))
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plug", choices=("SFP", "SC"), required=True)
    p.add_argument("--target", choices=("port", "holder"), default="port")
    p.add_argument("--mode", choices=("insert", "pick"), default="insert")
    p.add_argument("--weights", type=pathlib.Path, required=True)
    p.add_argument("--frames", default=str(HERE / "fusion_frames.json"))
    p.add_argument("--cam1-calibration", default=str(HERE.parent / "calibrations/cam1_20261213.json"))
    p.add_argument("--seated-tcp", help="record of this target (fusion_dryrun --record-seated): prints the true offset")
    p.add_argument("--gain", type=float, default=0.7, help="fraction of each predicted correction applied (sim-tuned: 0.85)")
    p.add_argument("--step-max", type=float, nargs=2, default=(2.0, 2.0), metavar=("MM", "DEG"), help="cap per correction")
    p.add_argument("--speed", type=float, default=0.01, help="m/s for corrections")
    p.add_argument("--slide-speed", type=float, default=0.004, help="m/s for the final slide in / pull out")
    p.add_argument("--pull-mm", type=float, default=None, help="pull-out distance (default: 60 port, 65 holder)")
    p.add_argument("--max-looks", type=int, default=fc.MAX_LOOKS)
    p.add_argument("--no-cam1", action="store_true")
    p.add_argument("--save", type=pathlib.Path)
    a = p.parse_args()

    fc.STEP_MAX = tuple(a.step_max)
    key = a.plug if a.target == "port" else a.plug + "_holder"
    frames = fc.Frames.load(a.frames, {key: a.seated_tcp if a.seated_tcp and pathlib.Path(a.seated_tcp).is_file() else None})
    seated = json.loads(pathlib.Path(a.seated_tcp).read_text()) if a.seated_tcp else None
    cal = json.loads(open(a.cam1_calibration).read())
    est = {s: Estimator(a.weights / f"{a.plug}_{s}.pt") for s in ("coarse", "fine")}
    ctl = fc.Controller(gain=a.gain, max_looks=a.max_looks)
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
    cell = connect()
    print(f"{a.plug} -> {a.target} ({a.mode}); gain {a.gain}, step cap {a.step_max} mm/deg, {a.speed * 1000:.0f} mm/s. "
          "Someone at the e-stop. Ctrl-C stops the arm.")
    try:
        st = wait_ready(cell)
        if a.mode == "pick":
            g = cell.gripper_state()
            print(f"gripper width {g.get('width', float('nan')) * 1000:.1f} mm")
            if ask("open the gripper first?"):
                print("  ", cell.gripper_open())
        aligned = False
        while ctl.looks < a.max_looks:
            st = wait_ready(cell)
            tcp = list(st["tcp_pose"])
            c2 = cell.image_array("cam2")
            c1 = None if a.no_cam1 else cell.image_array("cam1")
            centre = fc.cam1_centre(tcp, frames, key, cal) if c1 is not None else None
            stage = ctl.stage
            r = est[stage].estimate(c2, c1, centre)
            mu = [r[k] for k in KEYS]
            sg = [r["sigma"][k] for k in KEYS]
            act = ctl.update(mu, sg)
            print(f"look {ctl.looks} [{stage}]: d ({mu[0]:+.2f}, {mu[1]:+.2f}) mm phi ({mu[2]:+.2f}, {mu[3]:+.2f}, {mu[4]:+.2f}) "
                  f"deg height {mu[5]:.1f} mm | sigma {sg[0]:.2f}/{sg[1]:.2f} mm -> {act['status']}")
            rec = dict(look=ctl.looks, stage=stage, pred=dict(zip(KEYS, mu)), sigma=dict(zip(KEYS, sg)), status=act["status"],
                       tcp=tcp)
            if seated is not None:
                t = truth(tcp, seated, frames, key)
                rec["true"] = dict(zip(KEYS, np.round(t, 3).tolist()))
                print(f"   TRUE d ({t[0]:+.2f}, {t[1]:+.2f}) mm phi ({t[2]:+.2f}, {t[3]:+.2f}, {t[4]:+.2f}) deg height {t[5]:+.1f}")
            if a.save:
                stem = a.save / f"{time.strftime('%H%M%S')}_{ctl.looks:02d}"
                cv2.imwrite(f"{stem}_cam2.jpg", c2)
                if c1 is not None:
                    cv2.imwrite(f"{stem}_cam1.jpg", c1)
                pathlib.Path(f"{stem}.json").write_text(json.dumps(rec, indent=1, default=float))
            if act["status"] == "aligned":
                aligned = True
                break
            if act["status"] == "give_up":
                break
            if act["status"] == "look_again":
                continue
            D = fc.tool_delta(tcp, frames, key, act["d_mm"], act["phi_deg"], act["height_mm"])
            if not move(cell, fc.T_from_pose(tcp) @ D, a.speed, f"correction ({act['stage']} next)"):
                ctl.reset(ctl.stage)
        if not aligned:
            raise SystemExit("not aligned: stopping here (the arm stays where it is)")

        # final straight slide along the socket axis: to the seated depth (insert) or to the grasp (pick)
        tcp = list(cell.state()["tcp_pose"])
        D = fc.tool_delta(tcp, frames, key, [0, 0], [0, 0, 0], 0.0)
        if not move(cell, fc.T_from_pose(tcp) @ D, a.slide_speed, "slide along the socket axis to the seated depth"):
            raise SystemExit("slide skipped")
        pull = a.pull_mm if a.pull_mm is not None else (60.0 if a.target == "port" else 65.0)
        if a.mode == "insert":
            if ask("open the gripper (release the plug)?"):
                print("  ", cell.gripper_open())
            tcp = list(cell.state()["tcp_pose"])
            D = fc.tool_delta(tcp, frames, key, [0, 0], [0, 0, 0], 40.0)
            move(cell, fc.T_from_pose(tcp) @ D, a.slide_speed, "back out 40 mm along the socket axis")
        else:
            if ask("close the gripper on the plug?"):
                print("  ", cell.gripper_close())
                g = cell.gripper_state()
                print(f"   gripper width {g.get('width', float('nan')) * 1000:.1f} mm, grip detected {g.get('grip_detected')}")
            tcp = list(cell.state()["tcp_pose"])
            D = fc.tool_delta(tcp, frames, key, [0, 0], [0, 0, 0], pull)
            move(cell, fc.T_from_pose(tcp) @ D, a.slide_speed, f"pull out {pull:.0f} mm along the socket axis")
        print("done")
    except KeyboardInterrupt:
        print("\nCtrl-C: stopping the arm")
        cell.stop()
        raise


if __name__ == "__main__":
    main()
