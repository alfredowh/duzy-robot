"""Dry run of the fused insertion controller on the cell: reads cam1, cam2 and the TCP pose, prints what the controller would do.
It NEVER commands motion. Use it for the sign check (move the plug to known offsets by hand / teach pendant / your own tools and
compare) and to collect real frames with predictions.

    set -a; . ~/.config/forgis/cell.env; set +a          # CELL_HOST, CELL_TOKEN (never in the repo)
    PYTHONPATH=<repo>/Hackathon-NvidiaxForgis-CellsAPI .venv/bin/python fusion_dryrun.py --plug SFP \
        --weights fusion_runs/<run>/results --looks 5 --save ~/ws/dryrun_sfp

Offline (saved frames): --cam1 a.jpg --cam2 b.jpg --tcp "[x,y,z,qx,qy,qz,qw]"

Real test data / sign check: seat the plug, run with --record-seated seated_SFP.json; then move to offsets (any way you like) and run
with --seated-tcp seated_SFP.json --save DIR: each look prints the TRUE offset (from the two TCP poses; the plug is rigid in the
gripper) next to the prediction and saves both, so DIR is a labelled real test set.
Per look it prints: the stage network, predicted d (mm) and phi (deg) in socket axes with sigma, the controller status, the tool-frame
move D (mm, deg) and the target TCP pose, and the time for grab and inference.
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
from fusion_model import Estimator

HERE = pathlib.Path(__file__).resolve().parent


def connect():
    from cell_api import Cell
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        raise SystemExit("set CELL_HOST and CELL_TOKEN first:  set -a; . ~/.config/forgis/cell.env; set +a")
    return Cell(host, token, port=int(os.environ.get("CELL_PORT", 5560)))


def truth(tcp, seated, frames, plug):
    """the correction that brings the plug from the pose at tcp back onto the seated pose's axis (plug rigid in the gripper):
    d (mm) and phi (deg) in socket axes about the tip, as the network's labels; height = tip above the SEATED tip along the socket
    axis (the network's height is above the mouth, so it differs by the seating depth)"""
    X, Xs = fc.T_from_pose(tcp), fc.T_from_pose(seated)
    R_S = frames.socket_R(plug)
    tip = (X @ np.r_[frames.tip_in_tool(plug), 1])[:3]
    tip_s = (Xs @ np.r_[frames.tip_in_tool(plug), 1])[:3]
    v = R_S.T @ (tip - tip_s) * 1000
    dR = X[:3, :3] @ Xs[:3, :3].T                      # plug orientation now relative to seated (base frame)
    phi = R_S.T @ np.degrees(Rot.from_matrix(dR.T).as_rotvec())
    return np.r_[-v[:2], phi, v[2]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plug", choices=("SFP", "SC"), required=True)
    p.add_argument("--target", choices=("port", "holder"), default="port", help="Port A / SC port, or the start holder")
    p.add_argument("--weights", type=pathlib.Path, required=True)
    p.add_argument("--frames", default=str(HERE / "fusion_frames.json"))
    p.add_argument("--cam1-calibration", default=str(HERE.parent / "calibrations/cam1_20261213.json"))
    p.add_argument("--stage", choices=("coarse", "fine"), default="coarse", help="network for the first look")
    p.add_argument("--looks", type=int, default=1, help="number of looks (capture mode: number of captures)")
    p.add_argument("--every", type=float, default=0, help="capture mode: one look every N s while the arm stands still "
                   "(hand-guide it around in freedrive); the controller is reset each look")
    p.add_argument("--no-cam1", action="store_true", help="cam2 only")
    p.add_argument("--save", type=pathlib.Path)
    p.add_argument("--cam1")
    p.add_argument("--cam2")
    p.add_argument("--tcp", help="offline TCP pose as JSON list")
    p.add_argument("--seated-tcp", help="TCP pose (JSON list or file) with the plug SEATED: prints the true offset and the error")
    p.add_argument("--record-seated", type=pathlib.Path, help="save the current TCP pose as the seated pose and exit")
    a = p.parse_args()

    key = a.plug if a.target == "port" else a.plug + "_holder"   # socket frame in fusion_frames.json
    frames = fc.Frames.load(a.frames, {key: a.seated_tcp if a.seated_tcp and pathlib.Path(a.seated_tcp).is_file() else None})
    if getattr(frames, "report", None):
        print("seated-pose calibration:", frames.report)
    cal = json.loads(open(a.cam1_calibration).read())
    est = {s: Estimator(a.weights / f"{a.plug}_{s}.pt") for s in ("coarse", "fine")}
    ctl = fc.Controller()
    ctl.reset(a.stage)
    cell = None if (a.cam2 or (a.record_seated and a.tcp)) else connect()
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
    if a.record_seated:
        tcp = list(cell.state()["tcp_pose"]) if cell else json.loads(a.tcp)
        a.record_seated.write_text(json.dumps(tcp))
        print("seated TCP saved to", a.record_seated, tcp)
        print("check:", fc.Frames.load(a.frames).calibrate(a.plug if a.target == "port" else a.plug + "_holder", tcp))
        return
    seated = None
    if a.seated_tcp:
        seated = json.loads(pathlib.Path(a.seated_tcp).read_text() if pathlib.Path(a.seated_tcp).is_file() else a.seated_tcp)
    look = -1
    last_tcp = None
    while look + 1 < a.looks:
        t0 = time.perf_counter()
        if cell is None:
            c2 = cv2.imread(a.cam2)
            c1 = cv2.imread(a.cam1) if a.cam1 else None
            tcp = json.loads(a.tcp)
        else:
            try:
                st = cell.state()
            except Exception as e:   # noqa: BLE001 - Wi-Fi dropouts: wait and retry (read-only, nothing moves)
                print("cell not reachable, retrying in 2 s:", type(e).__name__, flush=True)
                time.sleep(2)
                continue
            if st.get("moving"):
                print("robot is moving: the controller looks only while it stands still")
            if a.every and (st.get("moving") or np.abs(st.get("velocity") or [0]).max() > 0.002):
                time.sleep(0.3)
                continue
            tcp = list(st["tcp_pose"])
            if a.every and last_tcp is not None:   # capture mode: only new poses (moved >= 1 mm or 1 deg)
                Xa, Xb = fc.T_from_pose(tcp), fc.T_from_pose(last_tcp)
                if (np.linalg.norm(Xa[:3, 3] - Xb[:3, 3]) < 0.001
                        and np.degrees(np.linalg.norm(Rot.from_matrix(Xb[:3, :3].T @ Xa[:3, :3]).as_rotvec())) < 1.0):
                    time.sleep(0.3)
                    continue
            last_tcp = tcp
            if a.every and seated is not None:   # capture mode: the network for the true height (fine below 22 mm)
                ctl.reset("coarse" if truth(tcp, seated, frames, key)[5] > 22 else "fine")
            try:
                c2 = cell.image_array("cam2")
                c1 = None if a.no_cam1 else cell.image_array("cam1")
            except Exception as e:   # noqa: BLE001
                print("image grab failed, retrying:", type(e).__name__, flush=True)
                last_tcp = None
                time.sleep(2)
                continue
        look += 1
        t1 = time.perf_counter()
        centre = fc.cam1_centre(tcp, frames, key, cal) if c1 is not None else None
        r = est[ctl.stage].estimate(c2, c1, centre)
        t2 = time.perf_counter()
        mu = [r[k] for k in ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")]
        sg = [r["sigma"][k] for k in ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")]
        stage = ctl.stage
        act = ctl.update(mu, sg)
        D = fc.tool_delta(tcp, frames, key, act["d_mm"], act["phi_deg"], act["height_mm"])
        X = fc.T_from_pose(tcp)
        T = X @ D
        target = [*T[:3, 3], *Rot.from_matrix(T[:3, :3]).as_quat()]
        rec = dict(look=look + 1, stage=stage, views=r["views_used"], cam1_centre=None if centre is None else np.round(centre, 1).tolist(),
                   pred=dict(zip(("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm"), np.round(mu, 3).tolist())),
                   sigma=dict(zip(("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm"), np.round(sg, 3).tolist())),
                   status=act["status"], next_stage=act["stage"],
                   tool_move_mm=np.round(D[:3, 3] * 1000, 3).tolist(),
                   tool_rot_deg=np.round(np.degrees(Rot.from_matrix(D[:3, :3]).as_rotvec()), 3).tolist(),
                   tcp=np.round(tcp, 5).tolist(), target_tcp=np.round(target, 5).tolist(),
                   grab_ms=round((t1 - t0) * 1e3), infer_ms=round((t2 - t1) * 1e3),
                   frames=[None if c1 is None else list(c1.shape[1::-1]), list(c2.shape[1::-1])])
        if seated is not None:
            true = truth(tcp, seated, frames, key)
            rec["true"] = dict(zip(("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm"), np.round(true, 3).tolist()))
            err = np.array(mu[:5]) - true[:5]
            rec["error"] = dict(lateral_mm=round(float(np.linalg.norm(err[:2])), 3), angle_deg=round(float(np.linalg.norm(err[2:])), 3))
            print(f"   TRUE d ({true[0]:+.2f}, {true[1]:+.2f}) mm phi ({true[2]:+.2f}, {true[3]:+.2f}, {true[4]:+.2f}) deg "
                  f"height {true[5]:+.1f} mm vs seated -> error {rec['error']['lateral_mm']:.2f} mm, {rec['error']['angle_deg']:.2f} deg")
        print(f"look {look + 1} [{stage}, {'+'.join(r['views_used'])}]: d ({mu[0]:+.2f}, {mu[1]:+.2f}) mm  phi ({mu[2]:+.2f}, {mu[3]:+.2f}, "
              f"{mu[4]:+.2f}) deg  height {mu[5]:.1f} mm | sigma {sg[0]:.2f}/{sg[1]:.2f} mm {sg[2]:.2f}/{sg[3]:.2f}/{sg[4]:.2f} deg\n"
              f"   -> {act['status']} (next {act['stage']}); tool move {rec['tool_move_mm']} mm, {rec['tool_rot_deg']} deg; "
              f"grab {rec['grab_ms']} ms, inference {rec['infer_ms']} ms", flush=True)
        if a.save:
            stem = a.save / f"{time.strftime('%H%M%S')}_{look + 1:02d}"
            cv2.imwrite(f"{stem}_cam2.jpg", c2)
            if c1 is not None:
                cv2.imwrite(f"{stem}_cam1.jpg", c1)
            pathlib.Path(f"{stem}.json").write_text(json.dumps(rec, indent=1))
        if a.every:
            time.sleep(a.every)
        elif act["status"] in ("aligned", "give_up"):
            break


if __name__ == "__main__":
    main()
