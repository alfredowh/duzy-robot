"""Dry run of the fused insertion controller on the cell: reads cam1, cam2 and the TCP pose, prints what the controller would do.
It NEVER commands motion. Use it for the sign check (move the plug to known offsets by hand / teach pendant / your own tools and
compare) and to collect real frames with predictions.

    set -a; . ~/.config/forgis/cell.env; set +a          # CELL_HOST, CELL_TOKEN (never in the repo)
    PYTHONPATH=<repo>/Hackathon-NvidiaxForgis-CellsAPI .venv/bin/python fusion_dryrun.py --plug SFP \
        --weights fusion_runs/<run>/results --looks 5 --save ~/ws/dryrun_sfp

Offline (saved frames): --cam1 a.jpg --cam2 b.jpg --tcp "[x,y,z,qx,qy,qz,qw]"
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plug", choices=("SFP", "SC"), required=True)
    p.add_argument("--weights", type=pathlib.Path, required=True)
    p.add_argument("--frames", default=str(HERE / "fusion_frames.json"))
    p.add_argument("--cam1-calibration", default=str(HERE.parent / "calibrations/cam1_20261213.json"))
    p.add_argument("--stage", choices=("coarse", "fine"), default="coarse", help="network for the first look")
    p.add_argument("--looks", type=int, default=1)
    p.add_argument("--no-cam1", action="store_true", help="cam2 only")
    p.add_argument("--save", type=pathlib.Path)
    p.add_argument("--cam1")
    p.add_argument("--cam2")
    p.add_argument("--tcp", help="offline TCP pose as JSON list")
    a = p.parse_args()

    frames = fc.Frames.load(a.frames)
    cal = json.loads(open(a.cam1_calibration).read())
    est = {s: Estimator(a.weights / f"{a.plug}_{s}.pt") for s in ("coarse", "fine")}
    ctl = fc.Controller()
    ctl.reset(a.stage)
    cell = None if a.cam2 else connect()
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
    for look in range(a.looks):
        t0 = time.perf_counter()
        if cell is None:
            c2 = cv2.imread(a.cam2)
            c1 = cv2.imread(a.cam1) if a.cam1 else None
            tcp = json.loads(a.tcp)
        else:
            st = cell.state()
            if st.get("moving"):
                print("robot is moving: the controller looks only while it stands still")
            tcp = list(st["tcp_pose"])
            c2 = cell.image_array("cam2")
            c1 = None if a.no_cam1 else cell.image_array("cam1")
        t1 = time.perf_counter()
        centre = fc.cam1_centre(tcp, frames, a.plug, cal) if c1 is not None else None
        r = est[ctl.stage].estimate(c2, c1, centre)
        t2 = time.perf_counter()
        mu = [r[k] for k in ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")]
        sg = [r["sigma"][k] for k in ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")]
        stage = ctl.stage
        act = ctl.update(mu, sg)
        D = fc.tool_delta(tcp, frames, a.plug, act["d_mm"], act["phi_deg"], act["height_mm"])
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
        if act["status"] in ("aligned", "give_up"):
            break


if __name__ == "__main__":
    main()
