"""Collect labelled REAL wrist images: the arm moves the held plug to random offsets around the recorded mouth (no hands in
view), waits, grabs cam2 and saves {stem}.json (tcp) + {stem}_cam2.jpg like fusion_dryrun --save, for fusion_real_dataset.py.

    collect_real.py SC seated/mouth_SC_port.json ~/ws/real_SC_auto --n 150

Poses: 70 % fine range (height 4-20 mm, |d| <= 4 mm, |phi| <= 5 deg), 30 % coarse (height 25-45 mm, |d| <= 12 mm, |phi| <= 10 deg).
Every move goes UP to the safe height first (straight up the socket axis), then across at that height, then down: never sideways
close to the port. Height never below 4 mm. Ctrl-C stops the arm.
"""
import argparse
import json
import pathlib
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

import fusion_controller as fc
from fusion_dryrun import connect, truth

SAFE_MM = 30.0


def pose_of(T):
    return [*map(float, T[:3, 3]), *map(float, Rot.from_matrix(T[:3, :3]).as_quat())]


def target(Xm, frames, key, d_mm, phi_deg, h_mm):
    """tool pose with the plug tip at socket-frame offset (d, h) from the mouth and turned by phi (socket axes) about the tip"""
    R_S = frames.socket_R(key)
    tip_t = frames.tip_in_tool(key)
    tip_m = (Xm @ np.r_[tip_t, 1])[:3]
    dR = Rot.from_rotvec(R_S @ np.radians(phi_deg)).as_matrix()
    T = np.eye(4)
    T[:3, :3] = dR @ Xm[:3, :3]
    tip = tip_m + R_S @ (np.r_[d_mm[0], d_mm[1], h_mm] / 1000)
    T[:3, 3] = tip - T[:3, :3] @ tip_t
    return T


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plug", choices=("SFP", "SC"))
    p.add_argument("mouth", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--speed", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fine-share", type=float, default=0.7, help="share of poses in the fine range (the rest coarse)")
    a = p.parse_args()
    key = a.plug
    frames = fc.Frames.load(str(pathlib.Path(__file__).with_name("fusion_frames.json")), {key: str(a.mouth)})
    mouth = json.loads(a.mouth.read_text())
    Xm = fc.T_from_pose(mouth)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    cell = connect()
    if cell.state().get("mode") != "ready":
        raise SystemExit("arm not ready (freedrive off?)")
    R_S = frames.socket_R(key)

    def settle():
        for _ in range(50):   # the arm must have stopped before the next command (the cell refuses overlapping motions)
            st = cell.state()
            if not st.get("moving"):
                return
            time.sleep(0.2)

    def move(T):
        for k in range(5):
            settle()
            try:
                return cell.move_l(pose_of(T), speed=a.speed)
            except Exception as e:   # noqa: BLE001
                if "another motion" not in str(e) or k == 4:
                    raise
                print("   cell busy, retrying in 1 s", flush=True)
                time.sleep(1.0)

    def lift_to(h):
        """straight along the socket axis to height h, keeping the current lateral offset and orientation"""
        X = fc.T_from_pose(cell.state()["tcp_pose"])
        t = truth(pose_of(X), mouth, frames, key)
        X2 = X.copy()
        X2[:3, 3] += R_S[:, 2] * (h - t[5]) / 1000
        move(X2)

    try:
        t0 = truth(cell.state()["tcp_pose"], mouth, frames, key)
        if t0[5] < SAFE_MM:
            lift_to(SAFE_MM)
        for i in range(a.n):
            fine = rng.random() < a.fine_share
            if fine:
                d, phi, h = rng.uniform(-4, 4, 2), rng.uniform(-5, 5, 3), rng.uniform(4, 20)
            else:
                d, phi, h = rng.uniform(-12, 12, 2), rng.uniform(-10, 10, 3), rng.uniform(25, 45)
            T = target(Xm, frames, key, d, phi, h)
            above = target(Xm, frames, key, d, phi, max(h, SAFE_MM))
            lift_to(SAFE_MM)
            move(above)
            if h < SAFE_MM:
                move(T)
            time.sleep(0.6)
            st = cell.state()
            tcp = list(st["tcp_pose"])
            c2 = cell.image_array("cam2")
            t = truth(tcp, mouth, frames, key)
            stem = a.out / f"{i:04d}"
            cv2.imwrite(f"{stem}_cam2.jpg", c2)
            pathlib.Path(f"{stem}.json").write_text(json.dumps(dict(tcp=tcp, true=dict(zip(
                ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm"), np.round(t, 3).tolist())), asked=dict(
                d=np.round(d, 2).tolist(), phi=np.round(phi, 2).tolist(), h=round(float(h), 2)))))
            print(f"{i + 1}/{a.n} {'fine' if fine else 'coarse'}: true d ({t[0]:+.2f}, {t[1]:+.2f}) phi ({t[2]:+.1f}, {t[3]:+.1f}, "
                  f"{t[4]:+.1f}) h {t[5]:.1f}", flush=True)
        lift_to(SAFE_MM)
        print("done", flush=True)
    except BaseException as e:
        print("STOPPING:", e, flush=True)
        cell.stop()
        raise


if __name__ == "__main__":
    main()
