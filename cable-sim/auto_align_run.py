"""Unattended closed loop on the cell (the person at the e-stop asked for it): align the held SFP to Port A with the networks,
2 s pause before every move, then approach to APPROACH_MM above the mouth and stop. The gripper stays closed.
Guard: stops if the TRUE offset (from the mouth record) grows past 8 mm / 10 deg, i.e. the loop is running away.
"""
import json
import os
import sys
import time

import numpy as np

import fusion_controller as fc
import fusion_skills as fs
from fusion_dryrun import truth

PLUG = sys.argv[3] if len(sys.argv) > 3 else "SFP"
TARGET, MOUTH = "port", f"seated/mouth_{PLUG}_port.json"
APPROACH_MM = 2.0


BIAS = [float(v) for v in os.environ.get("FUSION_BIAS", "0,0,0,0,0,0").split(",")]   # pred - true on the cell: subtracted
# per-axis real-image response pred = SLOPE * true + BIAS (fitted on cell looks): the estimate becomes (pred - BIAS) / SLOPE
SLOPE = [float(v) for v in os.environ.get("FUSION_SLOPE", "1,1,1,1,1,1").split(",")]


class Auto(fs.Skills):
    def _look(self, plug, target, stage):
        tcp, mu, sg = super()._look(plug, target, stage)
        return tcp, [(m - b) / k for m, b, k in zip(mu, BIAS, SLOPE)], sg

    def _move(self, T, speed, what, confirm):
        tcp = list(self.cell.state()["tcp_pose"])
        X = fc.T_from_pose(tcp)
        D = np.linalg.inv(X) @ T
        print(f"   {what}: tool move {np.round(D[:3, 3] * 1000, 2).tolist()} mm -> in 2 s", flush=True)
        time.sleep(2.0)
        self._ready_arm()
        self.cell.move_l(fs._pose(T), speed=speed)
        t = truth(list(self.cell.state()["tcp_pose"]), self.mouth, *self._framesfor(PLUG, TARGET)[::-1])
        print(f"   now TRUE d ({t[0]:+.2f}, {t[1]:+.2f}) mm phi ({t[2]:+.2f}, {t[3]:+.2f}, {t[4]:+.2f}) deg height {t[5]:.1f} mm",
              flush=True)
        if np.hypot(t[0], t[1]) > float(os.environ.get("GUARD_MM", "8")) or np.linalg.norm(t[2:5]) > 10:
            raise RuntimeError("guard: true offset past 8 mm / 10 deg, stopping")
        return True


def main():
    sk = Auto(weights=sys.argv[1], seated_dir="seated_none", log_dir=sys.argv[2], use_cam1=os.environ.get("FUSION_CAM1", "0") == "1")  # cam1 crop was off on the cell: opt in
    sk.mouth = json.load(open(MOUTH))
    key, frames = sk._framesfor(PLUG, TARGET)
    sk._frames[key] = fc.Frames.load(sk.frames_path, {key: MOUTH})
    frames = sk._frames[key]
    t = truth(list(sk.cell.state()["tcp_pose"]), sk.mouth, frames, key)
    print(f"start TRUE d ({t[0]:+.2f}, {t[1]:+.2f}) mm phi ({t[2]:+.2f}, {t[3]:+.2f}, {t[4]:+.2f}) deg height {t[5]:.1f} mm", flush=True)
    fc.SWITCH_OUT = (99.0, 99.0)   # stay in the fine stage: the coarse network is the weak one on real images
    try:
        if not 8.0 <= t[5] <= 16.0:   # start at the fine look height, straight along the socket axis
            tcp = list(sk.cell.state()["tcp_pose"])
            D = fc.tool_delta(tcp, frames, key, [0, 0], [0, 0, 0], fc.FINE_HEIGHT)
            sk._move(fc.T_from_pose(tcp) @ D, sk.speed, f"to the fine height {fc.FINE_HEIGHT:.0f} mm along the axis", False)
        r = sk.align(PLUG, TARGET, confirm=False, stage="fine")   # start <= 20 mm: the coarse net is ~10 mm biased on the cell
        print("align:", json.dumps(r), flush=True)
        if r["status"] == "aligned":
            tcp = list(sk.cell.state()["tcp_pose"])
            D = fc.tool_delta(tcp, frames, key, [0, 0], [0, 0, 0], APPROACH_MM)
            sk._move(fc.T_from_pose(tcp) @ D, sk.slide_speed, f"approach to {APPROACH_MM} mm above the mouth", False)
        t = truth(list(sk.cell.state()["tcp_pose"]), sk.mouth, frames, key)
        print(f"END TRUE d ({t[0]:+.2f}, {t[1]:+.2f}) mm |d| {np.hypot(t[0], t[1]):.2f} mm, phi ({t[2]:+.2f}, {t[3]:+.2f}, "
              f"{t[4]:+.2f}) deg, height {t[5]:.1f} mm", flush=True)
    except BaseException as e:
        print("STOPPING:", e, flush=True)
        sk.cell.stop()
        raise


if __name__ == "__main__":
    main()
