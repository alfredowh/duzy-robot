#!/usr/bin/env python3
"""Retreat to `start` (home) back along taught key poses with move_j at low joint speed, keeping the gripper as it is.

    ~/venvs/cell/bin/python retreat_home.py --via align_j6 lift_up pre_connector1 start [--speed 0.1] [--recover]

Each move_j runs in a thread (an exception from move_j or a mode other than ready at the end -> stop() and exit 1) while state() is polled at ~10 Hz: if the mode leaves ready or a joint leaves the
[start, target] envelope by more than 5 deg, cell.stop() is sent and the script exits 1. Token from CELL_TOKEN only.
Written 2026-12-12 22:21 after a pedal STOP on the way align_j6 -> lin_pre_insert (BB: collision at the top, go home).
"""
import argparse, json, math, os, pathlib, sys, threading, time

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  # code/vision, appended (no shadowing)
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim)

PROG = pathlib.Path(__file__).resolve().parents[3] / "programs" / "pullplace-reference" / "key_poses.json"
TOL_DEG = 5.0


def poses(path=PROG):
    """taught key poses plus the side-approach vias (side_approach.json next to key_poses.json, KIT-ADR-004 am.6)"""
    kp = {i["name"]: i for i in json.load(open(path))["items"] if i["kind"] == "pose"}
    side = pathlib.Path(path).with_name("side_approach.json")
    if side.exists():
        for v in json.load(open(side))["via"]:
            kp[v["name"]] = {"name": v["name"], "joints": v["joints"]}
    return kp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--via", nargs="+", required=True)
    ap.add_argument("--speed", type=float, default=0.1)
    ap.add_argument("--recover", action="store_true")
    ap.add_argument("--program", default=None, help="program folder with key_poses.json (default pullplace-reference)")
    backend.add_cli(ap)
    a = ap.parse_args()
    backend.apply_cli(a)
    if not 0 < a.speed <= 0.15:
        sys.exit("speed must be in (0, 0.15] rad/s")
    kp = poses(pathlib.Path(a.program) / "key_poses.json" if a.program else PROG)
    for n in a.via:
        if n not in kp:
            sys.exit(f"unknown pose {n}")
    import board_ref  # KIT-ADR-012 am. (team, 2026-12-13): board-relative vias only when the program's board is the world's; start/home only: allowed
    try:
        board_ref.require(pathlib.Path(a.program) if a.program else PROG.parent, poses=a.via, who="retreat_home")
    except board_ref.BoardMismatch as e:
        print(e)
        return 3
    c = backend.cell(timeout_s=10.0)
    print(backend.describe())
    s = c.state()
    if s["mode"] != "ready" and a.recover:
        print("recover:", c.recover()); time.sleep(1); print("enable:", c.enable(True)); time.sleep(1); s = c.state()
    if s["mode"] != "ready":
        sys.exit(f"not ready: {s['mode']}")
    for n in a.via:
        s0 = [math.degrees(v) for v in c.state()["position"][:6]]
        tj = kp[n]["joints"]
        t = [math.degrees(v) for v in tj]
        lo, hi = [min(x, y) - TOL_DEG for x, y in zip(s0, t)], [max(x, y) + TOL_DEG for x, y in zip(s0, t)]
        box = {}

        def work():
            try:
                box["r"] = c.move_j(tj, a.speed)
            except Exception as e:  # noqa: BLE001  (2026-12-12 22:40: an error here was swallowed and "reached" printed)
                box["error"] = e
        th = threading.Thread(target=work, daemon=True)
        t0 = time.time()
        print(f"move_j {n} at {a.speed} rad/s ...", flush=True)
        try:
            th.start()
            while th.is_alive():
                st = c.state()
                pos = [math.degrees(v) for v in st["position"][:6]]
                bad = st["mode"] != "ready" or any(p < l or p > h for p, l, h in zip(pos, lo, hi))
                if bad:
                    c.stop()
                    print(f"STOP: mode {st['mode']}, joints {[round(p, 1) for p in pos]}", flush=True)
                    return 1
                time.sleep(0.1)
        except KeyboardInterrupt:
            c.stop(); print("Ctrl-C: STOP"); return 130
        st = c.state()
        if "error" in box or st["mode"] != "ready":
            c.stop()
            print(f"FAILED at {n}: {box.get('error')}; mode {st['mode']}, TCP {[round(v * 1000, 1) for v in st['tcp_pose'][:3]]} mm", flush=True)
            return 1
        print(f"  {n} reached in {time.time() - t0:.1f} s, TCP {[round(v * 1000, 1) for v in st['tcp_pose'][:3]]} mm, mode {st['mode']}", flush=True)
    print("width", c.gripper_state()["width"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
