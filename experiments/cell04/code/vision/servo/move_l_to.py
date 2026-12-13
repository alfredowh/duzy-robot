#!/usr/bin/env python3
"""One guarded, monitored straight move to the recorded tcp_pose of a taught key pose (KIT-ADR-012 guard, kind "look").

    move_l_to.py <pose name> [--speed 0.01] [--max-dist 0.15] [--program DIR]

Refuses when the target is outside the guard box or farther than --max-dist from the current TCP. While moving, state() is
polled at ~10 Hz: mode not ready, a joint outside [current, target joints] +- 5 deg, or the TCP more than 20 mm off the
straight line -> cell.stop(), exit 1. Written 2026-12-12 for the vertical descent onto lin_pre_insert (KIT-ADR-004 am.6)."""
import argparse, json, math, os, pathlib, sys, threading, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import guard  # noqa: E402
import backend  # noqa: E402  (KIT-ADR-015 am.1: VISION_BACKEND=cell|sim)

PROG = HERE.parents[2] / "programs" / "pullplace-reference" / "key_poses.json"


def seg_dist(p, a, b):
    ab = [b[i] - a[i] for i in range(3)]; ap = [p[i] - a[i] for i in range(3)]
    L = sum(x * x for x in ab)
    t = 0.0 if L == 0 else max(0.0, min(1.0, sum(ap[i] * ab[i] for i in range(3)) / L))
    return math.dist(p[:3], [a[i] + t * ab[i] for i in range(3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pose")
    ap.add_argument("--speed", type=float, default=0.01)
    ap.add_argument("--max-dist", type=float, default=0.15)
    ap.add_argument("--program", default=None, help="program folder with key_poses.json (default pullplace-reference)")
    backend.add_cli(ap)
    a = ap.parse_args()
    backend.apply_cli(a)
    if not 0 < a.speed <= 0.02:
        sys.exit("speed must be in (0, 0.02] m/s")
    prog_dir = pathlib.Path(a.program) if a.program else PROG.parent
    kp = {i["name"]: i for i in json.load(open(prog_dir / "key_poses.json"))["items"] if i["kind"] == "pose"}
    if a.pose not in kp:
        sys.exit(f"unknown pose {a.pose} in {prog_dir}")
    tgt = kp[a.pose]
    import board_ref  # KIT-ADR-012 am. (team, 2026-12-13): the program's board must be the world's, before any motion
    try:
        board_ref.require(prog_dir, poses=[a.pose], who="move_l_to")
    except board_ref.BoardMismatch as e:
        sys.exit(str(e))
    c = backend.cell(timeout_s=10.0)
    print(backend.describe())
    s0 = c.state()
    if s0["mode"] != "ready":
        sys.exit(f"not ready: {s0['mode']}")
    cur, target = list(s0["tcp_pose"]), list(tgt["tcp_pose"])
    d = math.dist(cur[:3], target[:3])
    if d > a.max_dist:
        sys.exit(f"refused: target {d * 1000:.0f} mm away (max {a.max_dist * 1000:.0f} mm)")
    r = guard.check_target(target, target, "look", current_pose=cur)
    if not r.ok:
        sys.exit("GUARD REJECT: " + "; ".join(r.reasons))
    j0 = [math.degrees(v) for v in s0["position"][:6]]; jt = [math.degrees(v) for v in tgt["joints"]]
    lo = [min(x, y) - 5 for x, y in zip(j0, jt)]; hi = [max(x, y) + 5 for x, y in zip(j0, jt)]
    box = {}

    def work():
        try:
            box["r"] = c.move_l(target, a.speed)
        except Exception as e:  # noqa: BLE001
            box["error"] = e
    print(f"move_l {a.pose}: {d * 1000:.1f} mm at {a.speed} m/s", flush=True)
    th = threading.Thread(target=work, daemon=True); th.start(); t0 = time.time()
    try:
        while th.is_alive():
            st = c.state(); pos = [math.degrees(v) for v in st["position"][:6]]
            bad = None
            if st["mode"] != "ready":
                bad = f"mode {st['mode']}"
            elif any(p < l or p > h for p, l, h in zip(pos, lo, hi)):
                bad = f"joint envelope: {[round(p, 1) for p in pos]}"
            elif seg_dist(st["tcp_pose"], cur, target) > 0.02:
                bad = "TCP off the straight line by > 20 mm"
            elif time.time() - t0 > 3 * d / a.speed + 10:
                bad = "timeout"
            if bad:
                c.stop(); print("STOP:", bad, flush=True); return 1
            time.sleep(0.1)
    except KeyboardInterrupt:
        c.stop(); print("Ctrl-C: STOP"); return 130
    st = c.state()
    if "error" in box or st["mode"] != "ready":
        c.stop(); print(f"FAILED: {box.get('error')}; mode {st['mode']}"); return 1
    print(f"  {a.pose} reached in {time.time() - t0:.1f} s, TCP {[round(v * 1000, 1) for v in st['tcp_pose'][:3]]} mm (taught "
          f"{[round(v * 1000, 1) for v in target[:3]]})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
