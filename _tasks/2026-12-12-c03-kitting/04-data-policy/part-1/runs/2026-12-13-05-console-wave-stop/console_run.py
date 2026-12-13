"""Drive one console run and report. Any driver error -> STOP.

    python3 console_run.py TARGET MOTION [--until pregrasp] [--speed 0.05] [--stop-at 0.5] [--timeout 400]
TARGET must match the console's current target (sim / real): this script never switches it.
"""
import argparse
import json
import time
import urllib.request

B = "http://127.0.0.1:8090"
ap = argparse.ArgumentParser()
ap.add_argument("target", choices=["sim", "real"])
ap.add_argument("motion")
ap.add_argument("--until", default="pregrasp")
ap.add_argument("--speed", type=float, default=0.05)
ap.add_argument("--stop-at", type=float, default=None, help="STOP at this fraction of the replay")
ap.add_argument("--timeout", type=float, default=400)
ap.add_argument("--stop-in", default=None, help="STOP inside the plan segment whose name contains this")
ap.add_argument("--stop-seg-frac", type=float, default=0.5)
ap.add_argument("--max-line-mm-s", type=float, default=None, help="STOP before the replay if the slowed pick's straight lines are faster (or it was not slowed)")
a = ap.parse_args()


def call(path, body=None):
    req = urllib.request.Request(B + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-Stop-Source": "claude-test"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def stop(why):
    print(f"STOP sent ({why}): {call('/api/stop', {})}")


try:
    s = call("/api/status")
    assert s["target"] == a.target, f"console target is {s['target']}, not {a.target}"
    assert s["target_state"].get("mode") == "ready", f"target mode {s['target_state'].get('mode')}"
    n0 = max((e.get("n", 0) for e in s["events"]), default=0)
    body = {"motion": a.motion, "speed": a.speed, "until": a.until, "clear": a.target == "real"}
    print("run:", body, call("/api/run", body))
    t0, last = time.monotonic(), None
    while True:
        s = call("/api/status")
        ph, tp, plan = s["phase"], s["t_plan"], s["plan"] or {}
        key = (ph, s["jetson"]["state"])
        if key != last:
            print(f"{time.monotonic() - t0:6.1f} s  phase {ph}  jetson {s['jetson']['state']}  plan {plan.get('duration')}")
            last = key
        dur = plan.get("duration")
        if a.stop_at is not None and ph == "replay" and dur and tp is not None and tp >= a.stop_at * dur:
            print(f"t_plan {tp:.1f} of {dur:.1f} s")
            stop(f"at {a.stop_at:.0%}")
            break
        if a.max_line_mm_s is not None and ph == "rehearse":
            import re
            evs = [e["text"] for e in s["events"] if e.get("n", 0) > n0]
            m = [re.search(r"straight lines ([0-9.]+) mm/s", t) for t in evs]
            m = [float(x.group(1)) for x in m if x]
            if not m or m[-1] > a.max_line_mm_s:
                print(f"straight-line speed {m[-1] if m else '18 (not slowed)'} mm/s > {a.max_line_mm_s}: STOP before the replay")
                stop("too fast for the guard")
                break
            if not getattr(a, "_said", False):
                print(f"guard ok: straight lines {m[-1]} mm/s <= {a.max_line_mm_s}"); a._said = True
        segs = plan.get("segments") or []
        if a.stop_in and ph == "replay" and tp is not None:
            hit = [g for g in segs if a.stop_in in (g.get("name") or "")]
            if hit and tp >= hit[0]["t0"] + a.stop_seg_frac * (hit[0]["t1"] - hit[0]["t0"]):
                print(f"t_plan {tp:.1f}: {a.stop_seg_frac:.0%} into '{hit[0]['name']}' ({hit[0]['t0']:.1f}-{hit[0]['t1']:.1f} s)")
                stop(f"{a.stop_seg_frac:.0%} into {hit[0]['name']}")
                break
        if not s["running"] and ph not in ("sync", "planning"):
            break
        if time.monotonic() - t0 > a.timeout:
            stop("driver timeout")
            break
        time.sleep(0.1)
    time.sleep(2.0)
    s = call("/api/status")
    ts = s["target_state"]
    print("end: phase", s["phase"], "sync", s["sync"], "mode", ts.get("mode"), "jetson", s["jetson"]["state"])
    print("joints", [round(v, 4) for v in ts.get("position", [])])
    print("last_result:", json.dumps(s.get("last_result"))[:700])
    print("l0:", {k: v for k, v in s["l0"].items() if k in ("err_rehearsal", "err_plan", "latency_p50_ms", "latency_max_ms")})
    for e in sorted((e for e in s["events"] if e.get("n", 0) > n0), key=lambda e: e["n"]):
        print(f"  {e['kind']:5} {e['text'][:260]}")
except BaseException as e:  # noqa: BLE001
    print("driver error:", repr(e))
    try:
        stop("driver error")
    finally:
        raise
