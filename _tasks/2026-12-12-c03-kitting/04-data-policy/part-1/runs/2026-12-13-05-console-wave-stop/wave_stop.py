"""Console test: wave on the real target, STOP at half the replay, then report. Any error -> STOP."""
import json
import sys
import time
import urllib.request

B = "http://127.0.0.1:8090"
FRACTION = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5  # 0.5: STOP halfway; >1: no STOP (full run)


def call(path, body=None):
    req = urllib.request.Request(B + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-Stop-Source": "claude-test"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def st():
    return call("/api/status")


def stop(why):
    r = call("/api/stop", {})
    print(f"STOP sent ({why}): {r}")
    return r


try:
    s = st()
    assert s["target"] == "real" and s["target_state"].get("mode") == "ready", (s["target"], s["target_state"].get("mode"))
    print("run:", call("/api/run", {"motion": "wave", "speed": 0.05, "clear": True}))
    t0 = time.monotonic()
    last_phase, stopped, q_at_stop = None, False, None
    while True:
        s = st()
        ph, tp, plan = s["phase"], s["t_plan"], s["plan"] or {}
        if ph != last_phase:
            print(f"{time.monotonic() - t0:6.1f} s  phase {ph}  jetson {s['jetson']['state']}  plan {plan.get('duration')} s")
            last_phase = ph
        dur = plan.get("duration")
        if not stopped and ph == "replay" and dur and tp is not None and tp >= FRACTION * dur:
            q_at_stop = s["target_state"]["position"]
            print(f"t_plan {tp:.2f} of {dur:.2f} s, joints {[round(v, 4) for v in q_at_stop]}")
            stop("halfway")
            stopped = True
            break
        if not s["running"]:
            print(f"run ended by itself: phase {ph}, result {s.get('last_result')}")
            break
        if time.monotonic() - t0 > 240:
            stop("test timeout")
            stopped = True
            break
        time.sleep(0.05)
    time.sleep(2.0)
    s = st()
    q = s["target_state"]["position"]
    print("after: mode", s["target_state"].get("mode"), "phase", s["phase"], "sync", s["sync"],
          "jetson", s["jetson"]["state"])
    if q_at_stop:
        print("moved after STOP (2 s later vs at the STOP poll):", round(max(abs(a - b) for a, b in zip(q, q_at_stop)), 4), "rad")
    print("last_stop:", s.get("last_stop"))
    print("last_result:", json.dumps(s.get("last_result"))[:600])
    print("l0:", {k: v for k, v in s["l0"].items() if k in ("err_rehearsal", "err_plan", "latency_p50_ms", "latency_max_ms")})
    for e in reversed(s["events"][:14]):
        print("  event:", e)
except BaseException as e:  # noqa: BLE001
    print("driver error:", repr(e))
    try:
        stop("driver error")
    finally:
        raise
