"""End-to-end test of the twin console against the LOCAL sim gateway only (never the cell).

    code/ui/run_demo.sh &                                  # sim gateway + console
    cd code/twin && uv run python ../ui/test_e2e.py [--shots local-only/ui] [--tries 3]

1. a full wiggle run (sync, rehearse, replay) -> done, sync AGREE throughout;
2. STOP mid-replay (POST /api/stop) x N: the sim arm's velocity read straight from the gateway (own connection) must be
   ~0 and the console's run thread ended, both within 0.3 s of the STOP request;
3. STOP during the rehearsal: the run ends, nothing reaches the target;
4. the injected disagreement (sim only): SOFT, then HARD, L0 stops the arm by itself.
Screenshots (headless Chrome) of idle, running and stopped go to --shots.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/twin"))
from cell_api import Cell  # noqa: E402  # type: ignore[import-untyped]

UI = "http://127.0.0.1:8090"


def get(path):
    with urllib.request.urlopen(UI + path, timeout=5) as r:
        return json.loads(r.read())


def post(path, body=None):
    req = urllib.request.Request(UI + path, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def wait_for(cond, timeout, every=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        s = get("/api/status")
        if cond(s):
            return s
        time.sleep(every)
    raise TimeoutError(f"condition not met in {timeout} s; last phase {s['phase']} sync {s['sync']}")


def shot(name, shots: Path | None):
    if not shots:
        return
    shots.mkdir(parents=True, exist_ok=True)
    out = shots / f"{name}.png"
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--screenshot={out}",
                    "--window-size=1500,1180", "--virtual-time-budget=2500", UI + "/?poll"],
                   capture_output=True, timeout=30)
    print(f"  screenshot {out} ({out.stat().st_size if out.exists() else 0} bytes)")


def wait_idle():
    wait_for(lambda s: not s["running"], 60)
    post("/api/resync")


def stop_mid_replay(gw: Cell, at_t: float) -> dict:
    post("/api/run", {"motion": "wave", "speed": 0.1})
    s = wait_for(lambda s: s["phase"] == "replay" and (s["t_plan"] or 0) > at_t, 60)
    st = gw.state()
    v_before = max(abs(v) for v in st["velocity"])
    t0 = time.monotonic()
    r = post("/api/stop")
    t_resp = time.monotonic() - t0
    # the arm, read straight from the gateway on our own connection
    still_at = None
    while time.monotonic() - t0 < 1.0:
        st = gw.state()
        if max(abs(v) for v in st["velocity"]) < 1e-4:
            still_at = time.monotonic() - t0
            break
    q1 = gw.state()["position"]
    time.sleep(0.5)
    q2 = gw.state()["position"]
    drift = max(abs(a - b) for a, b in zip(q1, q2, strict=True))
    s2 = get("/api/status")
    return {"t_plan": round(s["t_plan"], 2), "sync_before": s["sync"], "v_before": v_before,
            "http_stop_ms": round(t_resp * 1000, 1), "stop_reply_ms": r["stop_reply_ms"],
            "run_thread_ended_ms": r["run_thread_ended_ms"],
            "arm_still_ms": None if still_at is None else round(still_at * 1000, 1),
            "drift_after_rad": drift, "running_after": s2["running"], "phase_after": s2["phase"],
            "reply": r["reply"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path, default=ROOT / "local-only/ui")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--gateway-port", type=int, default=15560)
    ap.add_argument("--skip-full", action="store_true")
    a = ap.parse_args()
    gw = Cell("127.0.0.1", "fake-token", port=a.gateway_port, timeout_s=2.0)
    fails = []

    s = get("/api/status")
    assert s["target"] == "sim" and not s["real_allowed"], "the console must be on sim with real disabled"
    m = get("/api/motions")
    print(f"motions {m['motions']}, pick paths: {m['picks'] or m['pick_status']}")
    print(f"idle: phase {s['phase']}, sync {s['sync']}, target {s['target_desc']}, twin online {s['twin']['online']}")
    shot("idle", a.shots)

    if not a.skip_full:
        print("1. full run (wave, 0.1 rad/s)")
        post("/api/run", {"motion": "wave", "speed": 0.1})
        seen = set()
        s = wait_for(lambda s: s["phase"] == "replay" and (s["t_plan"] or 0) > 4.0, 60)
        seen.add(s["sync"])
        shot("running", a.shots)
        end = time.monotonic() + 60
        while (s := get("/api/status"))["running"] and time.monotonic() < end:
            if s["phase"] == "replay":
                seen.add(s["sync"])
            time.sleep(0.05)
        print(f"  outcome {s['last_result']}; sync states seen in replay {sorted(seen)}")
        if s["phase"] != "done" or s["last_result"]["outcome"] != "done" or seen - {"AGREE"}:
            fails.append("full run")
        wait_idle()

    print(f"2. STOP mid-replay x{a.tries}")
    res = []
    for k in range(a.tries):
        r = stop_mid_replay(gw, 2.0 + 1.5 * k)
        res.append(r)
        print("  ", json.dumps(r))
        if k == 0:
            shot("stopped", a.shots)
        ok = (r["arm_still_ms"] is not None and r["arm_still_ms"] < 300 and isinstance(r["run_thread_ended_ms"], float)
              and r["run_thread_ended_ms"] < 300 and not r["running_after"] and r["v_before"] > 1e-3
              and r["drift_after_rad"] < 1e-6)
        if not ok:
            fails.append(f"stop try {k + 1}")
        wait_idle()

    print("3. STOP during the rehearsal")
    q_before = gw.state()["position"]
    post("/api/run", {"motion": "wave", "speed": 0.1})
    wait_for(lambda s: s["phase"] == "rehearse" and (s["t_plan"] or 0) > 1.0, 30)
    r = post("/api/stop")
    s = get("/api/status")
    q_after = gw.state()["position"]
    moved = max(abs(x - y) for x, y in zip(q_before, q_after, strict=True))
    print(f"   stop {r['stop_reply_ms']} ms, run thread ended {r['run_thread_ended_ms']} ms, phase {s['phase']}, "
          f"target moved {moved:.2e} rad")
    if s["running"] or moved > 1e-6:
        fails.append("stop in rehearsal")
    wait_idle()

    print("4. injected disagreement (sim only): SOFT -> HARD -> L0 stop")
    post("/api/run", {"motion": "wave", "speed": 0.1, "jam": True})
    seen = []
    end = time.monotonic() + 60
    while time.monotonic() < end:
        s = get("/api/status")
        if s["phase"] == "replay" and (not seen or seen[-1] != s["sync"]):
            seen.append(s["sync"])
        if not s["running"] and s["phase"] not in ("sync",):
            break
        time.sleep(0.02)
    time.sleep(0.3)
    v = max(abs(x) for x in gw.state()["velocity"])
    print(f"   sync sequence {seen}; outcome {s['last_result'] and s['last_result']['outcome']}; arm speed after {v:.1e}")
    shot("l0-stop", a.shots)
    if "HARD" not in seen and "SOFT" not in seen or not s["last_result"] or "L0" not in s["last_result"]["outcome"] or v > 1e-4:
        fails.append("jam")
    wait_idle()

    num = lambda v: v if isinstance(v, (int, float)) else 1e9  # noqa: E731
    worst = max(num(r["run_thread_ended_ms"]) for r in res), max(num(r["arm_still_ms"]) for r in res)
    print(f"\nSTOP worst case over {len(res)} tries: run thread ended {worst[0]} ms, arm velocity 0 after {worst[1]} ms")
    print("PASS" if not fails else f"FAIL: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
