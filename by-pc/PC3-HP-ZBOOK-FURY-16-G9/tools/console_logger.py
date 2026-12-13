"""Read-only logger for the twin console (code/ui/server.py): polls GET /api/status and writes one JSON line per
sample, plus every new console event once. Never POSTs: it cannot start, stop or change anything.

    python3 console_logger.py RUN_DIR [--url http://127.0.0.1:8090] [--hz 5] [--seconds 0 (= until Ctrl-C)]

Writes RUN_DIR/console_status.jsonl (phase, t_plan, target joints/mode/age, L0 errors and latency, Jetson state,
twin online + stats, last result/stop) and RUN_DIR/console_events.jsonl. Start it before a run, stop it after
(Ctrl-C). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

KEEP = ("phase", "running", "sync", "motion", "t_plan", "target", "jetson", "last_stop", "last_result", "planning")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=0.0)
    a = ap.parse_args()
    out = Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen, t_end = 0, (time.time() + a.seconds) if a.seconds else None
    n = errors = 0
    with (out / "console_status.jsonl").open("a") as fs, (out / "console_events.jsonl").open("a") as fe:
        while t_end is None or time.time() < t_end:
            t0 = time.time()
            try:
                with urllib.request.urlopen(f"{a.url}/api/status", timeout=2) as r:
                    s = json.loads(r.read())
                ts = s.get("target_state", {}) or {}
                twin = s.get("twin", {}) or {}
                rec = {"wall": round(t0, 3), **{k: s.get(k) for k in KEEP},
                       "q": ts.get("position"), "mode": ts.get("mode"), "age_s": ts.get("age_s"),
                       "latency_ms": ts.get("latency_ms"), "l0": s.get("l0"),
                       "twin_online": twin.get("online"), "twin_stats": twin.get("stats")}
                fs.write(json.dumps(rec) + "\n")
                for e in sorted(s.get("events", []), key=lambda e: e.get("n", 0)):
                    if e.get("n", 0) > seen:
                        fe.write(json.dumps(e) + "\n")
                        seen = e["n"]
                n += 1
            except Exception as e:  # noqa: BLE001  # the console restarting, Wi-Fi: log and go on
                errors += 1
                fs.write(json.dumps({"wall": round(t0, 3), "error": f"{type(e).__name__}: {e}"}) + "\n")
            fs.flush(); fe.flush()
            time.sleep(max(0.0, 1.0 / a.hz - (time.time() - t0)))
    print(f"{n} samples, {errors} errors -> {out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
