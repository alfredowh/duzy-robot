#!/usr/bin/env python3
"""Record camera frames together with the robot and gripper state, through cell_api (READ ONLY: moves nothing).

    set -a; . ./cell.env   # your own file exporting CELL_HOST and CELL_TOKEN, never committed; set +a
    ~/venvs/cell/bin/python capture_frames_state.py --camera cam1 --camera cam2 --interval 2 --label teach

Each tick reads the robot state, the gripper state, one frame per camera and the robot state again, and writes to
TASK-realization/local-only/datasets/<YYYYmmdd-HHMMSS>-<label>/ of the repository's main checkout (not synced):
  images/<camera>-<NNNNNN>.jpg
  frames.jsonl   one line per tick: host times, `state` (read just before the frames; `estimated_tcp_wrench` is the
                 arm's estimate from its joint currents, not a force sensor), `state_after` (just after), `gripper`
                 (every field), `images` per camera (file, bytes, t_s when received, call_s), `call_s` of the other
                 calls. NaN ("not measured") is written as null. `stamp` is the cell's clock.
  meta.json      cell capabilities, the recording settings and why the recording ended
The camera gives no capture time: a frame belongs between `state.stamp` and `state_after.stamp`.
Stops at --duration, --count, Ctrl-C / SIGTERM (the tick in progress is finished), after --max-fails failed ticks in a
row, or when a ping of the cell before a tick is lost or slower than --ping-limit-ms. Token from the environment only.
Exit code: 0 ok, 1 no frame, 3 stopped because of the link.
"""
import argparse, datetime, json, math, os, pathlib, re, signal, subprocess, sys, threading, time

from cell_api import PORT, Cell, CellError

STATE_KEYS = ("stamp", "age_s", "position", "velocity", "current", "effort", "tcp_pose", "mode", "moving")
WRENCH_KEYS = tuple(f"estimated_tcp_wrench_{i}" for i in range(6))
LINK_STOPS = ("ping", "cell calls failed")


def clean(v):
    """JSON has no NaN/inf: nothing measured becomes null."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def pick_state(sample):
    out = {k: clean(sample.get(k)) for k in STATE_KEYS}
    extras = sample.get("extras") or {}
    out["estimated_tcp_wrench"] = [clean(extras.get(k)) for k in WRENCH_KEYS]
    return out


def ping_ms(host, run=subprocess.run):
    """Round trip of one ping in ms, None when lost."""
    r = run(["ping", "-c", "1", "-W", "1", host], capture_output=True, text=True)
    m = re.search(r"time=([\d.]+) ms", r.stdout)
    return float(m.group(1)) if r.returncode == 0 and m else None


def datasets_root() -> pathlib.Path:
    """local-only/datasets of the MAIN checkout, so that data does not vanish with a git worktree."""
    here = pathlib.Path(__file__).resolve().parent
    try:
        common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        root = pathlib.Path(common).parent / "TASK-realization"
        if root.is_dir():
            return root / "local-only" / "datasets"
    except (OSError, subprocess.CalledProcessError):
        pass
    return here.parents[2] / "local-only" / "datasets"


def record(cell, out, cameras=("cam1",), interval=2.0, duration=None, count=None, stop=None,
           max_fails=1, ping=None, ping_limit_ms=200.0):
    """Record until stop, duration, count or a link problem. Returns (ticks written, why it ended).
    `ping` is a function returning the round trip in ms (None: lost); None switches the check off."""
    stop = stop or threading.Event()
    (out / "images").mkdir(parents=True, exist_ok=True)
    meta = {"cameras": list(cameras), "interval_s": interval, "ping_limit_ms": ping_limit_ms,
            "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "capabilities": clean(cell.capabilities())}
    n = fails = 0
    reason = "stopped"
    t0 = time.monotonic()

    def timed(call, *args):
        t = time.monotonic()
        value = call(*args)
        return value, round(time.monotonic() - t, 3)

    with open(out / "frames.jsonl", "a") as fh:
        while not stop.is_set():
            if count is not None and n >= count:
                reason = "count reached"
                break
            if duration is not None and time.monotonic() - t0 >= duration:
                reason = "duration reached"
                break
            tick = time.monotonic()
            rtt = None
            if ping:
                rtt = ping()
                if rtt is None or rtt > ping_limit_ms:
                    reason = "ping lost" if rtt is None else f"ping {rtt:.0f} ms"
                    break
            try:
                wall = datetime.datetime.now().isoformat(timespec="milliseconds")
                before, s_state = timed(cell.state)
                gripper, s_gripper = timed(cell.gripper_state)
                images = {}
                for cam in cameras:
                    jpg, s_img = timed(cell.image, cam)
                    name = f"images/{cam}-{n:06d}.jpg"
                    (out / name).write_bytes(jpg)
                    images[cam] = {"file": name, "bytes": len(jpg), "t_s": round(time.monotonic() - t0, 3),
                                   "call_s": s_img}
                after, s_after = timed(cell.state)
            except CellError as e:
                fails += 1
                print(f"tick failed ({fails}/{max_fails}): {e}", file=sys.stderr, flush=True)
                if fails >= max_fails:
                    reason = f"cell calls failed: {e}"
                    break
                stop.wait(1.0)
                continue
            fails = 0
            fh.write(json.dumps({"index": n, "time": wall, "t_s": round(tick - t0, 3), "ping_ms": rtt,
                                 "call_s": {"state": s_state, "gripper": s_gripper, "state_after": s_after},
                                 "state": pick_state(before), "gripper": clean(gripper), "images": images,
                                 "state_after": pick_state(after)}, allow_nan=False) + "\n")
            fh.flush()
            n += 1
            if n % 30 == 0:
                print(f"{n} ticks, {time.monotonic() - t0:.0f} s, ping {rtt} ms", flush=True)
            stop.wait(max(0.0, interval - (time.monotonic() - tick)))
    meta.update(ticks=n, ended=reason)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    return n, reason


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", action="append", help="camera name, repeatable (default cam1)")
    ap.add_argument("--duration", type=float, help="seconds (default: until --count or Ctrl-C)")
    ap.add_argument("--count", type=int, help="number of ticks")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds from one tick to the next")
    ap.add_argument("--max-fails", type=int, default=1, help="failed ticks in a row that end the recording")
    ap.add_argument("--ping-limit-ms", type=float, default=200.0, help="stop above this round trip; 0: no ping check")
    ap.add_argument("--label", default="capture")
    ap.add_argument("--out", help="dataset folder (default local-only/datasets/<time>-<label>)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CELL_PORT", PORT)))
    a = ap.parse_args()
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        print("set CELL_HOST and CELL_TOKEN first")
        return 2
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(a.out) if a.out else datasets_root() / f"{ts}-{a.label}"
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    cameras = a.camera or ["cam1"]
    ping = (lambda: ping_ms(host)) if a.ping_limit_ms > 0 else None
    cell = Cell(host, token, port=a.port, timeout_s=5.0)
    print(f"recording {'+'.join(cameras)} + state -> {out} (Ctrl-C stops)", flush=True)
    t0 = time.monotonic()
    try:
        n, reason = record(cell, out, cameras, a.interval, a.duration, a.count, stop, a.max_fails, ping,
                           a.ping_limit_ms)
    except CellError as e:
        print(f"cell not answering: {e}", file=sys.stderr)
        return 3
    print(f"{n} ticks in {time.monotonic() - t0:.1f} s, ended: {reason} -> {out}")
    if reason.startswith(LINK_STOPS):
        return 3
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
