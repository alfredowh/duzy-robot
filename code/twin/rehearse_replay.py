"""Rehearse a motion in the sim cell, then replay the same servo stream on the real cell with an L0 stop check.

    uv run python rehearse_replay.py sim                      # rehearse the free-space square in SimCell only
    uv run python rehearse_replay.py static --seconds 60      # REAL, read-only: log the state, no motion
    uv run python rehearse_replay.py replay --repeat 3        # REAL: the null run's free-space square, 3x
    uv run python rehearse_replay.py replay --jetson-l0 HOST  # REAL, plus the L0 watchdog on the Jetson (README_l0.md)
    uv run python rehearse_replay.py replay --sim-gateway 15560 --jetson-l0 127.0.0.1 --yes
                                                              # LOCAL test: sim_gateway.py, never the cell

replay: reads the real arm's joints, starts SimCell there (the twin synced), rehearses the path in sim, shows what will
run, asks you to confirm that someone is at the emergency stop, then plays the SAME stream on the real cell. The L0
check compares the real joints with the rehearsal at the same time and calls stop() on a breach, a stale state or a
mode other than "ready". After the run it fits the lag (dead time) between rehearsal and real.

Real runs are written to _tasks/2026-12-12-c03-kitting/04-data-policy/part-1/runs/<run id>/ plus a line in RUNS.md.
The token comes only from the environment (CELL_TOKEN); the host from configs/cell.yaml.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from sim_cell import ROOT, TWIN_ADDR, Lag, SimCell
from trajectory import at, free_square, joint_band_monitor, joint_wiggle, peak_joint_speed, play, tcp_pose

RUNS = ROOT / "_tasks/2026-12-12-c03-kitting/04-data-policy/part-1/runs"


def real_cell(sim_gateway_port: int | None = None):
    from cell_api import Cell  # type: ignore[import-untyped]

    if sim_gateway_port:  # sim_gateway.py on this machine: the fake cell's token, never the team's
        from sim_cell import fake

        return Cell("127.0.0.1", fake.FAKE_TOKEN, port=sim_gateway_port)
    cfg = yaml.safe_load((ROOT / "configs/cell.yaml").read_text())
    token = os.environ.get("CELL_TOKEN")
    if not token:
        sys.exit("CELL_TOKEN is not set: uv run --env-file ~/.config/forgis/cell.env python rehearse_replay.py ...")
    return Cell(cfg["host"], token, port=int(cfg.get("port", 5560)))


def ghost_sender():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(t: float, state: dict) -> None:
        try:
            sock.sendto(json.dumps({"t": time.time(), "ghost": state["position"]}).encode(), TWIN_ADDR)
        except OSError:
            pass

    return send


def rehearse(q0, args):
    traj = (joint_wiggle(q0, speed_rad_s=args.joint_speed) if args.path == "wiggle"
            else free_square(q0, up_m=args.up, side_m=args.side, speed_m_s=args.speed))
    sim = SimCell(start=list(q0), lag=Lag(args.dead, args.tau))
    log, outcome = play(sim, traj)
    sim.close()
    err = max(max(abs(a - b) for a, b in zip(q, at(traj, t), strict=True)) for t, q, *_ in log)
    print(f"rehearsal: {outcome}; {traj[-1][0]:.1f} s, {len(traj)} points, peak joint speed "
          f"{peak_joint_speed(traj):.3f} rad/s; sim tracking error max {err:.4f} rad")
    return traj, log


def fit_dead_time(rehearsal_log, real_log) -> tuple[float, float]:
    """The shift (s) of the real run against the rehearsal that fits best, and the max joint error at that shift."""
    rt = [(t, q) for t, q, *_ in rehearsal_log]
    best = (0.0, float("inf"))
    for shift in np.arange(-0.1, 0.4, 0.005):
        err = max(max(abs(a - b) for a, b in zip(q, at(rt, t - shift), strict=True)) for t, q, *_ in real_log)
        if err < best[1]:
            best = (float(shift), float(err))
    return best


def new_run(short: str) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    day = datetime.now().strftime("%Y-%m-%d")
    n = 1 + sum(1 for p in RUNS.iterdir() if p.is_dir() and p.name.startswith(day))
    run = RUNS / f"{day}-{n:02d}-{short}"
    run.mkdir()
    return run


def save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))


def log_line(run: Path, text: str) -> None:
    runs_md = RUNS / "RUNS.md"
    if not runs_md.exists():
        runs_md.write_text("# Runs (newest last)\n\n| run | what | result |\n|---|---|---|\n")
    with runs_md.open("a") as f:
        f.write(f"| {run.name} | {text} |\n")


def confirm(what: str, yes: bool = False) -> None:
    if yes:  # confirmed outside (the operator said someone is at the e-stop)
        print(f"\n{what}\nconfirmed with --yes: someone is at the emergency stop")
        return
    print(f"\n{what}\nSomeone must be at the emergency stop (rule 01). Type YES to start, anything else to cancel: ",
          end="", flush=True)
    if input().strip() != "YES":
        sys.exit("cancelled: nothing moved")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["sim", "static", "replay"])
    ap.add_argument("--seconds", type=float, default=60.0, help="static: how long to log")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--path", choices=["wiggle", "square"], default="wiggle",
                    help="wiggle: joint space (no IK, no singularity); square: TCP square (needs a pose away from singularities)")
    ap.add_argument("--joint-speed", type=float, default=0.05, help="rad/s, wiggle's mean speed of the fastest joint")
    ap.add_argument("--up", type=float, default=0.05, help="m up before the square")
    ap.add_argument("--side", type=float, default=0.06, help="m, the square's side")
    ap.add_argument("--speed", type=float, default=0.03, help="m/s, the TCP's mean speed")
    ap.add_argument("--band", type=float, default=0.05, help="rad, L0 stop band (widened until the null run sets it)")
    ap.add_argument("--dead", type=float, default=0.05, help="s, SimCell's dead time")
    ap.add_argument("--tau", type=float, default=0.05, help="s, SimCell's lag")
    ap.add_argument("--yes", action="store_true", help="the operator confirmed someone is at the e-stop")
    ap.add_argument("--jetson-l0", metavar="HOST[:PORT]", help="the L0 watchdog on the Jetson (UDP, default port 5591)")
    ap.add_argument("--jetson-band", type=float, help="rad, the watchdog's band (default: --band)")
    ap.add_argument("--jetson-lag", type=float, help="s, the arm behind the plan for the watchdog (default: dead + tau)")
    ap.add_argument("--sim-gateway", type=int, nargs="?", const=5560, metavar="PORT",
                    help="a LOCAL test: the cell is sim_gateway.py on 127.0.0.1 (runs go to local-only/)")
    args = ap.parse_args()
    if args.sim_gateway:
        global RUNS
        RUNS = ROOT / "local-only/sim-gateway-runs"

    if args.mode == "sim":
        from sim_cell import home

        rehearse(home(), args)
        return

    cell = real_cell(args.sim_gateway)
    st = cell.state()
    q0 = st["position"]
    print(f"real cell: mode {st['mode']}, joints {[round(v, 3) for v in q0]}, state age {st.get('age_s', 0):.3f} s")

    if args.mode == "static":
        run = new_run("null-static")
        rows, began = [], time.monotonic()
        while (t := time.monotonic() - began) < args.seconds:
            s = cell.state()
            rows.append({"t": t, "position": s["position"], "effort": s.get("effort"), "age_s": s.get("age_s"),
                         "mode": s.get("mode"), "wrench_est": s.get("extras", {})})
            time.sleep(0.008)
        save(run / "static.json", rows)
        pos = np.array([r["position"] for r in rows])
        ages = np.array([r["age_s"] or 0 for r in rows])
        summary = (f"static {args.seconds:.0f} s, {len(rows)} samples: joint std max {pos.std(0).max():.2e} rad; "
                   f"state age p50 {np.percentile(ages, 50) * 1e3:.1f} ms, p99 {np.percentile(ages, 99) * 1e3:.1f} ms, "
                   f"max {ages.max() * 1e3:.1f} ms")
        (run / "README.md").write_text(f"# {run.name}\n\nGoal: null run, static part (no motion).\nCell: "
                                       f"UFactory_850_3.\nCode: code/twin/rehearse_replay.py static.\n\n{summary}\n")
        log_line(run, f"null run static, read-only | {summary}")
        print(summary, "\n->", run)
        return

    if st["mode"] != "ready":
        sys.exit(f"the arm is not ready (mode {st['mode']}): nothing moved")
    traj, sim_log = rehearse(q0, args)
    p0, p1 = tcp_pose(q0)[:3, 3], tcp_pose(traj[-1][1])[:3, 3]
    zs = [tcp_pose(q)[2, 3] for _, q in traj]
    confirm(f"REAL replay ({args.path}), {args.repeat}x, {traj[-1][0]:.1f} s each, peak joint speed "
            f"{peak_joint_speed(traj):.3f} rad/s; TCP z {min(zs):.3f}..{max(zs):.3f} m (start {zs[0]:.3f}); ends "
            f"{np.linalg.norm(p1 - p0) * 1000:.1f} mm from the start. L0 band {args.band} rad. TCP now at {np.round(p0, 3).tolist()} m (base frame).", args.yes)
    run = new_run(f"null-replay-{args.path}")
    save(run / "rehearsal.json", {"traj": traj, "sim_log": sim_log, "args": vars(args)})
    l0 = None
    if args.jetson_l0:
        from l0_link import JetsonL0

        l0 = JetsonL0(args.jetson_l0)
        l0_band = args.jetson_band if args.jetson_band is not None else args.band
        l0_lag = args.jetson_lag if args.jetson_lag is not None else args.dead + args.tau
    results = []
    for k in range(args.repeat):
        st = cell.state()
        if st["mode"] != "ready":
            print(f"try {k + 1}: arm not ready ({st['mode']}), stopping the series")
            break
        if l0:
            print(f"Jetson L0: armed ({l0.arm(traj, l0_band, l0_lag)}), band {l0_band} rad, lag {l0_lag} s")
        try:
            log, outcome = play(cell, traj, monitor=joint_band_monitor(traj, args.band), on_state=ghost_sender(),
                                on_start=l0.on_start if l0 else None)
        finally:
            if l0:
                try:
                    l0.disarm()
                except RuntimeError as e:
                    print(f"WARNING: {e}")
        shift, err = fit_dead_time(sim_log, log)
        raw = max(max(abs(a - b) for a, b in zip(q, at(traj, t), strict=True)) for t, q, *_ in log)
        results.append({"try": k + 1, "outcome": outcome, "fit_shift_s": shift, "err_at_fit_rad": err,
                        "err_raw_rad": raw})
        save(run / f"real_{k + 1}.json", log)
        print(f"try {k + 1}: {outcome}; joint error vs plan max {raw:.4f} rad; best fit: real is {shift * 1000:.0f} ms "
              f"behind the rehearsal, error there {err:.4f} rad")
        if outcome != "done":
            break
        time.sleep(1.0)
    save(run / "results.json", results)
    summary = "; ".join(f"try {r['try']}: {r['outcome']}, shift {r['fit_shift_s'] * 1000:.0f} ms, "
                        f"err {r['err_at_fit_rad']:.4f} rad" for r in results)
    (run / "README.md").write_text(f"# {run.name}\n\nGoal: null run, free-space {args.path} rehearsed in SimCell and "
                                   f"replayed on the real arm.\nCell: UFactory_850_3.\nCode: code/twin/rehearse_replay.py "
                                   f"replay {' '.join(sys.argv[2:])}.\n\n{summary}\n")
    log_line(run, f"null run replay x{args.repeat} | {summary}")
    print("->", run)


if __name__ == "__main__":
    main()
