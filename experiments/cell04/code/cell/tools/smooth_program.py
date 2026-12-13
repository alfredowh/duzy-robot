#!/usr/bin/env python3
"""Smooth program from taught key poses (KIT-ADR-004 am.3, owner: smooth motion between waypoints, no stops).

Reads <run>/key_poses.json, builds ONE joint-space trajectory through all key poses: cubic Hermite segments, velocity
continuous at every via, zero velocity only at the first pose, at every gripper event (a dwell while the gripper acts)
and at the last pose. Segment time from the largest joint change at --speed (rad/s) and, into `insert`, from the TCP
distance at 5 mm/s. The peak joint speed stays below --cap (default 0.4 rad/s; the cell servo cap is 0.5).
Writes a new run folder <run>-smooth/ in the teach format (trajectory.json at 50 Hz + key_poses.json with the gripper
events at their times), so `replay.py <folder> --servo` plays it. No robot access here.

    ~/venvs/cell/bin/python smooth_program.py <teach or touchup run> [--speed 0.25] [--dwell 2.5]
"""
import argparse, json, math, pathlib, shutil, sys
import numpy as np

INSERT_SPEED = 0.005
LIN_SPEED = 0.03  # m/s mean-to-peak limit for segments touching a lin_/pull_out/insert pose (near the board)
TCP_SPEED = 0.15  # m/s for free moves
MIN_SEG_S = 0.8
DUP_DEG = 0.3


def build(items, speed, cap, dwell, rate=50.0):
    nodes = []  # (joints, tcp, name, stop)
    events = []  # (node index after which the event runs, item)
    for it in items:
        if it["kind"] == "pose":
            q = np.array(it["joints"], float)
            if nodes and np.degrees(np.abs(q - nodes[-1][0])).max() < DUP_DEG:
                continue
            nodes.append([q, it.get("tcp_pose"), it["name"], False])
        else:
            if nodes:
                nodes[-1][3] = True
                events.append((len(nodes) - 1, it))
    nodes[0][3] = nodes[-1][3] = True
    n = len(nodes)
    T = []
    for i in range(n - 1):
        dq = np.abs(nodes[i + 1][0] - nodes[i][0]).max()
        t = max(dq / speed, MIN_SEG_S)
        if nodes[i][1] and nodes[i + 1][1]:
            d = np.linalg.norm(np.array(nodes[i + 1][1][:3]) - np.array(nodes[i][1][:3]))
            name = nodes[i + 1][2]
            near = name in ("insert", "pull_out") or name.startswith("lin_") or nodes[i][2] == "insert"
            v = INSERT_SPEED if name == "insert" else (LIN_SPEED if near else TCP_SPEED)
            t = max(t, 1.5 * d / v)  # 1.5: a cubic segment peaks at 1.5x its mean speed
        T.append(t)
    for _ in range(20):
        V = [np.zeros(6) for _ in range(n)]
        for i in range(1, n - 1):
            if nodes[i][3]:
                continue
            a = (nodes[i][0] - nodes[i - 1][0]) / T[i - 1]
            b = (nodes[i + 1][0] - nodes[i][0]) / T[i]
            v = np.where(np.sign(a) == np.sign(b), (a * T[i] + b * T[i - 1]) / (T[i - 1] + T[i]), 0.0)
            V[i] = v
        # peak speed per segment (sampled) -> stretch segments over the cap
        ok = True
        for i in range(n - 1):
            s = np.linspace(0, 1, 41)
            vs = np.abs(np.array([hermite_d(nodes[i][0], nodes[i + 1][0], V[i], V[i + 1], T[i], u) for u in s])).max()
            if vs > cap:
                T[i] *= vs / cap * 1.02
                ok = False
        if ok:
            break
    ts, qs, ev = [], [], []
    t0 = 0.0
    dt = 1.0 / rate
    ev_by_node = {}
    for k, it in events:
        ev_by_node.setdefault(k, []).append(it)
    for i in range(n):
        if i in ev_by_node:  # dwell at a stop with gripper events
            for j, it in enumerate(ev_by_node[i]):
                ev.append((t0 + 0.2 + j * dwell, it))
            hold = 0.2 + len(ev_by_node[i]) * dwell
            for u in np.arange(0, hold, dt):
                ts.append(t0 + u); qs.append(nodes[i][0].copy())
            t0 += hold
        if i == n - 1:
            ts.append(t0); qs.append(nodes[i][0].copy())
            break
        for u in np.arange(0, T[i], dt):
            ts.append(t0 + u); qs.append(hermite(nodes[i][0], nodes[i + 1][0], V[i], V[i + 1], T[i], u / T[i]))
        t0 += T[i]
    return nodes, T, ts, qs, ev


def hermite(p0, p1, v0, v1, T, s):
    h00, h10, h01, h11 = 2*s**3 - 3*s**2 + 1, s**3 - 2*s**2 + s, -2*s**3 + 3*s**2, s**3 - s**2
    return h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1


def hermite_d(p0, p1, v0, v1, T, s):
    d00, d10, d01, d11 = 6*s**2 - 6*s, 3*s**2 - 4*s + 1, -6*s**2 + 6*s, 3*s**2 - 2*s
    return (d00 * p0 + d01 * p1) / T + d10 * v0 + d11 * v1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--speed", type=float, default=0.25, help="nominal joint speed rad/s for segment timing")
    ap.add_argument("--cap", type=float, default=0.4, help="peak joint speed rad/s (servo cap 0.5)")
    ap.add_argument("--dwell", type=float, default=2.5, help="s per gripper event at its stop")
    a = ap.parse_args(argv)
    src = pathlib.Path(a.run)
    kp = json.loads((src / "key_poses.json").read_text())
    nodes, T, ts, qs, ev = build(kp["items"], a.speed, a.cap, a.dwell)
    out = src.parent / (src.name + "-smooth")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    samples = [{"t_s": float(t), "position": [float(v) for v in q], "wrench": [None] * 6} for t, q in zip(ts, qs)]
    vmax = max(float(np.abs((np.array(qs[k]) - np.array(qs[k - 1]))).max() / (ts[k] - ts[k - 1])) for k in range(1, len(ts)) if ts[k] > ts[k - 1])
    meta = {"source": str(src), "tool": "smooth_program.py", "speed": a.speed, "cap": a.cap, "dwell": a.dwell, "duration_s": ts[-1], "max_joint_speed": vmax,
            "segments": [{"from": nodes[i][2], "to": nodes[i + 1][2], "T_s": round(T[i], 2), "stop_at_end": nodes[i + 1][3]} for i in range(len(T))]}
    (out / "trajectory.json").write_text(json.dumps({"meta": meta, "samples": samples}))
    items = [{"kind": "pose", "name": nd[2], "joints": nd[0].tolist(), "tcp_pose": nd[1], "t_s": None} for nd in nodes]
    for t, it in ev:
        e = dict(it); e["t_s"] = t; e.pop("frame_seq", None); items.append(e)
    (out / "key_poses.json").write_text(json.dumps({"run_id": out.name, "source": str(src), "items": items}, indent=1))
    if (src / "board_ref.json").exists():  # same poses, same board (KIT-ADR-012 am.: replay.py checks it); none -> the OLD board, as the source
        shutil.copy(src / "board_ref.json", out / "board_ref.json")
    print(f"smooth program: {out}")
    print(f"duration {ts[-1]:.1f} s, peak joint speed {vmax:.3f} rad/s, {len(nodes)} poses, {len(ev)} gripper events")
    for s in meta["segments"]:
        print(f"  {s['from']:>16} -> {s['to']:<16} {s['T_s']:6.2f} s{'  STOP' if s['stop_at_end'] else ''}")
    for t, it in ev:
        print(f"  gripper {it['op']} at {t:.1f} s (width {it.get('asked_width_m')}, force {it.get('asked_force_n')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
