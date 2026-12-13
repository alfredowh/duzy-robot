#!/usr/bin/env python3
"""Check plots for the world model: TCP path over the board drawing (top view) and FK vs controller TCP.

    ~/venvs/sim/bin/python code/sim/world/plot_checks.py      -> checks/topview_tcp_over_board.png, checks/fk_vs_controller.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world import World  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    w = World.load()
    traj = json.load(open(HERE / "trajectories/pullplace_ref.json"))
    Tbb = w.T("board", "base")
    s = traj["trajectory"]["samples"]
    P = np.array([x["tcp_base_ctrl"] for x in s])
    Pb = (Tbb @ np.c_[P, np.ones(len(P))].T)[:3].T * 1000
    F = np.array([x["tcp_base_fk"][:3] for x in s])

    fig, ax = plt.subplots(figsize=(8, 9))
    W, H = 212.5, 250
    ax.add_patch(plt.Rectangle((-W / 2, -H / 2), W, H, fc="#333", ec="k", alpha=0.25, label="board 212.5 x 250"))
    ax.add_patch(plt.Rectangle((-W / 2, H / 2), 290, 30, fc="#aaa", ec="k", alpha=0.5, label="foot profile"))
    for name, mk, col in (("port_a", "s", "tab:red"), ("port_b", "s", "tab:blue"), ("holder_sfp", "o", "tab:red"), ("holder_sc", "o", "tab:blue")):
        p = w.T("board", name)[:3, 3] * 1000
        ax.plot(p[0], p[1], mk, ms=11, mfc="none", mec=col, mew=2)
        ax.annotate(name, (p[0], p[1]), xytext=(6, 6), textcoords="offset points", color=col)
    ax.plot(-44.3, -52.5, "x", color="tab:red", ms=9, label="SFP holder in Michal's model")
    stages = sorted(set(x["anchor"] for x in s))
    cols = dict(zip(stages, plt.cm.tab10.colors))
    for a in stages:
        m = np.array([x["anchor"] == a for x in s])
        ax.scatter(Pb[m, 0], Pb[m, 1], s=3, color=cols[a], label=f"TCP, stage anchored to {a}")
    for k in traj["key_poses"]:
        if k["kind"] == "pose":
            p = (Tbb @ np.r_[k["tcp_base"][:3], 1])[:3] * 1000
            ax.plot(p[0], p[1], "k.", ms=5)
            ax.annotate(k["name"], (p[0], p[1]), fontsize=6, xytext=(3, -8), textcoords="offset points")
    ax.set_xlim(-260, 260)
    ax.set_ylim(-300, 200)
    ax.set_aspect("equal")
    ax.set_xlabel("board X [mm] (NIC rail -> SC rail)")
    ax.set_ylabel("board Y [mm] (holders -> foot / camera post)")
    ax.set_title("Reference program TCP over the board (top view, board frame = Michal's /World)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "checks/topview_tcp_over_board.png", dpi=130)

    # FK check on the raw recorded samples (not the resampled playback)
    import csv
    from world import T_from_pose7
    rows = list(csv.DictReader(open(HERE.parents[2] / "programs/pullplace-reference/trajectory.csv")))
    t = np.array([float(r["t_s"]) for r in rows])
    q = np.array([[float(r[f"pos{i}_rad"]) for i in range(1, 7)] for r in rows])
    still = np.array([max(abs(float(r[f"vel{i}_rad_s"])) for i in range(1, 7)) <= 1e-3 for r in rows])
    tcp = np.array([[float(r[k]) for k in ("tcp_x", "tcp_y", "tcp_z")] for r in rows])
    e = np.array([np.linalg.norm(w.fk_tcp(qi)[:3, 3] - ti) for qi, ti in zip(q, tcp)]) * 1000
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(t[~still], e[~still], ".", ms=2, color="tab:orange", label="moving (joint/TCP timing skew included)")
    ax.plot(t[still], e[still], ".", ms=2, color="tab:blue", label="static")
    ax.set_xlabel("recording time [s]")
    ax.set_ylabel("|FK(q) - controller TCP| [mm]")
    ax.set_title(f"Nominal URDF FK + TCP offset {w.tcp_offset[2, 3]:.4f} m vs controller TCP; static: mean {e[still].mean():.1f} mm, "
                 f"max {e[still].max():.1f} mm")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "checks/fk_vs_controller.png", dpi=130)
    print(f"FK vs controller, static samples: mean {e[still].mean():.2f} mm, max {e[still].max():.2f} mm; "
          f"moving: mean {e[~still].mean():.2f} mm, max {e[~still].max():.2f} mm")


if __name__ == "__main__":
    main()
