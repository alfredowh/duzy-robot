#!/usr/bin/env python3
"""Distance of each replay run to the successful run 21 along its path, and the port-area views (review 2026-12-12-runs-vs-reference). Run from TASK-realization/."""
import csv, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rd = pathlib.Path("_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs")
def load(k):
    p = sorted(rd.glob(f"2026-12-12-{k}-*"))[0]; rows = list(csv.DictReader(open(p / "poll_samples.csv")))
    return p.name[11:], np.array([[float(r["tcp_x_mm"]), float(r["tcp_y_mm"]), float(r["tcp_z_mm"])] for r in rows]), [r["step"] for r in rows]
ref_name, ref, ref_steps = load(21)
d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref, axis=0), axis=1))]; prog = d / d[-1] * 100
runs = [load(k) for k in (20, 17, 18, 19, 22, 24, 25, 30, 31)]
fig = plt.figure(figsize=(18, 10)); gs = fig.add_gridspec(2, 3)
ax = fig.add_subplot(gs[0, :])
for name, P, _ in runs:
    dist = np.linalg.norm(P[:, None, :] - ref[None, ::3, :], axis=2); j = dist.argmin(1) * 3
    ok = name.endswith("run5") and name.startswith(("20",))
    ax.plot(prog[j], dist.min(1), ".", ms=3, label=f"{name}" + ("  (ok)" if ok else ""))
seen = []
for i, s in enumerate(ref_steps):
    if s not in seen and s != "gripper_move":
        seen.append(s); ax.axvline(prog[i], color="0.85", lw=0.8); ax.text(prog[i], ax.get_ylim()[1] if False else 0, s, rotation=90, fontsize=7, va="bottom")
ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 300); ax.set_xlabel(f"progress along the successful run {ref_name} (% of its path)")
ax.set_ylabel("distance to the successful path (mm)"); ax.set_title("How far each run is from the successful trajectory, along the trajectory"); ax.legend(fontsize=7, ncol=5, loc="upper right"); ax.grid(alpha=0.3)
near = lambda P: (P[:, 0] > 690) & (P[:, 2] < 240)
for k, (i0, i1, lab) in enumerate([(1, 0, "top view at the port: y vs x"), (0, 2, "side view at the port: x vs z"), (1, 2, "front view at the port: y vs z")]):
    a = fig.add_subplot(gs[1, k])
    m = near(ref); a.plot(ref[m, i0], ref[m, i1], "k-", lw=3, alpha=0.35, label=f"{ref_name} (ok)")
    for name, P, _ in runs:
        m = near(P)
        if m.sum() > 2:
            a.plot(P[m, i0], P[m, i1], "-", lw=1.2, label=name); a.plot(P[m, i0][-1], P[m, i1][-1], "x", ms=9)
    a.set_xlabel("xyz"[i0] + " mm"); a.set_ylabel("xyz"[i1] + " mm"); a.set_title(lab + "  (x = where the run ended)"); a.axis("equal"); a.grid(alpha=0.3)
    if k == 0: a.legend(fontsize=7)
fig.tight_layout(); out = pathlib.Path("_tasks/2026-12-12-c03-kitting/review/2026-12-12-runs-vs-reference/deviation_along_path.png"); fig.savefig(out, dpi=85); print(out)
