#!/usr/bin/env python3
"""Compare replay runs with the successful reference runs, step by step (reads run folders only, moves nothing).

For every run (replay.py run folder: poll_samples.csv + summary.json) the TCP where each step ended (last sample of the step)
is compared with the mean of the successful runs (summary result 'ok'); the taught key pose is shown too. Writes
<out>/compare.md (table, mm) and <out>/compare.png (top view, side view, deviation per step).

    ~/venvs/sim/bin/python compare_runs.py <runs dir> --runs 20 21 22 30 31 [--ok 20 21] [--out local-only/compare]
"""
import argparse, csv, json, pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[3]


def load(run):
    rows = list(csv.DictReader(open(run / "poll_samples.csv")))
    steps, order = {}, []
    for r in rows:
        s = r["step"]
        if s not in steps:
            order.append(s); steps[s] = []
        steps[s].append([float(r["tcp_x_mm"]), float(r["tcp_y_mm"]), float(r["tcp_z_mm"])])
    summ = json.loads((run / "summary.json").read_text())
    path = np.array([[float(r["tcp_x_mm"]), float(r["tcp_y_mm"]), float(r["tcp_z_mm"])] for r in rows])
    return dict(name=run.name, order=order, end={s: np.array(v[-1]) for s, v in steps.items()}, path=path, result=str(summ.get("result")),
                source=str(summ.get("source", "")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir"); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--ok", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "local-only" / "compare"))
    a = ap.parse_args()
    rd = pathlib.Path(a.runs_dir); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = []
    for k in a.runs:
        m = sorted(rd.glob(f"2026-12-12-{k}-*"))
        m = [p for p in m if (p / "poll_samples.csv").exists()]
        if m:
            runs.append(load(m[0]))
    ok = [r for r in runs if (r["name"].split("-")[3] in (a.ok or [])) or (a.ok is None and r["result"] == "ok")]
    steps = []
    for r in ok + runs:
        for s in r["order"]:
            if s not in steps:
                steps.append(s)
    ref = {s: np.mean([r["end"][s] for r in ok if s in r["end"]], axis=0) for s in steps if any(s in r["end"] for r in ok)}
    spread = {s: max((np.linalg.norm(r["end"][s] - ref[s]) for r in ok if s in r["end"]), default=0) for s in ref}
    kp = {}
    taught = ROOT / "programs" / "pullplace-reference" / "key_poses.json"
    if taught.exists():
        kp = {i["name"]: np.array(i["tcp_pose"][:3]) * 1000 for i in json.loads(taught.read_text())["items"] if i["kind"] == "pose"}
    lines = ["# Runs against the successful reference runs", "",
             f"Reference = mean of {', '.join(r['name'] for r in ok)} (result ok). Values: |TCP at the end of the step - reference| in mm; "
             "'ok spread' = how far the successful runs are from their own mean; 'taught' = the key pose of programs/pullplace-reference.", "",
             "| step | ok spread | taught | " + " | ".join(r["name"][11:] for r in runs) + " |", "|---" * (3 + len(runs)) + "|"]
    for s in steps:
        if s not in ref:
            continue
        row = [s, f"{spread[s]:.1f}", f"{np.linalg.norm(kp[s] - ref[s]):.1f}" if s in kp else ""]
        for r in runs:
            row.append(f"{np.linalg.norm(r['end'][s] - ref[s]):.1f}" if s in r["end"] else "-")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "| run | result | source |", "|---|---|---|"] + [f"| {r['name']} | {r['result'][:110]} | {pathlib.Path(r['source']).name} |" for r in runs]
    (out / "compare.md").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.5))
    for r in runs:
        st = "-" if r in ok else "--"
        ax[0].plot(r["path"][:, 1], r["path"][:, 0], st, lw=1.5 if r in ok else 1, label=r["name"][11:])
        ax[1].plot(r["path"][:, 0], r["path"][:, 2], st, lw=1.5 if r in ok else 1)
        ax[0].plot(r["path"][-1, 1], r["path"][-1, 0], "x", ms=10)
    ks = [s for s in ref]
    for s in ks:
        ax[0].annotate(s, (ref[s][1], ref[s][0]), fontsize=7)
    ax[0].set_xlabel("y mm"); ax[0].set_ylabel("x mm"); ax[0].set_title("top view (x = end of each run)"); ax[0].axis("equal"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("x mm"); ax[1].set_ylabel("z mm"); ax[1].set_title("side view")
    x = np.arange(len(ks))
    for r in runs:
        ax[2].plot(x, [np.linalg.norm(r["end"][s] - ref[s]) if s in r["end"] else np.nan for s in ks], "o-" if r in ok else "s--", label=r["name"][11:])
    ax[2].plot(x, [np.linalg.norm(kp[s] - ref[s]) if s in kp else np.nan for s in ks], "k^:", label="taught key pose")
    ax[2].set_xticks(x); ax[2].set_xticklabels(ks, rotation=70, fontsize=7); ax[2].set_ylabel("mm from the reference"); ax[2].set_yscale("symlog", linthresh=1)
    ax[2].set_title("end of each step vs the successful mean"); ax[2].legend(fontsize=7); ax[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "compare.png", dpi=90)
    print((out / "compare.md").read_text()); print("wrote", out / "compare.png")


if __name__ == "__main__":
    main()
