#!/usr/bin/env python3
"""Run pose methods on a pull-out benchmark dataset; write results.jsonl, report.md and PNG plots.

    ~/venvs/cell/bin/python run_bench.py --dataset <dir> --methods goal_image,null [--out reports/<name>] [--opt goal_image.jacobian=fit]

Methods are adapters/<name>.py (see method.py). All methods are scored on the SAME evaluation samples. When a method asks for calibration
(`uses_calibration`) and the dataset has >= 20 samples, 30 percent of the samples (hash of the id, deterministic) are kept out of the evaluation
and handed to every method as ctx.calibration; smaller datasets are not split (override: --calib-frac). Samples tagged goal_frame (the goal image
itself, error 0 by construction) are left out unless --keep-goal-frames.

Metrics (per method, answered = returned a dict): n, answered %, MAE dx / dy (mm) and yaw (deg) over the answered samples, p90 of the xy error
norm (mm) and of the |yaw error| (deg), success rate = answered with xy error norm < 1 mm AND |yaw error| < 2 deg, as a share of ALL n (a
missing answer is a failure), mean ms per answered-or-not estimate() call (images are loaded before the clock starts). Winner: highest success
rate, then lowest mean of the two xy MAEs, then yaw MAE; baselines (null) never win.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import subprocess
import sys
import time
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dataset as ds  # noqa: E402
import method as mt  # noqa: E402

XY_OK_MM, YAW_OK_DEG = 1.0, 2.0


def parse_opts(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        m, _, key = k.partition(".")
        out.setdefault(m, {})[key] = v
    return out


def run_method(cls, dset, eval_samples, calib, options, workdir, log=print):
    """-> (rows, notes): one result row per evaluation sample"""
    m = cls()
    ctx = mt.Context(dataset=dset, calibration=calib, options=options, workdir=str(workdir), log=log)
    t0 = time.perf_counter()
    m.setup(ctx)
    setup_s = time.perf_counter() - t0
    rows = []
    for s in eval_samples:
        row = {"method": m.name, "id": s.id, "source": s.source, "state": s.state, "pose": s.pose, "gt": s.gt}
        try:
            view = s.view(m.needs)
        except Exception as e:  # noqa: BLE001
            row.update(answered=False, error=f"load: {type(e).__name__}: {e}", ms=0.0)
            rows.append(row)
            continue
        t = time.perf_counter()
        try:
            a = m.estimate(view)
            err = None
        except Exception as e:  # noqa: BLE001
            a, err = None, f"{type(e).__name__}: {e}"
        row["ms"] = (time.perf_counter() - t) * 1000.0
        if a is None or any(a.get(k) is None or not math.isfinite(float(a[k])) for k in mt.ANSWER_KEYS):
            row.update(answered=False, error=err or "no answer")
        else:
            est = {k: float(a[k]) for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg") if a.get(k) is not None}
            row.update(answered=True, est=est, conf=a.get("conf"), state_est=a.get("state"),
                       err={"dx_mm": est["dx_mm"] - s.gt["dx_mm"], "dy_mm": est["dy_mm"] - s.gt["dy_mm"],
                            "dyaw_deg": est["dyaw_deg"] - s.gt["dyaw_deg"]})
            if "dz_mm" in est:
                row["err"]["dz_mm"] = est["dz_mm"] - s.gt["dz_mm"]
            if a.get("info"):
                row["info"] = a["info"]
        rows.append(row)
    return rows, {"name": m.name, "baseline": bool(m.baseline), "description": m.description, "setup_s": setup_s, "notes": ctx.notes,
                  "needs": sorted(m.needs)}


def _p90(x):
    return float(np.percentile(x, 90)) if len(x) else float("nan")


def metrics(rows):
    n = len(rows)
    ok = [r for r in rows if r["answered"]]
    ex = np.array([r["err"]["dx_mm"] for r in ok])
    ey = np.array([r["err"]["dy_mm"] for r in ok])
    ew = np.array([r["err"]["dyaw_deg"] for r in ok])
    exy = np.hypot(ex, ey)
    succ = int(((exy < XY_OK_MM) & (np.abs(ew) < YAW_OK_DEG)).sum()) if ok else 0
    nan = float("nan")
    return {"n": n, "answered": len(ok), "answered_pct": 100.0 * len(ok) / n if n else nan,
            "mae_dx": float(np.abs(ex).mean()) if ok else nan, "mae_dy": float(np.abs(ey).mean()) if ok else nan,
            "mae_yaw": float(np.abs(ew).mean()) if ok else nan, "p90_xy": _p90(exy), "p90_yaw": _p90(np.abs(ew)),
            "success_pct": 100.0 * succ / n if n else nan, "ms": float(np.mean([r["ms"] for r in rows])) if rows else nan}


def winner(table, baselines=()):
    """name of the best non-baseline method: success rate (desc), mean of the xy MAEs, yaw MAE; None when nothing answered"""
    best = None
    for name, m in table.items():
        if name in baselines or m["answered"] == 0:
            continue
        key = (-m["success_pct"], (m["mae_dx"] + m["mae_dy"]) / 2.0, m["mae_yaw"])
        if best is None or key < best[0]:
            best = (key, name)
    return best[1] if best else None


def plots(name, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = [r for r in rows if r["answered"]]
    made = []
    if not ok:
        return made
    axes = (("dx_mm", "dx (mm)"), ("dy_mm", "dy (mm)"), ("dyaw_deg", "yaw (deg)"))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for a, (k, lab) in zip(ax, axes):
        e = [r["err"][k] for r in ok]
        a.hist(e, bins=min(30, max(5, len(e) // 2)), color="#3b6ea5")
        a.axvline(0, color="k", lw=0.8)
        a.set_title(f"{name}: error {lab}  (n={len(e)}, MAE {np.mean(np.abs(e)):.2f})", fontsize=9)
        a.set_xlabel("estimate - ground truth")
    fig.tight_layout()
    fig.savefig(out / f"hist_{name}.png", dpi=110)
    plt.close(fig)
    made.append(f"hist_{name}.png")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (k, lab) in zip(ax, axes):
        g = [r["gt"][k] for r in ok]
        e = [r["est"][k] for r in ok]
        a.scatter(g, e, s=14, color="#c0504d", alpha=0.8)
        lim = [min(g + e + [0]) - 0.5, max(g + e + [0]) + 0.5]
        a.plot(lim, lim, "k--", lw=0.8)
        a.set_xlabel(f"ground truth {lab}")
        a.set_ylabel(f"estimate {lab}")
        a.set_title(f"{name}: {lab}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"scatter_{name}.png", dpi=110)
    plt.close(fig)
    made.append(f"scatter_{name}.png")
    return made


def _f(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def table_md(table):
    h = ("| method | n | answered % | MAE dx mm | MAE dy mm | MAE yaw deg | p90 xy mm | p90 yaw deg | success % (<1 mm, <2 deg) | mean ms/frame |\n"
         "|---|---|---|---|---|---|---|---|---|---|\n")
    return h + "".join(f"| {k} | {m['n']} | {_f(m['answered_pct'], 1)} | {_f(m['mae_dx'])} | {_f(m['mae_dy'])} | {_f(m['mae_yaw'])} | {_f(m['p90_xy'])} | "
                       f"{_f(m['p90_yaw'])} | {_f(m['success_pct'], 1)} | {_f(m['ms'], 1)} |\n" for k, m in table.items())


def git_sha():
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "?"
    except OSError:
        return "?"


def write_report(out, dset, n_total, n_eval, n_cal, excluded, infos, table, per_row, win, plot_files, command):
    L = [f"# Pull-out pose benchmark: {dset.name}", "",
         f"Generated {datetime.datetime.now().isoformat(timespec='seconds')}, repo {git_sha()}.", "",
         f"Command: `{command}`", "",
         f"Dataset: `{dset.root}`, look pose `{dset.meta.get('pose')}`, {n_total} samples; evaluated {n_eval}, calibration split {n_cal}"
         f"{', left out: ' + excluded if excluded else ''}.",
         f"Sources: {dict(Counter(s.source for s in dset.samples))}; plug state: {dict(Counter(s.state for s in dset.samples))}.", "",
         "Ground truth and answers are the tool-frame correction that returns the gripper to the taught pose (c1/geometry.py `correction`). "
         f"Success = answered, xy error norm < {XY_OK_MM} mm and |yaw error| < {YAW_OK_DEG} deg, counted over all n (no answer = failure).", "",
         "## Result", "", table_md(table),
         f"**Winner (success rate, then MAE): {win or 'none (no non-baseline method answered)'}**"
         + ("  (baselines are never the winner: " + ", ".join(i["name"] for i in infos if i["baseline"]) + ")" if any(i["baseline"] for i in infos) else ""), ""]
    for key in ("source", "state"):
        groups = sorted({r[key] for rs in per_row.values() for r in rs})
        if len(groups) > 1:
            L += [f"## By {key}", ""]
            for g in groups:
                L += [f"### {key} = {g}", "", table_md({m: metrics([r for r in rs if r[key] == g]) for m, rs in per_row.items()
                                                      if any(r[key] == g for r in rs)}), ""]
    L += ["## Methods", ""]
    for i in infos:
        L += [f"- **{i['name']}**{' (baseline)' if i['baseline'] else ''}: {i['description']}; needs {i['needs']}; setup {i['setup_s']:.1f} s"]
        L += [f"  - {n}" for n in i["notes"]]
    for b in (i["name"] for i in infos if i["baseline"]):
        for m, t in table.items():
            if m != b and t["answered"] and (t["success_pct"], -t["mae_dx"] - t["mae_dy"]) < (table[b]["success_pct"], -table[b]["mae_dx"] - table[b]["mae_dy"]):
                L += ["", f"NOTE: the baseline `{b}` scores better than `{m}` on this dataset (the offsets in it are small or `{m}` has a bias)."]
    L += ["", "## Method diagnostics (mean of the numeric `info` an adapter returns, over the answered samples)", ""]
    for m, rs in per_row.items():
        inf = [r["info"] for r in rs if r.get("info")]
        keys = sorted({k for i in inf for k, v in i.items() if isinstance(v, (int, float))})
        if keys:
            L += [f"- {m}: " + ", ".join(f"{k} {np.mean([i[k] for i in inf if k in i]):+.2f} (mean abs {np.mean([abs(i[k]) for i in inf if k in i]):.2f})" for k in keys)]
    L += ["", "## Failure modes", ""]
    for m, rs in per_row.items():
        bad = Counter(r["error"] for r in rs if not r["answered"])
        worst = sorted((r for r in rs if r["answered"]), key=lambda r: -math.hypot(r["err"]["dx_mm"], r["err"]["dy_mm"]))[:3]
        L += [f"- {m}: no answer {sum(bad.values())}" + (f" ({dict(bad)})" if bad else "") +
              ("; worst xy errors: " + ", ".join(f"{r['id']} {math.hypot(r['err']['dx_mm'], r['err']['dy_mm']):.2f} mm" for r in worst) if worst else "")]
    L += ["", "## Plots", ""]
    for p in plot_files:
        L += [f"![{p}]({p})", ""]
    L += ["Per-sample results: `results.jsonl`.", ""]
    (out / "report.md").write_text("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--methods", default="goal_image,null", help="adapter module names, comma separated")
    ap.add_argument("--out", help="report folder (default reports/<dataset name>)")
    ap.add_argument("--opt", action="append", help="<method>.<key>=<value>")
    ap.add_argument("--calib-frac", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-goal-frames", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    dset = ds.Dataset(a.dataset)
    out = pathlib.Path(a.out) if a.out else HERE / "reports" / dset.name
    out.mkdir(parents=True, exist_ok=True)
    classes = mt.discover([m for m in a.methods.split(",") if m])
    opts = parse_opts(a.opt)
    samples = list(dset.samples)
    n_total = len(samples)
    excluded = ""
    if not a.keep_goal_frames:
        g = [s for s in samples if "goal_frame" in s.tags]
        samples = [s for s in samples if "goal_frame" not in s.tags]
        excluded = f"{len(g)} goal frame(s) (error 0 by construction)" if g else ""
    if a.limit:
        samples = samples[:a.limit]
    frac = a.calib_frac if a.calib_frac is not None else (0.3 if len(samples) >= 20 and any(getattr(c, "uses_calibration", False) for c in classes.values()) else 0.0)
    calib, ev = ds.split_calibration(samples, frac, a.seed) if frac > 0 else ([], samples)
    per_row, infos, table = {}, [], {}
    for name, cls in classes.items():
        rows, info = run_method(cls, dset, ev, calib, opts.get(name, {}), out)
        per_row[name], table[name] = rows, metrics(rows)
        infos.append(info)
    with open(out / "results.jsonl", "w") as fh:
        for rows in per_row.values():
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    win = winner(table, {i["name"] for i in infos if i["baseline"]})
    plot_files = [p for name, rows in per_row.items() for p in plots(name, rows, out)]
    write_report(out, dset, n_total, len(ev), len(calib), excluded, infos, table, per_row, win, plot_files,
                 "python run_bench.py " + " ".join(argv if argv is not None else sys.argv[1:]))
    print(table_md(table))
    print(f"winner: {win}\nreport: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
