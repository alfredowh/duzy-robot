"""Per-run analysis and session summary of auto_run.py from runs.jsonl (KIT-ADR-010).

    ~/venvs/cell/bin/python analyse_run.py <autorun folder>      # rewrites README.md from runs.jsonl
"""
from __future__ import annotations

import collections
import json
import pathlib
import statistics
import sys


def load_runs(jsonl):
    p = pathlib.Path(jsonl)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []


def _fmt(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def check_rows(rec):
    """(end, check name, offset dict or None, decision) for every cam2 check of a run"""
    out = []
    for e in rec.get("ends", []):
        for name, c in (e.get("checks") or {}).items():
            out.append((e["end"], name, c.get("offset"), (c.get("decision") or {}).get("decision"), c))
    return out


def write_run_analysis(rec, path):
    L = [f"# Run {rec['run']}: {rec['outcome'].upper()}" + (f" at {rec['failing']}" if rec.get("failing") else ""), "",
         f"- Task: {rec['task']}", f"- Started {rec['started']}, ended {rec.get('ended')}, {rec.get('duration_s')} s; recorder episode {rec.get('episode')}"]
    if rec.get("offsets"):
        for k, v in rec["offsets"].items():
            o = v["offset"]
            L.append(f"- Offsets end {k}: dx {o['dx_mm']:+.1f} dy {o['dy_mm']:+.1f} dz {o['dz_mm']:+.1f} mm, yaw {o['yaw_deg']:+.1f} deg; applied to {v['applied_to']}, "
                     f"unchanged (move_j) {v['left_unchanged_move_j']}")
    L += ["", "| end | stage | from -> to | rc | s | max current A (per joint) | max track err deg |", "|---|---|---|---|---|---|---|"]
    for e in rec.get("ends", []):
        for s in e.get("stages", []):
            L.append(f"| {e['end']} | {s['name']} | {s['from'] or 'start'} -> {s['to'] or 'end'} | {s['rc']} | {s['duration_s']} | "
                     f"{s.get('max_current_A', '-')} | {s.get('max_tracking_err_deg', '-')} |")
    L += ["", "## cam2 checks (logged, no correction)", "", "| end | check | dx px | dy px | rot deg | scale | conf | decision | method |", "|---|---|---|---|---|---|---|---|---|"]
    for end, name, o, dec, c in check_rows(rec):
        if o:
            L.append(f"| {end} | {name} | {o['dx_px']:.1f} | {o['dy_px']:.1f} | {o['rot_deg']:.2f} | {o['scale']:.3f} | {o['conf']:.2f} | {dec} | {o['method']} |")
        else:
            L.append(f"| {end} | {name} | - | - | - | - | - | error: {c.get('error')} | - |")
    L += ["", "## gripper", ""]
    for e in rec.get("ends", []):
        L.append(f"- end {e['end']}: after pull-out {e.get('grip_after_pull_out')}; after release {e.get('grip_after_release')}")
    pathlib.Path(path).write_text("\n".join(L) + "\n")


def write_session(jsonl, readme, cmdline=""):
    runs = load_runs(jsonl)
    n = len(runs)
    ok = sum(r["outcome"] == "success" for r in runs)
    hist = collections.Counter(r["failing"] for r in runs if r["outcome"] != "success")
    times = collections.defaultdict(list)
    chk = collections.defaultdict(list)
    for r in runs:
        for e in r.get("ends", []):
            for s in e.get("stages", []):
                if s["rc"] == 0:
                    times[f"{e['end']}:{s['name']}"].append(s["duration_s"])
        for end, name, o, dec, c in check_rows(r):
            if o:
                chk[f"{end}:{name}"].append((o["dx_px"], o["dy_px"], o["rot_deg"], o["conf"]))
    L = ["# Autorun summary", "", f"- Command: `{cmdline}`", f"- Runs: {n}, successful {ok}" + (f" ({100 * ok / n:.0f} %)" if n else ""), ""]
    if hist:
        L += ["## Failing stage histogram", ""] + [f"- {k}: {v}" for k, v in hist.most_common()] + [""]
    L += ["## Mean stage times (successful stages)", "", "| end:stage | n | mean s | min | max |", "|---|---|---|---|---|"]
    for k, v in times.items():
        L.append(f"| {k} | {len(v)} | {statistics.mean(v):.1f} | {min(v):.1f} | {max(v):.1f} |")
    L += ["", "## cam2 offsets at the look poses (current vs goal frame)", "", "| end:check | n | mean dx px | mean dy px | mean rot deg | mean conf |", "|---|---|---|---|---|---|"]
    for k, v in chk.items():
        L.append(f"| {k} | {len(v)} | " + " | ".join(f"{statistics.mean(x[i] for x in v):.2f}" for i in range(4)) + " |")
    L += ["", "## Runs", "", "| run | outcome | failing | s | offsets (dx,dy,dz mm / yaw deg per end) |", "|---|---|---|---|---|"]
    for r in runs:
        offs = "; ".join(f"{k}: {v['offset']['dx_mm']:+.1f},{v['offset']['dy_mm']:+.1f},{v['offset']['dz_mm']:+.1f} / {v['offset']['yaw_deg']:+.1f}" for k, v in (r.get("offsets") or {}).items()) or "none"
        L.append(f"| {r['run']} | {r['outcome']} | {r.get('failing') or '-'} | {r.get('duration_s')} | {offs} |")
    pathlib.Path(readme).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    d = pathlib.Path(sys.argv[1])
    write_session(d / "runs.jsonl", d / "README.md", "analyse_run.py " + str(d))
