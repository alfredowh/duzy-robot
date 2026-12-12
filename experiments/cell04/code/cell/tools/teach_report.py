"""Trajectory visualization report of one freedrive teach run (KIT-ADR-004 am.3). No robot access, offline.

    ~/venvs/cell/bin/python teach_report.py <teach run folder>

Reads <run>/trajectory.json, <run>/key_poses.json and <run>/frames/ (made by teach_record.py) and writes into <run>/report/:
    report.html   self-contained (PNGs and thumbnails inline as base64, links to the full frames relative to the run folder)
    stages.md     the stage table in Markdown with empty "BB notes" and "risks" columns
    *.png         path3d, projections, joints, gripper, force
A stage is the segment between two consecutive named key poses ("A -> B"). Nothing outside report/ is written.
"""
import base64
import html
import io
import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LIN_NAMES = ("insert", "pull_out")  # same rule as replay.is_lin: moves INTO these (and lin_*) are move_l
THUMB_PX = 320
CAMS = ("cam1", "cam2")
COLORS = plt.get_cmap("tab10").colors


def is_lin(name):
    return name in LIN_NAMES or str(name).startswith("lin_")


def fin(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def load(run):
    run = pathlib.Path(run)
    traj = json.loads((run / "trajectory.json").read_text())
    kp = json.loads((run / "key_poses.json").read_text())
    return traj.get("meta", {}), traj.get("samples", []), kp


def sample_xyz_mm(s):
    p = s.get("tcp_pose") or []
    return [v * 1000 for v in p[:3]] if len(p) >= 3 and all(fin(v) for v in p[:3]) else None


def force_norm(s):
    w = s.get("wrench")
    if not w or len(w) < 3 or not all(fin(v) for v in w[:3]):
        return math.nan
    return math.sqrt(sum(v * v for v in w[:3]))


def stages_of(items, samples):
    """List of stage dicts between consecutive named pose items (ordered by t_s) with the metrics of the samples inside."""
    poses = sorted((i for i in items if i.get("kind") == "pose"), key=lambda i: i["t_s"])
    grips = [i for i in items if i.get("kind") == "gripper"]
    out = []
    for k in range(len(poses) - 1):
        a, b = poses[k], poses[k + 1]
        ta, tb = a["t_s"], b["t_s"]
        seg = [s for s in samples if ta <= s["t_s"] <= tb]
        xyz = [(s["t_s"], sample_xyz_mm(s)) for s in seg]
        xyz = [(t, p) for t, p in xyz if p]
        path = sum(math.dist(xyz[i][1], xyz[i + 1][1]) for i in range(len(xyz) - 1))
        pa, pb = (a.get("tcp_pose") or [])[:3], (b.get("tcp_pose") or [])[:3]
        straight = math.dist([v * 1000 for v in pa], [v * 1000 for v in pb]) if len(pa) == 3 and len(pb) == 3 else math.nan
        jmax, tmax = 0.0, 0.0
        for s0, s1 in zip(seg, seg[1:]):
            dt = s1["t_s"] - s0["t_s"]
            if dt <= 0:
                continue
            q0, q1 = s0.get("position") or [], s1.get("position") or []
            for x, y in zip(q0, q1):
                if fin(x) and fin(y):
                    jmax = max(jmax, abs(math.degrees(y - x)) / dt)
            p0, p1 = sample_xyz_mm(s0), sample_xyz_mm(s1)
            if p0 and p1:
                tmax = max(tmax, math.dist(p0, p1) / dt)
        ev = [g for g in grips if ta <= g["t_s"] < tb]
        out.append({"name": f"{a['name']} -> {b['name']}", "from": a["name"], "to": b["name"], "t0": ta, "t1": tb,
                    "duration_s": tb - ta, "path_mm": path, "straight_mm": straight, "max_joint_deg_s": jmax,
                    "max_tcp_mm_s": tmax, "grip": [f"{g.get('op')} @ {g['t_s']:.1f}s" for g in ev],
                    "move": "move_l" if is_lin(b["name"]) else "move_j", "n_samples": len(seg)})
    return out


def fmt(v, nd=1):
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def table_rows(stages):
    return [[s["name"], s["from"], s["to"], fmt(s["duration_s"]), fmt(s["path_mm"]), fmt(s["straight_mm"]), fmt(s["max_joint_deg_s"]),
             fmt(s["max_tcp_mm_s"]), "; ".join(s["grip"]) or "-", s["move"]] for s in stages]


HEAD = ["Stage", "From pose", "To pose", "Duration s", "TCP path mm", "Straight mm", "Max joint deg/s", "Max TCP mm/s", "Gripper events", "Replay move"]


def stages_md(stages, run_id):
    cols = HEAD + ["BB notes", "risks"]
    lines = [f"# Stages of {run_id}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table_rows(stages):
        lines.append("| " + " | ".join(c.replace("|", "/") for c in r) + " |  |  |")
    return "\n".join(lines) + "\n"


def stage_of_time(stages, t):
    for i, s in enumerate(stages):
        if s["t0"] <= t <= s["t1"]:
            return i
    return None


def save(fig, path):
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def make_plots(out, samples, items, stages):
    poses = sorted((i for i in items if i.get("kind") == "pose"), key=lambda i: i["t_s"])
    grips = [i for i in items if i.get("kind") == "gripper"]
    pts = [(s["t_s"], sample_xyz_mm(s)) for s in samples]
    pts = [(t, p) for t, p in pts if p]
    files = {}

    def colored(ax_plot):
        for i, st in enumerate(stages):
            seg = [p for t, p in pts if st["t0"] <= t <= st["t1"]]
            if len(seg) > 1:
                ax_plot(seg, COLORS[i % 10], st["name"])
        rest = [p for t, p in pts if stage_of_time(stages, t) is None]
        if rest:
            ax_plot(rest, "0.7", "outside stages", scatter=True)

    def marks(ax, dims):
        for it in poses:
            p = (it.get("tcp_pose") or [])[:3]
            if len(p) == 3:
                q = [v * 1000 for v in p]
                ax.scatter(*[q[d] for d in dims], c="k", marker="o", s=30, zorder=5)
                ax.text(*[q[d] for d in dims], " " + it["name"], fontsize=8)
        for g in grips:
            p = (g.get("tcp_pose") or [])[:3]
            if len(p) == 3:
                q = [v * 1000 for v in p]
                ax.scatter(*[q[d] for d in dims], c="r", marker="*", s=90, zorder=6)
                ax.text(*[q[d] for d in dims], f" grip {g.get('op')}", fontsize=8, color="r")

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    def p3(seg, c, lab, scatter=False):
        xs, ys, zs = zip(*seg)
        (ax.scatter if scatter else ax.plot)(xs, ys, zs, **({"c": c, "s": 2} if scatter else {"color": c, "label": lab}))

    colored(p3)
    marks(ax, (0, 1, 2))
    ax.set_xlabel("X mm"); ax.set_ylabel("Y mm"); ax.set_zlabel("Z mm")
    ax.set_title("TCP path (colour = stage, dot = pose, star = gripper event)")
    if stages:
        ax.legend(fontsize=7)
    files["path3d"] = out / "path3d.png"; save(fig, files["path3d"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (da, db, na, nb) in zip(axes, [(0, 1, "X", "Y"), (0, 2, "X", "Z"), (1, 2, "Y", "Z")]):
        def p2(seg, c, lab, scatter=False, da=da, db=db, ax=ax):
            xs, ys = [p[da] for p in seg], [p[db] for p in seg]
            (ax.scatter if scatter else ax.plot)(xs, ys, **({"c": c, "s": 2} if scatter else {"color": c, "label": lab}))
        colored(p2)
        marks(ax, (da, db))
        ax.set_xlabel(f"{na} mm"); ax.set_ylabel(f"{nb} mm"); ax.set_title(f"{na}{nb}"); ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=.3)
    files["proj"] = out / "projections.png"; save(fig, files["proj"])

    def vlines(ax):
        for it in poses:
            ax.axvline(it["t_s"], color="0.4", ls="--", lw=.8)
            ax.text(it["t_s"], 1.0, it["name"], transform=ax.get_xaxis_transform(), rotation=90, va="bottom", fontsize=7)
        for g in grips:
            ax.axvline(g["t_s"], color="r", ls=":", lw=.8)

    ts = [s["t_s"] for s in samples]
    fig, ax = plt.subplots(figsize=(11, 5))
    for j in range(6):
        ys = [math.degrees(s["position"][j]) if len(s.get("position") or []) > j and fin(s["position"][j]) else math.nan for s in samples]
        ax.plot(ts, ys, label=f"J{j + 1}")
    vlines(ax); ax.set_xlabel("t s"); ax.set_ylabel("joint deg"); ax.legend(ncol=6, fontsize=8); ax.grid(alpha=.3)
    ax.set_title("Joint angles (dashed = key poses, dotted red = gripper events)", pad=40)
    files["joints"] = out / "joints.png"; save(fig, files["joints"])

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(ts, [s["gripper_width_m"] * 1000 if fin(s.get("gripper_width_m")) else math.nan for s in samples], color="C2")
    vlines(ax); ax.set_xlabel("t s"); ax.set_ylabel("gripper width mm"); ax.grid(alpha=.3)
    files["gripper"] = out / "gripper.png"; save(fig, files["gripper"])

    fn = [force_norm(s) for s in samples]
    if any(math.isfinite(v) for v in fn):
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(ts, fn, color="C3")
        vlines(ax); ax.set_xlabel("t s"); ax.set_ylabel("estimated TCP force norm N"); ax.grid(alpha=.3)
        files["force"] = out / "force.png"; save(fig, files["force"])
    return files


def b64(path):
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode()


def thumb_uri(path):
    """Inline thumbnail (PIL if present), else the file itself; None when unreadable."""
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        im.thumbnail((THUMB_PX, THUMB_PX))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def waypoint_block(run, it, frames_by_seq):
    name = html.escape(str(it["name"]))
    p = it.get("tcp_pose") or []
    xyz = " ".join(fmt(v * 1000) for v in p[:3]) if len(p) >= 3 else "-"
    q = " ".join(fmt(math.degrees(v)) for v in (it.get("joints") or []))
    imgs, fs = [], frames_by_seq.get(it.get("frame_seq"))
    for cam in CAMS:
        rel = (fs or {}).get("files", {}).get(cam)
        if rel and (run / rel).exists():
            uri = thumb_uri(run / rel)
            href = "../" + rel
            imgs.append(f'<a href="{html.escape(href)}"><img src="{uri}" alt="{cam}" title="{cam}"></a>' if uri
                        else f'<a href="{html.escape(href)}">{cam}</a>')
        else:
            err = ((fs or {}).get("errors") or {}).get(cam)
            imgs.append(f"<span class=miss>{cam}: {html.escape(err) if err else 'no image'}</span>")
    return f"<tr><td>{name}</td><td>{fmt(it['t_s'])}</td><td>{xyz}</td><td>{q}</td><td class=im>{''.join(imgs)}</td></tr>"


def build_html(run, meta, items, stages, files, frames):
    run_id = html.escape(str(meta.get("run_id") or run.name))
    fbs = {f.get("seq"): f for f in frames}
    esc = html.escape
    rows = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in table_rows(stages))
    poses = sorted((i for i in items if i.get("kind") == "pose"), key=lambda i: i["t_s"])
    grips = [i for i in items if i.get("kind") == "gripper"]
    wp = "".join(waypoint_block(run, it, fbs) for it in poses)
    gr = "".join(f"<tr><td>{esc(str(g.get('op')))}</td><td>{fmt(g['t_s'])}</td><td>{fmt((g.get('asked_width_m') or math.nan) * 1000 if fin(g.get('asked_width_m')) else None)}</td>"
                 f"<td>{fmt(g['measured_width_m'] * 1000) if fin(g.get('measured_width_m')) else '-'}</td></tr>" for g in grips)

    def img(k, cap):
        return f'<h3>{cap}</h3><img class=plot src="data:image/png;base64,{b64(files[k])}">' if k in files else ""

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Teach report {run_id}</title><style>
body{{font-family:sans-serif;margin:20px;max-width:1300px}} table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #bbb;padding:3px 7px;text-align:right}}
td:first-child,th:first-child{{text-align:left}} th{{background:#eee}} img.plot{{max-width:100%}} td.im img{{height:110px;margin:2px;border:1px solid #888}} .miss{{color:#a00;font-size:11px}}
</style></head><body><h1>Teach run {run_id}</h1>
<p>{len(stages)} stage(s), {len(poses)} pose(s), {len(grips)} gripper event(s). Run folder: {esc(str(run))}</p>
<h2>1. TCP path</h2>{img('path3d', '3-D')}{img('proj', 'Projections XY, XZ, YZ')}
<h2>2. Time series</h2>{img('joints', 'Joint angles')}{img('gripper', 'Gripper width')}{img('force', 'Estimated TCP force norm')}
<h2>3. Stages</h2><table><tr>{''.join(f'<th>{h}</th>' for h in HEAD)}</tr>{rows}</table>
<h2>4. Waypoints</h2><table><tr><th>Name</th><th>t s</th><th>TCP x y z mm</th><th>Joints deg</th><th>cam1 / cam2</th></tr>{wp}</table>
<h3>Gripper events</h3><table><tr><th>Op</th><th>t s</th><th>asked mm</th><th>measured mm</th></tr>{gr}</table>
</body></html>"""


def make_report(run):
    run = pathlib.Path(run)
    meta, samples, kp = load(run)
    meta = dict(meta); meta.setdefault("run_id", kp.get("run_id") or run.name)
    items = kp.get("items", [])
    stages = stages_of(items, samples)
    out = run / "report"
    out.mkdir(exist_ok=True)
    files = make_plots(out, samples, items, stages)
    (out / "stages.md").write_text(stages_md(stages, meta["run_id"]))
    (out / "report.html").write_text(build_html(run, meta, items, stages, files, kp.get("frames", [])))
    return out, stages


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    run = pathlib.Path(argv[1])
    if not (run / "trajectory.json").exists() or not (run / "key_poses.json").exists():
        print(f"not a teach run folder (trajectory.json / key_poses.json missing): {run}")
        return 2
    out, stages = make_report(run)
    print(f"report: {out / 'report.html'} ({len(stages)} stage(s)); {out / 'stages.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
