#!/usr/bin/env python3
"""Graphs and a README.md with the numbers of one dataset of capture_frames_state.py (offline, no cell calls).

    ~/venvs/cell/bin/python analyze_capture.py <dataset folder>

Writes gripper.png, tcp_force.png, frame_interval.png and README.md into the folder.
"""
import io, json, math, pathlib, statistics, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else float("nan")


def camera_stats(folder, rows, cam):
    shots = [r["images"][cam] for r in rows if cam in r["images"]]
    sizes = sorted({Image.open(folder / s["file"]).size for s in shots})
    with Image.open(io.BytesIO((folder / shots[0]["file"]).read_bytes())) as im:
        table = im.quantization.get(0)
    return {"frames": len(shots), "px": ", ".join(f"{w}x{h}" for w, h in sizes),
            "kb": med([s["bytes"] / 1024 for s in shots]), "call_s": max(med([s["call_s"] for s in shots]), 0.001),
            "luma_q_mean": statistics.mean(table) if table else float("nan"),
            "t": [s["t_s"] for s in shots]}


def plot(path, x, series, ylabel, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, y in series:
        ax.plot(x[:len(y)], [float("nan") if v is None else v for v in y], label=label, marker=".", ms=3)
    ax.set(xlabel="time [s]", ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def analyze(folder):
    folder = pathlib.Path(folder)
    rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {}
    t = [r["t_s"] for r in rows]
    width = [None if r["gripper"].get("width") is None else r["gripper"]["width"] * 1000 for r in rows]
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a.plot(t, [float("nan") if w is None else w for w in width], marker=".", ms=3)
    a.set(ylabel="width [mm]", title="gripper")
    b.step(t, [int(bool(r["gripper"].get("grip_detected"))) for r in rows], where="post", label="grip_detected")
    b.step(t, [int(bool(r["gripper"].get("busy"))) for r in rows], where="post", label="busy", alpha=0.5)
    b.set(xlabel="time [s]", yticks=[0, 1])
    b.legend()
    for ax in (a, b):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "gripper.png", dpi=120)
    plt.close(fig)

    wrench = [r["state"]["estimated_tcp_wrench"] for r in rows]
    plot(folder / "tcp_force.png", t, [(f"F{ax}", [w[i] for w in wrench]) for i, ax in enumerate("xyz")],
         "force [N]", "TCP force ESTIMATED by the arm (from joint currents, not a sensor)")

    cams = sorted({c for r in rows for c in r["images"]})
    stats = {c: camera_stats(folder, rows, c) for c in cams}
    fig, ax = plt.subplots(figsize=(10, 4))
    for c, s in stats.items():
        ax.plot(s["t"][1:], [y - x for x, y in zip(s["t"], s["t"][1:])], marker=".", label=c)
    ax.set(xlabel="time [s]", ylabel="interval between frames [s]",
           title=f"frame interval per camera (requested {meta.get('interval_s')} s)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "frame_interval.png", dpi=120)
    plt.close(fig)

    calls = {k: med([r["call_s"][k] for r in rows]) for k in ("state", "gripper", "state_after")}
    pings = [r["ping_ms"] for r in rows if r.get("ping_ms") is not None]
    span = t[-1] - t[0] if len(t) > 1 else float("nan")
    lines = [f"# {folder.name}", "",
             f"{len(rows)} ticks over {span:.0f} s (requested interval {meta.get('interval_s')} s), "
             f"ended: {meta.get('ended')}.", "",
             "| Camera | Frames | Size [px] | Median JPEG [KiB] | Median image() [s] | Max frames/s if back to back | "
             "Mean JPEG luma quantiser |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {c} | {s['frames']} | {s['px']} | {s['kb']:.0f} | {s['call_s']:.3f} | {1 / s['call_s']:.1f} | "
              f"{s['luma_q_mean']:.1f} |" for c, s in stats.items()]
    all_images = sum(s["call_s"] for s in stats.values())
    with_state = all_images + sum(calls.values())
    lines += ["", "Estimated from the call times, not measured with a back-to-back burst:",
              f"- all cameras, images only: {1 / all_images:.1f} ticks/s",
              f"- all cameras + state, gripper, state_after: {1 / with_state:.1f} ticks/s",
              "", f"Median call times [s]: state {calls['state']:.3f}, gripper_state {calls['gripper']:.3f}.",
              f"Ping [ms]: median {med(pings):.0f}, max {max(pings) if pings else math.nan:.0f}.", "",
              "The cell sets the JPEG compression; cell_api has no quality or size option. After a recording "
              "(record_start) the cameras stay in the smaller dataset mode, so check the size column.",
              "A frame has no capture time: it belongs between state.stamp and state_after.stamp.", "",
              "Graphs: gripper.png, tcp_force.png, frame_interval.png."]
    (folder / "README.md").write_text("\n".join(lines) + "\n")
    return folder / "README.md"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(analyze(sys.argv[1]).read_text())
