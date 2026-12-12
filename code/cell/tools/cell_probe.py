#!/usr/bin/env python3
"""First contact with a hackathon cell: reads everything, moves NOTHING.

Usage (token only from the environment, never in a file):
    export CELL_HOST=<gateway address>; export CELL_TOKEN=<team token>
    cd code/cell && uv run --env-file ~/.config/forgis/cell.env tools/cell_probe.py [--port N] [--out DIR]

Prints and saves (DIR/probe-<time>.json + one JPEG per camera): capabilities, measured fields, a state sample,
state rate over 2 s, gripper state, camera frames and their sizes.
"""
import argparse, datetime, json, os, pathlib, sys, time

from cell_api import PORT, Cell, CellError, Unreachable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parents[2] / "by-pc/PC2B-THINKBOOK-15-G4/logs"))
    a = ap.parse_args()
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        print("set CELL_HOST and CELL_TOKEN first (export ...)"); return 2
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rep = {"time": ts, "host": host, "port": a.port}
    try:
        cell = Cell(host, token, port=a.port)
        cap = cell.capabilities(); rep["capabilities"] = cap
        print("robot     :", cap.get("robot")); print("joints    :", cap.get("joint_names"))
        print("commands  :", cap.get("commands")); print("measured  :", cap.get("measured"), "@", cap.get("state_rate_hz"), "Hz")
        st = cell.state(); rep["state"] = st
        print("mode      :", st.get("mode")); print("position  :", st.get("position")); print("tcp_pose  :", st.get("tcp_pose"))
        print("effort    :", st.get("effort")); print("wrench    :", st.get("wrench"))
        n, t0 = 0, time.time()
        while time.time() - t0 < 2.0:
            cell.state(); n += 1
        rep["state_calls_per_s"] = n / 2.0; print("state() calls/s from this laptop:", rep["state_calls_per_s"])
        try:
            g = cell.gripper_state(); rep["gripper"] = g; print("gripper   :", g)
        except CellError as e:
            rep["gripper"] = f"refused: {e}"; print("gripper   : refused:", e)
        cams = cap.get("cameras") or [c for c in ("cam1", "cam2", "cam3", "cam4")]
        rep["cameras"] = {}
        for c in cams:
            try:
                jpg = cell.image(c); p = out / f"probe-{ts}-{c}.jpg"; p.write_bytes(jpg)
                rep["cameras"][c] = {"bytes": len(jpg), "file": str(p)}; print(f"camera {c:5}: {len(jpg)} bytes -> {p}")
            except CellError as e:
                rep["cameras"][c] = f"refused: {e}"
    except Unreachable as e:
        print("UNREACHABLE:", e, "- check Wi-Fi, address and port"); rep["error"] = str(e); rc = 1
    except CellError as e:
        print("CELL ERROR:", e); rep["error"] = str(e); rc = 1
    else:
        rc = 0
    f = out / f"probe-{ts}.json"; f.write_text(json.dumps(rep, indent=2, default=str)); print("saved", f)
    return rc


if __name__ == "__main__":
    sys.exit(main())
