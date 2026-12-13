#!/usr/bin/env python3
"""Smoke test of SimCell through the UNMODIFIED cell_api client (laptop side, ssh tunnel 5561/8092 to the Brev instance).

    ~/venvs/cell/bin/python code/sim/brev/simcell_smoke.py [--host 127.0.0.1] [--port 5561] [--out DIR]

Checks: capabilities, state keys, move_j to home, a guarded move_l 2 cm up, a refused move_l below the table (KIT-ADR-012),
gripper_move, image(cam1/cam2) as JPEG, and the /stats.json frame counter advancing after a move. Prints PASS/FAIL per check.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

from cell_api import Cell

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=5561)
ap.add_argument("--stream", default="http://127.0.0.1:8092")
ap.add_argument("--out", default="")
a = ap.parse_args()
HOME = [0.1762, 0.6501, -0.2553, -1.4317, -0.0124, 6.2482]  # programs/pullplace-reference key pose 'home'
c = Cell(a.host, "sim-world-test", port=a.port)
res = []


def check(name, fn):
    t0 = time.time()
    try:
        out = fn()
        res.append((name, "PASS", round(time.time() - t0, 2), str(out)[:160]))
    except Exception as e:  # noqa: BLE001
        res.append((name, "FAIL", round(time.time() - t0, 2), f"{type(e).__name__}: {e}"[:200]))


def frames(cam):
    return json.loads(urllib.request.urlopen(a.stream + "/stats.json", timeout=5).read())[cam]["frames"]


check("capabilities", lambda: c.capabilities()["backend"])
check("state keys", lambda: sorted(k for k in c.state() if k in ("mode", "position", "tcp_pose", "moving")))
check("enable", lambda: c.enable(True))
check("move_j home", lambda: c.move_j(HOME, speed=0.5))


def up2cm():
    p = c.state()["tcp_pose"]
    p[2] += 0.02
    return c.move_l(p, speed=0.05)


check("move_l +2 cm", up2cm)


def below_table():
    p = c.state()["tcp_pose"]
    p[2] = -0.20
    try:
        c.move_l(p, speed=0.05)
    except Exception as e:  # noqa: BLE001
        return f"refused as expected: {e}"
    raise AssertionError("move_l below the table was NOT refused")


check("guard: move_l below table refused", below_table)
check("gripper_move 30 mm", lambda: c.gripper_move(0.03, 20))
check("gripper_state", lambda: c.gripper_state())


def img(cam):
    j = c.image(cam)
    assert j[:2] == b"\xff\xd8", "not a JPEG"
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / f"simcell_{cam}.jpg").write_bytes(j)
    return f"{len(j)} bytes"


check("image cam1", lambda: img("cam1"))
check("image cam2", lambda: img("cam2"))


def fresh():
    n0 = frames("cam1")
    c.move_j(HOME, speed=0.5)
    time.sleep(0.6)
    n1 = frames("cam1")
    assert n1 >= n0 + 2, f"frames {n0} -> {n1}"
    return f"frames {n0} -> {n1}"


check("frame counter advances after a move", fresh)
for r in res:
    print(f"{r[1]:4s} {r[0]:40s} {r[2]:6.2f} s  {r[3]}")
if a.out:
    json.dump([dict(zip(("check", "result", "s", "detail"), r)) for r in res], open(Path(a.out) / "simcell_smoke.json", "w"), indent=1)
sys.exit(0 if all(r[1] == "PASS" for r in res) else 1)
