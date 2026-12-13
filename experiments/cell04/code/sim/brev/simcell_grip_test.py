#!/usr/bin/env python3
"""Grip test of SimCell + sim_server (laptop side, through the tunnel): plug rendered in its holder, a real grip at approach1,
the plug follows a lift, close on nothing reports no grip, reset puts the plug back.

    ~/venvs/cell/bin/python code/sim/brev/simcell_grip_test.py [--out DIR]
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import zmq
from cell_api import Cell

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="")
a = ap.parse_args()
REF = Path(__file__).resolve().parents[3] / "programs/pullplace-reference/key_poses.json"
kp = {i["name"]: i for i in json.load(open(REF))["items"] if i["kind"] == "pose"}
c = Cell("127.0.0.1", "sim-world-test", port=5561)
out = Path(a.out) if a.out else None
if out:
    out.mkdir(parents=True, exist_ok=True)
res = []


def st():
    return json.loads(urllib.request.urlopen("http://127.0.0.1:8092/api/state", timeout=5).read())


def snap(name):
    if out:
        for cam in ("cam1", "cam2"):
            (out / f"{name}_{cam}.jpg").write_bytes(c.image(cam))


def reset_scene():
    s = zmq.Context.instance().socket(zmq.REQ)
    s.connect("tcp://127.0.0.1:5561")
    s.send(json.dumps({"token": "sim-world-test", "command": "reset_scene", "args": {}}).encode())
    r = json.loads(s.recv_multipart()[0])
    s.close()
    time.sleep(1.0)
    return r


def ok(name, cond, detail):
    res.append((name, "PASS" if cond else "FAIL", detail))


c.recover()
c.enable(True)
ok("reset_scene", reset_scene().get("ok"), "")
c.gripper_move(0.10, 20)
c.move_j(kp["start"]["joints"], speed=0.5)
p0 = st()["plugs"]
snap("01_home_plug_in_holder")
c.move_j(kp["pre_connector1"]["joints"], speed=0.5)
# close on nothing, far from any plug
r = c.gripper_move(0.0, 20)
ok("close on nothing -> no grip", not r["holding"] and st()["carry"] is None, json.dumps(r))
c.gripper_move(0.10, 20)
c.move_j(kp["approach1"]["joints"], speed=0.3)
s = st()
ok("TCP at the SFP grip point (approach1)", s["tcp_to_grip_mm"]["ParkedSFP"] < 25, f"TCP to grip {s['tcp_to_grip_mm']} mm")
snap("02_approach1")
r = c.gripper_move(0.0, 40)
ok("close at approach1 -> grip", r["holding"] and st()["carry"] is not None, json.dumps(r) + " carry " + str(st()["carry"]))
c.move_j(kp["lift_up"]["joints"], speed=0.3)
p1 = st()["plugs"]
moved = sum((x - y) ** 2 for x, y in zip(p1["ParkedSFP"], p0["ParkedSFP"])) ** 0.5
ok("plug follows the lift", moved > 0.05, f"SFP moved {moved * 1000:.0f} mm")
snap("03_lift_up_holding")
c.gripper_move(0.10, 20)
ok("open -> released", st()["carry"] is None, "")
ok("reset_scene -> plug back", reset_scene().get("ok"), "")
p2 = st()["plugs"]
back = sum((x - y) ** 2 for x, y in zip(p2["ParkedSFP"], p0["ParkedSFP"])) ** 0.5
ok("plug back in holder after reset", back < 0.002, f"{back * 1000:.2f} mm from the start pose")
c.move_j(kp["start"]["joints"], speed=0.5)
snap("04_home_after_reset")
for r_ in res:
    print(f"{r_[1]:4s} {r_[0]:40s} {r_[2][:180]}")
if out:
    json.dump([dict(zip(("check", "result", "detail"), r_)) for r_ in res], open(out / "grip_test.json", "w"), indent=1)
sys.exit(0 if all(r_[1] == "PASS" for r_ in res) else 1)
