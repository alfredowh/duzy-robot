#!/usr/bin/env python3
"""Board-reference gate (KIT-ADR-012 amendment, team safety order 2026-12-13): a taught program may move the arm only when the task board
it was taught (or retargeted) for is where the world model says the board is NOW.

    check_program_board(program_dir, world=None) -> (ok, info)
    require(program_dir, poses=None, log=print)  -> raises BoardMismatch (fail closed) unless ok or every pose is robot-relative
    ~/venvs/cell/bin/python code/vision/board_ref.py <program> [--poses start home]   # exit 0 ok, 3 refused (shell scripts)

A program declares its board in `<program>/board_ref.json`: {"xy": [x, y] (m, base), "yaw_deg": yaw, "world_yaml_sha256": ..., "world_commit": ...}
(written by code/vision/retarget/retarget_program.py). A program WITHOUT that file was taught on the OLD board (run 5 reference):
OLD_BOARD below, frames.board of code/sim/world/cell04_world.yaml at 0b6e299^ (quat z -0.660525, w 0.750804).
ok = |dxy| <= 10 mm and |dyaw| <= 2 deg against frames.board of the CURRENT cell04_world.yaml. Any error (missing or bad file, a board not
parented to base) -> ok False. Poses anchored to the robot (start, home) do not depend on the board: a move whose targets are all in
ROBOT_RELATIVE is allowed whatever the program. Needs only the standard library and pyyaml (runs in ~/venvs/cell, ml and sim). Moves nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[1]
WORLD_YAML = TASK / "code" / "sim" / "world" / "cell04_world.yaml"
TOL_MM, TOL_DEG = 10.0, 2.0
EPS = 1e-6  # the edges are inclusive: 0.5229 + 0.010 - 0.5229 is 10.000000000000009 mm in floating point
OLD_BOARD = {"xy": [0.67331, 0.06831], "yaw_deg": -82.68, "source": "OLD board, run-5 reference: frames.board of cell04_world.yaml at "
             "0b6e299^ (refit_board_z.py 2026-12-12T21:27:23 from the taught contacts of run 5); the program has no board_ref.json"}
ROBOT_RELATIVE = frozenset({"start", "home"})
RETARGET_HINT = "retarget it with code/vision/retarget/retarget_program.py and rehearse in the sim first"


class BoardMismatch(Exception):
    pass


def yaw_from_quat(q) -> float:
    x, y, z, w = (float(v) for v in q)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def file_sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def world_board(world=None) -> dict:
    """{"xy", "yaw_deg", "source", "sha256"} of frames.board. world: None (cell04_world.yaml), a yaml path, a parsed yaml dict, or a
    dict {"xy", "yaw_deg"} (tests)."""
    if isinstance(world, dict) and "xy" in world and "yaw_deg" in world:
        return {"xy": [float(v) for v in world["xy"]][:2], "yaw_deg": float(world["yaw_deg"]), "source": world.get("source", "given"), "sha256": world.get("sha256")}
    sha = None
    if world is None or isinstance(world, (str, pathlib.Path)):
        path = pathlib.Path(world) if world is not None else WORLD_YAML
        import yaml
        sha = file_sha256(path)
        data = yaml.safe_load(path.read_text())
        src = str(path)
    else:
        data, src = world, "given world dict"
    b = data["frames"]["board"]
    if b.get("parent") != "base":
        raise ValueError(f"frames.board has parent {b.get('parent')!r}, not base")
    return {"xy": [float(b["xyz"][0]), float(b["xyz"][1])], "yaw_deg": yaw_from_quat(b["quat_xyzw"]), "source": src, "sha256": sha}


def resolve_program(program) -> pathlib.Path:
    """a bare name (pullplace-reference), a path relative to TASK-realization or the cwd, or an absolute path"""
    p = pathlib.Path(program)
    if p.is_absolute():
        return p
    for c in (TASK / p, TASK / "programs" / p, pathlib.Path.cwd() / p):
        if c.is_dir():
            return c.resolve()
    return TASK / p


def program_board(program_dir) -> dict:
    """the board the program was taught or retargeted for: board_ref.json, else OLD_BOARD"""
    f = resolve_program(program_dir) / "board_ref.json"
    if not f.exists():
        return dict(OLD_BOARD, declared=False)
    d = json.loads(f.read_text())
    return {"xy": [float(d["xy"][0]), float(d["xy"][1])], "yaw_deg": float(d["yaw_deg"]), "declared": True, "source": str(f),
            "world_yaml_sha256": d.get("world_yaml_sha256"), "world_commit": d.get("world_commit")}


def check_program_board(program_dir, world=None):
    """(ok, info). info: program, program_board, world_board, d_mm, dyaw_deg, reason. Fail closed: any error -> ok False."""
    info = {"program": str(program_dir), "tol_mm": TOL_MM, "tol_deg": TOL_DEG}
    try:
        pb, wb = program_board(program_dir), world_board(world)
    except Exception as e:  # noqa: BLE001  (fail closed)
        info["reason"] = f"board check failed ({type(e).__name__}: {e}): refused"
        return False, info
    d_mm = math.hypot(pb["xy"][0] - wb["xy"][0], pb["xy"][1] - wb["xy"][1]) * 1000.0
    dyaw = wrap_deg(pb["yaw_deg"] - wb["yaw_deg"])
    ok = d_mm <= TOL_MM + EPS and abs(dyaw) <= TOL_DEG + EPS
    info.update(program_board=pb, world_board=wb, d_mm=d_mm, dyaw_deg=dyaw)
    sim_only = program_sim_only(program_dir)
    if ok and sim_only and not _backend_is_sim():
        info["sim_only"] = True
        info["reason"] = (f"program {pathlib.Path(str(program_dir)).name} is SIM ONLY (board_ref.json sim_only: {sim_only}): its grasp / seat are not "
                          "taught; refused on the real cell (VISION_BACKEND=sim for the SimCell)")
        return False, info
    info["reason"] = ("board matches" if ok else
                      f"program {pathlib.Path(str(program_dir)).name} was taught for board ({pb['xy'][0]:.4f}, {pb['xy'][1]:.4f}, {pb['yaw_deg']:.1f} deg); "
                      f"the world board is ({wb['xy'][0]:.4f}, {wb['xy'][1]:.4f}, {wb['yaw_deg']:.1f} deg): off by {d_mm:.0f} mm / {abs(dyaw):.1f} deg "
                      f"(limits {TOL_MM:g} mm / {TOL_DEG:g} deg) -> {RETARGET_HINT}")
    return ok, info


def program_sim_only(program_dir):
    """the sim_only declaration of board_ref.json (sc_program.py from-world): False when absent; fail closed on an unreadable file"""
    try:
        f = resolve_program(program_dir) / "board_ref.json"
        if not f.exists():
            return False
        d = json.loads(f.read_text())
        return d.get("sim_only_reason", True) if d.get("sim_only") else False
    except Exception:  # noqa: BLE001
        return "board_ref.json unreadable"


def _backend_is_sim() -> bool:
    """VISION_BACKEND=sim (backend.py); read from the environment so this module keeps its few dependencies"""
    import os
    return (os.environ.get("VISION_BACKEND") or "cell").strip().lower() == "sim"


def robot_relative_only(poses) -> bool:
    """True when every target pose is anchored to the robot (start, home): such a move does not depend on the board"""
    names = [p for p in (poses or []) if p is not None]
    return bool(names) and all(n in ROBOT_RELATIVE for n in names)


def require(program_dir, poses=None, world=None, log=print, who="") -> dict:
    """the gate for an entry point, before any motion: returns info when allowed, raises BoardMismatch otherwise"""
    if robot_relative_only(poses):
        log(f"board check{' (' + who + ')' if who else ''}: robot-relative move only ({', '.join(poses)}): allowed")
        return {"ok": True, "robot_relative": True}
    ok, info = check_program_board(program_dir, world)
    if not ok:
        raise BoardMismatch(f"REFUSED before any motion{' (' + who + ')' if who else ''}: {info['reason']}")
    log(f"board check{' (' + who + ')' if who else ''}: {pathlib.Path(str(program_dir)).name} board within {info['d_mm']:.1f} mm / "
        f"{abs(info['dyaw_deg']):.2f} deg of the world board")
    return info


def trajectory_for_replay(program_dir) -> bool:
    """False when the program's board_ref.json says its dense trajectory.json must not be replayed (retarget_program.py
    --allow-trajectory-gaps); True otherwise (no file, no flag)"""
    try:
        f = resolve_program(program_dir) / "board_ref.json"
        return bool(json.loads(f.read_text()).get("trajectory_for_replay", True)) if f.exists() else True
    except Exception:  # noqa: BLE001  (fail closed: an unreadable declaration is no permission to replay)
        return False


def board_ref_record(xy, yaw_deg, how: str, world_yaml=WORLD_YAML) -> dict:
    """the content of board_ref.json for a retargeted program (retarget_program.py)"""
    rec = {"xy": [round(float(xy[0]), 6), round(float(xy[1]), 6)], "yaw_deg": round(float(yaw_deg), 4), "how": how,
           "world_yaml": str(pathlib.Path(world_yaml).relative_to(TASK)) if pathlib.Path(world_yaml).is_relative_to(TASK) else str(world_yaml)}
    try:
        rec["world_yaml_sha256"] = file_sha256(world_yaml)
    except OSError:
        rec["world_yaml_sha256"] = None
    try:
        import subprocess
        rec["world_commit"] = subprocess.run(["git", "-C", str(TASK), "log", "-1", "--format=%h", "--", str(world_yaml)], capture_output=True,
                                             text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001  (information only)
        rec["world_commit"] = None
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="board-reference gate: exit 0 when the program's board matches the world board, 3 otherwise")
    ap.add_argument("program")
    ap.add_argument("--poses", nargs="*", default=None, help="the target poses of the move: all in {start, home} -> allowed")
    a = ap.parse_args(argv)
    try:
        require(a.program, a.poses, who="board_ref.py")
    except BoardMismatch as e:
        print(e)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
