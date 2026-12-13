"""Tests of the board-reference gate (KIT-ADR-012 am., team 2026-12-13): board_ref.check_program_board and every entry point that moves the
arm from a program. No cell, no sim: the connect call of each entry point is replaced by one that raises PastGate, so a refusal proves the
gate fired BEFORE any connect and a PastGate proves the gate let the program through. Run: ~/venvs/sim/bin/python -m pytest -q code/vision/test_board_ref.py
"""
from __future__ import annotations

import importlib
import json
import math
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parents[1]
for p in (HERE, HERE / "adaptive", HERE / "autorun", HERE / "solution" / "runtime", HERE / "c1", TASK / "code" / "cell" / "tools",
          TASK / "code" / "cell" / "forgisx-cell-api"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import board_ref as B  # noqa: E402

SRC_PROGRAM = TASK / "programs" / "pullplace-reference-j6short"
BACKENDS = ("cell", "sim")


class PastGate(Exception):
    pass


def past_gate(*_a, **_k):
    raise PastGate()


def world_dict(x=0.5229, y=0.00739, yaw=-89.4):
    return {"xy": [x, y], "yaw_deg": yaw}


def make_program(d, board="world", src=SRC_PROGRAM):
    """a copy of a taught program; board "world": board_ref.json at the current world board; None: no file (OLD board); a dict: that board"""
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for f in ("key_poses.json", "trajectory.json", "stages.json", "side_approach.json", "manifest.json"):
        if (src / f).exists():
            shutil.copy(src / f, d / f)
    if board == "world":
        wb = B.world_board()
        board = {"xy": wb["xy"], "yaw_deg": wb["yaw_deg"]}
    if board is not None:
        (d / "board_ref.json").write_text(json.dumps(dict(board, how="test")))
    return d


# ---------------------------------------------------------------- the check function
def test_world_board_is_the_station_now():
    wb = B.world_board()
    assert wb["xy"] == pytest.approx([0.5229, 0.00739], abs=1e-6)
    assert wb["yaw_deg"] == pytest.approx(-89.4, abs=0.05)
    assert len(wb["sha256"]) == 64


def test_old_board_constant_matches_git_history():
    q = (0.0, 0.0, -0.660525, 0.750804)   # frames.board quat of cell04_world.yaml at 0b6e299^
    assert B.yaw_from_quat(q) == pytest.approx(B.OLD_BOARD["yaw_deg"], abs=0.01)


def test_program_without_board_ref_is_the_old_board_and_refused(tmp_path):
    p = make_program(tmp_path / "old", board=None)
    ok, info = B.check_program_board(p)
    assert not ok and not info["program_board"]["declared"]
    assert info["d_mm"] == pytest.approx(162, abs=2) and abs(info["dyaw_deg"]) == pytest.approx(6.7, abs=0.2)
    for s in ("was taught for board (0.6733, 0.0683, -82.7 deg)", "the world board is (0.5229, 0.0074, -89.4 deg)", "off by 162 mm",
              "retarget_program.py", "rehearse in the sim first"):
        assert s in info["reason"]


def test_real_programs_are_refused_today():
    for name in ("pullplace-reference", "pullplace-reference-j6short", "pullplace-reference-run5b"):
        ok, _ = B.check_program_board(name)
        assert not ok, name


def test_retargeted_program_passes(tmp_path):
    ok, info = B.check_program_board(make_program(tmp_path / "new"))
    assert ok and info["d_mm"] < 1e-6 and info["program_board"]["declared"]


@pytest.mark.parametrize("dx_mm, dy_mm, dyaw, ok", [
    (10.0, 0.0, 0.0, True), (10.01, 0.0, 0.0, False), (0.0, -10.0, 0.0, True), (0.0, -10.01, 0.0, False),
    (7.07, 7.07, 0.0, True), (7.08, 7.08, 0.0, False),
    (0.0, 0.0, 2.0, True), (0.0, 0.0, -2.0, True), (0.0, 0.0, 2.01, False), (0.0, 0.0, -2.01, False),
    (10.0, 0.0, 2.0, True), (10.0, 0.0, 2.01, False)])
def test_edges_10_mm_2_deg(tmp_path, dx_mm, dy_mm, dyaw, ok):
    w = world_dict()
    p = make_program(tmp_path / "p", board={"xy": [w["xy"][0] + dx_mm / 1000, w["xy"][1] + dy_mm / 1000], "yaw_deg": w["yaw_deg"] + dyaw})
    assert B.check_program_board(p, world=w)[0] is ok


def test_yaw_wraps_at_180(tmp_path):
    p = make_program(tmp_path / "p", board={"xy": [0.5, 0.0], "yaw_deg": 179.5})
    assert B.check_program_board(p, world=world_dict(0.5, 0.0, -179.5))[0]
    assert not B.check_program_board(p, world=world_dict(0.5, 0.0, -177.0))[0]


def test_fail_closed(tmp_path):
    p = make_program(tmp_path / "p")
    (p / "board_ref.json").write_text("{not json")
    ok, info = B.check_program_board(p)
    assert not ok and "refused" in info["reason"]
    good = make_program(tmp_path / "g")
    bad_world = {"frames": {"board": {"parent": "table", "xyz": [0.5229, 0.00739, 0], "quat_xyzw": [0, 0, 0, 1]}}}
    assert not B.check_program_board(good, world=bad_world)[0]
    assert not B.check_program_board(good, world=tmp_path / "missing.yaml")[0]


def test_robot_relative_only():
    assert B.robot_relative_only(["start"]) and B.robot_relative_only(["home", "start"])
    assert not B.robot_relative_only([]) and not B.robot_relative_only(None)
    assert not B.robot_relative_only(["pre_connector1", "start"]) and not B.robot_relative_only(["approach1"])


def test_require(tmp_path):
    old = make_program(tmp_path / "old", board=None)
    with pytest.raises(B.BoardMismatch, match="REFUSED before any motion"):
        B.require(old, poses=["lift_up", "start"], log=lambda *_: None)
    assert B.require(old, poses=["start", "home"], log=lambda *_: None)["robot_relative"]
    assert B.require(make_program(tmp_path / "new"), poses=["approach1"], log=lambda *_: None)["d_mm"] < 1e-6


def test_cli_for_the_shell_scripts(tmp_path):
    py = sys.executable
    r = subprocess.run([py, str(HERE / "board_ref.py"), "programs/pullplace-reference"], capture_output=True, text=True, cwd=str(TASK))
    assert r.returncode == 3 and "REFUSED before any motion" in r.stdout
    r = subprocess.run([py, str(HERE / "board_ref.py"), "programs/pullplace-reference", "--poses", "start"], capture_output=True, text=True, cwd=str(TASK))
    assert r.returncode == 0
    r = subprocess.run([py, str(HERE / "board_ref.py"), str(make_program(tmp_path / "new"))], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_shell_scripts_call_the_check_before_any_motion():
    for f in ("autorun/cycle_pull.sh", "autorun/cycle_pull_v2.sh", "autorun/repeat_pull.sh", "autorun/batch_pull.sh", "autorun/full_side.sh",
              "adaptive/capture_seated_refs.sh"):
        lines = (HERE / f).read_text().splitlines()
        gate = next(i for i, l in enumerate(lines) if "board_ref.py" in l and "exit 3" in l)
        first_motion = next((i for i, l in enumerate(lines) if l.startswith(("$REP", "$RH", "  $REP", "  $RH", "$PY -c", "  $PY -u code/cell")) or
                             ("replay.py" in l and not l.startswith(("REP=", "#")) and "board_ref" not in l)), len(lines))
        assert gate < first_motion, f


# ---------------------------------------------------------------- retarget_program.py writes board_ref.json
def test_retarget_board_after_and_to_world():
    np = pytest.importorskip("numpy")
    sys.path.insert(0, str(HERE / "retarget"))
    RP = importlib.import_module("retarget_program")
    src, wb = B.OLD_BOARD, B.world_board()
    D = RP.to_world_shift(src, wb)
    xy, yaw = RP.board_after(D, src)
    assert xy == pytest.approx(wb["xy"], abs=1e-9) and yaw == pytest.approx(wb["yaw_deg"], abs=1e-9)
    D2 = RP.shift_matrix(0.02, -0.01, 3.0, pivot=src["xy"])   # manual shift about the board centre: centre moves by (dx, dy), yaw by dyaw
    xy, yaw = RP.board_after(D2, src)
    assert xy == pytest.approx([src["xy"][0] + 0.02, src["xy"][1] - 0.01], abs=1e-9) and yaw == pytest.approx(src["yaw_deg"] + 3.0, abs=1e-9)
    assert np.allclose(RP.board_matrix([0, 0], 0), np.eye(4))
    rec = B.board_ref_record(xy, yaw, "test")
    assert rec["world_yaml_sha256"] == B.world_board()["sha256"] and rec["world_yaml"] == "code/sim/world/cell04_world.yaml"


# ---------------------------------------------------------------- entry points: refused before connect on cell AND sim; retargeted -> past the gate
@pytest.fixture
def env(monkeypatch, tmp_path):
    """--backend writes VISION_BACKEND into os.environ: setting it here first makes monkeypatch restore it (no sim leak into later tests).
    The sim-before-real gate (simgate.py, KIT-ADR-008 am.22, tested in test_simgate.py) is let through here and its records go to tmp_path,
    so these tests reach the board gate on the cell backend too."""
    import os
    import simgate
    monkeypatch.setenv("SIMGATE_DIR", str(tmp_path / "simgate"))
    monkeypatch.setattr(simgate, "require", lambda *a, **k: {"ok": True})
    if "VISION_BACKEND" in os.environ:
        monkeypatch.setenv("VISION_BACKEND", os.environ["VISION_BACKEND"])
    else:
        monkeypatch.setenv("VISION_BACKEND", "cell")
        monkeypatch.delenv("VISION_BACKEND")
    monkeypatch.setenv("CELL_TOKEN", "test-token-not-real")
    monkeypatch.setenv("CELL_HOST", "127.0.0.9")
    return monkeypatch


@pytest.mark.parametrize("backend_name", BACKENDS)
@pytest.mark.parametrize("mode", [[], ["--insert"], ["--to-port"], ["--putback-only"], ["--recover-plug"]])
def test_rounds_every_mode_refused(env, tmp_path, backend_name, mode):
    R = importlib.import_module("rounds")
    cells = importlib.import_module("cells")
    env.setattr(cells, "connect_real", past_gate)
    env.setattr(importlib.import_module("estimators"), "load", past_gate)
    rc = R.main(mode + ["--backend", backend_name, "--program", str(make_program(tmp_path / "old", board=None)),
                        "--state-dir", str(tmp_path / "state"), "--set", str(tmp_path / "set")])
    assert rc == 3


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_rounds_retargeted_passes(env, tmp_path, backend_name):
    R = importlib.import_module("rounds")
    env.setattr(importlib.import_module("cells"), "connect_real", past_gate)
    env.setattr(importlib.import_module("estimators"), "load", past_gate)
    with pytest.raises(PastGate):
        R.main(["--insert", "--backend", backend_name, "--program", str(make_program(tmp_path / "new")), "--state-dir", str(tmp_path / "state"),
                "--set", str(tmp_path / "set")])


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_c02_run(env, tmp_path, backend_name):
    c02 = importlib.import_module("c02_run")
    env.setattr(c02.backend, "cell", past_gate)
    assert c02.main(["--backend", backend_name, "--yes"]) == 3   # its program is pullplace-reference: the OLD board
    env.setattr(c02, "PROGRAM", str(make_program(tmp_path / "new")))
    with pytest.raises(PastGate):
        c02.main(["--backend", backend_name, "--yes"])


def test_first_plug(env, tmp_path):
    fp = importlib.import_module("servo.first_plug")
    env.setattr(fp, "connect", past_gate)
    assert fp.main(["--live", "--yes"]) == 3
    env.setattr(fp, "PROGRAM", str(make_program(tmp_path / "new")))
    with pytest.raises(PastGate):
        fp.main(["--live", "--yes"])


def test_auto_run(env, tmp_path):
    ar = importlib.import_module("auto_run")
    env.setattr(ar, "connect", past_gate)
    assert ar.main(["--program", str(make_program(tmp_path / "old", board=None)), "--yes"]) == 4
    assert ar.main(["--program", str(make_program(tmp_path / "new")), "--program", str(make_program(tmp_path / "old2", board=None)), "--yes"]) == 4
    with pytest.raises(PastGate):
        ar.main(["--program", str(make_program(tmp_path / "new2")), "--yes"])


def test_auto_run_offset_copy_keeps_board_ref(env, tmp_path):
    import argparse
    import random
    ar = importlib.import_module("auto_run")
    prog = make_program(tmp_path / "new")
    r = ar.Runner(argparse.Namespace(offsets="small", dry_run=True), [prog], tmp_path / "out", None, random.Random(1), log=lambda *_: None)
    rdir = tmp_path / "rdir"
    rdir.mkdir()
    prep = r.prepare_end(0, prog, rdir, {"offsets": {}})
    assert (prep["source"] / "board_ref.json").exists() and B.check_program_board(prep["source"])[0]


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_retreat_home(env, tmp_path, backend_name):
    rh = importlib.import_module("servo.retreat_home")
    env.setattr(rh.backend, "cell", past_gate)
    old = make_program(tmp_path / "old", board=None)
    env.setattr(sys, "argv", ["retreat_home.py", "--via", "lift_up", "pre_connector1", "start", "--program", str(old), "--backend", backend_name])
    assert rh.main() == 3
    env.setattr(sys, "argv", ["retreat_home.py", "--via", "start", "--program", str(old), "--backend", backend_name])
    with pytest.raises(PastGate):   # home/start only: allowed for any program
        rh.main()
    env.setattr(sys, "argv", ["retreat_home.py", "--via", "lift_up", "start", "--program", str(make_program(tmp_path / "new")), "--backend", backend_name])
    with pytest.raises(PastGate):
        rh.main()


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_move_l_to(env, tmp_path, backend_name):
    mlt = importlib.import_module("servo.move_l_to")
    env.setattr(mlt.backend, "cell", past_gate)
    env.setattr(sys, "argv", ["move_l_to.py", "lin_pre_insert", "--backend", backend_name])
    with pytest.raises(SystemExit, match="REFUSED before any motion"):
        mlt.main()
    env.setattr(mlt, "PROG", make_program(tmp_path / "new") / "key_poses.json")
    with pytest.raises(PastGate):
        mlt.main()


def test_collect_c1(env, tmp_path):
    cc = importlib.import_module("collect_c1")
    assert cc.main(["--live", "--yes", "--samples", "1"], cell_factory=past_gate) == 4
    with pytest.raises(PastGate):
        cc.main(["--live", "--yes", "--samples", "1", "--program", str(make_program(tmp_path / "new"))], cell_factory=past_gate)


def test_teach_touchup(env, tmp_path):
    import types
    tt = importlib.import_module("teach_touchup")
    env.setitem(sys.modules, "cell_api", types.SimpleNamespace(Cell=past_gate))   # no zmq needed: the gate fires before the import
    assert tt.main([str(make_program(tmp_path / "old", board=None)), "--name", "t"]) == 4
    with pytest.raises(PastGate):
        tt.main([str(make_program(tmp_path / "new")), "--name", "t"])


def test_smooth_program_keeps_board_ref(tmp_path):
    sp = importlib.import_module("smooth_program")
    prog = make_program(tmp_path / "new")
    assert sp.main([str(prog)]) == 0
    assert B.check_program_board(tmp_path / "new-smooth")[0]
    old = make_program(tmp_path / "old", board=None)
    assert sp.main([str(old)]) == 0
    assert not (tmp_path / "old-smooth" / "board_ref.json").exists() and not B.check_program_board(tmp_path / "old-smooth")[0]
