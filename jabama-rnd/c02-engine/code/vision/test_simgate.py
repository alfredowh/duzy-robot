"""Tests of the sim-before-real gate (KIT-ADR-008 am.22, code/vision/simgate.py). No cell, no sim: records go to a tmp SIMGATE_DIR, the code
state is given, and the entry points' connect calls raise PastGate (a refusal proves the gate fired before any connect).
Run: ~/venvs/sim/bin/python -m pytest -q code/vision/test_simgate.py
"""
from __future__ import annotations

import datetime as dt
import importlib
import json
import os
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
import simgate as G  # noqa: E402

SRC_PROGRAM = TASK / "programs" / "pullplace-reference-j6short"
CLEAN = {"sha": "a" * 40, "dirty": False, "dirty_files": []}


class PastGate(Exception):
    pass


def past_gate(*_a, **_k):
    raise PastGate()


def make_program(d, board="world"):
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for f in ("key_poses.json", "trajectory.json", "stages.json", "side_approach.json"):
        if (SRC_PROGRAM / f).exists():
            shutil.copy(SRC_PROGRAM / f, d / f)
    if board == "world":
        wb = B.world_board()
        board = {"xy": wb["xy"], "yaw_deg": wb["yaw_deg"]}
    if board is not None:
        (d / "board_ref.json").write_text(json.dumps(dict(board, how="test")))
    return d


@pytest.fixture
def gdir(monkeypatch, tmp_path):
    d = tmp_path / "simgate"
    monkeypatch.setenv("SIMGATE_DIR", str(d))
    return d


def ns(**kw):
    base = {"rounds": 1, "insert": True, "program": "programs/x", "backend": "sim", "dry_run": False, "set": "/tmp/a", "state_dir": None,
            "estimator": "goal_image", "no_op_check": False, "ws_write_refs": False, "insert_no_load_watch": False, "capture_refs": False}
    base.update(kw)
    return base


def write_pass(prog, args, code=CLEAN, finished=None, result="PASS", entry="rounds"):
    start = {"started": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "plan": G.plan(entry, args, prog), "code": code,
             "world": G.world_state(prog)}
    rec = G.record(entry, args, prog, 0 if result == "PASS" else 1, start, argv=["1", "--insert"])
    if finished is not None:
        f = G.gate_dir() / f"{rec['plan_hash']}.json"
        r = json.loads(f.read_text())
        r["finished"] = finished.isoformat(timespec="seconds")
        f.write_text(json.dumps(r))
    return rec


# ---------------------------------------------------------------- normalisation and the plan hash
def test_hash_ignores_backend_output_and_sim_only_flags(tmp_path):
    prog = make_program(tmp_path / "p")
    h = G.plan("rounds", ns(), prog)["hash"]
    assert G.plan("rounds", ns(backend="cell", set="/elsewhere", state_dir="/s", capture_refs=True), prog)["hash"] == h
    p2 = G.plan("rounds", ns(no_op_check=True, ws_write_refs=True, insert_no_load_watch=True), prog)
    assert p2["hash"] == h and p2["sim_only_flags"] == {"insert_no_load_watch": True, "no_op_check": True, "ws_write_refs": True}
    assert G.plan("rounds", ns(insert=False), prog)["hash"] != h       # a mode changes the plan
    assert G.plan("rounds", ns(rounds=2), prog)["hash"] != h
    assert G.plan("c02_run", ns(), prog)["hash"] != h                 # the entry point is part of the plan


def test_hash_follows_program_content_not_path(tmp_path):
    a, b = make_program(tmp_path / "a"), make_program(tmp_path / "b")
    assert G.plan("rounds", ns(program=str(a)), a)["hash"] == G.plan("rounds", ns(program=str(b)), b)["hash"]
    (b / "key_poses.json").write_text((b / "key_poses.json").read_text().replace("]", " ]", 1))
    assert G.plan("rounds", ns(), a)["hash"] != G.plan("rounds", ns(), b)["hash"]


def test_file_arguments_hashed_by_content(tmp_path, monkeypatch):
    prog = make_program(tmp_path / "p")
    f = tmp_path / "goal.jpg"
    f.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    h_rel = G.plan("rounds", ns(goal="goal.jpg"), prog)["hash"]
    assert G.plan("rounds", ns(goal=str(f)), prog)["hash"] == h_rel
    f.write_bytes(b"y")
    assert G.plan("rounds", ns(goal=str(f)), prog)["hash"] != h_rel


def test_sim_command_drops_backend():
    assert G.sim_command("rounds", ["1", "--insert", "--backend", "cell", "--program", "programs/x"]) == \
        "VISION_BACKEND=sim code/vision/adaptive/cycle_adaptive.sh 1 --insert --program programs/x"
    assert G.sim_command("c02_run", ["--backend=cell", "--yes", "--until", "S3"]).endswith("c02_run.py --until S3")


# ---------------------------------------------------------------- pass / refuse
def test_no_record_refused_with_the_command(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    r = G.check("rounds", ns(), prog, argv=["1", "--insert", "--backend", "cell"], code=CLEAN)
    assert not r["ok"] and any("no sim record" in x for x in r["reasons"])
    assert "run this first: VISION_BACKEND=sim code/vision/adaptive/cycle_adaptive.sh 1 --insert" in G.message(r)


def test_fresh_pass_allows(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    write_pass(prog, ns())
    r = G.check("rounds", ns(backend="cell", no_op_check=False), prog, code=CLEAN)
    assert r["ok"], r["reasons"]


def test_fail_record_refused(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    write_pass(prog, ns(), result="FAIL")
    r = G.check("rounds", ns(), prog, code=CLEAN)
    assert not r["ok"] and any("did not pass" in x for x in r["reasons"])


def test_staleness(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    t0 = dt.datetime.now().astimezone()
    write_pass(prog, ns(), finished=t0)
    assert G.check("rounds", ns(), prog, code=CLEAN, at=t0 + dt.timedelta(hours=2.9))["ok"]
    r = G.check("rounds", ns(), prog, code=CLEAN, at=t0 + dt.timedelta(hours=3.1))
    assert not r["ok"] and any("h old" in x for x in r["reasons"])


def test_dirty_tree_now_refused(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    write_pass(prog, ns())
    r = G.check("rounds", ns(), prog, code=dict(CLEAN, dirty=True, dirty_files=["code/vision/x.py"]))
    assert not r["ok"] and any("dirty" in x for x in r["reasons"])


def test_sim_from_dirty_tree_refused(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    write_pass(prog, ns(), code=dict(CLEAN, dirty=True))
    r = G.check("rounds", ns(), prog, code=CLEAN)
    assert not r["ok"] and any("dirty tree" in x for x in r["reasons"])


def test_code_change_refused(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    write_pass(prog, ns())
    r = G.check("rounds", ns(), prog, code=dict(CLEAN, sha="b" * 40))
    assert not r["ok"] and any("code changed" in x for x in r["reasons"])


def test_board_change_invalidates(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    write_pass(prog, ns())
    # the world board moved (relocate --apply wrote a new cell04_world.yaml): world sha and world board differ
    y = tmp_path / "world.yaml"
    txt = G.WORLD_YAML.read_text()
    assert "- 0.5229\n" in txt
    y.write_text(txt.replace("- 0.5229\n", "- 0.5429\n", 1))
    r = G.check("rounds", ns(), prog, code=CLEAN, world=y)
    assert not r["ok"]
    assert any("cell04_world.yaml changed" in x for x in r["reasons"]) and any("world board changed" in x for x in r["reasons"])
    # the program was retargeted to another board: its content changed, so it is another plan without a record
    (prog / "board_ref.json").write_text(json.dumps({"xy": [0.55, 0.0], "yaw_deg": -89.4}))
    r = G.check("rounds", ns(), prog, code=CLEAN)
    assert not r["ok"] and any("no sim record" in x for x in r["reasons"])


def test_ops_verdict(tmp_path):
    f = tmp_path / "adaptive_ops.jsonl"
    rows = [{"t": "2026-12-13T10:00:00", "op": "after_put_back", "decision": "abort"},
            {"t": "2026-12-13T12:00:00", "op": "after_approach", "decision": "retry"},
            {"t": "2026-12-13T12:00:01", "op": "after_approach", "decision": "proceed"}]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert G.ops_verdict(f, since="2026-12-13T11:00:00")[0]              # the older abort is another run's; a resolved retry passes
    assert not G.ops_verdict(f)[0]
    f.write_text(f.read_text() + json.dumps({"t": "2026-12-13T12:00:02", "op": "putback_jam", "decision": "jam"}) + "\n")
    ok, bad = G.ops_verdict(f, since="2026-12-13T11:00:00")
    assert not ok and bad[0]["decision"] == "jam"


def test_record_rounds_fail_on_abort_op(gdir, tmp_path):
    prog = make_program(tmp_path / "p")
    start = G.begin("rounds", ns(), prog)
    f = tmp_path / "adaptive_ops.jsonl"
    f.write_text(json.dumps({"t": "2999-01-01T00:00:00", "op": "putback_seat", "decision": "abort"}) + "\n")
    rec = G.record("rounds", ns(), prog, 0, start, ops_path=f)
    assert rec["result"] == "FAIL" and "putback_seat" in rec["why"]
    assert G.record("rounds", ns(), prog, 2, start)["result"] == "FAIL"


def test_code_state_scope():
    s = G.code_state()
    assert len(s["sha"]) == 40 and isinstance(s["dirty"], bool)


# ---------------------------------------------------------------- the entry points
@pytest.fixture
def env(monkeypatch, gdir):
    if "VISION_BACKEND" in os.environ:
        monkeypatch.setenv("VISION_BACKEND", os.environ["VISION_BACKEND"])
    else:
        monkeypatch.setenv("VISION_BACKEND", "cell")
        monkeypatch.delenv("VISION_BACKEND")
    monkeypatch.setenv("CELL_TOKEN", "test-token-not-real")
    monkeypatch.setenv("CELL_HOST", "127.0.0.9")
    monkeypatch.setattr(G, "code_state", lambda *a, **k: dict(CLEAN))
    return monkeypatch


def test_rounds_live_refused_then_allowed_after_sim(env, tmp_path, capsys):
    R = importlib.import_module("rounds")
    env.setattr(importlib.import_module("cells"), "connect_real", past_gate)
    env.setattr(importlib.import_module("estimators"), "load", past_gate)
    prog = make_program(tmp_path / "new")
    argv = ["--insert", "--program", str(prog), "--state-dir", str(tmp_path / "state"), "--set", str(tmp_path / "set")]
    assert R.main(argv + ["--backend", "cell"]) == 3
    out = capsys.readouterr().out
    assert "REFUSED before any motion" in out and "run this first: VISION_BACKEND=sim" in out
    # a sim run of the same plan that crashes past its own refusals (here: estimators.load) records a FAIL, never a PASS
    with pytest.raises(PastGate):
        R.main(argv + ["--backend", "sim", "--no-op-check"])
    recs = list(G.gate_dir().glob("*.json"))
    assert len(recs) == 1 and json.loads(recs[0].read_text())["result"] == "FAIL"
    assert R.main(argv + ["--backend", "cell"]) == 3
    # a passing sim record of this plan lets the live run through to the connect
    a = R.parse(argv + ["--backend", "sim", "--no-op-check"])
    write_pass(prog, a)
    with pytest.raises(PastGate):
        R.main(argv + ["--backend", "cell"])


def test_rounds_dry_run_only_warns(env, tmp_path, capsys):
    R = importlib.import_module("rounds")
    env.setattr(importlib.import_module("estimators"), "load", past_gate)
    prog = make_program(tmp_path / "new")
    with pytest.raises(PastGate):   # past both gates (no refusal), stopped at the estimator
        R.main(["--dry-run", "--program", str(prog), "--set", str(tmp_path / "set")])
    assert "WARNING (dry run; a live run would be refused)" in capsys.readouterr().out


def test_c02_run_live_refused_then_allowed(env, tmp_path, capsys):
    c02 = importlib.import_module("c02_run")
    env.setattr(c02.backend, "cell", past_gate)
    prog = make_program(tmp_path / "new")
    env.setattr(c02, "PROGRAM", str(prog))
    assert c02.main(["--backend", "cell", "--yes"]) == 3
    assert "run this first: VISION_BACKEND=sim ~/venvs/cell/bin/python code/vision/solution/runtime/c02_run.py" in capsys.readouterr().out
    write_pass(c02.parse(["--backend", "sim"]).program_dir, c02.parse(["--backend", "sim"]), entry="c02_run")
    with pytest.raises(PastGate):
        c02.main(["--backend", "cell", "--yes"])
    with pytest.raises(PastGate):   # the sim run records a FAIL when it dies
        c02.main(["--backend", "sim", "--yes"])
    assert c02.main(["--backend", "cell", "--yes"]) == 3


def test_cycle_adaptive_sh_live_refused(gdir, tmp_path):
    prog = make_program(tmp_path / "new")
    env = dict(os.environ, CELL_TOKEN="test-token-not-real", CELL_HOST="127.0.0.9", VISION_BACKEND="cell", ADAPTIVE_PY=sys.executable,
               SIMGATE_DIR=str(gdir))
    r = subprocess.run(["bash", str(HERE / "adaptive" / "cycle_adaptive.sh"), "1", "--insert", "--program", str(prog), "--state-dir",
                        str(tmp_path / "state"), "--set", str(tmp_path / "set")], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 3, r.stdout + r.stderr
    assert "REFUSED before any motion: sim-before-real gate" in r.stdout and "run this first: VISION_BACKEND=sim" in r.stdout
