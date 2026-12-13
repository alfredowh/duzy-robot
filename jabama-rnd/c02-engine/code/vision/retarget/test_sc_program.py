"""offline tests of sc_program.py (SC into Port B, KIT-ADR-004 am.9), the board_ref sim_only gate and adaptive/plug_profile.py
    ~/venvs/sim/bin/python -m pytest code/vision/retarget/test_sc_program.py -q   # pc1-test-ok: offline unit suite"""
import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "adaptive"))
import sc_program as S  # noqa: E402
import board_ref  # noqa: E402
import plug_profile as PP  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("prog") / "scportb-test-sim"
    rc = S.main(["from-world", "--out", str(out)])
    return rc, out


def poses(out):
    return {i["name"]: i for i in json.loads((out / "key_poses.json").read_text())["items"] if i["kind"] == "pose"}


def test_from_world_builds_and_passes_gates(built):
    rc, out = built
    assert rc == 0
    b = json.loads((out / "build.json").read_text())
    assert b["gates_ok"] is True
    assert b["notes"]["collision_gate"]["ok"] in (True, None)
    names = list(poses(out))
    for n in ("start", "pre_connector1", "approach1", "grasp1", "pull_out", "lift_up", "lin_pre_insert", "insert", "lin_insert_deep",
              "lin_retreat_up", "lin_retreat", "home"):
        assert n in names
    assert json.loads((out / "side_approach.json").read_text())["via"][0]["name"] == "sc_via_carry"


def test_gripper_events_and_force(built):
    _, out = built
    items = json.loads((out / "key_poses.json").read_text())["items"]
    seq = [(i["kind"], i.get("name") or i.get("asked_width_m")) for i in items]
    k_g = seq.index(("pose", "grasp1")); k_d = seq.index(("pose", "lin_insert_deep"))
    assert items[k_g + 1]["kind"] == "gripper" and items[k_g + 1]["asked_width_m"] == 0.0 and items[k_g + 1]["asked_force_n"] <= 40.0
    assert items[k_d + 1]["kind"] == "gripper" and items[k_d + 1]["asked_width_m"] == 0.025


def test_depth_and_vertical_insert(built):
    _, out = built
    P = poses(out)
    a, d = np.array(P["insert"]["tcp_target"][:3]), np.array(P["lin_insert_deep"]["tcp_target"][:3])
    assert abs(np.linalg.norm(a - d) * 1000 - 18.0) < 0.01
    assert abs(a[0] - d[0]) < 1e-6 and abs(a[1] - d[1]) < 1e-6     # straight down along base z (port_b faces up)


def test_sim_only_refused_on_cell_allowed_on_sim(built, monkeypatch):
    _, out = built
    monkeypatch.setenv("VISION_BACKEND", "cell")
    ok, info = board_ref.check_program_board(out)
    assert not ok and "SIM ONLY" in info["reason"]
    monkeypatch.setenv("VISION_BACKEND", "sim")
    ok, info = board_ref.check_program_board(out)
    assert ok, info["reason"]


def test_sim_only_absent_is_not_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_BACKEND", "cell")
    wb = board_ref.world_board()
    (tmp_path / "board_ref.json").write_text(json.dumps({"xy": wb["xy"], "yaw_deg": wb["yaw_deg"]}))
    assert board_ref.check_program_board(tmp_path)[0]


def test_from_teach_round_trip(built, tmp_path):
    """a synthetic teach run made of the sim program's grasp / lift / above / seated joints with a close and an open event"""
    _, out = built
    P = poses(out)
    items, t = [], 0.0
    def pose(name, src):
        nonlocal t
        t += 10.0
        items.append({"kind": "pose", "name": name, "t_s": t, "joints": P[src]["joints"], "tcp_pose": P[src]["tcp_pose"]})
    def grip(w_, f):
        nonlocal t
        t += 1.0
        items.append({"kind": "gripper", "op": "move", "asked_width_m": w_, "asked_force_n": f, "t_s": t, "measured_width_m": 0.0101,
                      "grip_detected": True})
    pose("start", "start"); grip(0.1, 20.0); pose("sc_grasp", "grasp1"); grip(0.0, 60.0); pose("sc_lift", "lift_up")
    pose("above_b", "lin_pre_insert"); pose("seated", "lin_insert_deep"); grip(0.025, 20.0)
    run = tmp_path / "teach"; run.mkdir()
    (run / "key_poses.json").write_text(json.dumps({"run_id": "t", "items": items}))
    prog = tmp_path / "scportb-from-teach"
    rc = S.main(["from-teach", str(run), "--out", str(prog)])
    assert rc == 0
    b = json.loads((prog / "build.json").read_text())
    assert b["notes"]["grasp"] == "sc_grasp" and b["notes"]["seated"] == "seated" and b["notes"]["above"] == "above_b"
    assert b["events"]["close"][1] == 40.0          # 60 N taught -> clamped to 40 N (KIT-ADR-008 am.11)
    ref = json.loads((prog / "board_ref.json").read_text())
    assert ref["sim_only"] is False and ref["plug"] == "sc"
    T = poses(prog)
    assert np.allclose(T["lin_insert_deep"]["joints"], P["lin_insert_deep"]["joints"])


def test_from_teach_c_and_o_events(built, tmp_path):
    """teach_record.py `c` / `o`: op close / open, asked width None"""
    _, out = built
    P = poses(out)
    it = lambda n, src, t: {"kind": "pose", "name": n, "t_s": t, "joints": P[src]["joints"], "tcp_pose": P[src]["tcp_pose"]}  # noqa: E731
    items = [it("start", "start", 1), it("g", "grasp1", 2), {"kind": "gripper", "op": "close", "asked_width_m": None, "asked_force_n": None, "t_s": 3},
             it("l", "lift_up", 4), it("a", "lin_pre_insert", 5), it("s", "lin_insert_deep", 6),
             {"kind": "gripper", "op": "open", "asked_width_m": None, "asked_force_n": None, "t_s": 7}]
    run = tmp_path / "teach"; run.mkdir()
    (run / "key_poses.json").write_text(json.dumps({"run_id": "t", "items": items}))
    assert S.main(["from-teach", str(run), "--out", str(tmp_path / "p")]) == 0
    ev = json.loads((tmp_path / "p" / "build.json").read_text())["events"]
    assert ev["close"] == [0.0, 40.0] and ev["release"] == [0.025, 20.0]


def test_from_teach_without_close_is_refused(tmp_path):
    run = tmp_path / "teach"; run.mkdir()
    (run / "key_poses.json").write_text(json.dumps({"run_id": "t", "items": [
        {"kind": "pose", "name": "start", "t_s": 1.0, "joints": [0] * 6, "tcp_pose": [0.4, 0, 0.3, 0, 1, 0, 0]}]}))
    with pytest.raises(SystemExit, match="no close event"):
        S.main(["from-teach", str(run), "--out", str(tmp_path / "x")])


# ---------------------------------------------------------------- plug_profile
def test_resolve():
    assert PP.resolve(None, HERE) == "sfp"
    assert PP.resolve("sc", HERE) == "sc"


def test_resolve_contradiction(built):
    _, out = built
    assert PP.resolve(None, out) == "sc"
    with pytest.raises(ValueError):
        PP.resolve("sfp", out)


def test_aliased_frames():
    d = {"frames": {"holder_sfp": {"xyz": [1]}, "holder_sc": {"xyz": [2]}, "port_a": {"xyz": [3]}, "port_b": {"xyz": [4]},
                    "sfp_grip_parked": {"xyz": [5]}, "sc_grip_parked": {"xyz": [6]}}}
    a = PP.aliased(d, "sc")
    assert a["frames"]["holder_sfp"]["xyz"] == [2] and a["frames"]["port_a"]["xyz"] == [4] and a["frames"]["sfp_grip_parked"]["xyz"] == [6]
    assert d["frames"]["port_a"]["xyz"] == [3]       # the source is not changed
    assert PP.aliased(d, "sfp") is d


def test_install_sets_grip_window_and_world_alias():
    import types
    import world as Wm
    fake_rounds = types.SimpleNamespace(GRIP_MIN_M=0.010, GRIP_MAX_M=0.014, GRIP_CLOSE=(0.0, 40.0))
    fake_ins = types.SimpleNamespace(RELEASE=(0.025, 20.0), RELEASED_MIN_M=0.02, CELL_RELEASE=(0.0435, 20.0), CELL_RELEASED_MIN_M=0.038)
    orig = Wm.World.load
    try:
        PP.install("sc", fake_rounds, Wm, fake_ins, sim=True)
        assert (fake_rounds.GRIP_MIN_M, fake_rounds.GRIP_MAX_M) == (0.008, 0.012)
        w = Wm.World.load()
        assert np.allclose(w.T("base", "port_a"), w.T("base", "port_b"))
        assert np.allclose(w.T("base", "holder_sfp"), w.T("base", "holder_sc"))
    finally:
        Wm.World.load = orig
        Wm.World._plug_alias = None


def test_install_cell_numbers_and_sfp_untouched():
    import types
    r = types.SimpleNamespace(GRIP_MIN_M=0.026, GRIP_MAX_M=0.034, GRIP_CLOSE=(0.0, 40.0))
    ins = types.SimpleNamespace(RELEASE=(0.025, 20.0), RELEASED_MIN_M=0.02, CELL_RELEASE=(0.0435, 20.0), CELL_RELEASED_MIN_M=0.038)
    p = PP.install("sfp", r, None, ins, sim=False)          # SFP on the cell: the cell window and release stay (never narrowed to 10-14)
    assert (r.GRIP_MIN_M, r.GRIP_MAX_M) == (0.026, 0.034) and ins.CELL_RELEASE == (0.0435, 20.0) and p["grip_window_m"] == (0.026, 0.034)
    import world as Wm
    orig = Wm.World.load
    try:
        PP.install("sc", r, Wm, ins, sim=False)
        assert (r.GRIP_MIN_M, r.GRIP_MAX_M) == (0.025, 0.031)
        assert ins.CELL_RELEASE == (0.0415, 20.0) and ins.CELL_RELEASED_MIN_M == 0.036 and ins.RELEASE == (0.025, 20.0)
    finally:
        Wm.World.load = orig
        Wm.World._plug_alias = None
