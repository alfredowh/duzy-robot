"""Offline tests of code/vision/adaptive (no robot, no network): ~/venvs/sim/bin/python -m pytest code/vision/adaptive/test_adaptive.py -q

FakeCell (cells.py) moves joints instantly; the fake estimator answers the tool-frame correction from the pose the cell is at to a "true" plug
pose (taught approach1 displaced by TRUE), so the residual loop, the prior and the C1 labels can be checked against a known answer.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import correct  # noqa: E402
import learnlog  # noqa: E402
import rounds as R  # noqa: E402
from cells import FakeCell  # noqa: E402
from checks import NoVLM, OpCheck, combine  # noqa: E402
from prior import Prior, record_failure  # noqa: E402

TAUGHT = C.taught_poses()
A = TAUGHT[C.LOOK]


def fk():
    return correct.default_fk()


# ---------------------------------------------------------------- correct.py
@pytest.mark.parametrize("d", [(1, 0, 0, 0), (0, 2, 0, 0), (0, 0, 3, 0), (0, 0, 0, 3), (3, -2, 1, 2), (-4, 4, -2, -3)])
def test_fk_round_trip_within_0_2_mm(d):
    p = correct.joint_delta_for_tool_delta(A["joints"], *d, tcp_taught=A["tcp_pose"], tcp_current=A["tcp_pose"])
    assert p["ok"], p["reasons"]
    assert p["pred_err_mm"] <= 0.2 and p["pred_err_deg"] <= 0.2
    D = C.inv(fk()(np.array(A["joints"]))) @ fk()(np.array(p["q_target"]))
    got = C.delta_of_T(D)
    for k, v in zip(("dx_mm", "dy_mm", "dz_mm", "dyaw_deg"), d):
        assert abs(got[k] - v) < 0.2
    assert got["tilt_deg"] < 0.2


def test_total_clamp_8_mm_and_yaw():
    p = correct.joint_delta_for_tool_delta(A["joints"], 10, 10, 0, 9, tcp_taught=A["tcp_pose"])
    assert p["clamped"]
    t = math.hypot(p["used"]["dx_mm"], p["used"]["dy_mm"])
    assert t == pytest.approx(8.0, abs=1e-6)
    assert p["used"]["dyaw_deg"] == pytest.approx(correct.MAX_TOTAL_DEG)
    assert p["used"]["dx_mm"] == pytest.approx(p["used"]["dy_mm"])  # direction kept


def test_step_clamp_3_mm_3_deg():
    new, step, hit = correct.step_toward({"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0},
                                         {"dx_mm": 6, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": -5})
    assert hit and step["dx_mm"] == pytest.approx(3.0) and step["dyaw_deg"] == pytest.approx(-3.0)
    assert new["dx_mm"] == pytest.approx(3.0)


def test_guard_reject_outside_box():
    tcp = list(A["tcp_pose"])
    tcp[2] -= 0.040  # a taught pose shifted 40 mm down: the box floor and the 30 mm limit reject it
    p = correct.joint_delta_for_tool_delta(A["joints"], 0, 0, 0, 0, tcp_taught=tcp)
    assert p["ok"] is False and any("workspace box" in r for r in p["reasons"])
    q = correct.joint_delta_for_tool_delta(A["joints"], 0, 0, 0, 0, tcp_taught=A["tcp_pose"], tcp_current=tcp)
    assert q["ok"] is False and any("current pose" in r for r in q["reasons"])


def test_transfer_keeps_rigid_position_and_yaw():
    p = correct.joint_delta_for_tool_delta(A["joints"], 2, 1, 0, 2, tcp_taught=A["tcp_pose"])
    L = correct.base_displacement(A["tcp_pose"], p["target_tcp"])
    for name in (C.PULL, C.LIFT, "grasp1"):
        t = correct.transfer_plan(TAUGHT[name]["joints"], TAUGHT[name]["tcp_pose"], L, 2.0)
        assert t["ok"], (name, t["reasons"])
        want = (L @ np.r_[TAUGHT[name]["tcp_pose"][:3], 1.0])[:3]
        assert np.linalg.norm(np.array(t["target_tcp"][:3]) - want) * 1000 < 0.01
    g = correct.transfer_plan(TAUGHT["grasp1"]["joints"], TAUGHT["grasp1"]["tcp_pose"], L, 2.0)
    assert np.allclose(g["q_target"], p["q_target"], atol=1e-4)  # grasp1 and approach1 are taught 0.01 mm apart


# ---------------------------------------------------------------- prior.py / learnlog.py
def test_prior_update_success_and_failure(tmp_path):
    p = Prior.load(tmp_path / "prior.json")
    assert p.start_correction() == {k: 0.0 for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}
    p.update_success({"dx_mm": 2.0, "dy_mm": -1.0, "dz_mm": 0.0, "dyaw_deg": 1.0})
    p.save()
    q = Prior.load(tmp_path / "prior.json")
    assert q.n == 1 and q.mean["dx_mm"] == 2.0 and q.start_correction()["dx_mm"] == pytest.approx(2.0 * 0.25)
    for _ in range(9):
        q.update_success({"dx_mm": 2.0, "dy_mm": -1.0, "dz_mm": 0.0, "dyaw_deg": 1.0})
    assert q.confidence > 0.75 and q.start_correction()["dx_mm"] == pytest.approx(2.0 * q.confidence)
    before = json.dumps(q.to_dict(), sort_keys=True)
    record_failure(tmp_path / "failures.jsonl", {"round_id": "x", "reason": "test"})
    assert json.dumps(q.to_dict(), sort_keys=True) == before
    assert len((tmp_path / "failures.jsonl").read_text().splitlines()) == 1


def test_c1_label_is_per_look():
    look_tcp = C.pose_from_T(C.T_from_pose(A["tcp_pose"]) @ C.tool_delta_T(1.0, 0, 0, 0))
    succ = C.pose_from_T(C.T_from_pose(A["tcp_pose"]) @ C.tool_delta_T(3.0, 0, 0, 0))
    s = learnlog.look_labels([{"cam2": "a.jpg", "tcp_pose": look_tcp}], succ)
    assert s[0]["label"]["dx_mm"] == pytest.approx(2.0, abs=1e-6)


# ---------------------------------------------------------------- the round with fakes
class FakeEstimator:
    name, ref, goal_path, notes, calibrated = "fake", "taught", "goal.jpg", [], True
    goal = np.zeros((768, 1024, 3), np.uint8)

    def __init__(self, cell, true, noise=0.0, none_first=0):
        self.cell, self.true, self.noise, self.none_first, self.calls = cell, true, noise, none_first, 0

    def estimate(self, img):
        self.calls += 1
        if self.calls <= self.none_first:
            return None
        target = C.pose_from_T(C.T_from_pose(A["tcp_pose"]) @ C.tool_delta_T(**self.true))
        c = C.correction_between(self.cell.state()["tcp_pose"], target)
        return {**{k: c[k] for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}, "conf": 0.9, "info": {"method": "fake"}}


class FakeFrames:
    def __init__(self, cell):
        self.cell, self.tags = cell, []

    def grab(self, tag):
        self.tags.append(tag)
        s = self.cell.state()
        return {"tag": tag, "cam1": None, "cam2": f"{tag}.jpg", "cam2_bgr": np.zeros((4, 4, 3), np.uint8), "tcp_pose": s["tcp_pose"]}


@pytest.fixture(autouse=True)
def _seated(monkeypatch):
    """the fake frames are blank: the release check sees a seated plug unless a test says otherwise"""
    import align
    monkeypatch.setattr(align, "seated_strip", lambda cur, ref=None: {"seated": True, "strip_diff": 0.0})


def make_round(tmp_path, true, prior=None, **kw):
    cell = FakeCell(TAUGHT, fk(), start=C.HOVER, **{k: v for k, v in kw.items() if k in ("close_width", "close_detect")})
    est = FakeEstimator(cell, true, none_first=kw.get("none_first", 0))
    cfg = {"dry_run": False, "set": tmp_path / "set", "ops_path": tmp_path / "ops.jsonl", "aligner": kw.get("aligner")}
    (tmp_path / "set").mkdir(exist_ok=True)
    r = R.Round(cell, FakeFrames(cell), est, NoVLM(), None, prior or Prior.load(tmp_path / "prior.json"), cfg, log=lambda *a: None,
                fk=fk(), taught=TAUGHT, sleep=lambda s: None)
    r.clear = lambda seg: None
    return r, cell, est


def test_full_round_converges_and_logs(tmp_path):
    true = {"dx_mm": 2.5, "dy_mm": -1.5, "dz_mm": 0.0, "dyaw_deg": 1.0}
    r, cell, est = make_round(tmp_path, true)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert 1 <= len(rec["corrections"]) <= 3
    assert R.tnorm(rec["looks"][-1]["residual"]) <= R.CONVERGE_MM
    for k in ("dx_mm", "dy_mm", "dyaw_deg"):
        assert rec["total"][k] == pytest.approx(true[k], abs=0.3)
    checks = [o for o in rec["ops"] if not o["op"].startswith("still_") and o["op"] != "putback_jam"]   # diagnostics are logged apart
    assert [o["op"] for o in checks] == ["before_round", "after_approach", "after_grasp", "after_grasp_pull", "putback_align",
                                         "putback_seat", "putback_release", "after_put_back"]
    assert all(o["decision"] == "proceed" for o in checks)
    assert rec["c1_samples"] and rec["c1_samples"][0]["label"]["dx_mm"] == pytest.approx(true["dx_mm"], abs=0.3)
    assert all(e[0] != "stop" for e in cell.events)
    # moves after the correction never go to the taught approach / grasp joints
    tq = np.array(A["joints"])
    after_grasp = [e for e in cell.events if e[0] == "move_j"][-6:]
    assert all(not np.allclose(e[1], tq, atol=1e-6) for e in after_grasp)
    paths = {"root": tmp_path, "rounds": tmp_path / "rounds.jsonl", "prior": tmp_path / "prior.json", "failures": tmp_path / "failures.jsonl"}
    R.finish_round(rec, r.prior, paths, dry=False)
    line = json.loads((tmp_path / "rounds.jsonl").read_text().splitlines()[0])
    assert line["outcome"] == "success" and "c1_samples" in line and "_grasp_plan" not in line
    p = Prior.load(tmp_path / "prior.json")
    assert p.n == 1 and p.mean["dx_mm"] == pytest.approx(true["dx_mm"], abs=0.3)


def test_prior_shrinks_the_first_residual(tmp_path):
    true = {"dx_mm": 3.0, "dy_mm": 2.0, "dz_mm": 0.0, "dyaw_deg": 0.0}
    paths = {"root": tmp_path, "rounds": tmp_path / "rounds.jsonl", "prior": tmp_path / "prior.json", "failures": tmp_path / "failures.jsonl"}
    first = []
    prior = Prior.load(paths["prior"])
    for k in range(1, 5):
        r, _, _ = make_round(tmp_path, true, prior=prior)
        rec = r.run(k)
        assert rec["outcome"] == "success"
        first.append(R.tnorm(rec["looks"][0]["residual"]))
        R.finish_round(rec, prior, paths, dry=False)
    assert first[-1] < first[0] * 0.6  # start = mean x n / (n + 3): 0.5 of the way after three rounds


def test_guard_reject_stops_the_round(tmp_path):
    true = {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0}
    r, cell, _ = make_round(tmp_path, true)
    orig = r.plan_total

    def bad(total, kind="correction", from_here=True, pose=C.LOOK):
        p = orig(total, kind, from_here, pose)
        if pose == C.LOOK and not from_here:
            tcp = list(p["target_tcp"])
            tcp[2] -= 0.1
            import guard
            p["guard"] = guard.check_target(tcp, A["tcp_pose"], "correction")
            p["ok"], p["reasons"] = False, ["guard: " + x for x in p["guard"].reasons]
        return p
    r.plan_total = bad
    r.dry = True  # do not write to the real reject log
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "plan not OK" in rec["reason"]
    assert ("stop",) not in cell.events  # a check that aborts at standstill sends no STOP
    moves = [e for e in cell.events if e[0] == "move_j"]
    assert len(moves) == 1  # only the hover move; the rejected target was never sent


def test_no_estimate_is_a_soft_fail(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 1, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0}, none_first=99)
    rec = r.run(1)
    assert rec["outcome"] == "soft_fail"
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"])  # back at the hover


def test_not_held_after_close_is_soft_and_failure_logged(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0}, close_width=0.002, close_detect=False)
    rec = r.run(1)
    assert rec["outcome"] == "soft_fail" and "after_grasp" in rec["reason"]
    paths = {"root": tmp_path, "rounds": tmp_path / "rounds.jsonl", "prior": tmp_path / "prior.json", "failures": tmp_path / "failures.jsonl"}
    R.finish_round(rec, r.prior, paths, dry=False)
    assert not (tmp_path / "prior.json").exists()
    assert (tmp_path / "failures.jsonl").read_text().strip()


def test_move_failure_is_hard(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    cell.fail_next_move = True
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and ("stop",) in cell.events


# ---------------------------------------------------------------- put-back alignment (am.9)
class FakeAligner:
    """the holder opening sits at the pull_out pose displaced by OFF; measure() answers the move from where the cell is"""
    available, calibrated, ref2, held = True, True, None, None

    def __init__(self, cell, off):
        self.cell, self.off = cell, off

    def why_unavailable(self):
        return None

    def measure(self, cam2, cam1=None):
        P = TAUGHT[C.PULL]
        target = C.pose_from_T(C.T_from_pose(P["tcp_pose"]) @ C.tool_delta_T(**self.off))
        c = C.correction_between(self.cell.state()["tcp_pose"], target)
        mv = {k: c[k] for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}
        mv["dz_mm"] = 0.0
        e = math.hypot(mv["dx_mm"], mv["dy_mm"])
        return {"ok": True, "move": mv, "err_mm": e, "err_deg": abs(mv["dyaw_deg"]), "aligned": e <= 0.5 and abs(mv["dyaw_deg"]) <= 2,
                "d_scene_px": [0, 0], "d_plug_px": [0, 0], "plug_ncc": 0.95}


def test_put_back_aligns_before_the_push(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.aligner = FakeAligner(cell, {"dx_mm": 1.5, "dy_mm": -1.0, "dz_mm": 0.0, "dyaw_deg": 0.0})
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    al = rec["putback"]["align"]
    assert len(al) >= 2 and al[-1]["aligned"] and al[-1]["err_mm"] <= 0.5
    seat = np.array(rec["putback"]["seat_target_tcp"][:3])
    want = C.T_from_pose(TAUGHT["grasp1"]["tcp_pose"])[:3, 3]
    assert 1.0 < np.linalg.norm(seat - want) * 1000 < 2.5  # the seat moved with the alignment


def test_put_back_regrasp_when_plug_hangs(tmp_path, monkeypatch):
    import align
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    fa = FakeAligner(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    fa.ref2 = np.zeros((4, 4, 3), np.uint8)
    r.aligner = fa
    seq = iter([False, True])  # first release: not seated (plug came out with the gripper); after the re-grasp: seated
    monkeypatch.setattr(align, "seated_strip", lambda cur, ref=None: {"seated": next(seq, True), "strip_diff": 0.0})
    monkeypatch.setattr(align, "seat_check", lambda tcp, seat, cam2=None, ref=None: {"ok": True, "tcp_dev_mm": 0.0})
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    rel = [o for o in rec["ops"] if o["op"] == "putback_release"]
    assert [o["decision"] for o in rel] == ["retry", "proceed"]
    closes = [e for e in cell.events if e[0] == "gripper_move" and e[1] < 0.05]
    assert len(closes) == 2  # the grasp and the re-grasp


def test_seat_fail_twice_is_hard_and_gripper_stays_closed(tmp_path, monkeypatch):
    import align
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.aligner = FakeAligner(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    monkeypatch.setattr(align, "seat_check", lambda tcp, seat, cam2=None, ref=None: {"ok": False, "tcp_dev_mm": 1.2})
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "seat check" in rec["reason"]
    assert cell.width < 0.05  # never opened on an unseated plug


# ---------------------------------------------------------------- checks.py
def test_combine_takes_the_stricter():
    assert combine("proceed", {"decision": "retry"}) == "retry"
    assert combine("abort", {"decision": "proceed"}) == "abort"
    assert combine("proceed", None) == "proceed"
    assert combine("proceed", {"decision": None}) == "proceed"


def test_opcheck_cli_mapping(tmp_path):
    seen = {}

    class P:
        returncode, stdout, stderr = 10, 'x\n{"op": "after_approach", "decision": "retry"}\n', ""

    def run(argv, **kw):
        seen["argv"] = argv
        return P()
    script = tmp_path / "op_check.py"
    script.write_text("")
    oc = OpCheck(tmp_path, script=script, run=run)
    a = oc.check("after_approach", 2, 1, cam2="c.jpg", goal="g.jpg")
    assert a["decision"] == "retry" and a["source"] == "op_check"
    assert seen["argv"][2:4] == ["after_approach", "--set"] and "--cam2" in seen["argv"] and "--goal" in seen["argv"]
    P.returncode, P.stdout = 2, "usage"
    assert oc.check("after_put_back", 1, cam1="a.jpg")["decision"] is None


def test_dry_run_writes_nothing_and_prints_plans(tmp_path, capsys, monkeypatch):
    # hermetic: local-only/ (jacobians, adaptive state, prior) is a tmp dir, never the main checkout's; a MEASURED pull_out Jacobian is
    # there, so the put-back aligner is calibrated and the dry-run (no stream frames) must still skip the alignment, not abort
    lo = tmp_path / "local-only"
    jdir = lo / "vision" / "jacobians"
    jdir.mkdir(parents=True)
    (jdir / "pull_out.json").write_text(json.dumps({"pose": "pull_out", "J": [[3.0, 0.0], [0.0, 3.0]],
                                                    "Jinv": [[1 / 3, 0.0], [0.0, 1 / 3]], "cond": 1.0}))
    monkeypatch.setenv("VISION_LOCAL_ONLY", str(lo))
    monkeypatch.delenv("VISION_BACKEND", raising=False)
    rc = R.main(["1", "--dry-run", "--no-vlm", "--no-op-check", "--set", str(tmp_path / "set")])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "plan approach1 + prior" in out and "guard OK" in out and "FK pred err" in out
    assert "alignment unavailable in dry-run" in (tmp_path / "set" / "adaptive_ops.jsonl").read_text()
    assert sorted(p.name for p in jdir.iterdir()) == ["pull_out.json"]  # nothing measured or saved
    assert not (lo / "vision" / "adaptive").exists()  # no learning state written


def test_check_abort_sends_no_stop(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    states = iter([{"state": "FULL"}, {"state": "EMPTY"}])  # start OK, after_put_back aborts at the hover
    r.numeric_holder = lambda f: next(states)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "after_put_back" in rec["reason"]
    assert ("stop",) not in cell.events and cell.mode == "ready"


def _at_lift_up_holding(cell, total):
    g = correct.joint_delta_for_tool_delta(A["joints"], **{k[:-3] if k != "dyaw_deg" else "dyaw": v for k, v in
                                                          {"dx_mm": total["dx_mm"], "dy_mm": total["dy_mm"], "dz_mm": total["dz_mm"],
                                                           "dyaw_deg": total["dyaw_deg"]}.items()}, tcp_taught=A["tcp_pose"])
    L = correct.base_displacement(A["tcp_pose"], g["target_tcp"])
    lift = correct.transfer_plan(TAUGHT[C.LIFT]["joints"], TAUGHT[C.LIFT]["tcp_pose"], L, total["dyaw_deg"])
    cell.q = np.array(lift["q_target"])
    cell.width, cell.detect, cell.mode = 0.0122, True, "disabled"


def test_resume_putback_recovers_and_puts_back(tmp_path):
    total = {"dx_mm": 0.4, "dy_mm": -0.9, "dz_mm": 0.0, "dyaw_deg": 0.2}
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.aligner = FakeAligner(cell, {"dx_mm": 0.3, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0})
    _at_lift_up_holding(cell, total)
    rec = r.resume_putback(1, total, "test")
    assert rec["outcome"] == "success", rec["reason"]
    assert ("recover",) in cell.events and ("enable", True) in cell.events
    assert [o["op"] for o in rec["ops"]][:2] == ["resume_holding", "putback_align"]
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"]) and cell.width >= 0.05
    assert rec["total"]["dx_mm"] == pytest.approx(0.4, abs=0.05)


def test_resume_refuses_without_plug(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    _at_lift_up_holding(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    cell.width, cell.detect = 0.0, False
    rec = r.resume_putback(1, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0}, "test")
    assert rec["outcome"] == "hard_fail" and "REFUSED" in rec["reason"]
    assert not [e for e in cell.events if e[0] == "move_j"]


# ---------------------------------------------------------------- KIT-ADR-008 am.13: --to-port (carry to Port A pre-insert and back)
class Cam1Frames(FakeFrames):
    def grab(self, tag):
        f = super().grab(tag)
        f["cam1"] = f"{tag}_cam1.jpg"
        return f


def make_port_round(tmp_path, cell=None):
    r, cell0, est = make_round(tmp_path, {"dx_mm": 0.5, "dy_mm": -0.3, "dz_mm": 0, "dyaw_deg": 0.2})
    if cell is not None:
        r.cell, est.cell = cell, cell
    r.frames = Cam1Frames(r.cell)
    r.cfg["to_port"] = True
    return r, r.cell


def test_to_port_plans_every_segment_and_returns_holding(tmp_path):
    r, cell = make_port_round(tmp_path)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    tp = rec["to_port"]
    assert [s["to"] for s in tp["plan_out"]] == ["side_w0a_wrist_trade", "side_w0b_wrist_trade", "side_w0c_wrist_trade", "side_w1_retreat", "side_w1a_reorient", "side_w1b_reorient", "side_w2_reorient",
                                                 "side_v_above_pre_insert", "lin_pre_insert"]
    assert [s["to"] for s in tp["plan_back"]] == ["side_v_above_pre_insert", "side_w2_reorient", "side_w1b_reorient", "side_w1a_reorient", "side_w1_retreat",
                                                  "side_w0c_wrist_trade", "side_w0b_wrist_trade", "side_w0a_wrist_trade",
                                                  "lift_up_corrected", C.HOVER]
    assert all(s["guard_ok"] and s["swept_ok"] and s["cable_ok"] for s in tp["plan_out"] + tp["plan_back"])
    assert max(s["dq_max_deg"] for s in tp["plan_out"] + tp["plan_back"]) <= 90       # KIT-ADR-004 am.7: no big wrist spin with the plug
    assert [s["speed"] for s in tp["plan_out"]] == [0.15] * 8 + [0.05]
    assert tp["plan_back"][0]["speed"] == 0.05 and all(s["speed"] <= 0.15 for s in tp["plan_back"])
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"]) and R.grip_ok(cell.gripper_state())   # held at the hover
    assert tp["pre_insert"]["grip_ok"] and tp["pre_insert"]["tcp_dev_mm"] < 0.01 and not tp["pre_insert"]["stills_missing"]
    ops = [o["op"] for o in rec["ops"]]
    assert "at_pre_insert" in ops and not any(o.startswith("putback") for o in ops)
    closes = [i for i, e in enumerate(cell.events) if e[0] == "gripper_move" and e[1] < 0.05]
    assert len(closes) == 1 and not [e for e in cell.events[closes[0] + 1:] if e[0] == "gripper_move"]   # never opened after the grasp
    pre = [e for e in cell.events if e[0] == "move_j" and np.allclose(e[1], TAUGHT["lin_pre_insert"]["joints"])]
    assert len(pre) == 1 and pre[0][2] == 0.05                                                          # stop there, no insert pose
    for name in ("lin_at_port2", "insert", "lin_insert_final"):
        assert not [e for e in cell.events if e[0] == "move_j" and np.allclose(e[1], TAUGHT[name]["joints"])]


def test_to_port_guard_reject_sends_no_carry_motion(tmp_path, monkeypatch):
    import guard
    orig = guard.check_target

    def reject_pre_insert(target, nominal, kind, *a, **k):
        res = orig(target, nominal, kind, *a, **k)
        if nominal is None and kind == "look" and target[2] < 0.25 and target[1] < 0.06:   # lin_pre_insert (z 217, y 37 mm) only
            return guard.GuardResult(False, ["test reject"], {})
        return res
    monkeypatch.setattr(guard, "check_target", reject_pre_insert)
    r, cell = make_port_round(tmp_path)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "plan rejected at -> lin_pre_insert" in rec["reason"]
    last = [e for e in cell.events if e[0] == "move_j"][-1]
    lift = r.plan_transfer(C.LIFT, rec["_grasp_plan"] if "_grasp_plan" in rec else r.rec["_grasp_plan"])
    assert np.allclose(last[1], lift["q_target"])          # nothing sent after lift_up
    assert ("stop",) not in cell.events


def test_to_port_swept_reject_sends_no_carry_motion(tmp_path, monkeypatch):
    import recover_plug as RP
    orig = RP.swept_ok
    calls = []

    def sw(fk_, A_, q0, q1, z_min, **k):
        calls.append(1)
        ok, d = orig(fk_, A_, q0, q1, z_min, **k)
        return (False, {**d, "bad": [[0.5, [0, 0, 0]]]}) if len(calls) == 2 else (ok, d)
    monkeypatch.setattr(RP, "swept_ok", sw)
    r, cell = make_port_round(tmp_path)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "plan rejected at -> side_w0b_wrist_trade" in rec["reason"]
    assert not [e for e in cell.events if e[0] == "move_j" and np.allclose(e[1], r.side_path()[0][1])]


def test_to_port_cable_wind_reject_sends_no_carry_motion(tmp_path, monkeypatch):
    """KIT-ADR-004 am.7: a carried segment that turns a joint by more than 120 deg (the old one-segment reorient, J6 +218.8 deg) is
    refused at planning time; 119 deg passes"""
    r, cell = make_port_round(tmp_path)
    path = r.side_path()
    q0 = list(path[0][1])
    ok = [(path[0][0], q0, None), ("j6_119", q0[:5] + [q0[5] + math.radians(119)], None)]
    segs = r.plan_segments(q0, r.T[C.LIFT]["tcp_pose"], ok, [0.15, 0.15])
    assert segs[1]["cable_ok"] and segs[1]["dq_max_joint"] == 6 and abs(segs[1]["dq_max_deg"] - 119) < 0.1
    bad = [(path[0][0], q0, None), ("j6_121", q0[:5] + [q0[5] + math.radians(121)], None)]
    with pytest.raises(R.HardFail, match=r"plan rejected at -> j6_121: .*cable wind: J6 turns 121.0 deg"):
        r.plan_segments(q0, r.T[C.LIFT]["tcp_pose"], bad, [0.15, 0.15])
    monkeypatch.setattr(R, "CABLE_WIND_MAX_DEG", 60.0)                # the first carried segment turns J4 / J6 by 64 deg
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "cable wind" in rec["reason"]
    assert not [e for e in cell.events if e[0] == "move_j" and np.allclose(e[1], path[0][1])]   # no carry motion sent


class DropCell(FakeCell):
    """a move to the via `drop_at` runs until stopped (or 3 s) and the plug falls out of the gripper as it starts"""

    def __init__(self, *a, drop_at=None, **k):
        super().__init__(*a, **k)
        import threading
        self.drop_at, self.stopped = drop_at, threading.Event()

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        if self.drop_at is not None and np.allclose(joints, self.drop_at):
            self.events.append(("move_j", [float(v) for v in joints], speed))
            self.width, self.detect = 0.0, False
            self.stopped.wait(3.0)
            return "stopped"
        return super().move_j(joints, speed, acceleration)

    def stop(self):
        self.stopped.set()
        return super().stop()


def test_to_port_grip_loss_mid_carry_stops_where_it_stands(tmp_path):
    import time as _t
    r, _ = make_port_round(tmp_path)
    w2 = r.side_path()[1][1]
    cell = DropCell(TAUGHT, fk(), start=C.HOVER, drop_at=w2)
    r, cell = make_port_round(tmp_path, cell)
    r.sleep = _t.sleep            # real polling: the watch runs every 0.5 s during the move
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "grip lost" in rec["reason"]
    assert ("stop",) in cell.events and cell.stopped.is_set()
    moves = [e for e in cell.events if e[0] == "move_j"]
    assert np.allclose(moves[-1][1], w2)                          # no motion after the stop
    assert [o["decision"] for o in rec["ops"] if o["op"] == "carry_grip"] == ["abort"]
    assert not [e for e in cell.events if e[0] == "gripper_move" and e[1] >= 0.05][1:]   # only the opening before the approach


def test_cli_dry_run_to_port(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("VISION_LOCAL_ONLY", str(tmp_path / "local-only"))
    monkeypatch.delenv("VISION_BACKEND", raising=False)
    rc = R.main(["1", "--dry-run", "--no-vlm", "--no-op-check", "--to-port", "--set", str(tmp_path / "set")])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "plan segment -> lin_pre_insert" in out and "to-port done" in out and "(to-port: plug held at the hover)" in out
    assert R.main(["1", "--dry-run", "--to-port", "--resume", "putback"]) == 2


class FlakyGripCell(FakeCell):
    """gripper_state raises once, on its n-th call"""

    def __init__(self, *a, fail_on=None, **k):
        super().__init__(*a, **k)
        self.n, self.fail_on = 0, fail_on

    def gripper_state(self):
        self.n += 1
        if self.n == self.fail_on:
            raise TimeoutError("flaky read")
        return super().gripper_state()


def test_to_port_one_flaky_grip_read_does_not_stop(tmp_path):
    cell = FlakyGripCell(TAUGHT, fk(), start=C.HOVER, fail_on=None)
    r, cell = make_port_round(tmp_path, cell)
    orig = r.carry

    def carry(segs, tag):
        if tag == "to-port":
            cell.fail_on = cell.n + 2   # the end-of-move read of the second carried segment
        return orig(segs, tag)
    r.carry = carry
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert cell.fail_on is not None and cell.n > cell.fail_on   # the flaky read happened
    assert ("stop",) not in cell.events and np.allclose(cell.q, TAUGHT[C.HOVER]["joints"])


# ---------------------------------------------------------------- put-back root cause action 1: stills, fail-closed release, alignment, retreat
class StillFrames(FakeFrames):
    """cam1 + cam2 for every grab; drop: {tag prefix: number of grabs that come back without cam2}; cam2: {tag prefix: image}"""

    def __init__(self, cell, drop=None, cam2=None):
        super().__init__(cell)
        self.drop, self.cam2 = dict(drop or {}), dict(cam2 or {})

    def grab(self, tag):
        f = super().grab(tag)
        f["cam1"] = f"{tag}_cam1.jpg"
        for pre, img in self.cam2.items():
            if tag.startswith(pre):
                f["cam2_bgr"] = img
        for pre, n in self.drop.items():
            if tag.startswith(pre) and n > 0:
                self.drop[pre] = n - 1
                f["cam2"], f["cam2_bgr"] = None, None
        return f


def make_pb_round(tmp_path, **kw):
    r, cell, est = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0}, **kw)
    r.frames = StillFrames(cell)
    r.aligner = FakeAligner(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    recovered = []
    r.run_recovery = lambda: recovered.append(1) or {"outcome": "aborted", "reason": "test stub"}
    return r, cell, recovered


def test_stills_s1_to_s6_are_captured_with_sensors(tmp_path):
    r, cell, _ = make_pb_round(tmp_path)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    got = [(s["still"], s["label"]) for s in rec["stills"]]
    assert got == [("S1", "approach1_closed"), ("S2", "pull_out"), ("S2", "lift_up"), ("S3", "seat_closed_t1"), ("S4", "seat_open"),
                   ("S5", "seat_open_3s"), ("S6", "after_leave")]
    assert all(s["ok"] and s["grabs"] == 1 and "width_mm" in s["sensors"] for s in rec["stills"])
    assert rec["stills"][0]["sensors"]["width_mm"] == pytest.approx(12.0) and rec["stills"][4]["sensors"]["width_mm"] == pytest.approx(100.0)
    assert "r1_S3_seat_closed_t1" in r.frames.tags and "r1_S6_after_leave" in r.frames.tags
    lines = [json.loads(x) for x in (tmp_path / "ops.jsonl").read_text().splitlines()]
    assert [x["op"] for x in lines if x["op"].startswith("still_")] == ["still_S1", "still_S2", "still_S2", "still_S3", "still_S4",
                                                                       "still_S5", "still_S6"]


def test_a_missing_frame_triggers_a_regrab(tmp_path):
    r, cell, _ = make_pb_round(tmp_path)
    r.frames.drop = {"r1_S3_": 1, "r1_S4_": 3}   # S3: one frame missing then fine; S4: missing on all three grabs
    rec = r.run(1)
    s3 = [s for s in rec["stills"] if s["still"] == "S3"][0]
    s4 = [s for s in rec["stills"] if s["still"] == "S4"][0]
    assert s3["grabs"] == 2 and s3["ok"] and s3["tags"] == ["r1_S3_seat_closed_t1", "r1_S3_seat_closed_t1_g2"]
    assert s4["grabs"] == R.MAX_STILL_GRABS and not s4["ok"] and s4["missing"] == ["cam2"]
    dec = [(o["op"], o["decision"]) for o in rec["ops"] if o["op"] == "still_S4"]
    assert dec == [("still_S4", "retry"), ("still_S4", "retry"), ("still_S4", "missing")]


def test_release_without_any_estimate_is_never_proceed(tmp_path, monkeypatch):
    import align
    monkeypatch.setattr(align, "seated_strip", lambda cur, ref=None: {"seated": None, "error": "no reference"})
    r, cell, recovered = make_pb_round(tmp_path)
    r.frames.drop = {"r1_S6_": 99}
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "fail-closed" in rec["reason"]
    rel = [o["decision"] for o in rec["ops"] if o["op"] == "putback_release"]
    assert rel == ["retry", "retry", "abort"] and "proceed" not in rel
    assert [s["grabs"] for s in rec["stills"] if s["still"] == "S6"] == [R.MAX_STILL_GRABS]
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"]) and cell.width >= 0.05   # never stuck: back at the hover, gripper open
    assert recovered == [1]


def test_release_with_cam1_only_decides(tmp_path, monkeypatch):
    import align
    monkeypatch.setattr(align, "seated_strip", lambda cur, ref=None: {"seated": None})
    monkeypatch.setattr(align, "holder_numeric", lambda img: {"state": "FULL"})
    import cv2
    monkeypatch.setattr(cv2, "imread", lambda p, *a: np.zeros((4, 4, 3), np.uint8))
    r, cell, _ = make_pb_round(tmp_path)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert [o["decision"] for o in rec["ops"] if o["op"] == "putback_release"] == ["proceed"]


class ScriptAligner(FakeAligner):
    """measure() answers the scripted errors (mm along tool x), each with the move that 'should' fix it"""

    def __init__(self, cell, errs):
        super().__init__(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
        self.errs = list(errs)

    def measure(self, cam2, cam1=None):
        e = self.errs.pop(0)
        return {"ok": True, "move": {"dx_mm": e, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0}, "err_mm": e, "err_deg": 0.0,
                "aligned": e <= 0.5, "d_scene_px": [0, 0], "d_plug_px": [0, 0], "plug_ncc": 1.0}


def test_alignment_keeps_the_best_pose_and_stops_on_no_improvement(tmp_path):
    r, cell, _ = make_pb_round(tmp_path)
    r.aligner = ScriptAligner(cell, [1.0, 0.6, 0.9, 0.1])
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    al = rec["putback"]["align"]
    assert len(al) == 3                                        # stopped after look 2 (0.6 -> 0.9), the 0.1 was never asked
    best_total = al[1]["total"]
    assert rec["putback"]["above_total"]["dx_mm"] == pytest.approx(best_total["dx_mm"], abs=0.01)   # the best, not the last
    assert al[2]["total"]["dx_mm"] != pytest.approx(best_total["dx_mm"], abs=0.01)
    op = [o for o in rec["ops"] if o["op"] == "putback_align"][-1]
    assert op["decision"] == "proceed" and op["evidence"]["best_i"] == 1 and "did not reduce" in op["evidence"]["stopped"]
    assert any(m["label"].startswith("put back: back to the best align pose") for m in rec["moves"])


def test_alignment_accepts_under_half_a_millimetre_at_once(tmp_path):
    r, cell, _ = make_pb_round(tmp_path)
    r.aligner = ScriptAligner(cell, [0.4])
    rec = r.run(1)
    assert len(rec["putback"]["align"]) == 1 and not any("align step" in m["label"] for m in rec["moves"])


def test_alignment_best_still_too_far_is_a_hard_fail_holding(tmp_path):
    r, cell, recovered = make_pb_round(tmp_path)
    r.aligner = ScriptAligner(cell, [2.6, 2.4, 2.5])
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "best 2.40 mm" in rec["reason"]
    assert R.grip_ok(cell.gripper_state()) and recovered == [] and "retreat" not in rec   # held: the old path


def test_no_align_seats_at_the_grasp_total(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 1.2, "dy_mm": -0.8, "dz_mm": 0, "dyaw_deg": 0.5})
    r.frames = StillFrames(cell)
    r.aligner = ScriptAligner(cell, [])                       # would raise if it were asked
    r.cfg["no_align"] = True
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert rec["putback"]["align"] == [] and rec["putback"]["no_align"]
    want = r.plan_transfer("grasp1", rec["_grasp_plan"])["target_tcp"]
    assert np.allclose(rec["putback"]["seat_target_tcp"][:3], want[:3], atol=1e-9)
    op = [o for o in rec["ops"] if o["op"] == "putback_align"][0]
    assert "--no-align" in op["evidence"]["SKIPPED"] and "NOT measured" in op["evidence"]["plug_offset"]


def _texture(seed=1):
    rng = np.random.default_rng(seed)
    import cv2
    img = (rng.random((96, 128)) * 255).astype(np.uint8)
    img = cv2.resize(cv2.GaussianBlur(img, (3, 3), 0), (1024, 768), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


JAC_A1 = {"J": [[0.967, -0.009], [0.028, 1.611]], "Jinv": [[1.0334, 0.0059], [-0.0177, 0.6205]], "pixel_frame": [960, 720]}


def test_held_plug_shift_subpixel_and_mm():
    import align
    ref = _texture()
    cur = np.roll(ref, 4, axis=1)                             # the plug image moved 4 px to the right (1024x768)
    r = align.held_plug_shift(cur, ref, JAC_A1)
    assert r["dx_px"] == pytest.approx(4.0, abs=0.2) and abs(r["dy_px"]) < 0.2
    want = -np.asarray(JAC_A1["Jinv"]) @ np.array([4.0 * 960 / 1024, 0.0])
    assert r["dx_mm"] == pytest.approx(want[0], abs=0.25) and r["dy_mm"] == pytest.approx(want[1], abs=0.25)
    assert "mm_note" in align.held_plug_shift(cur, ref, None) and "dx_mm" not in align.held_plug_shift(cur, ref, None)


def test_s1_is_the_held_plug_reference_at_the_seat(tmp_path):
    ref = _texture(3)
    r, cell, _ = make_pb_round(tmp_path)
    r.frames.cam2 = {"r1_S1_": ref, "r1_S3_": np.roll(ref, 3, axis=1)}
    r.cfg["jac_approach1"] = JAC_A1
    rec = r.run(1)
    hp = rec["putback"]["seat"][0]["held_plug_vs_S1"]
    assert hp["measured"] and hp["ref"] == "S1" and hp["dx_px"] == pytest.approx(3.0, abs=0.2) and "dx_mm" in hp
    assert rec["held_plug"]["S2_lift_up"]["measured"]           # S2 compared against the same S1 frame


class CurrentCell(FakeCell):
    """state() carries currents and target_position; spike raises J2 / J3 current (a push against a jam)"""
    spike = False

    def state(self):
        s = super().state()
        s["current"] = [1.0, 3.0 if self.spike else 1.0, 3.0 if self.spike else 1.0, 0.5, 0.5, 0.2]
        s["target_position"] = list(s["position"])
        return s


def test_seat_jam_indication_from_currents(tmp_path):
    cell = CurrentCell(TAUGHT, fk(), start=C.HOVER)
    r, _, _ = make_pb_round(tmp_path)
    r.cell, r.est.cell, r.frames.cell = cell, cell, cell
    r.aligner = FakeAligner(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    orig = r.move

    def move(label, *a, **k):
        cell.spike = label.startswith("put back: push")
        return orig(label, *a, **k)
    r.move = move
    rec = r.run(1)
    jam = rec["putback"]["seat"][0]["jam"]
    assert jam["jam"] is True and any("S3 standstill vs S1" in x for x in jam["reasons"])
    assert rec["putback"]["seat"][0]["ok"]                     # advisory: the TCP check still decides
    assert [o["decision"] for o in rec["ops"] if o["op"] == "putback_jam"] == ["jam"]
    assert rec["baseline"]["standstill"]["current"][1] == 1.0


class RegraspFailCell(FakeCell):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.closes = 0

    def gripper_move(self, width, force):
        if width < 0.05:
            self.closes += 1
            if self.closes == 2:                              # the re-grasp closes on nothing
                self.events.append(("gripper_move", width, force))
                self.width, self.detect = 0.002, False
                return {"ok": True}
        return super().gripper_move(width, force)


def test_hard_fail_at_the_seat_with_the_gripper_open_leaves_to_the_hover(tmp_path, monkeypatch):
    import align
    seq = iter([False])                                       # the first release: hanging -> re-grasp
    monkeypatch.setattr(align, "seated_strip", lambda cur, ref=None: {"seated": next(seq, True), "strip_diff": 0.0})
    cell = RegraspFailCell(TAUGHT, fk(), start=C.HOVER)
    r, _, recovered = make_pb_round(tmp_path)
    r.cell, r.est.cell, r.frames.cell = cell, cell, cell
    r.aligner = FakeAligner(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "re-grasp: not holding" in rec["reason"]
    assert rec["retreat"]["from"] == "seat" and rec["retreat"]["result"] == "at the hover"
    labels = [m["label"] for m in rec["moves"]]
    i = labels.index("retreat: slow leave along the plug axis to above the holder")
    assert labels[i + 1] == "retreat: hover" and np.allclose(cell.q, TAUGHT[C.HOVER]["joints"])
    assert rec["moves"][i]["speed"] == R.SPEED["leave"]
    fail = max(j for j, e in enumerate(cell.events) if e[0] == "gripper_move" and e[1] < 0.05)
    assert cell.events[fail + 1][0] == "gripper_move" and cell.events[fail + 1][1] >= 0.05   # opened before the leave
    assert recovered == [1] and ("stop",) not in cell.events


def test_retreat_hover_is_path_checked(tmp_path, monkeypatch):
    import recover_plug as RP
    monkeypatch.setattr(RP, "swept_ok", lambda *a, **k: (False, {"z_min_mm": -50.0, "bad": [[0.5, [0, 0, -50]]]}))
    r, cell, _ = make_pb_round(tmp_path)
    r.k = 1
    r.new_rec(1)
    r.pb_at = "above"
    cell.q = np.array(TAUGHT[C.PULL]["joints"])
    rt = r.retreat_after_putback()
    assert "no safe path" in rt["result"] and not [e for e in cell.events if e[0] == "move_j"]


def test_soft_fail_hover_uses_the_path_check(tmp_path, monkeypatch):
    import recover_plug as RP
    calls = []
    real = RP.safe_move_to
    monkeypatch.setattr(RP, "safe_move_to", lambda *a, **k: calls.append(a[6]) or real(*a, **k))
    r, cell, _ = make_round(tmp_path, {"dx_mm": 1, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0}, none_first=99)
    rec = r.run(1)
    assert rec["outcome"] == "soft_fail" and calls == ["hover (soft fail)"]


def test_diagnose_does_not_touch_the_prior(tmp_path):
    rec = {"round_id": "x/r1", "round": 1, "outcome": "success", "total": {"dx_mm": 1.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0},
           "diagnose": True}
    prior = Prior.load(tmp_path / "prior.json")
    paths = {"root": tmp_path, "rounds": tmp_path / "rounds.jsonl", "prior": tmp_path / "prior.json", "failures": tmp_path / "failures.jsonl"}
    R.finish_round(rec, prior, paths, dry=False, learn=False)
    assert prior.n == 0 and not (tmp_path / "prior.json").exists()
    assert json.loads((tmp_path / "rounds.jsonl").read_text())["diagnose"] is True


def test_cli_dry_run_diagnose(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("VISION_LOCAL_ONLY", str(tmp_path / "local-only"))
    monkeypatch.delenv("VISION_BACKEND", raising=False)
    rc = R.main(["3", "--dry-run", "--no-vlm", "--no-op-check", "--diagnose", "--set", str(tmp_path / "set")])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "--diagnose: one round" in out and "DIAGNOSE" in out and "NOT update the prior" in out
    ops = [json.loads(x) for x in (tmp_path / "set" / "adaptive_ops.jsonl").read_text().splitlines()]
    assert sorted({o["op"] for o in ops if o["op"].startswith("still_")}) == [f"still_S{i}" for i in range(1, 7)]
    assert "--no-align" in [o for o in ops if o["op"] == "putback_align"][0]["evidence"]["SKIPPED"]
    assert "DRY-RUN" in [o for o in ops if o["op"] == "putback_release"][0]["evidence"]
    assert R.main(["1", "--dry-run", "--diagnose", "--to-port"]) == 2


class EffortCell(FakeCell):
    """the cell_api state() shape: effort (Nm) and wrench, no current / target_position; push raises the TCP force"""
    push = False

    def state(self):
        s = super().state()
        s["effort"] = [0.0, 20.0, 8.0, 1.0, 0.5, 0.1]
        s["wrench"] = [0.0, 0.0, 12.0 if self.push else 2.0, 0.0, 0.0, 0.0]
        return s


def test_seat_jam_indication_from_cell_api_effort_and_wrench(tmp_path):
    cell = EffortCell(TAUGHT, fk(), start=C.HOVER)
    r, _, _ = make_pb_round(tmp_path)
    r.cell, r.est.cell, r.frames.cell = cell, cell, cell
    r.aligner = FakeAligner(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    orig = r.move

    def move(label, *a, **k):
        cell.push = label.startswith("put back: push")
        return orig(label, *a, **k)
    r.move = move
    rec = r.run(1)
    jam = rec["putback"]["seat"][0]["jam"]
    assert jam["jam"] is True and any("TCP force differs by 10.0 N" in x for x in jam["reasons"])
    assert jam["baseline"]["load"] == "effort" and "tracking: not available (no target_position)" in jam["notes"]
    assert rec["stills"][0]["sensors"]["wrench"][2] == 2.0
