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
    cfg = {"dry_run": False, "set": tmp_path / "set", "ops_path": tmp_path / "ops.jsonl", "aligner": kw.get("aligner"),
           "jacobian_root": tmp_path / "jacobians", "holder_local": False}   # the scene-loop tests; holder-local has its own tests
    (tmp_path / "set").mkdir(exist_ok=True)
    r = R.Round(cell, FakeFrames(cell), est, NoVLM(), None, prior or Prior.load(tmp_path / "prior.json"), cfg, log=lambda *a: None,
                fk=fk(), taught=TAUGHT, sleep=lambda s: None)
    r.clear = lambda seg, pose=None: None
    return r, cell, est


def test_full_round_converges_and_logs(tmp_path):
    true = {"dx_mm": 2.5, "dy_mm": -1.5, "dz_mm": 0.0, "dyaw_deg": 1.0}
    r, cell, est = make_round(tmp_path, true)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert 1 <= len(rec["corrections"]) <= 3
    assert R.tnorm(rec["looks"][-1]["residual"]) <= R.CONVERGE_MM
    assert rec["yaw_correction"]["on"] is False   # no measured 3x3 for the fake estimator: translation only
    for k in ("dx_mm", "dy_mm"):
        assert rec["total"][k] == pytest.approx(true[k], abs=0.3)
    checks = [o for o in rec["ops"] if not o["op"].startswith("still_") and o["op"] != "putback_jam"]   # diagnostics are logged apart
    assert [o["op"] for o in checks] == ["before_round", "after_approach", "after_grasp", "after_grasp_pull", "putback_align",
                                         "putback_contact", "putback_seat", "putback_release", "after_put_back"]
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
    rc = R.main(["1", "--dry-run", "--no-vlm", "--no-op-check", "--align", "--set", str(tmp_path / "set")])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "plan approach1 + prior" in out and "guard OK" in out and "FK pred err" in out
    assert "alignment unavailable in dry-run" in (tmp_path / "set" / "adaptive_ops.jsonl").read_text()
    assert sorted(p.name for p in jdir.iterdir()) == ["pull_out.json"]  # nothing measured or saved
    assert not (lo / "vision" / "adaptive").exists()  # no learning state written


def test_check_abort_sends_no_stop(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    states = iter([{"state": "FULL"}, {"state": "EMPTY"}])  # start OK, after_put_back aborts at the hover
    r.numeric_holder = lambda f, regrab_tag=None: next(states)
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


def test_held_plug_lateral_and_axial_slip_in_plug_scale():
    """KIT-ADR-008 am.15: lateral (template of the plug core, NCC >= 0.85) and axial slip (1-D profile) in the plug's own mm scale (cam2
    calibration at the TCP), not the scene Jacobian"""
    import align
    lat, ax, _ = align.plug_scales()
    ref = _texture()
    r = align.held_plug_shift(np.roll(ref, 4, axis=1), ref, JAC_A1)          # 4 px right = tool -x
    assert r["lateral"]["status"] == "measured" and r["dx_px"] == pytest.approx(4.0, abs=0.2)
    assert r["dx_mm"] == pytest.approx(-4.0 / lat, abs=0.1) and abs(r["slip_mm"]) < 0.2 and r["entered"] is True
    r = align.held_plug_shift(np.roll(ref, 6, axis=0), ref)                  # 6 px down = the plug slid toward the flange
    assert r["axial"]["status"] == "measured" and r["slip_mm"] == pytest.approx(6.0 / ax, abs=0.15) and r["entered"] is (6.0 / ax <= 1.5)
    r = align.held_plug_shift(np.roll(ref, 30, axis=0), ref)                 # a large slip is a measurement, not "implausible"
    assert r["slip_mm"] == pytest.approx(30.0 / ax, abs=0.3) and r["entered"] is False
    r = align.held_plug_shift(np.roll(ref, 20, axis=1), ref)                 # 20 px across the clamped fingers: implausible
    assert r["lateral"]["status"] == "implausible" and "dx_mm" not in r
    r = align.held_plug_shift(_texture(9), ref)                              # another view: unmeasured, never a number
    assert r["lateral"]["status"] == "unmeasured" and r["axial"]["status"] == "unmeasured" and r["slip_mm"] is None
    assert r["entered"] is None and r["axial"]["measurable"] is True
    flat = np.full_like(ref, 128)
    r = align.held_plug_shift(flat, flat)
    assert r["entered"] is None and r["axial"]["measurable"] is False


RUN0303 = C.TASK / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-13-adaptive-0303/cam2"


@pytest.mark.skipif(not (RUN0303 / "r1_S3_seat_closed_t1.jpg").is_file(), reason="run 0303 frames not in this checkout")
def test_held_plug_on_the_real_0303_frames():
    """S1 -> S2 pull_out: the plug did not move in the fingers (slip about 0, measured); S1 -> S3 at the seat (same pose as S1): the view
    does not match S1 at any shift -> unmeasured but measurable (the not-entered evidence of run 0303)"""
    import align
    import cv2
    s1 = cv2.imread(str(RUN0303 / "r1_S1_approach1_closed.jpg"))
    r2 = align.held_plug_shift(cv2.imread(str(RUN0303 / "r1_S2_pull_out.jpg")), s1)
    assert r2["axial"]["status"] == "measured" and abs(r2["slip_mm"]) < 0.5 and r2["entered"] is True
    r3 = align.held_plug_shift(cv2.imread(str(RUN0303 / "r1_S3_seat_closed_t1.jpg")), s1)
    assert r3["slip_mm"] is None and r3["axial"]["measurable"] and r3["axial"]["ncc"] < align.HELD_NCC_MIN


def test_s1_is_the_held_plug_reference_at_the_seat(tmp_path):
    ref = _texture(3)
    r, cell, _ = make_pb_round(tmp_path)
    r.frames.cam2 = {"r1_S1_": ref, "r1_S2_": ref, "r1_S3_": np.roll(ref, 2, axis=1)}
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    hp = rec["putback"]["seat"][0]["held_plug_vs_S1"]
    assert hp["measured"] and hp["ref"] == "S1" and hp["dx_px"] == pytest.approx(2.0, abs=0.2) and "dx_mm" in hp and hp["entered"] is True
    assert rec["held_plug"]["S2_lift_up"]["measured"]           # S2 compared against the same S1 frame


@pytest.mark.parametrize("result", [None, {}, {"lateral": None}, {"axial": {"status": "measured"}}, {"lateral": {"status": "measured"}},
                                    {"dx_px": 1.0}, "garbage", RuntimeError("boom")])
def test_held_shift_never_raises_on_missing_or_partial_results(tmp_path, monkeypatch, result):
    """live crash adaptive15 (KeyError 'dy_mm' in held_shift after S2, the arm left holding the plug): any missing or partial result is
    'unmeasured' and the report lines print"""
    import align
    r, cell, _ = make_pb_round(tmp_path)
    r.new_rec(1)
    r.s1_cam2 = np.zeros((4, 4, 3), np.uint8)

    def fake(cur, ref, jac=None):
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(align, "held_plug_shift", fake)
    for tag, f in (("S2 pull_out", {"cam2_bgr": np.zeros((4, 4, 3), np.uint8)}), ("S2 lift_up", {}), ("S3", {"cam2_bgr": None}),
                   ("S3", None)):
        h = r.held_shift(f, tag)
        assert isinstance(h, dict) and "measured" in h
        assert isinstance(R.held_text(h), str)
        ent, why = r.entered(h)
        assert ent in (True, False, None) and isinstance(why, str)
    r.s1_cam2 = None
    assert r.held_shift({"cam2_bgr": np.zeros((4, 4, 3), np.uint8)}, "S2")["measured"] is False
    rec = {"held_plug": {"S2_pull_out": {"measured": True}, "S2_lift_up": {"measured": True, "lateral": {"status": "measured"}}},
           "putback": {"seat": [{"attempt": 1, "held_plug_vs_S1": {"measured": True, "axial": {}}}]}}
    for hp in list(rec["held_plug"].values()) + [rec["putback"]["seat"][0]["held_plug_vs_S1"]]:
        assert isinstance(R.held_text(hp), str)


def _seat_round(tmp_path, s3_frames, **cfg):
    """put-back round whose S3 cam2 frames come from s3_frames (one per seat attempt), S1 = a texture"""
    ref = _texture(5)
    r, cell, _ = make_pb_round(tmp_path)
    seq = iter(s3_frames(ref))

    class SeatFrames(StillFrames):
        def grab(self, tag):
            f = super().grab(tag)
            if tag.startswith("r1_S1_"):
                f["cam2_bgr"] = ref
            elif tag.startswith("r1_S3_"):
                f["cam2_bgr"] = next(seq)
            return f
    r.frames = SeatFrames(cell)
    r.cfg.update(cfg)
    return r, cell


def test_seat_slip_over_1_5_mm_backs_out_and_pushes_again_without_release(tmp_path):
    """run 0303: the plug slid up in the fingers at the seat; > 1.5 mm = not entered: back out 5 mm, above, push again; no release before"""
    r, cell = _seat_round(tmp_path, lambda ref: [np.roll(ref, 8, axis=0), ref])
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    seats = rec["putback"]["seat"]
    assert [s_["entered"] for s_ in seats] == [False, True] and seats[0]["held_plug_vs_S1"]["slip_mm"] > 1.5
    labels = [m["label"] for m in rec["moves"]]
    i_bo = next(i for i, lb in enumerate(labels) if lb.startswith("put back: back out 5 mm"))
    assert labels[i_bo + 1].startswith("put back: lift back above the holder") and "(try 2)" in labels[i_bo + 2]
    bo = next(p for p in rec["plans"] if p["label"].startswith("put back: back out"))
    seat_tcp = np.array(rec["putback"]["seat_target_tcp"][:3])
    assert np.linalg.norm(np.array(bo["target_tcp"][:3]) - seat_tcp) * 1000 == pytest.approx(5.0, abs=0.05)
    opens = [i for i, e in enumerate(cell.events) if e[0] == "gripper_move" and e[1] >= 0.05]
    assert len(opens) == 2   # the open before the grasp and the release after the second (entered) push only
    assert [o["decision"] for o in rec["ops"] if o["op"] == "putback_seat"] == ["retry", "proceed"]


def test_seat_slip_twice_is_a_hard_fail_holding(tmp_path):
    r, cell = _seat_round(tmp_path, lambda ref: [np.roll(ref, 8, axis=0)] * 2)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "seat check failed" in rec["reason"]
    assert cell.width < 0.05   # never opened on a plug that did not enter


def test_seat_view_changed_is_not_entered_by_default_and_proceed_on_request(tmp_path):
    r, cell = _seat_round(tmp_path, lambda ref: [_texture(11), ref])
    rec = r.run(1)
    assert rec["outcome"] == "success" and [s_["entered"] for s_ in rec["putback"]["seat"]] == [False, True]
    assert "view changed" in rec["putback"]["seat"][0]["entered_why"]
    (tmp_path / "p").mkdir()
    r, cell = _seat_round(tmp_path / "p", lambda ref: [_texture(11)], seat_slip_unmeasured="proceed")
    rec = r.run(1)
    assert rec["outcome"] == "success" and len(rec["putback"]["seat"]) == 1 and rec["putback"]["seat"][0]["entered"] is None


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


# ---------------------------------------------------------------- insert-stage wiring (coordinator, 2026-12-13)
def test_cli_wires_the_insert_stage_flags_into_cfg(tmp_path, monkeypatch):
    a = R.parse(["1", "--insert", "--insert-aim-only", "--insert-no-load-watch"])
    assert a.insert_aim_only and a.insert_no_load_watch
    assert not R.parse(["1"]).insert_aim_only
    monkeypatch.setenv("VISION_LOCAL_ONLY", str(tmp_path / "local-only"))
    monkeypatch.delenv("VISION_BACKEND", raising=False)
    seen = {}

    class Stop(Exception):
        pass

    def fake_round(cell, frames, est, vlm, oc, prior, cfg, **kw):
        seen.update(cfg)
        raise Stop()
    monkeypatch.setattr(R, "Round", fake_round)
    with pytest.raises(Stop):
        R.main(["1", "--dry-run", "--no-vlm", "--no-op-check", "--insert", "--insert-aim-only", "--set", str(tmp_path / "set")])
    assert seen["insert"] and seen["insert_aim_only"] is True and seen["insert_no_load_watch"] is False


def test_insert_stage_moves_poll_the_watch_every_100_ms(tmp_path, monkeypatch):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.new_rec(1)
    calls = []

    def fake_mmj(cell_, q, speed, **kw):
        calls.append(kw.get("watch_s"))
        return {"ok": True, "joint_err_deg": 0.0}
    monkeypatch.setattr(R, "monitored_move_j", fake_mmj)
    q = TAUGHT[C.HOVER]["joints"]
    r.move("free move", q, 0.1)
    r.move("watched, outside the insert stage", q, 0.1, watch=lambda: None)
    r.stage = "insert"
    r.move("insert 1/5", q, 0.01, watch=lambda: None)
    r.move("explicit", q, 0.01, watch=lambda: None, watch_s=0.3)
    assert calls == [None, None, R.INSERT_WATCH_S, 0.3] and R.INSERT_WATCH_S == 0.1


def test_numeric_holder_unsure_regrabs_and_votes(tmp_path, monkeypatch):
    """F6: an UNSURE numeric holder verdict re-grabs 2 more cam1 frames and takes the majority; no majority stays not FULL"""
    import align
    r, _, _ = make_round(tmp_path, {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0})
    seq = iter([{"state": "EMPTY", "state3": "UNSURE"}, {"state": "FULL", "state3": "FULL"}, {"state": "FULL", "state3": "FULL"}])
    monkeypatch.setattr(align, "holder_numeric", lambda img: next(seq))
    grabs = []
    r.grab = lambda tag: grabs.append(tag) or {"cam1": "x.jpg"}
    import cv2
    monkeypatch.setattr(cv2, "imread", lambda p: object())
    v = r.numeric_holder({"cam1": "x.jpg"}, regrab_tag="r1_0_hover")
    assert (v["state"], v["state3"], grabs) == ("FULL", "FULL", ["r1_0_hover_hn1", "r1_0_hover_hn2"])
    seq = iter([{"state": "EMPTY", "state3": "UNSURE"}, {"state": "FULL", "state3": "FULL"}, {"state": "EMPTY", "state3": "EMPTY"}])
    v = r.numeric_holder({"cam1": "x.jpg"}, regrab_tag="r1_3_put_back")
    assert (v["state"], v["state3"]) == ("EMPTY", "UNSURE")


@pytest.mark.parametrize("numeric", [{"state": "EMPTY", "state3": "UNSURE"}, {"state": "EMPTY", "state3": "EMPTY"}])
def test_release_numeric_unsure_or_empty_with_cam2_seated_still_proceeds(tmp_path, monkeypatch, numeric):
    """F6 made UNSURE read as EMPTY; at the release the cam1 numeric holder is informational (runs 0310, 0314: all release frames with the
    arm over the holder read UNSURE): cam2 seated proceeds, no abort, no re-grasp"""
    import align
    import cv2
    monkeypatch.setattr(align, "seated_strip", lambda cur, ref=None: {"seated": True, "strip_diff": 0.0})
    monkeypatch.setattr(align, "holder_numeric", lambda img: dict(numeric))
    monkeypatch.setattr(cv2, "imread", lambda p, *a: np.zeros((4, 4, 3), np.uint8))
    r, cell, _ = make_pb_round(tmp_path)
    r.numeric_holder = lambda f, regrab_tag=None: {"state": "FULL"}   # the before-round and after-put-back checks are not under test
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    rel = [o for o in rec["ops"] if o["op"] == "putback_release"]
    assert [o["decision"] for o in rel] == ["proceed"] and rel[0]["evidence"]["holder_numeric_cam1"] == "EMPTY"
    closes = [e for e in cell.events if e[0] == "gripper_move" and e[1] < 0.05]
    assert len(closes) == 1   # the grasp only, no re-grasp


# ---------------------------------------------------------------- KIT-ADR-008 am.15: measured yaw response (3x3) at the look pose
# The fake cell's image model: image [dx px, dy px, rot deg] = J3_TRUE @ (current pose - goal pose, tool frame [x mm, y mm, yaw deg]).
# rot = -1 * yaw (sign INVERTED against the adapter's assumed +1) and a yaw -> image x coupling of 6 px/deg (the far board features).
# The goal_image adapter's assumed conversion (2x2 J = 3 px/mm, yaw = -rot) then makes each yaw step double the yaw, as on the arm.
J3_TRUE = np.array([[3.0, 0.0, 6.0], [0.0, 3.0, 0.0], [0.0, 0.0, -1.0]])


class PoseImg(np.ndarray):
    """a blank cam2 frame that remembers the TCP pose it was taken at"""


def pose_img(tcp):
    a = np.zeros((4, 4, 3), np.uint8).view(PoseImg)
    a.tcp = list(tcp)
    return a


def image_vec(tcp_cur, tcp_ref):
    d = C.correction_between(tcp_ref, tcp_cur)
    return J3_TRUE @ np.array([d["dx_mm"], d["dy_mm"], d["dyaw_deg"]])


class PoseFrames(FakeFrames):
    def grab(self, tag):
        f = super().grab(tag)
        f["cam2_bgr"] = pose_img(self.cell.state()["tcp_pose"])
        return f


class GoalImageFake:
    """answers like the goal_image adapter (assumed 2x2 J = 3 px/mm, yaw = -rot), with the raw image vector in info"""
    name, ref, goal_path, notes, calibrated = "goal_image", "taught", "goal.jpg", [], True
    goal = np.zeros((768, 1024, 3), np.uint8)

    def __init__(self, true):
        self.goal_tcp = C.pose_from_T(C.T_from_pose(A["tcp_pose"]) @ C.tool_delta_T(**true))

    def estimate(self, img):
        v = image_vec(img.tcp, self.goal_tcp)
        return {"dx_mm": -v[0] / 3.0, "dy_mm": -v[1] / 3.0, "dz_mm": 0.0, "dyaw_deg": -v[2], "conf": 0.9,
                "info": {"method": "fake", "dx_px": float(v[0]), "dy_px": float(v[1]), "rot_deg": float(v[2])}}


def yaw_round(tmp_path, true, **cfg):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.est = GoalImageFake(true)
    r.frames = PoseFrames(cell)
    r.image_shift = lambda cur, ref, size: dict(zip(("dx_px", "dy_px", "rot_deg"), image_vec(cur.tcp, ref.tcp)), conf=0.9)
    r.cfg.update(cfg)
    logs = []
    r.log = logs.append
    return r, cell, logs


def true_residual(r, rec):
    """the true remaining error at the pose the grasp was made from (tool frame of the goal)"""
    d = C.correction_between(r.est.goal_tcp, rec["_grasp_plan"]["target_tcp"])
    return math.hypot(d["dx_mm"], d["dy_mm"]), abs(d["dyaw_deg"])


INJECT = {"dx_mm": 1.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 1.5}


def test_fit_response3_recovers_sign_and_coupling():
    from servo import jacobian as jac
    M = [[2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 1], [0, 0, -1]]
    f = jac.fit_response3(M, [J3_TRUE @ np.array(m, float) for m in M])
    assert np.allclose(f["J3"], J3_TRUE) and f["yaw_ok"] and f["cond3"] < jac.COND3_MAX
    dx, dy, dyaw = jac.correction3(J3_TRUE @ np.array([1.0, 0.0, 1.5]), f["J3inv"])
    assert (dx, dy, dyaw) == pytest.approx((-1.0, 0.0, -1.5), abs=1e-9)
    bad = jac.fit_response3(M, [np.diag([3.0, 3.0, 0.05]) @ np.array(m, float) for m in M])
    assert not bad["yaw_ok"] and "not observable" in bad["yaw_why"]
    assert jac.yaw_response_ok({"J": [[1, 0], [0, 1]], "Jinv": [[1, 0], [0, 1]]})[0] is False   # an old 2x2-only file


def test_probe_measures_the_3x3_and_the_loop_converges_on_centre_and_angle_in_3_steps(tmp_path):
    r, cell, logs = yaw_round(tmp_path, INJECT)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    saved = json.loads((tmp_path / "jacobians" / "approach1.json").read_text())
    assert np.allclose(saved["J3"], J3_TRUE, atol=0.05) and saved["J3"][2][2] < 0 and saved["yaw_ok"]   # the inverted sign is measured
    assert len(saved["moves3"]) == 6 and saved["J"] and saved["Jinv"]                                      # the 2x2 kept for old readers
    probe = [m["label"] for m in rec["moves"] if m["label"].startswith("jacobian approach1")]
    assert len(probe) == 12 and "jacobian approach1 +yaw" in probe and "jacobian approach1 -yaw" in probe
    assert rec["yaw_correction"]["on"] and 1 <= len(rec["corrections"]) <= 3
    assert all(c["yaw_corrected"] for c in rec["corrections"])
    n, y = true_residual(r, rec)
    assert n <= R.CONVERGE_MM and y <= R.CONVERGE_DEG
    assert any("image rot per tool deg -1.000" in line for line in logs)


def test_assumed_yaw_response_doubles_the_yaw_and_the_loop_stops_at_the_best_pose(tmp_path):
    """the fidelity check of the fake: the adapter's assumed response (yaw = -rot) makes the measured yaw double (runs 0251, 0301), the
    no-improvement stop returns to the best look instead of chasing it"""
    from servo import jacobian as jac
    r, cell, logs = yaw_round(tmp_path, INJECT, measure_jacobian=False)
    assumed = np.diag([3.0, 3.0, 1.0])
    r.response = lambda pose: ({"J3": assumed.tolist(), "J3inv": np.linalg.inv(assumed).tolist()}, True, None)
    rec = r.run(1)
    y0, y1 = (abs(lk["residual"]["dyaw_deg"]) for lk in rec["looks"][:2])
    assert y1 == pytest.approx(2 * y0, rel=0.05)
    assert "did not improve" in rec["looks"][1].get("note", "") or any("did not improve" in x for x in logs)
    assert any(m["label"].startswith("back to the best look") for m in rec["moves"])
    # the assumed model also misreads x (the yaw coupling: 1 mm + 1.5 deg reads as 4 mm), so even the best look is over ACCEPT_MM: the
    # round soft-fails (open, leave) instead of grasping at a diverged pose
    assert rec["outcome"] == "soft_fail" and "did not improve" in rec["reason"]
    back = next(p for p in rec["plans"] if p["label"].startswith("back to the best look"))
    assert back["used"]["dyaw_deg"] == pytest.approx(0.0, abs=1e-6)   # back at the start pose, not at the doubled yaw
    _ = jac


def test_without_a_measured_3x3_the_loop_stays_translation_only_and_logs_why(tmp_path):
    from servo import jacobian as jac
    r, cell, logs = yaw_round(tmp_path, INJECT, measure_jacobian=False)
    jac.save_jacobian(C.LOOK, {"J": [[3.0, 0.0], [0.0, 3.0]], "Jinv": [[1 / 3, 0.0], [0.0, 1 / 3]], "cond": 1.0}, root=tmp_path / "jacobians")
    rec = r.run(1)
    assert rec["yaw_correction"]["on"] is False and "no measured yaw response" in rec["yaw_correction"]["why"]
    assert any("translation only" in x for x in logs)
    assert rec["corrections"] and all(c["step"]["dyaw_deg"] == 0.0 for c in rec["corrections"])
    assert not any(m["label"].startswith("jacobian") for m in rec["moves"])


def test_ill_conditioned_3x3_is_not_used(tmp_path):
    from servo import jacobian as jac
    r, cell, logs = yaw_round(tmp_path, INJECT, measure_jacobian=False)
    M = [[2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 1], [0, 0, -1]]
    weak = np.array([[3.0, 0.0, 6.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.05]])
    f3 = jac.fit_response3(M, [weak @ np.array(m, float) for m in M])
    jac.save_jacobian(C.LOOK, {"J": [[3.0, 0.0], [0.0, 3.0]], "Jinv": [[1 / 3, 0.0], [0.0, 1 / 3]], "cond": 1.0, **f3}, root=tmp_path / "jacobians")
    rec = r.run(1)
    assert rec["yaw_correction"]["on"] is False and "not observable" in rec["yaw_correction"]["why"]


def test_putback_aligner_uses_the_3x3_and_falls_back_to_translation_only(monkeypatch):
    import align
    from servo import jacobian as jac
    from servo import offset as off
    v = J3_TRUE @ np.array([0.8, -0.4, 1.2])     # the tool is off by (0.8, -0.4) mm and 1.2 deg
    monkeypatch.setattr(off, "estimate_offset", lambda cur, ref: {"dx_px": v[0], "dy_px": v[1], "rot_deg": v[2], "conf": 0.9, "method": "ecc"})
    al = align.PutBackAligner.__new__(align.PutBackAligner)
    al.held, al.ref2, al.ref1, al.ref2_path, al.dir = None, np.zeros((768, 1024, 3), np.uint8), None, "ref", None
    M = [[2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 1], [0, 0, -1]]
    f3 = jac.fit_response3(M, [J3_TRUE @ np.array(m, float) for m in M])
    al.set_jacobian({"J": [[3.0, 0.0], [0.0, 3.0]], "Jinv": [[1 / 3, 0.0], [0.0, 1 / 3]], **f3})
    m = al.measure(np.zeros((768, 1024, 3), np.uint8))
    assert m["yaw_correction"] == "J3"
    assert [m["move"][k] for k in ("dx_mm", "dy_mm", "dyaw_deg")] == pytest.approx([-0.8, 0.4, -1.2], abs=1e-6)
    al.set_jacobian({"J": [[3.0, 0.0], [0.0, 3.0]], "Jinv": [[1 / 3, 0.0], [0.0, 1 / 3]]})
    m = al.measure(np.zeros((768, 1024, 3), np.uint8))
    assert m["yaw_correction"].startswith("off:") and m["move"]["dyaw_deg"] == 0.0 and align.ALIGN_DEG == 1.0


def test_cli_dry_run_measure_response_parses_and_plans_the_probe(tmp_path, capsys, monkeypatch):
    """the live command of am.15 (--measure-response) parses and runs in dry-run: the probe moves at approach1 are planned, nothing saved"""
    monkeypatch.setenv("VISION_LOCAL_ONLY", str(tmp_path / "local-only"))
    monkeypatch.delenv("VISION_BACKEND", raising=False)
    rc = R.main(["1", "--dry-run", "--no-vlm", "--no-op-check", "--measure-response", "--set", str(tmp_path / "set")])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "jacobian approach1 +yaw" in out and "jacobian approach1 -yaw" in out and "dry-run, nothing measured or saved" in out
    a = R.parse(["1", "--measure-response", "--seat-slip-unmeasured", "proceed"])
    assert a.measure_response and a.seat_slip_unmeasured == "proceed" and a.no_align   # am.16 default kept


def test_yaw_correct_off_measures_but_never_steps_the_yaw(tmp_path):
    r, cell, logs = yaw_round(tmp_path, INJECT, yaw_correct="off")
    rec = r.run(1)
    saved = json.loads((tmp_path / "jacobians" / "approach1.json").read_text())
    assert saved["yaw_ok"] and saved["J3"][2][2] < 0                       # measured and stored
    assert rec["yaw_correction"]["on"] is False and "measure only" in rec["yaw_correction"]["why"]
    assert all(c["step"]["dyaw_deg"] == 0.0 for c in rec["corrections"])


def test_seat_slip_gate_advisory_logs_but_releases(tmp_path):
    r, cell = _seat_round(tmp_path, lambda ref: [np.roll(ref, 8, axis=0)], seat_slip_gate="advisory")
    rec = r.run(1)
    assert rec["outcome"] == "success" and len(rec["putback"]["seat"]) == 1
    assert "advisory" in rec["putback"]["seat"][0]["entered_why"] and rec["putback"]["seat"][0]["held_plug_vs_S1"]["slip_mm"] > 1.5


def test_cli_live_measure_command_parses(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("VISION_LOCAL_ONLY", str(tmp_path / "local-only"))
    monkeypatch.delenv("VISION_BACKEND", raising=False)
    rc = R.main(["1", "--dry-run", "--no-vlm", "--no-op-check", "--measure-response", "--yaw-correct", "off", "--set", str(tmp_path / "set")])
    assert rc == 0, capsys.readouterr().out
    a = R.parse(["1", "--measure-response", "--yaw-correct", "off", "--seat-slip-gate", "advisory"])
    assert a.yaw_correct == "off" and a.seat_slip_gate == "advisory" and R.parse(["1"]).seat_slip_gate == "on"


# ---------------------------------------------------------------- KIT-ADR-008 am.18: stepped seat push, stop on contact
class ContactCell(FakeCell):
    """a seat with a contact plane along the push axis: a commanded pose below the plane is not reached (the arm stalls where it
    stood), target_position = the commanded joints, and J2 / J3 currents rise while stalled. planes: one per contact (the next plane
    applies after the stall is released). depth_fn: mm above the seat target of a tcp (Round.seat_depth_mm)."""

    def __init__(self, *a, planes=(0.0,), rise=(1.0, 0.6), **k):
        super().__init__(*a, **k)
        self.planes, self.rise, self.i = list(planes), rise, 0
        self.stalled, self.cmd, self.depth_fn = False, None, None

    def plane(self):
        return self.planes[min(self.i, len(self.planes) - 1)]

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        self.cmd = [float(v) for v in joints]
        d = self.depth_fn(self.tcp(np.array(joints, float))) if self.depth_fn else None
        if d is not None and d < self.plane() - 1e-6:
            self.events.append(("move_j", self.cmd, speed))
            self.stalled = True
            return "ok"
        if self.stalled:
            self.stalled, self.i = False, self.i + 1
        return super().move_j(joints, speed, acceleration)

    def state(self):
        s = super().state()
        s["current"] = [0.1, 2.4 + (self.rise[0] if self.stalled else 0.0), -1.6 - (self.rise[1] if self.stalled else 0.0), 0.1, 0.1, 0.1]
        s["target_position"] = list(self.cmd) if self.cmd is not None else list(s["position"])
        return s


def contact_round(tmp_path, **ck):
    cell = ContactCell(TAUGHT, fk(), start=C.HOVER, **ck)
    r, _, recovered = make_pb_round(tmp_path)
    r.cell, r.est.cell, r.frames.cell = cell, cell, cell
    r.aligner = FakeAligner(cell, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    cell.depth_fn = r.seat_depth_mm
    return r, cell


def _opens(cell):
    return [i for i, e in enumerate(cell.events) if e[0] == "gripper_move" and e[1] >= 0.05]


def test_stepped_seat_contact_at_the_target_releases(tmp_path):
    r, cell = contact_round(tmp_path, planes=(0.0,))
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    c = rec["putback"]["contact"]
    assert len(c) == 1 and c[0]["contact"] and c[0]["sensing"]
    assert c[0]["contact_depth_mm"] == pytest.approx(0.0, abs=0.1)        # stalled at the plane: the 0.0 step, measured at the plane
    assert any("J2 |I|" in x for x in c[0]["contact_reasons"])
    assert [s["cmd_mm"] for s in c[0]["steps"]] == [2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5]   # the first step below the plane stalls
    labels = [m["label"] for m in rec["moves"]]
    assert labels.count("put back: relax at the contact (command the measured joints)") == 1
    assert rec["putback"]["seat"][0]["ok"] and "seated" in rec["putback"]["seat"][0]["tcp_band"]
    steps = [m for m in rec["moves"] if m["label"].startswith("put back: seat step")]
    assert all(m["speed"] <= R.SPEED["seat"] for m in steps)
    for m, p in zip(steps, [p for p in rec["plans"] if p["label"].startswith("put back: seat step")]):
        assert 0 < m["speed"] <= R.SPEED["seat"]
    assert len(_opens(cell)) == 2   # released after the seat (the other open is before the grasp)
    assert [o["decision"] for o in rec["ops"] if o["op"] == "putback_contact"] == ["proceed"]


def test_stepped_seat_early_contact_backs_out_and_retries_without_release(tmp_path):
    r, cell = contact_round(tmp_path, planes=(2.2, 0.0))
    n_open_before = []
    orig = r.seat_push_stepped

    def spy(*a, **k):
        n_open_before.append(len(_opens(cell)))
        return orig(*a, **k)
    r.seat_push_stepped = spy
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    c = rec["putback"]["contact"]
    assert [x["retry"] for x in c] == [0, 1] and c[0]["contact_depth_mm"] == pytest.approx(2.5, abs=0.05)   # stalled at the last reached step
    assert "early contact" in c[0]["decision"] and c[0]["recentre"].startswith("re-centred")
    assert c[1]["free_mm"] == pytest.approx(3.5) and c[1]["contact_depth_mm"] == pytest.approx(0.0, abs=0.1)
    labels = [m["label"] for m in rec["moves"]]
    i = labels.index("put back: back out 3 mm from the early contact (still holding)")
    assert labels[i + 1] == "put back: lift back above the holder to re-centre (still holding)"
    assert any("retry after an early contact" in lb for lb in labels[i + 2:])
    assert r.aligner.yaw_enabled is not False                           # yaw switched off only for the re-centre
    bo = next(p for p in rec["plans"] if p["label"].startswith("put back: back out 3 mm"))
    assert r.seat_depth_mm(bo["target_tcp"]) == pytest.approx(5.5, abs=0.05)
    # no open between the first push and the release of the retry
    assert n_open_before == [1] and len(_opens(cell)) == 2
    assert [o["decision"] for o in rec["ops"] if o["op"] == "putback_contact"] == ["retry", "proceed"]


def test_stepped_seat_early_contact_twice_is_a_hard_fail_holding_at_the_hover(tmp_path):
    r, cell = contact_round(tmp_path, planes=(2.4,))
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "early contact twice" in rec["reason"]
    assert cell.width < 0.05 and len(_opens(cell)) == 1               # never opened on the plug
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"])
    assert [o["decision"] for o in rec["ops"] if o["op"] == "putback_contact"] == ["retry", "abort"]


def test_stepped_seat_no_contact_stops_at_the_budget(tmp_path):
    r, cell = contact_round(tmp_path, planes=(-5.0,))
    rec = r.run(1)
    c = rec["putback"]["contact"][0]
    assert not c["contact"] and "no contact within the budget" in c["decision"]
    assert c["steps"][-1]["cmd_mm"] == -R.SEAT_BUDGET_MM and c["stop_depth_mm"] == pytest.approx(-1.0, abs=0.05)
    deepest = min(r.seat_depth_mm(p["target_tcp"]) for p in rec["plans"] if p["label"].startswith("put back: seat step"))
    assert deepest == pytest.approx(-R.SEAT_BUDGET_MM, abs=0.01)       # never deeper than the budget
    assert rec["outcome"] == "success", rec["reason"]


def test_stepped_seat_without_contact_signals_stops_at_the_target(tmp_path):
    r, cell, _ = make_pb_round(tmp_path)                                # FakeCell: no current, no target_position
    rec = r.run(1)
    c = rec["putback"]["contact"][0]
    assert not c["sensing"] and "not measurable" in c["decision"] and c["stop_depth_mm"] == pytest.approx(0.0, abs=0.05)
    assert rec["outcome"] == "success", rec["reason"]


def test_stepped_seat_gripper_width_drop_is_a_contact(tmp_path):
    r, cell = contact_round(tmp_path, planes=(-5.0,))
    orig = cell.gripper_state

    def gs():
        g = orig()
        d = r.seat_depth_mm(cell.tcp()) if getattr(r, "_seat_axis", None) is not None else None
        if g["grip_detected"] and d is not None and d < 1.2:
            g = {**g, "width": g["width"] - 0.0004}                    # the 0.4 mm drop of runs 0303 / 0310 / 0325 r2
        return g
    cell.gripper_state = gs
    rec = r.run(1)
    c = rec["putback"]["contact"][0]
    assert c["contact"] and any("gripper width" in x for x in c["contact_reasons"]) and c["contact_depth_mm"] == pytest.approx(1.0, abs=0.05)


def test_single_seat_push_is_still_available(tmp_path):
    r, cell = contact_round(tmp_path, planes=(-5.0,))
    r.cfg["seat_push"] = "single"
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    labels = [m["label"] for m in rec["moves"]]
    assert "put back: push along the axis to the seat (try 1)" in labels
    assert not any(lb.startswith("put back: seat step") for lb in labels) and "contact" not in rec["putback"]


def test_cli_seat_push_flags(tmp_path):
    a = R.parse(["1", "--dry-run"])
    assert a.seat_push == "stepped" and a.seat_contact_a is None
    a = R.parse(["1", "--dry-run", "--seat-push", "single", "--seat-contact-a", "0.7", "0.4"])
    assert a.seat_push == "single" and a.seat_contact_a == [0.7, 0.4]


def test_stepped_seat_step_that_never_returns_is_stopped_by_the_ceiling(tmp_path, monkeypatch):
    """cell_api move_j blocks; a step stalled on the seat must not press for the 600 s move timeout"""
    import threading
    monkeypatch.setattr(R, "SEAT_STEP_CEIL_S", 0.3)
    r, cell = contact_round(tmp_path, planes=(-5.0,))
    gate = threading.Event()
    orig = cell.move_j

    def move_j(joints, speed=0.0, acceleration=0.0):
        d = cell.depth_fn(cell.tcp(np.array(joints, float))) if cell.depth_fn else None
        if d is not None and d < 1.75 and not gate.is_set():
            gate.wait(5.0)                                             # the controller never reports the step done
            return "ok"
        return orig(joints, speed, acceleration)
    cell.move_j = move_j
    cell.stop = lambda: (gate.set(), cell.events.append(("stop",)))
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "not finished after" in rec["reason"] and ("stop",) in cell.events
    assert cell.width < 0.05                                           # still holding: never released


def test_no_op_check_live_sim_logs_the_cam1_holder_verdict_without_deciding(tmp_path, monkeypatch):
    """station-now sim (2026-12-13): the cam1 holder ROIs are for the old mount; with cam1_holder_logged_only an EMPTY numeric verdict does
    not abort before_round; without it, it does"""
    import align
    import cv2
    monkeypatch.setattr(align, "holder_numeric", lambda img: {"state": "EMPTY", "state3": "EMPTY"})
    monkeypatch.setattr(cv2, "imread", lambda p, *a: np.zeros((4, 4, 3), np.uint8))
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.cfg["cam1_holder_logged_only"] = True
    r.numeric_holder = lambda frame, regrab_tag=None: {"state": "EMPTY", "state3": "EMPTY"}
    rec = r.run(1)
    br = [o for o in rec["ops"] if o["op"] == "before_round"]
    assert br and br[0]["decision"] == "proceed" and br[0]["evidence"]["holder_numeric"]["state"] == "EMPTY"
    assert "logged, not deciding" in br[0]["evidence"]["note"]
    (tmp_path / "b").mkdir()
    r2, _, _ = make_round(tmp_path / "b", {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r2.numeric_holder = lambda frame, regrab_tag=None: {"state": "EMPTY", "state3": "EMPTY"}
    rec2 = r2.run(1)
    assert [o["decision"] for o in rec2["ops"] if o["op"] == "before_round"][0] == "abort"


def test_holder_local_xy_decides_x_y_and_needs_a_repeat_when_it_disagrees(tmp_path):
    """coordinator 2026-12-13 (station-now sim: the whole scene read (+6.4, -2.4) mm against a truth of 0): holder-local x / y, yaw from the
    scene; > 1 mm from the scene: one re-look, decides only when it repeats within 0.3 mm, else UNSURE"""
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.new_rec(1)
    seq = []

    class HL:
        def estimate(self, img):
            return seq.pop(0)
    r._holder_local = HL()
    r.grab = lambda tag: {"cam2_bgr": np.zeros((4, 4, 3), np.uint8)}
    f = {"cam2_bgr": np.zeros((4, 4, 3), np.uint8)}
    scene = {"dx_mm": 6.4, "dy_mm": -2.4, "dz_mm": 0.0, "dyaw_deg": -5.3}
    seq[:] = [{"dx_mm": 0.1, "dy_mm": 0.0, "conf": 0.9}, {"dx_mm": 0.15, "dy_mm": 0.05, "conf": 0.9}]
    lk = {}
    out = r.holder_local_xy(f, scene, lk, "t")
    assert (out["dx_mm"], out["dy_mm"], out["dyaw_deg"]) == (0.15, 0.05, -5.3) and "repeated" in lk["holder_decision"]
    seq[:] = [{"dx_mm": 0.1, "dy_mm": 0.0, "conf": 0.9}, {"dx_mm": 1.0, "dy_mm": 0.0, "conf": 0.9}]
    assert "UNSURE" in r.holder_local_xy(f, scene, {}, "t")["error"]
    seq[:] = [{"dx_mm": 6.0, "dy_mm": -2.0, "conf": 0.9}]
    lk = {}
    assert r.holder_local_xy(f, scene, lk, "t")["dx_mm"] == 6.0 and "agrees" in lk["holder_decision"]


def test_holder_roi_and_analytic_jacobian_at_the_world_program_approach1():
    import feature_local as FL
    T = C.taught_poses("programs/pullplace-reference-world-1020")
    roi = FL.project_roi(T["approach1"]["joints"], (960, 720))
    assert roi[0] < 480 < roi[2] and roi[1] < 330 < roi[3], roi   # the holder and the standing plug (sim render 10:40, 960x720)
    fit = FL.analytic_jacobian(T["approach1"]["joints"], T["approach1"]["tcp_pose"], (960, 720))
    assert fit["cond"] < 2 and 1.5 < abs(fit["J"][0][0]) < 3.5 and 1.5 < abs(fit["J"][1][1]) < 3.5, fit


def test_seat_depth_is_relative_to_the_measured_push_start(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    seat = {"target_tcp": [0.40, 0.03, 0.005, 0, 0, 0, 1]}
    above = {"target_tcp": [0.40, 0.03, 0.030, 0, 0, 0, 1]}
    r.seat_axis(seat, above)
    bias = np.array([0.0, 0.0, -0.0035])
    pre_cmd = [0.40, 0.03, 0.008]
    r.cell.state = lambda: {"tcp_pose": list(np.array(pre_cmd) + bias) + [0, 0, 0, 1]}
    off = r.set_seat_offset(pre_cmd)
    assert np.allclose(off, [0.0, 0.0, -3.5])
    assert abs(r.seat_depth_mm(list(np.array(pre_cmd) + bias) + [0, 0, 0, 1]) - 3.0) < 1e-6   # 3 mm above the seat, not -0.5


# ---- --approach-standoff (coordinator 2026-12-13: the first real run on a retargeted program)
def _standoff_round(tmp_path, monkeypatch, contact_at=None):
    import insert_stage as IS
    import feature_local as FL
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    r.cfg.update(approach_standoff_mm=5.0, capture_goal=True, state_dir=str(tmp_path))
    monkeypatch.setattr(FL, "project_roi", lambda q, size, **k: (0, 0, 4, 4))
    monkeypatch.setattr(FL, "analytic_jacobian", lambda q, tcp, size, **k: {"J": [[2, 0], [0, 2]], "Jinv": [[0.5, 0], [0, 0.5]], "cond": 1.0})

    class HL:
        def __init__(self, goal, roi, fit, src=""):
            self.roi = roi

        def estimate(self, img):
            return {"dx_mm": 0.0, "dy_mm": 0.0, "conf": 1.0}
    monkeypatch.setattr(IS, "PortLocal", HL)
    reads = {"n": 0}

    def read(n=None):
        reads["n"] += 1
        h = reads["n"]
        hit = contact_at is not None and h >= contact_at
        return {"J2": 1.0, "J3": 0.5, "I15": [0.3, 1.0 + (0.6 if hit else 0.0), 0.5, 0.4, 0.4], "trk_min": 0.0, "trk_max": 0.0, "width_mm": 100.0,
                "depth_mm": None, "q": []}
    monkeypatch.setattr(r, "contact_read", read)
    return r, cell


def test_standoff_plan_moves_up_along_the_tool_axis(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    p0 = r.plan_total({"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0}, from_here=False)
    ps = r.standoff_plan(p0, 20.0)
    d = np.array(ps["target_tcp"][:3]) - np.array(p0["target_tcp"][:3])
    assert abs(np.linalg.norm(d) - 0.020) < 2e-4 and d[2] > 0.0, d


def test_standoff_descends_to_approach1_without_contact_and_grasps(tmp_path, monkeypatch):
    r, cell = _standoff_round(tmp_path, monkeypatch)
    rec = r.run(1)
    sd = rec["standoff"]
    assert sd["contact"] is None and "no contact" in sd["result"] and [s["cmd_height_mm"] for s in sd["steps"]] == [4.0, 3.0, 2.0, 1.0, 0.0]
    assert ("approach_descent", "reached") in [(o["op"], o["decision"]) for o in rec["ops"]]
    assert (tmp_path / "goal_standoff_5mm_cam2.jpg").exists() and rec["outcome"] == "success", rec.get("reason")


def test_standoff_contact_stops_above_approach1_and_backs_to_the_standoff(tmp_path, monkeypatch):
    r, cell = _standoff_round(tmp_path, monkeypatch, contact_at=4)   # base read, then the 3rd step reads a J2 rise of 0.6 A
    rec = r.run(1)
    sd = rec["standoff"]
    assert sd["contact"] and sd["contact"]["cmd_height_mm"] == 2.0, sd
    assert rec["outcome"] == "hard_fail" and "approach contact" in rec["reason"]
    assert not [o for o in rec["ops"] if o["op"] == "after_grasp"]


def test_a_lost_link_mid_round_is_a_recorded_hard_fail(tmp_path):
    """station-now sim J2: the ssh tunnel dropped mid-transfer and the round died with a bare cell_api Unreachable traceback (no record)"""
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})

    class Unreachable(Exception):
        pass

    def boom():
        raise Unreachable("the cell at 127.0.0.1:5561 isn't reachable")
    r.new_rec(1)
    rec = r._guarded(1, boom)
    assert rec["outcome"] == "hard_fail" and rec["reason"].startswith("link lost: Unreachable") and "link_lost" in rec

    def other():
        raise ValueError("a bug")
    r.new_rec(1)
    try:
        r._guarded(1, other)
        assert False, "a non-link error must still raise"
    except ValueError:
        pass


def test_pose_now_names_the_taught_pose_the_arm_stands_at(tmp_path):
    r, cell, _ = make_round(tmp_path, {"dx_mm": 0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0})
    assert r.pose_now() == C.HOVER                     # the fake cell starts at the hover
    cell.q = np.array(cell.q) + np.radians(5.0)        # 5 deg off every taught pose: no name (the home reference, conservative)
    assert r.pose_now() is None
