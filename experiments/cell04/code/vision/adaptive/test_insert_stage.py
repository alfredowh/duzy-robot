"""Offline tests of the Port A insert stage (insert_stage.py, KIT-ADR-008 am.14): no robot, no network.

    ~/venvs/ml/bin/python -m pytest code/vision/adaptive/test_insert_stage.py -q

FakeCell moves instantly; the fake port estimator answers the tool-frame correction from the current pose to a "true" port view (the taught
look pose displaced by TRUE). EffortCell adds a joint effort that rises while the TCP is inside the port (a jam) when asked.
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import insert_stage as IS  # noqa: E402
import rounds as R  # noqa: E402
from cells import FakeCell  # noqa: E402
from test_adaptive import TAUGHT, fk, make_round, Cam1Frames, _seated  # noqa: E402,F401

LOOK = IS.PORT_LOOK


class PortEstimator:
    name, ref, goal_path, notes, calibrated = "fake-port", "taught", "port_goal.jpg", [], True
    goal = np.zeros((768, 1024, 3), np.uint8)

    def __init__(self, cell, true):
        self.cell, self.true = cell, true

    def estimate(self, img):
        target = C.pose_from_T(C.T_from_pose(TAUGHT[LOOK]["tcp_pose"]) @ C.tool_delta_T(**self.true))
        c = C.correction_between(self.cell.state()["tcp_pose"], target)
        return {**{k: c[k] for k in ("dx_mm", "dy_mm", "dz_mm", "dyaw_deg")}, "conf": 0.9}


class EffortCell(FakeCell):
    """effort J2 rises by `jam` Nm from the 5th move of the insert phase on (the plug meets resistance in the port); jam_once: only on
    the first try. The stage's phase is mirrored into the cell by the make_insert_round wrapper."""

    def __init__(self, *a, jam=0.0, jam_once=True, **kw):
        super().__init__(*a, **kw)
        self.jam, self.jam_once, self.phase, self.n_phase, self.tries_jammed = jam, jam_once, None, 0, 0

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        self.n_phase += 1
        return super().move_j(joints, speed, acceleration)

    def state(self):
        s = super().state()
        e = [1.0, 2.0, 1.5, 0.5, 0.3, 0.1]
        if self.jam and self.phase == "insert" and self.n_phase >= 5 and not (self.jam_once and self.tries_jammed > 1):
            e[1] += self.jam
        s["effort"] = e
        return s


def make_insert_round(tmp_path, true=None, cell=None, monkeypatch=None, **cfg):
    r, cell0, est = make_round(tmp_path, {"dx_mm": 0.5, "dy_mm": -0.3, "dz_mm": 0, "dyaw_deg": 0.2})
    if cell is not None:
        r.cell, est.cell = cell, cell
    r.frames = Cam1Frames(r.cell)
    r.cfg.update({"insert": True, "port_prior": tmp_path / "prior_port.json", "port_refs": tmp_path / "port_refs", "no_port_cam2_steps": True, **cfg})
    pe = PortEstimator(r.cell, true or {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0})
    monkeypatch.setattr(IS.PortInsert, "estimator", lambda self: pe)
    monkeypatch.setattr(IS.PortInsert, "compare", lambda self, f, pose: None)
    orig = IS.PortInsert.run_steps

    def run_steps(self, steps, tr, phase, held=True):
        c = self.r.cell
        c.phase, c.n_phase = phase, 0
        if phase == "insert":
            c.tries_jammed = getattr(c, "tries_jammed", 0) + 1
        try:
            return orig(self, steps, tr, phase, held)
        finally:
            c.phase = None
    monkeypatch.setattr(IS.PortInsert, "run_steps", run_steps)
    return r, r.cell, pe


# ---------------------------------------------------------------- geometry
def test_axes_report_pull_mirror_vs_taught():
    a = IS.axes_report(TAUGHT)
    assert 30 < a["angle_deg"] < 45 and 21 < a["taught_depth_mm"] < 23


def test_plan_line_reaches_the_corrected_targets_in_small_slow_steps():
    f = fk()
    L = C.T_from_pose(C.pose_from_T(np.eye(4)))
    L[:3, 3] = [0.0008, -0.0005, 0.0003]
    wps = [(n, IS.corrected(TAUGHT, n, L, 0.5), C.T_from_pose(TAUGHT[n]["tcp_pose"]), n) for n in ("insert", "lin_insert_final", "lin_insert_deep")]
    q0 = R.correct.transfer_plan(TAUGHT["insert"]["joints"], TAUGHT["insert"]["tcp_pose"], L, 0.5, fk=f)["q_target"]
    steps, bad = IS.plan_line(f, TAUGHT, q0, wps, 1.0, 1.0, 3.0, "insert")
    assert not bad
    assert all(s["dist_mm"] <= 1.0 + 1e-6 and s["rot_deg"] <= 1.0 + 1e-6 for s in steps)
    for s in steps:   # the joint speed keeps the TCP at <= 3 mm/s
        dq = max(abs(a - b) for a, b in zip(s["q"], q0))
        assert s["dist_mm"] / (dq / s["speed"] if dq > 0 else 1e9) <= 3.0 * 1.01   # dist_mm is rounded to 1 um
        q0 = s["q"]
    anchored = IS.anchor(f, TAUGHT, "lin_insert_deep") @ f(np.array(steps[-1]["q"]))
    assert np.linalg.norm(anchored[:3, 3] - wps[-1][1][:3, 3]) * 1000 < 0.25


def test_axis_check_per_axis():
    ok, ax = IS.axis_check({"dx_mm": 0.3, "dy_mm": -0.6, "dz_mm": 0, "dyaw_deg": 1.0}, {"observable": False, "reason": "x"})
    assert not ok and ax["y_mm"]["ok"] is False and ax["x_mm"]["ok"] and ax["z_mm"]["observable"] is False and ax["tilt_deg"]["ok"] is None
    ok, ax = IS.axis_check({"dx_mm": 0.3, "dy_mm": 0.2, "dz_mm": 0, "dyaw_deg": 1.0}, {"observable": True, "tilt_deg": 3.0})
    assert not ok and ax["tilt_deg"]["ok"] is False


# ---------------------------------------------------------------- the stage
def test_insert_round_aims_inserts_verifies_releases_and_learns(tmp_path, monkeypatch):
    r, cell, pe = make_insert_round(tmp_path, true={"dx_mm": 1.2, "dy_mm": -0.8, "dz_mm": 0.0, "dyaw_deg": 0.0}, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    ins = rec["insert"]
    tr = ins["tries"][0]
    assert tr["result"] == "inserted and released" and len(ins["tries"]) == 1
    assert len(tr["corrections"]) >= 1 and tr["looks"][-1]["ready"]
    assert tr["verify"]["inserted"] and abs(tr["verify"]["depth_mm"] - tr["verify"]["planned_depth_mm"]) < 1.0
    ops = [(o["op"], o["decision"]) for o in rec["ops"]]
    for want in [("before_insert", "correct"), ("before_insert", "proceed"), ("insert_step", "proceed"), ("after_insert", "proceed"),
                 ("after_release", "proceed")]:
        assert want in ops
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"]) and cell.width >= 0.02   # left, gripper open
    assert (tmp_path / "prior_port.json").is_file()
    lines = "\n".join(IS.report_lines(rec, R.fmt))
    assert "port look 0" in lines and "verify: inserted True" in lines


def test_jam_backs_out_and_retries(tmp_path, monkeypatch):
    cell = EffortCell(TAUGHT, fk(), start=C.HOVER, jam=0.7)
    r, cell, pe = make_insert_round(tmp_path, cell=cell, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    tries = rec["insert"]["tries"]
    assert len(tries) == 2 and tries[0]["result"].startswith("back out") and "effort rise" in tries[0]["result"]
    assert ("insert_step", "back_out") in [(o["op"], o["decision"]) for o in rec["ops"]]


def test_three_misses_carry_back_and_put_back(tmp_path, monkeypatch):
    cell = EffortCell(TAUGHT, fk(), start=C.HOVER, jam=0.7, jam_once=False)
    r, cell, pe = make_insert_round(tmp_path, cell=cell, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "3 tries" in rec["reason"]
    assert len(rec["insert"]["tries"]) == 3 and rec["insert"].get("putback_after_abort")
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"])
    assert (tmp_path / "failures_port.jsonl").read_text().count("\n") == 3


def test_effort_spike_is_an_anomaly_not_a_retry(tmp_path, monkeypatch):
    cell = EffortCell(TAUGHT, fk(), start=C.HOVER, jam=5.0)
    r, cell, pe = make_insert_round(tmp_path, cell=cell, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "effort spike" in rec["reason"]
    assert len(rec["insert"]["tries"]) == 1
    assert ("insert_step", "abort") in [(o["op"], o["decision"]) for o in rec["ops"]]


def test_misaligned_view_never_inserts(tmp_path, monkeypatch):
    """the port view is 20 mm off (beyond the 8 mm clamp): the aim never gets ready, no insert step is sent, the plug is put back"""
    r, cell, pe = make_insert_round(tmp_path, true={"dx_mm": 20.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0}, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail"
    assert not [o for o in rec["ops"] if o["op"] == "insert_step"]
    assert ("before_insert", "back_out") in [(o["op"], o["decision"]) for o in rec["ops"]]
