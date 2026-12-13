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


NAN6 = [float("nan")] * 6


class LoadCell(FakeCell):
    """the real cell's state() shape (2026-12-12 recordings, run 0254 S1): a finite motor `current` (A) and `effort` as given (default all
    NaN, the plan's worst case). spike_move: the n-th move of the insert phase takes `spike_s` seconds and the current of J2 is raised by
    `spike` while it runs (the monitored move polls state() and the watch can stop the arm mid-move). current=None: no current field."""

    def __init__(self, *a, current=(0.31, 2.895, -1.117, 0.04, -0.06, -0.03), effort=NAN6, spike=0.0, spike_move=3, spike_s=0.7, **kw):
        super().__init__(*a, **kw)
        self.current, self.effort = current, effort
        self.spike, self.spike_move, self.spike_s = spike, spike_move, spike_s
        self.phase, self.n_phase, self.in_spike = None, 0, False

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        self.n_phase += 1
        if self.spike and self.phase == "insert" and self.n_phase == self.spike_move:
            import time as _t
            self.in_spike = True
            t_end = _t.time() + self.spike_s
            while _t.time() < t_end and not any(e[0] == "stop" for e in self.events):
                _t.sleep(0.01)
            self.in_spike = False
            if any(e[0] == "stop" for e in self.events):
                return "stopped"
        return super().move_j(joints, speed, acceleration)

    def state(self):
        s = super().state()
        if self.current is not None:
            c = list(self.current)
            if self.in_spike:
                c[1] += self.spike
            s["current"] = c
        if self.effort is not None:
            s["effort"] = list(self.effort)
        return s


def make_insert_round(tmp_path, true=None, cell=None, monkeypatch=None, **cfg):
    r, cell0, est = make_round(tmp_path, {"dx_mm": 0.5, "dy_mm": -0.3, "dz_mm": 0, "dyaw_deg": 0.2})
    if cell is None:   # F1: the insert needs a finite load signal; the default cell reports the real cell's finite current
        cell = LoadCell(TAUGHT, fk(), start=C.HOVER)
    if cell is not None:
        r.cell, est.cell = cell, cell
    r.frames = Cam1Frames(r.cell)
    no_prof = cfg.pop("_no_seat_profile", False)
    r.cfg.update({"insert": True, "port_prior": tmp_path / "prior_port.json", "port_refs": tmp_path / "port_refs", "no_port_cam2_steps": True, **cfg})
    cfg["_no_seat_profile"] = no_prof
    pe = PortEstimator(r.cell, true or {"dx_mm": 0.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0})
    monkeypatch.setattr(IS.PortInsert, "estimator", lambda self: pe)
    monkeypatch.setattr(IS.PortInsert, "compare", lambda self, f, pose: None)
    if not cfg.pop("_no_seat_profile", False):   # the cell refuses to insert without a seated profile: tests get a flat one
        monkeypatch.setattr(IS, "load_seat_profile", lambda path=None: [(0.0, [0.0] * 6), (IS.SEAT_WINDOW_MM, [0.0] * 6)])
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


# ---------------------------------------------------------------- F1: the load watch fails closed
def test_load_of_prefers_finite_current_and_treats_nan_as_missing():
    cur = [0.31, 2.895, -1.117, 0.04, -0.06, -0.03]
    assert IS.load_of({"current": cur, "effort": [0.0, 39.9, -14.4, -0.15, -0.52, 0.0]}) == ("current", cur)
    assert IS.load_of({"current": cur, "effort": NAN6}) == ("current", cur)
    assert IS.load_of({"current": NAN6, "effort": [1, 2, 3, 4, 5, 6]})[0] == "effort"
    assert IS.load_of({"current": [1, 2, float("inf"), 4, 5, 6], "effort": NAN6}) == (None, None)
    assert IS.load_of({"current": None, "effort": None}) == (None, None)
    assert IS.load_of({"current": [1, 2, 3]}) == (None, None)
    assert IS.load_of({"current": cur, "effort": [1] * 6}, kind="effort")[0] == "effort"


def test_nan_effort_with_real_current_a_current_spike_stops_the_arm(tmp_path, monkeypatch):
    """(a) effort all NaN, current finite: a current spike of 4x the baseline (floor 0.3 A -> +1.2 A on J2) during an insert step stops
    the arm (cell.stop) and the round is an anomaly, not a retry"""
    cell = LoadCell(TAUGHT, fk(), start=C.HOVER, spike=4 * IS.EFFORT_FLOOR)
    r, cell, pe = make_insert_round(tmp_path, cell=cell, monkeypatch=monkeypatch)
    rec = r.run(1)
    ins = rec["insert"]
    assert ins["load_signal"]["kind"] == "current"
    assert ins["tries"][0]["effort_baseline"] == [IS.EFFORT_FLOOR] * 6
    assert ("stop",) in cell.events
    assert rec["outcome"] == "hard_fail" and "effort spike" in rec["reason"] and "current" in rec["reason"]
    assert len(ins["tries"]) == 1 and ("insert_step", "abort") in [(o["op"], o["decision"]) for o in rec["ops"]]
    assert "load signal: current (A)" in "\n".join(IS.report_lines(rec, R.fmt))


@pytest.mark.parametrize("current,effort", [(None, None), (NAN6, NAN6), (None, NAN6), ([0.3, float("inf"), 0, 0, 0, 0], None)])
def test_no_finite_load_signal_aborts_before_any_insert_step(tmp_path, monkeypatch, current, effort):
    """(b) current and effort NaN, inf or absent: op before_insert abort ("no load signal"), no transfer or insert step is sent, the plug
    is carried back held and put back"""
    cell = LoadCell(TAUGHT, fk(), start=C.HOVER, current=current, effort=effort)
    r, cell, pe = make_insert_round(tmp_path, cell=cell, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "no load signal" in rec["reason"]
    ops = [(o["op"], o["decision"]) for o in rec["ops"]]
    assert ("before_insert", "abort") in ops and ("before_insert", "proceed") not in ops
    assert not [o for o in rec["ops"] if o["op"] == "insert_step"]
    tr = rec["insert"]["tries"][0]
    assert not tr["steps"] and "plan" not in tr
    assert rec["insert"].get("putback_after_abort") and np.allclose(cell.q, TAUGHT[C.HOVER]["joints"])
    assert "load signal: NONE" in "\n".join(IS.report_lines(rec, R.fmt))


def test_no_load_watch_override_is_refused_on_the_cell_and_allowed_in_the_sim(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_BACKEND", "cell")
    cell = LoadCell(TAUGHT, fk(), start=C.HOVER, current=None, effort=NAN6)
    r, cell, pe = make_insert_round(tmp_path, cell=cell, monkeypatch=monkeypatch, insert_no_load_watch=True)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "refused outside the sim" in rec["reason"]
    assert not [o for o in rec["ops"] if o["op"] == "insert_step"]

    monkeypatch.setenv("VISION_BACKEND", "sim")
    (tmp_path / "sim").mkdir()
    cell = LoadCell(TAUGHT, fk(), start=C.HOVER, current=None, effort=NAN6)
    r, cell, pe = make_insert_round(tmp_path / "sim", cell=cell, monkeypatch=monkeypatch, insert_no_load_watch=True)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert "NO LOAD WATCH" in rec["insert"]["load_signal"]["note"]
    assert "--insert-no-load-watch GIVEN" in "\n".join(IS.report_lines(rec, R.fmt))


def test_nan_baseline_is_no_baseline_and_aborts_before_the_insert_steps(tmp_path, monkeypatch):
    """the gate sees a current, but no transfer step yields a finite peak: no insert step is sent, the executed transfer is backed out"""
    cell = LoadCell(TAUGHT, fk(), start=C.HOVER)
    r, cell, pe = make_insert_round(tmp_path, cell=cell, monkeypatch=monkeypatch)
    orig = IS.PortInsert.load_gate

    def gate_then_lose(self):
        orig(self)
        self.r.cell.current = None   # the signal disappears after the gate
    monkeypatch.setattr(IS.PortInsert, "load_gate", gate_then_lose)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "baseline" in rec["reason"]
    assert not [o for o in rec["ops"] if o["op"] == "insert_step"]
    assert rec["insert"]["tries"][0]["backed_out_steps"] > 0


# ---------------------------------------------------------------- F8: tilt advisory, aim-only
def _grating(theta_deg, size, period=24.0):
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    t = math.radians(theta_deg)
    g = 128 + 100 * np.sin(2 * math.pi * (x * math.cos(t) + y * math.sin(t)) / period)
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)


def test_plug_tilt_estimator_reads_a_synthetic_3_deg_rotation():
    """two synthetic crops (a grating at 30 deg and at 33 deg, analytic, no border artefacts): 3 deg in, 3 +- 0.5 deg out"""
    import align
    ref, cur = _grating(30.0, align.GOAL_SIZE), _grating(33.0, align.GOAL_SIZE)
    t = IS.plug_tilt(cur, ref)
    assert t["observable"] and min(t["coherence"]) >= IS.TILT_MIN_COH
    assert t["tilt_deg"] == pytest.approx(3.0, abs=0.5)
    assert IS.plug_tilt(ref, cur)["tilt_deg"] == pytest.approx(-3.0, abs=0.5)


def _tilts(monkeypatch, seq):
    """plug_tilt answers from seq (then 0 deg observable): deg values, None = not observable"""
    it = iter(seq)

    def fake(cur, ref):
        v = next(it, 0.0)
        if v is None:
            return {"observable": False, "tilt_deg": 5.0, "coherence": [0.2, 0.2], "reason": "edge coherence 0.20 < 0.5 (ASSUMED)"}
        return {"observable": True, "tilt_deg": v, "coherence": [0.9, 0.9], "reason": None}
    monkeypatch.setattr(IS, "plug_tilt", fake)


def test_a_single_tilt_look_is_advisory_and_the_insert_goes_on(tmp_path, monkeypatch):
    _tilts(monkeypatch, [3.0, 0.5, None])   # over once, the re-look clears it; not observable never counts
    r, cell, pe = make_insert_round(tmp_path, true={"dx_mm": 1.2, "dy_mm": -0.8, "dz_mm": 0.0, "dyaw_deg": 0.0}, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    tr = rec["insert"]["tries"][0]
    assert len(tr["tilt_advisory"]) == 1 and tr["looks"][1]["tag"].endswith("_tilt1") and tr["result"] == "inserted and released"
    assert "tilt advisory" in "\n".join(IS.report_lines(rec, R.fmt))


def test_tilt_confirmed_on_two_consecutive_looks_aborts_before_the_insert(tmp_path, monkeypatch):
    _tilts(monkeypatch, [3.0, -2.6])
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "2 consecutive looks" in rec["reason"]
    assert not [o for o in rec["ops"] if o["op"] == "insert_step"]
    assert ("before_insert", "abort") in [(o["op"], o["decision"]) for o in rec["ops"]]
    assert rec["insert"].get("putback_after_abort")


def test_tilt_not_observable_never_aborts(tmp_path, monkeypatch):
    _tilts(monkeypatch, [None] * 10)
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert not rec["insert"]["tries"][0].get("tilt_advisory")


def test_aim_only_aims_logs_and_carries_back_held_without_an_insert_step(tmp_path, monkeypatch):
    r, cell, pe = make_insert_round(tmp_path, true={"dx_mm": 1.2, "dy_mm": -0.8, "dz_mm": 0.0, "dyaw_deg": 0.0}, monkeypatch=monkeypatch,
                                    insert_aim_only=True)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    ops = [(o["op"], o["decision"]) for o in rec["ops"]]
    assert ("before_insert", "aim_only") in ops and ("before_insert", "proceed") not in ops
    assert not [o for o in rec["ops"] if o["op"] in ("insert_step", "after_insert", "after_release")]
    ev = next(o for o in rec["ops"] if o["decision"] == "aim_only")["evidence"]
    assert ev["ready"] and ev["corrections"] >= 1 and ev["load"]["kind"] == "current"
    tr = rec["insert"]["tries"][0]
    assert tr["result"].startswith("aim only") and not tr["steps"] and tr["end"]["plug_held"]
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"]) and R.grip_ok(cell.gripper_state())
    assert not (tmp_path / "prior_port.json").exists() and not rec["insert"].get("putback_after_abort")
    assert "--insert-aim-only" in "\n".join(IS.report_lines(rec, R.fmt))


def test_cli_flags():
    import argparse
    ap = argparse.ArgumentParser()
    IS.add_cli(ap)
    assert IS.cfg_from_args(ap.parse_args(["--insert-aim-only"])) == {"insert_aim_only": True, "insert_no_load_watch": False, "port_local": True,
                                                                     "ws_write_refs": False}
    assert IS.cfg_from_args(ap.parse_args(["--ws-write-refs"]))["ws_write_refs"] is True
    assert IS.cfg_from_args(ap.parse_args(["--no-port-local"]))["port_local"] is False
    assert IS.cfg_from_args(ap.parse_args(["--insert-no-load-watch"]))["insert_no_load_watch"]


def test_aim_only_aim_failure_carries_back_held_without_the_putback(tmp_path, monkeypatch):
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch, insert_aim_only=True)
    pe.estimate = lambda img: {"error": "no port in view"}
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "aim-only: the aim failed" in rec["reason"]
    assert not [o for o in rec["ops"] if o["op"].startswith("putback") or o["op"] in ("insert_step", "after_put_back")]
    assert ("before_insert", "aim_only") in [(o["op"], o["decision"]) for o in rec["ops"]]
    assert not (tmp_path / "failures_port.jsonl").exists() and not rec["insert"].get("putback_after_abort")
    assert np.allclose(cell.q, TAUGHT[C.HOVER]["joints"]) and R.grip_ok(cell.gripper_state())


def test_aim_only_confirmed_tilt_also_carries_back_held(tmp_path, monkeypatch):
    _tilts(monkeypatch, [3.0, 3.0])
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch, insert_aim_only=True)
    rec = r.run(1)
    assert rec["outcome"] == "hard_fail" and "consecutive looks" in rec["reason"]
    assert not [o for o in rec["ops"] if o["op"].startswith("putback")] and np.allclose(cell.q, TAUGHT[C.HOVER]["joints"])


# ---- port-local registration (coordinator 2026-12-13, B-real: the whole scene saw ~45 % / 26 % of a real port shift)
def _textured(h=720, w=960, seed=3):
    import cv2
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur((rng.random((h, w)) * 255).astype(np.uint8), (0, 0), 3)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_port_local_recovers_a_shift_of_the_roi_only():
    import cv2
    goal = _textured()
    roi = (200, 150, 420, 330)
    cur = goal.copy()
    dx, dy = 6.0, -4.0     # only the port region moves (the board around it stays)
    x0, y0, x1, y1 = roi
    patch = _textured(seed=9)[0:400, 0:500]
    goal[y0 - 30:y1 + 30, x0 - 30:x1 + 30] = patch[: y1 - y0 + 60, : x1 - x0 + 60]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(patch, M, (patch.shape[1], patch.shape[0]), borderMode=cv2.BORDER_REFLECT)
    cur = goal.copy()
    cur[y0 - 30:y1 + 30, x0 - 30:x1 + 30] = moved[: y1 - y0 + 60, : x1 - x0 + 60]
    J = np.array([[2.0, 0.0], [0.0, 2.0]])   # px per mm
    pl = IS.PortLocal(goal, roi, {"Jinv": np.linalg.inv(J).tolist()})
    o = pl.shift_px(cur)
    assert abs(o["dx_px"] - dx) <= 0.1 * abs(dx) and abs(o["dy_px"] - dy) <= 0.1 * abs(dy), o
    est = pl.estimate(cur)
    # px_to_mm: the tool move that cancels the offset = Jinv @ (-shift)
    assert abs(est["dx_mm"] + dx / 2.0) <= 0.1 * abs(dx / 2.0) and abs(est["dy_mm"] + dy / 2.0) <= 0.1 * abs(dy / 2.0), est
    from servo import offset as off
    whole = off.estimate_offset(cur, goal)   # the scene estimate sees much less of it
    assert math.hypot(whole["dx_px"], whole["dy_px"]) < 0.9 * math.hypot(dx, dy)


# the world model moved the board (station now, sim-world 4ff44c4 / 394968b): the port projections are checked at the poses of the program
# retargeted to that world (retarget_program.py --to-world from j6short: FK(q) and the port move by the same D, so the tool-to-port relation,
# hence the pixels, are the run-5 ones)
WORLD_PROGRAM = "programs/pullplace-reference-world-1014"


def test_projected_port_roi_holds_port_a_at_lin_pre_insert():
    T = C.taught_poses(WORLD_PROGRAM)
    x0, y0, x1, y1 = IS.project_port_roi(T["lin_pre_insert"]["joints"], (960, 720))
    assert x0 < 277 < x1 and y0 < 248 < y1, (x0, y0, x1, y1)   # port_a projects to (277, 248) at 960x720 (world model, cam2 calibration)
    assert (x1 - x0) * (y1 - y0) >= IS.PORT_ROI_MIN_PX
    assert x0 <= 170 and y0 <= 110 and x1 >= 340 and y1 >= 270, (x0, y0, x1, y1)   # covers the NIC card (sim render, 960x720), not only the cage mouth


# ---- jam watch (coordinator decision 2026-12-13; numbers PROVISIONAL)
def _jam_data():
    import json
    return json.loads((pathlib.Path(__file__).resolve().parent / "test_data_jam_sim.json").read_text())


def _replay(seq, profile, stop_reading=None):
    """feed recorded per-step loads through jam_check -> (index of the first stopping step or None, reason)"""
    base = [0.3] * 6
    e_ins0 = seq[0][1]
    prev = e_ins0
    for k, (rem, peak) in enumerate(seq):
        e = peak if peak is not None else [a + b for a, b in zip(prev, stop_reading)]
        why = IS.jam_check(e, prev, e_ins0, rem, profile, base, prev)
        if why:
            return k, why
        prev = e
    return None, None


def _profile_of(seq):
    b0 = seq[0][1]
    return sorted((rem, [a - b for a, b in zip(p, b0)]) for rem, p in seq if p)


def test_jam_rules_pass_the_clean_insert_A():
    d = _jam_data()
    k, why = _replay(d["A_0315"], _profile_of(d["A_0315"]))
    assert k is None, why


def test_jam_rules_stop_0427_at_the_latest_at_its_stop_point():
    d = _jam_data()
    seq = d["jam_0427"]
    k, why = _replay(seq, _profile_of(d["A_0315"]), stop_reading=[0.1, 1.07, 0.81, 0.07, 0.0, 0.0])
    assert k is not None and k <= len(seq) - 1, why


def test_a_synthetic_early_contact_stops_at_its_step():
    d = _jam_data()
    seq = [list(s) for s in d["A_0315"]]
    hit = 4   # the 5th insert step, well before the seat window
    assert seq[hit][0] > IS.SEAT_WINDOW_MM
    for s in seq[hit:]:
        s[1] = [v + (0.3 if j in (1, 3) else 0.0) for j, v in enumerate(s[1])]   # +0.3 A on J2 and J4 from step 5 on (contact)
    k, why = _replay(seq, _profile_of(d["A_0315"]))
    assert k == hit, (k, why)


def test_jam_window_uses_the_seated_profile_and_the_stall_rule_constants():
    prof = [(0.0, [0, 1.0, 0, 0, 0, 0]), (3.0, [0, 0.0, 0, 0, 0, 0])]
    e0 = [0.3, 2.0, 1.0, 0.5, 0.5, 0.1]
    ok = [0.3, 3.0, 1.0, 0.5, 0.5, 0.1]        # the expected seat rise at the bottom
    bad = [0.3, 3.4, 1.0, 0.5, 0.5, 0.1]       # 0.4 A over the profile
    assert IS.jam_check(ok, ok, e0, 0.0, prof) is None
    assert "seat window" in IS.jam_check(bad, bad, e0, 0.0, prof)
    assert IS.SEAT_STALL_MM == 0.3 and IS.JAM_STEP_RISE_A == 0.25 and IS.JAM_CUM_RISE_A == 0.4


def test_seat_profile_is_loaded_and_used_in_the_insert_path(tmp_path, monkeypatch):
    """security review of dc73e47: the seated profile must really be loaded and reach the in-window jam rule"""
    prof = [(0.0, [0.0, 0.5, 0.0, 0.0, 0.0, 0.0]), (IS.SEAT_WINDOW_MM, [0.0] * 6)]
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    monkeypatch.setattr(IS, "load_seat_profile", lambda path=None: prof)
    seen = []
    orig = IS.jam_check

    def spy(e, e_prev, e_ins0, remaining_mm, profile=None, baseline=None, e_step0=None):
        seen.append((remaining_mm, profile))
        return orig(e, e_prev, e_ins0, remaining_mm, profile, baseline, e_step0)
    monkeypatch.setattr(IS, "jam_check", spy)
    rec = r.run(1)
    assert rec["insert"]["seat_profile"] == str(IS.seat_profile_file())
    assert any(p is prof for _, p in seen), "the seated profile never reached jam_check"
    assert any(rem is not None and rem <= IS.SEAT_WINDOW_MM for rem, _ in seen), "no reading inside the seat window"


def test_missing_seat_profile_on_the_cell_aborts_before_the_first_insert_step(tmp_path, monkeypatch):
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch, _no_seat_profile=True)
    monkeypatch.setattr(IS, "load_seat_profile", lambda path=None: None)
    rec = r.run(1)
    ins = rec["insert"]
    assert ins["seat_profile"] == "missing"
    assert ("before_insert", "abort") in [(o["op"], o["decision"]) for o in rec["ops"]]
    assert not any(st.get("step", "").startswith("insert ") for t in ins["tries"] for st in t.get("steps", []))


def test_analytic_port_jacobian_at_lin_pre_insert():
    """regression on the derived value (B-real 0451): the card points at the port depth, not the blended probe J"""
    T = C.taught_poses(WORLD_PROGRAM)
    fit = IS.analytic_port_jacobian(T["lin_pre_insert"]["joints"], T["lin_pre_insert"]["tcp_pose"], (960, 720))
    J = np.array(fit["J"])
    assert np.allclose(J, [[1.63, 0.36], [-0.34, 1.82]], atol=0.15), J
    assert fit["cond"] < 3


def test_near_card_shift_with_a_far_background_needs_the_near_jacobian():
    """two depths: the probe moves both the near card (J_near) and the far background (J_far); a port shift moves only the card.
    The estimate with the near J recovers the shift within 10 %; a blended J over-estimates it (the 0451 finding)."""
    import cv2
    J_near, J_far = np.array([[1.6, 0.0], [0.0, 1.8]]), np.array([[0.9, 0.0], [0.0, 0.6]])
    goal = _textured(seed=5)
    roi = (200, 150, 420, 330)
    x0, y0, x1, y1 = roi
    card = _textured(seed=11)[0:400, 0:500]
    goal[y0:y1, x0:x1] = card[: y1 - y0, : x1 - x0]
    true_mm = np.array([1.5, -1.0])
    sh = -(J_near @ true_mm)            # px_to_mm convention: the tool move that cancels the shift = Jinv @ (-shift)
    M = np.float32([[1, 0, sh[0]], [0, 1, sh[1]]])
    moved = cv2.warpAffine(card, M, (card.shape[1], card.shape[0]), borderMode=cv2.BORDER_REFLECT)
    cur = goal.copy()
    cur[y0:y1, x0:x1] = moved[: y1 - y0, : x1 - x0]
    near = IS.PortLocal(goal, (x0 + 10, y0 + 10, x1 - 10, y1 - 10), {"Jinv": np.linalg.inv(J_near).tolist()}).estimate(cur)
    assert abs(near["dx_mm"] - true_mm[0]) <= 0.15 and abs(near["dy_mm"] - true_mm[1]) <= 0.15, near
    J_blend = (J_near + J_far) / 2
    blend = IS.PortLocal(goal, (x0 + 10, y0 + 10, x1 - 10, y1 - 10), {"Jinv": np.linalg.inv(J_blend).tolist()}).estimate(cur)
    assert abs(blend["dx_mm"]) > 1.2 * abs(true_mm[0]) and abs(blend["dy_mm"]) > 1.2 * abs(true_mm[1]), blend


# ---- jam watch over J1-J5 (sim-world 2026-12-13: a side contact with the cage shows on J1 / J5, hardly on J2)
def test_a_side_contact_on_J1_alone_stops():
    d = _jam_data()
    seq = [list(s) for s in d["A_0315"]]
    hit = 4
    for s in seq[hit:]:
        s[1] = [v + (0.45 if j == 0 else 0.0) for j, v in enumerate(s[1])]   # J1 only (a J2-J5 watch misses it)
    k, why = _replay(seq, _profile_of(d["A_0315"]))
    assert k == hit and "J1" in why, (k, why)


def test_the_J1_J5_sum_catches_a_contact_spread_over_joints():
    e0 = [0.3, 2.3, 1.2, 0.7, 0.9, 0.1]
    e = [v + (0.15 if j < 5 else 0.0) for j, v in enumerate(e0)]   # 0.15 A on each of J1-J5: no joint over 0.4, sum 0.75
    why = IS.jam_check(e, e0, e0, 10.0)
    assert why is not None and "sum" in why, why
    small = [v + (0.1 if j < 5 else 0.0) for j, v in enumerate(e0)]   # sum 0.5 < JAM_CUM_SUM_A
    assert IS.jam_check(small, e0, e0, 10.0) is None
    assert IS.JAM_CUM_JOINTS == (0, 1, 2, 3, 4)


def test_the_seat_window_sum_rule():
    prof = [(0.0, [0.0] * 6), (3.0, [0.0] * 6)]
    e0 = [0.3, 2.0, 1.0, 0.5, 0.5, 0.1]
    e = [v + (0.2 if 1 <= j <= 3 else 0.0) for j, v in enumerate(e0)]   # 0.2 A on J2-J4 (axial; J1 / J5 have the lateral rule): sum 0.6 > 0.5
    why = IS.jam_check(e, e, e0, 1.0, prof)
    assert why is not None and "sum" in why, why


def test_contact_log_reports_the_sim_contact_peaks_and_the_load_rise():
    trace = [{"t": 0.1, "position": [0.0] * 6, "contact_part": [0.0] * 6, "contact_force": [0.0, 0.0, 0.0]},
             {"t": 0.2, "position": [0.0] * 6, "contact_part": [1.2, 0.1, 0, 0, 0.8, 0], "contact_force": [30.0, 0.0, 40.0]}]
    end = {"current_contact_part_sim": [1.0, 0.1, 0, 0, 0.7, 0], "contact_force_n_sim": [3.0, 0.0, 4.0], "position": [0.0] * 6}
    out = IS.contact_log(trace, end, [1.3, 2.0, 1.0, 0.5, 1.2, 0.1], [0.3, 2.0, 1.0, 0.5, 0.5, 0.1])
    assert out["contact_part_peak"][0] == 1.2 and out["contact_part_peak"][4] == 0.8
    assert out["contact_force_peak_n"] == 50.0
    assert out["load_rise"][0] == 1.0 and out["contact_first_t"] == 0.2
    assert IS.contact_log([], {}, None) == {}   # the cell: no sim fields, no load -> nothing


# ---- --ws-write-refs (sim only): per-pose cam1 workspace references written where the round stands
def test_transfer_segment_end_names_the_pose_reached():
    assert IS.transfer_segment_end("transfer lin_pre_insert->lin_at_port2 7/7") == "lin_at_port2"
    assert IS.transfer_segment_end("transfer lin_at_port2->insert 3/3") == "insert"
    assert IS.transfer_segment_end("transfer lin_at_port2->insert 2/3") is None
    assert IS.transfer_segment_end("insert insert->lin_insert_final 12/12") == "lin_insert_final"


def test_ws_write_ref_is_a_noop_on_the_cell_and_without_the_flag(tmp_path, monkeypatch):
    import subprocess
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    r.dry = False
    monkeypatch.setenv("VISION_BACKEND", "cell")
    r.cfg["ws_write_refs"] = True
    assert r.ws_write_ref("lin_insert_deep") is None          # the cell: never
    monkeypatch.setenv("VISION_BACKEND", "sim")
    r.cfg["ws_write_refs"] = False
    assert r.ws_write_ref("lin_insert_deep") is None          # sim without the flag: never
    assert r.ws_write_ref("home") is None and not called


def test_ws_write_ref_writes_only_a_missing_sim_pose_reference(tmp_path, monkeypatch):
    import subprocess
    import types
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd) or types.SimpleNamespace(returncode=0, stdout="wrote x", stderr=""))
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    r.dry = False
    monkeypatch.setenv("VISION_BACKEND", "sim")
    monkeypatch.delenv("WORKSPACE_REF", raising=False)
    r.cfg["ws_write_refs"] = True
    r.rec = {}   # the round's record (made by Round.run)
    sys.path.insert(0, str(R.WORKSPACE_CLEAR.parent))
    import workspace_clear as wsc
    monkeypatch.setattr(wsc, "ref_for_pose", lambda pose, refs=None: (pathlib.Path("h.jpg"), "home", pose == "lin_retreat"))
    assert r.ws_write_ref("lin_retreat") == 0 and calls[-1][-3:] == ["--write-ref", "--pose", "lin_retreat"]
    assert r.ws_write_ref("lin_insert_deep") is None and len(calls) == 1   # has its own reference: kept
    assert r.rec["ws_refs_written"] == [{"pose": "lin_retreat", "rc": 0, "line": "wrote x"}]


# ---- seat_profile.py: the seated profile from a clean insert (step peaks against the first insert step)
def test_seat_profile_built_from_a_clean_try_passes_its_own_replay(tmp_path):
    import json
    import seat_profile as SP
    e0 = [0.3, 2.3, 1.2, 0.7, 0.9, 0.1]
    steps = []
    for i, rem in enumerate([6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]):
        seat = max(0.0, 3.0 - rem) * 0.5           # the seat rise in the last 3 mm (J2)
        end = [v + (seat if j == 1 else 0.0) for j, v in enumerate(e0)]
        peak = [v + (0.05 if j == 1 and seat else 0.0) for v, j in zip(end, range(6))]
        steps.append({"step": f"insert insert->lin_insert_deep {i + 1}/7", "remaining_mm": rem, "load_end": end,
                      "load_rise": [a - b for a, b in zip(end, e0)], "load_abs_peak": peak})
    rec = {"round_id": "t/r1", "insert": {"tries": [{"steps": [{"step": "transfer a->b 1/1"}] + steps}]}}
    p = tmp_path / "rounds.jsonl"
    p.write_text(json.dumps(rec) + "\n")
    out = tmp_path / "prof.json"
    assert SP.main([str(p), "--out", str(out)]) == 0
    prof = IS.load_seat_profile(out)
    assert abs(IS.profile_at(prof, 0.0)[1] - 1.55) < 1e-6        # the PEAK at the bottom, not the end value 1.5
    # the same insert with +0.4 A on J1 at the bottom stops in the window
    e = [v + (0.4 if j == 0 else 0.0) for j, v in enumerate(steps[-1]["load_end"])]
    assert "seat window" in IS.jam_check(e, e, e0, 0.0, prof)


def test_port_refs_are_kept_per_backend(tmp_path, monkeypatch):
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    st = IS.PortInsert.__new__(IS.PortInsert)
    st.cfg = {}
    monkeypatch.setenv("VISION_BACKEND", "sim")
    assert st.refs_dir().name == "sim" and st.refs_dir().parent.name == "port_refs"
    monkeypatch.setenv("VISION_BACKEND", "cell")
    assert st.refs_dir().name == "cell"


def test_port_goal_prefers_the_programs_own_sim_goal(tmp_path, monkeypatch):
    """station-now sim: the program's own goal (rendered in its scene) before the run-5 GOAL_PROGRAM goal; on the cell unchanged"""
    from servo import goals
    st = IS.PortInsert.__new__(IS.PortInsert)
    st.cfg, st.r = {}, type("R", (), {"cfg": {"program": "programs/pullplace-reference-world-1020"}})()
    monkeypatch.setenv("VISION_BACKEND", "sim")
    own = tmp_path / "own.jpg"
    monkeypatch.setattr(goals, "frame_path", lambda prog, pose, cam="cam2": own if prog == "pullplace-reference-world-1020" else "old")
    assert st.goal_path("lin_pre_insert") == own
    monkeypatch.setattr(goals, "frame_path", lambda prog, pose, cam="cam2": None if prog != IS.GOAL_PROGRAM else "old")
    assert st.goal_path("lin_pre_insert") == "old"
    monkeypatch.setenv("VISION_BACKEND", "cell")
    monkeypatch.setattr(goals, "frame_path", lambda prog, pose, cam="cam2": prog)
    assert st.goal_path("lin_pre_insert") == IS.GOAL_PROGRAM


# ---- (b) relative depth / stall / deviation (coordinator 2026-12-13: a constant controller / anchor bias must not read as depth)
def test_step_deltas_cancel_a_constant_bias():
    bias = np.array([0.0, 0.0, -0.0034])   # the 3.4 mm the SimCell report sat off the program's TCP
    tgt0, tgt1 = np.array([0.5, 0.0, 0.20]), np.array([0.5, 0.0, 0.199])
    rel = IS.step_deltas(tgt1, tgt0, tgt0 + bias, tgt1 + bias)
    assert np.allclose(rel["cmd"] - rel["meas"], 0.0) and rel["ref"] == "previous commanded target"
    first = IS.step_deltas(tgt1, None, tgt0 + bias, tgt1 + bias)
    assert first["ref"].startswith("measured start")


def test_verify_depth_is_the_travel_from_the_measured_entry(tmp_path, monkeypatch):
    st = IS.PortInsert.__new__(IS.PortInsert)
    bias = np.array([0.0, 0.0, -0.0034])
    entry, deep = np.array([0.57, 0.05, 0.186]), np.array([0.57, 0.05, 0.1642])
    st._entry_meas = entry + bias
    st.state = lambda: {"tcp_pose": list(deep + bias) + [0, 0, 0, 1]}

    class Cell:
        def gripper_state(self):
            return {"width": 0.0119, "grip_detected": True}
    st.r = type("R", (), {"cell": Cell(), "still": lambda self, n, tag: ({}, None)})()
    st.M = type("M", (), {"grip_ok": staticmethod(lambda g: True)})
    st.compare = lambda f, pose: None
    st.cam1_check = lambda f, what: None
    st.peak_of = lambda tr: None
    plan = {"entry_tcp": list(entry), "deep_tcp": list(deep), "axis": [0.0, 0.0, -1.0], "depth_mm": 21.8}
    v = st.verify(plan, {"try": 1, "steps": []})
    assert abs(v["depth_mm"] - 21.8) < 1e-6 and v["tcp_dev_mm"] < 1e-6 and v["inserted"], v
    assert abs(v["depth_abs_mm"] - 25.2) < 1e-6   # the absolute value is kept in the log only


# ---- --capture-refs (coordinator 2026-12-13: the new cam1 mount's first real run)
def test_capture_refs_writes_every_pose_once_on_the_cell_with_the_flag(tmp_path, monkeypatch):
    import subprocess
    import types
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd) or types.SimpleNamespace(returncode=0, stdout="wrote x", stderr=""))
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    r.dry, r.rec = False, {}
    monkeypatch.setenv("VISION_BACKEND", "cell")
    assert r.ws_write_ref("home") is None and not calls          # no flag: never on the cell
    r.cfg["capture_refs"] = True
    assert r.ws_write_ref("home") == 0 and calls[-1][-4:] == ["--write-ref", "--pose", "home", "--capture-refs"]
    assert r.ws_write_ref("hover") == 0 and r.ws_write_ref("hover") is None and len(calls) == 2   # once per pose and run


def test_capture_seg_ref_copies_the_frame_and_archives_an_old_one(tmp_path, monkeypatch):
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    r.dry, r.rec = False, {}
    monkeypatch.setattr(C, "VISION", tmp_path)
    (tmp_path / "autorun" / "refs").mkdir(parents=True)
    monkeypatch.setenv("VISION_BACKEND", "cell")
    f = tmp_path / "f.jpg"
    f.write_bytes(b"new")
    assert r.capture_seg_ref("empty", {"cam1": str(f)}) is None   # no flag: nothing
    r.cfg["capture_refs"] = True
    old = tmp_path / "autorun" / "refs" / "cam1_empty_holder_cell.jpg"
    old.write_bytes(b"old")
    out = r.capture_seg_ref("empty", {"cam1": str(f)})
    assert out == old and old.read_bytes() == b"new" and len(list((tmp_path / "autorun" / "refs" / "oldmount").iterdir())) == 1
    assert r.rec["captured_refs"][0]["kind"] == "empty"


def test_workspace_clear_capture_refs_flag_is_needed_on_the_cell(tmp_path):
    import subprocess
    import os
    env = {k: v for k, v in os.environ.items() if k not in ("WORKSPACE_REF",)}
    env.update(VISION_BACKEND="cell")
    r = subprocess.run([sys.executable, str(R.WORKSPACE_CLEAR), "--write-ref", "--pose", "hover"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "REFUSED" in r.stdout


def test_bootstrap_upright_only_for_the_missing_reference_with_capture_refs(tmp_path, monkeypatch):
    r, cell, pe = make_insert_round(tmp_path, monkeypatch=monkeypatch)
    no_ref = {"decision": "retry", "checks": [{"name": "holder_upright", "value": "UNSURE", "ok": None,
                                               "reason": "no EMPTY reference for this backend / mount"}]}
    tilted = {"decision": "abort", "checks": [{"name": "holder_upright", "value": "NOT_UPRIGHT", "ok": False, "reason": "angle 30 deg"}]}
    assert r.bootstrap_upright(no_ref) is no_ref                     # without --capture-refs: unchanged
    r.cfg["capture_refs"] = True
    out = r.bootstrap_upright(no_ref)
    assert out["decision"] == "proceed" and "BOOTSTRAP" in out["bootstrap"] and out["decision_op_check"] == "retry"
    assert r.bootstrap_upright(tilted) is tilted                     # a real NOT_UPRIGHT is never waived


def _station_data():
    import json
    return json.loads((pathlib.Path(__file__).resolve().parent / "test_data_jam_station.json").read_text())


def _replay_station(seq, profile):
    """feed each step's peak and end reading through jam_check (as the 0.1 s watch sees them) -> (step index, reason) of the first stop"""
    e_ins0 = [a - b for a, b in zip(seq[0][2], seq[0][3])]
    prev = e_ins0
    for k, (rem, peak, end, rise, force) in enumerate(seq):
        for e in (peak, end):
            why = IS.jam_check(e, prev, e_ins0, rem, profile)
            if why:
                return k, why
        prev = end
    return None, None


def test_station_jam_stops_at_the_first_cage_contact_and_the_clean_insert_passes():
    """station-now sim: the clean I2 insert builds the profile; the J1 jam (aim 2.5 mm off) must stop at its FIRST contact step (10 N,
    1.92 mm left), not at the bottom (38 N) as with the 0.3 A margin alone"""
    import seat_profile as SP
    d = _station_data()
    steps = [{"step": f"insert s{i}", "remaining_mm": rem, "load_abs_peak": peak, "load_end": end, "load_rise": rise}
             for i, (rem, peak, end, rise, f) in enumerate(d["clean_I2"])]
    prof = sorted(((p["remaining_mm"], p["delta"]) for p in SP.build(steps)), key=lambda t: t[0])
    assert _replay_station(d["clean_I2"], prof) == (None, None)
    k, why = _replay_station(d["jam_J1"], prof)
    first_contact = next(i for i, s in enumerate(d["jam_J1"]) if (s[4] or 0) > 1.0)
    assert k == first_contact and "lateral" in why, (k, first_contact, why)


def test_release_width_per_backend(monkeypatch):
    """coordinator 2026-12-13: the new real fingers close on an SFP at 30.5 mm: the cell releases to 43.5 mm (>= 38 mm), the sim keeps 25 / 20"""
    monkeypatch.setenv("VISION_BACKEND", "sim")
    assert IS.release_params() == ((0.025, 20.0), 0.02)
    monkeypatch.setenv("VISION_BACKEND", "cell")
    assert IS.release_params() == ((0.0435, 20.0), 0.038)
