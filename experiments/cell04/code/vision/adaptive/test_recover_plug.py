"""Tests of recover_plug.py (KIT-ADR-008 am.11) and its hook in rounds.py. Offline: real saved cam1 / cam2 frames, a fake cell, rendered cam2.

    ~/venvs/sim/bin/python -m pytest code/vision/adaptive/test_recover_plug.py -q
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import cv2
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import correct  # noqa: E402
import guard  # noqa: E402
import recover_plug as RP  # noqa: E402

RUNS = RP.RUNS
DROP_0022 = RUNS / "2026-12-13-cycle-pull-0022" / "cam1" / "r2_0_hover.jpg"      # plug lying beside the holder, arm out of view
IN_HOLDER = RUNS / "2026-12-13-cycle-pull-0022" / "cam1" / "r1_0_hover.jpg"      # plug standing in the holder
CAM2_0022 = RUNS / "2026-12-13-cycle-pull-0022" / "cam2" / "r1_3_put_back.jpg"   # the same drop seen by cam2 at the failed put-back


@pytest.fixture(scope="module")
def world():
    return RP.load_world()


@pytest.fixture(scope="module")
def cam1(world):
    return RP.Cam1Model(world=world)


@pytest.fixture(scope="module")
def taught():
    return C.taught_poses()


@pytest.fixture(scope="module")
def fk():
    return correct.default_fk()


# ---------------------------------------------------------------- locate (real frames)
def test_cam1_pose_source_is_the_calibration_and_about_half_a_metre_up(cam1):
    assert cam1.mode == "calib"
    h = cam1.T_base_cam[2, 3] - RP.TABLE_Z
    assert 0.40 < h < 0.60   # the lowered mount (12-12 ~20:40): 0.46-0.51 m above the board


def test_locate_on_a_real_frame_matches_cam2_within_15_mm(cam1, world, taught):
    r = RP.locate_cam1(cv2.imread(str(DROP_0022)), cam1, world, taught)
    assert r["ok"], r["reason"]
    assert r["surface"] == "table" and r["directed"]
    # absolute reference: the same drop through cam2 + hand-eye (2 mm) at the failed put-back (stills tcp)
    st = {json.loads(line)["tag"]: json.loads(line) for line in open(RUNS / "2026-12-13-cycle-pull-0022" / "stills.jsonl")}
    r2 = RP.locate_cam2(cv2.imread(str(CAM2_0022)), RP.Cam2Model(), st["r1_3_put_back"]["tcp_pose"], r["z_top"], r["xy"], r["yaw_deg"])
    assert r2["ok"], r2["reason"]
    assert math.dist(r["xy"], r2["xy"]) < 0.015
    assert abs(RP.axis_diff_deg(r["yaw_deg"], r2["yaw_deg"])) < 20


def test_the_plug_standing_in_the_holder_is_not_a_drop(cam1, world, taught):
    r = RP.locate_cam1(cv2.imread(str(IN_HOLDER)), cam1, world, taught)
    assert not r["ok"]


def test_locate_hit_rate_on_the_labelled_frames(cam1):
    s = RP.eval_locate(model=cam1, log=lambda *a: None)
    assert s["arm_out_of_view"]["hits"] == s["arm_out_of_view"]["positives"] >= 5
    assert s["arm_out_of_view"]["false_positives"] == 0


# ---------------------------------------------------------------- guard.check_pick_target
DOWN = [0.0, 1.0, 0.0, 0.0]   # tool z straight down


def pose(x, y, z):
    return [x, y, z] + DOWN


def test_pick_guard_lowered_floor_only_inside_the_radius():
    plug = [0.52, 0.045]
    z = guard.TABLE_Z + RP.GRASP_H                      # 11.8 mm above the table: under the normal floor (16.8)
    ok = guard.check_pick_target(pose(0.52, 0.045, z), plug, "pick", cam2_confirmed=True, speed_mm_s=5.0)
    assert ok.ok and ok.details["lowered_floor"]
    far = guard.check_pick_target(pose(0.52 + 0.035, 0.045, z), plug, "pick", cam2_confirmed=True, speed_mm_s=5.0)
    assert not far.ok and "radius 30 mm" in "; ".join(far.reasons)
    for kw in ({"cam2_confirmed": False, "speed_mm_s": 5.0}, {"cam2_confirmed": True, "speed_mm_s": 8.0},
               {"cam2_confirmed": True, "speed_mm_s": None}):
        assert not guard.check_pick_target(pose(0.52, 0.045, z), plug, "pick", **kw).ok
    assert not guard.check_pick_target(pose(0.52, 0.045, z), plug, "correction", cam2_confirmed=True, speed_mm_s=5.0).ok
    low = guard.check_pick_target(pose(0.52, 0.045, guard.TABLE_Z + 0.008), plug, "pick", cam2_confirmed=True, speed_mm_s=5.0)
    assert not low.ok   # fingertips 1.2 mm above the table: below table + 2 mm


def test_pick_guard_floor_follows_the_board_top():
    plug = [0.60, 0.05]
    zb = guard.TABLE_Z + RP.BOARD_TOP_H
    on_table_height = guard.TABLE_Z + RP.GRASP_H
    r = guard.check_pick_target(pose(0.60, 0.05, on_table_height), plug, "pick", cam2_confirmed=True, surface_z=zb, speed_mm_s=5.0)
    assert not r.ok   # 11.8 mm above the table is inside the board
    assert guard.check_pick_target(pose(0.60, 0.05, zb + RP.GRASP_H), plug, "pick", cam2_confirmed=True, surface_z=zb, speed_mm_s=5.0).ok


def test_pick_guard_tilt_box_and_jump():
    plug = [0.52, 0.045]
    tilted = [0.52, 0.045, 0.05] + C.quat_from_rot(C.rot_from_quat(DOWN) @ np.array(
        [[1, 0, 0], [0, math.cos(0.5), -math.sin(0.5)], [0, math.sin(0.5), math.cos(0.5)]]))
    assert not guard.check_pick_target(tilted, plug, "pick").ok
    assert not guard.check_pick_target(pose(0.52, 0.045, 0.05), [0.80, 0.0], "pick").ok        # plug outside the box: not chased
    assert not guard.check_pick_target(pose(0.52, 0.045, 0.05), plug, "pick", current_pose=pose(0.52, 0.045, 0.08), max_jump_m=0.005).ok


def test_check_target_is_unchanged():
    nom = [0.55, 0.0, 0.20, 0, 0, 0, 1]
    low = [0.55, 0.0, guard.TABLE_Z + 0.012, 0, 0, 0, 1]
    assert not guard.check_target(low, None, "correction").ok     # the normal floor stays (table + 10 mm + 6.8 mm at the TCP)
    assert guard.WORKSPACE_BOX["z"][0] == pytest.approx(guard.TABLE_Z + 0.010 + 0.0068)
    assert guard.check_target(nom, nom, "correction").ok


# ---------------------------------------------------------------- the recovery on the fake cell
def make(taught, fk, world, cam1, *, true_dxy=(-0.005, -0.006), true_dyaw=8.0, contact_mm=None, close_widths=None, cfg=None, cam1_path=None):
    cam1_path = cam1_path or DROP_0022
    L = RP.locate_cam1(cv2.imread(str(cam1_path)), cam1, world, taught)
    zs = L["surface_z"] if L["ok"] else RP.TABLE_Z
    contact = None if contact_mm is None else zs + RP.GRASP_H + contact_mm / 1000
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL, close_width=0.0132, contact_z=contact, close_widths=close_widths)
    cell.width, cell.detect = 0.1, False
    xy = [L["xy"][0] + true_dxy[0], L["xy"][1] + true_dxy[1]] if L["ok"] else [0.52, 0.04]
    frames = RP.SynthFrames(cell, cam1_path, RP.Cam2Model(), xy, (L["yaw_deg"] if L["ok"] else 70) + true_dyaw, zs + RP.PLUG_H)
    rec = RP.Recovery(cell, frames.grab, {"dry_run": True, **(cfg or {})}, log=lambda *a: None, fk=fk, taught=taught, sleep=lambda s: None,
                      cam1=cam1, world=world)
    return rec, cell, xy


def test_full_recovery_parks_the_plug_held_across(taught, fk, world, cam1):
    rec, cell, xy = make(taught, fk, world, cam1)
    r = rec.run()
    assert r["outcome"] == "held_parked", r.get("reason")
    assert r["orientation"]["axial"] is False
    assert math.dist(rec.plug["xy"], xy) < 0.0015          # cam2-confirmed within 1.5 mm of the true plug
    assert len(r["descent"]) >= 25 and all(not d["contact"] for d in r["descent"])
    assert all(g["ok"] for g in r["guard"])
    low = [g for g in r["guard"] if g["details"].get("lowered_floor")]
    assert low and all(g["details"]["speed_mm_s"] <= 5.0 and g["details"]["from_plug_mm"] <= 30 for g in low)
    assert not any(e[0] == "stop" for e in cell.events)
    assert cell.width == pytest.approx(0.0132) and cell.detect


def test_contact_stop_on_a_tracking_error_spike_then_grasp(taught, fk, world, cam1):
    rec, cell, _ = make(taught, fk, world, cam1, contact_mm=2.0)   # the arm stalls 2 mm above the grasp height
    r = rec.run()
    c = [s for s in r["steps"] if s["step"] == "contact"]
    assert c and c[0]["kind"] == "contact_low"
    assert any("tracking error" in x for x in c[0]["reasons"]) and any("current rise" in x for x in c[0]["reasons"])
    assert r["outcome"] == "held_parked"


def test_high_contact_backs_up_and_gives_up_after_two_tries(taught, fk, world, cam1):
    rec, cell, _ = make(taught, fk, world, cam1, contact_mm=12.0)
    r = rec.run()
    kinds = [s["kind"] for s in r["steps"] if s["step"] == "contact"]
    assert kinds == ["contact_high", "contact_high"]
    assert r["outcome"] == "aborted" and "not held after 2 tries" in r["reason"]
    assert any("back up" in m["label"] for m in r["moves"])


def test_grasp_retry_succeeds_on_the_second_try(taught, fk, world, cam1):
    rec, cell, _ = make(taught, fk, world, cam1, close_widths=[None, 0.0132])
    r = rec.run()
    assert r["tries"] == 2 and r["outcome"] == "held_parked"
    g = [s for s in r["steps"] if s["step"] == "grasp"]
    assert [s["ok"] for s in g] == [False, True]
    assert any("after a failed grasp" in m["label"] for m in r["moves"])


def test_grasp_fails_twice_aborts(taught, fk, world, cam1):
    rec, cell, _ = make(taught, fk, world, cam1, close_widths=[None, 0.008])   # the second closes on 8 mm: outside 10-14
    r = rec.run()
    assert r["outcome"] == "aborted" and "not held" in r["reason"]


def test_out_of_box_plug_is_reported_not_chased(taught, fk, world, cam1, monkeypatch):
    rec, cell, _ = make(taught, fk, world, cam1)
    real = RP.locate_cam1

    def far(*a, **k):
        r = real(*a, **k)
        r["xy"] = [0.80, 0.02]
        return r
    monkeypatch.setattr(RP, "locate_cam1", far)
    r = rec.run()
    assert r["outcome"] == "out_of_box" and "not chased" in r["reason"]
    assert [m["label"] for m in r["moves"]] == ["hover"]


def test_plug_at_the_board_edge_is_not_picked(taught, fk, world, cam1):
    rec, cell, _ = make(taught, fk, world, cam1, true_dxy=(0.006, -0.005))   # 23 mm from the board edge: a finger would land on it
    r = rec.run()
    assert r["outcome"] == "aborted" and "board edge" in r["reason"]
    assert not any("descent" in m["label"] for m in r["moves"])


def test_not_found_when_no_plug_lies_on_the_table(taught, fk, world, cam1):
    rec, cell, _ = make(taught, fk, world, cam1, cam1_path=IN_HOLDER)
    r = rec.run()
    assert r["outcome"] == "not_found"


def test_held_plug_needs_no_recovery(taught, fk, world, cam1):
    rec, cell, _ = make(taught, fk, world, cam1)
    cell.width, cell.detect = 0.012, True
    assert rec.run()["outcome"] == "held"


def test_handover_runs_only_behind_the_orientation_check(taught, fk, world, cam1):
    calls = []
    cfg = {"handover": lambda: calls.append(1) or {"outcome": "success"},
           "orientation_check": lambda kind, img, ref: {"axial": True, "reason": "test"}}
    rec, cell, _ = make(taught, fk, world, cam1, cfg=cfg)
    r = rec.run()
    assert calls == [1] and r["outcome"] == "put_back"
    rec, cell, _ = make(taught, fk, world, cam1, cfg={"handover": lambda: calls.append(2) or {"outcome": "success"}})
    r = rec.run()
    assert 2 not in calls and r["outcome"] == "held_parked"   # the real check: a flat tool-down pick is never axial


def test_orientation_check_flat_pick_is_never_axial():
    assert RP.orientation_check("flat_tool_down")["axial"] is False
    assert RP.orientation_check("other", None, None)["axial"] is False


# ---------------------------------------------------------------- pieces
def test_contact_monitor_baseline_then_current_rise():
    m = RP.ContactMonitor()
    st = {"position": [0.0] * 6, "target_position": [0.0] * 6, "tcp_pose": [0, 0, 0.1], "current": [1.0] * 6}
    for _ in range(2):
        assert m.check({"joint_err_deg": 0.0}, st, 0.1)[0] == []
    hi = dict(st, current=[1.0, 1.5, 1.0, 1.0, 1.0, 1.0])
    reasons, _ = m.check({"joint_err_deg": 0.0}, hi, 0.1)
    assert reasons and "J2" in reasons[0]
    lag = dict(st, tcp_pose=[0, 0, 0.1011])
    assert any("above the commanded" in x for x in m.check({"joint_err_deg": 0.0}, lag, 0.1)[0])


def test_wrap_to_takes_the_nearest_turn():
    q = RP.wrap_to([0.0, 0.0, 0.0, -6.2, 0.0, 5.0], [0.0] * 6)
    assert np.all(np.abs(q) <= math.pi)


def test_pick_rotation_is_tool_down_and_across_the_plug():
    for yaw in (0.0, 45.0, 90.0, -120.0):
        R = RP.pick_rotation(yaw, np.eye(3))
        assert np.allclose(R[:, 2], [0, 0, -1])
        a = [math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0]
        assert abs(float(R[:, 0] @ a)) < 1e-9
        assert np.allclose(R @ R.T, np.eye(3))


# ---------------------------------------------------------------- rounds.py hook
def _round(tmp_path, taught, fk, cell):
    import align
    import rounds as R
    from cells import FileFrames
    from checks import NoVLM
    from prior import Prior
    est = type("E", (), {"name": "goal_image", "ref": "t", "goal_path": "g", "calibrated": True, "notes": []})()
    cfg = {"dry_run": True, "set": tmp_path, "aligner": align.PutBackAligner(tmp_path), "measure_jacobian": False}
    return R, R.Round(cell, FileFrames(tmp_path, cell), est, NoVLM(), None, Prior(), cfg, log=lambda *a: None, fk=fk, taught=taught,
                      sleep=lambda s: None)


def _fail_in_putback(R, rnd, msg, hanging=False):
    def body():
        rnd.stage = "putback"
        if hanging:
            rnd.no_recover = True
        raise R.HardFail(msg)
    rnd.k = 1
    rnd.new_rec(1)
    return rnd._guarded(1, body)


def test_putback_hard_fail_without_plug_calls_the_recovery(tmp_path, taught, fk, monkeypatch):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    R, rnd = _round(tmp_path, taught, fk, cell)
    called = []
    monkeypatch.setattr(rnd, "run_recovery", lambda: called.append(1) or {"outcome": "held_parked", "reason": "test"})
    rec = _fail_in_putback(R, rnd, "after_put_back: abort")
    assert called == [1] and rec["outcome"] == "hard_fail" and "recovery held_parked" in rec["reason"]
    assert rnd.stage is None


def test_putback_hard_fail_with_the_plug_held_keeps_the_old_path(tmp_path, taught, fk, monkeypatch):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    cell.width, cell.detect = 0.012, True
    R, rnd = _round(tmp_path, taught, fk, cell)
    called = []
    monkeypatch.setattr(rnd, "run_recovery", lambda: called.append(1) or {})
    assert _fail_in_putback(R, rnd, "put-back alignment failed")["outcome"] == "hard_fail" and called == []


def test_plug_hanging_on_the_gripper_is_not_searched_on_the_table(tmp_path, taught, fk, monkeypatch):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    R, rnd = _round(tmp_path, taught, fk, cell)
    called = []
    monkeypatch.setattr(rnd, "run_recovery", lambda: called.append(1) or {})
    _fail_in_putback(R, rnd, "the plug came out with the gripper 3 times", hanging=True)
    assert called == []


def test_recovered_put_back_marks_the_round_recovered(tmp_path, taught, fk, monkeypatch):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    R, rnd = _round(tmp_path, taught, fk, cell)
    monkeypatch.setattr(rnd, "run_recovery", lambda: {"outcome": "put_back", "reason": "picked up and put back"})
    assert _fail_in_putback(R, rnd, "after_put_back: abort")["outcome"] == "recovered"


def test_cli_dry_run_recover_plug(tmp_path, capsys):
    import rounds as R
    rc = R.main(["--recover-plug", "--dry-run", "--no-vlm", "--set", str(tmp_path / "set"), "--state-dir", str(tmp_path / "state")])
    out = capsys.readouterr().out
    assert rc == 2 and "RECOVER PLUG HELD_PARKED" in out
    assert (tmp_path / "set" / "recovery.json").is_file()
    assert not (tmp_path / "state" / "rounds.jsonl").exists()   # dry-run writes nothing to the learning state


# ---------------------------------------------------------------- safe_move_to (security review 2026-12-13): untaught-start moves
def _moves(cell):
    return [e for e in cell.events if e[0] == "move_j"]


def _mover(cell, labels):
    from cells import monitored_move_j

    def move(label, q, sp):
        labels.append(label)
        r = monitored_move_j(cell, q, sp, sleep=lambda s: None)
        assert r["ok"], r
    return move


def test_safe_move_to_hover_from_the_pull_out_pose_goes_straight(taught, fk):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    labels = []
    ev = RP.safe_move_to(cell, fk, taught, taught[C.HOVER]["joints"], taught[C.HOVER]["tcp_pose"], _mover(cell, labels), "hover", 0.15,
                         log=lambda *a: None)
    assert labels == ["hover"] and ev["moved"] and len(ev["checks"]) == 1 and ev["checks"][0]["ok"]
    assert np.allclose(cell.q, taught[C.HOVER]["joints"])


def test_safe_move_to_lifts_first_when_the_path_dips(taught, fk, monkeypatch):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    real, n = RP.swept_ok, []

    def sw(*a, **k):
        n.append(1)
        ok, d = real(*a, **k)
        return (False, {**d, "bad": [[0.5, [600, 80, -30]]]}) if len(n) == 1 else (ok, d)   # only the first hover check dips
    monkeypatch.setattr(RP, "swept_ok", sw)
    labels = []
    ev = RP.safe_move_to(cell, fk, taught, taught[C.HOVER]["joints"], taught[C.HOVER]["tcp_pose"], _mover(cell, labels), "hover", 0.15,
                         log=lambda *a: None)
    assert labels == ["hover: vertical lift to the look height", "hover"]
    assert ev["lift"]["to_z_mm"] == pytest.approx(RP.SAFE_LIFT_Z * 1000, abs=0.1) and ev["lift"]["speed"] <= RP.SAFE_LIFT_MAX_SPEED
    lift_q = _moves(cell)[0][1]
    A = RP.anchor_of(fk, taught, taught[C.PULL]["joints"])   # one anchor for both ends: the lift is solved relative to the start
    p0, p1 = (A @ fk(np.array(taught[C.PULL]["joints"])))[:3, 3], (A @ fk(np.array(lift_q)))[:3, 3]
    assert p1[2] == pytest.approx(RP.SAFE_LIFT_Z, abs=0.0005) and math.dist(p0[:2], p1[:2]) < 0.0005   # straight up


def test_safe_move_to_blocked_twice_sends_no_motion(taught, fk, monkeypatch):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    monkeypatch.setattr(RP, "swept_ok", lambda *a, **k: (False, {"z_min_mm": -40.0, "bad": [[0.5, [600, 80, -40]]]}))
    with pytest.raises(RP.PathBlocked):
        RP.safe_move_to(cell, fk, taught, taught[C.HOVER]["joints"], taught[C.HOVER]["tcp_pose"], _mover(cell, []), "hover", 0.15,
                        log=lambda *a: None)
    assert not _moves(cell)


def test_safe_move_to_checks_the_current_pose_with_the_guard(taught, fk, monkeypatch):
    cell = RP.SensorFakeCell(taught, fk, start=C.PULL)
    real = guard.check_target
    seen = []

    def chk(target, nominal, kind, *a, **k):
        seen.append((list(target)[:3], kind))
        return guard.GuardResult(False, ["test: current pose outside"], {}) if nominal is None and len(seen) == 1 else real(
            target, nominal, kind, *a, **k)
    monkeypatch.setattr(guard, "check_target", chk)
    labels = []
    RP.safe_move_to(cell, fk, taught, taught[C.HOVER]["joints"], taught[C.HOVER]["tcp_pose"], _mover(cell, labels), "hover", 0.15,
                    log=lambda *a: None)
    assert seen[0][0] == pytest.approx(taught[C.PULL]["tcp_pose"][:3], abs=1e-4) and seen[0][1] == "look"
    assert labels[0].endswith("vertical lift to the look height") and labels[-1] == "hover"


def test_recovery_hover_blocked_aborts_with_no_motion(taught, fk, world, cam1, monkeypatch):
    rec, cell, _ = make(taught, fk, world, cam1)
    monkeypatch.setattr(RP, "swept_ok", lambda *a, **k: (False, {"z_min_mm": -40.0, "bad": [[0.5, [600, 80, -40]]]}))
    r = rec.run()
    assert r["outcome"] == "aborted" and "hover" in r["reason"] and "no safe path" in r["reason"]
    assert not _moves(cell)


def test_park_uses_the_path_check(taught, fk, world, cam1, monkeypatch):
    rec, cell, _ = make(taught, fk, world, cam1)
    calls = []
    real = RP.safe_move_to

    def spy(*a, **k):
        calls.append(a[6])
        return real(*a, **k)
    monkeypatch.setattr(RP, "safe_move_to", spy)
    r = rec.run()
    assert r["outcome"] == "held_parked" and calls == ["hover", "park at lift_up (plug held)"]
