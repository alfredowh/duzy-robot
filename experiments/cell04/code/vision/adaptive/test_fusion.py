"""Offline tests of the team-network fusion (KIT-ADR-008 am.21 add.1): fusion_estimator.py, the --fusion path of insert_stage.py and
code/vision/estimators/frames_check.py. No robot, no sim, no torch (stub networks), no network calls.

    ~/venvs/sim/bin/python -m pytest code/vision/adaptive/test_fusion.py -q    # pc1-test-ok: offline unit suite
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
import fusion_estimator as FE  # noqa: E402
import insert_stage as IS  # noqa: E402
from test_adaptive import TAUGHT, _seated  # noqa: E402,F401
from test_insert_stage import make_insert_round  # noqa: E402

sys.path.insert(0, str(HERE.parent / "estimators"))
import frames_check  # noqa: E402

LOOK = IS.PORT_LOOK
TRUE = {"dx_mm": 1.2, "dy_mm": -0.8, "dz_mm": 0.0, "dyaw_deg": 0.0}


def above(h_mm):
    """the seated TCP (taught lin_insert_deep) lifted h_mm along the socket axis: the tip h_mm above the mouth"""
    fr = FE.Frames(seated_tcp=TAUGHT[IS.DEEP]["tcp_pose"])
    X = C.T_from_pose(TAUGHT[IS.DEEP]["tcp_pose"])
    X[:3, 3] += fr.f.socket_R("SFP")[:, 2] * h_mm / 1000
    return C.pose_from_T(X)


# ---------------------------------------------------------------- frames (task 2)
def test_frame_check_finds_the_11_8_mm_datum_and_the_reexport_lands_on_our_ports():
    rep, new = frames_check.check()
    sfp = next(p for p in rep["ports"] if p["entry"] == "SFP")
    sc = next(p for p in rep["ports"] if p["entry"] == "SC")
    assert sfp["delta_theirs_minus_ours_mm"][2] == pytest.approx(11.8, abs=0.1)
    assert sc["delta_theirs_minus_ours_mm"][2] == pytest.approx(11.8, abs=0.1)
    assert rep["board_bottom_z_m"]["difference_mm"] == pytest.approx(11.8, abs=0.05)
    assert rep["T_fix"]["translation_mm"][2] == pytest.approx(-11.8, abs=0.1)
    for p in rep["ports"]:
        assert np.linalg.norm(p["after_reexport_residual_mm"]) < 0.2
    # his socket axis convention is kept: the re-exported x axis is his x axis turned by the small fitted yaw only (no flip to ours)
    Rt = np.array(frames_check.json.loads(frames_check.THEIRS.read_text())["SFP"]["base_R_socket"])
    Rn = np.array(new["SFP"]["base_R_socket"])
    assert frames_check.angle_deg(Rt[:, 0], Rn[:, 0]) == pytest.approx(abs(rep["T_fix"]["yaw_deg"]), abs=0.05)
    assert abs(rep["T_fix"]["yaw_deg"]) < 5


def test_the_committed_reexport_is_current():
    _, new = frames_check.check()
    disk = frames_check.json.loads(frames_check.OUT.read_text())
    assert disk["SFP"]["base_p_socket_m"] == new["SFP"]["base_p_socket_m"]
    w = frames_check.our_world()
    assert np.allclose(disk["SFP"]["base_p_socket_m"], w.T("base", "port_a")[:3, 3], atol=1e-4)


def test_cam1_calibrations_are_the_same_file_when_given():
    rep = frames_check.compare_cam1(frames_check.OUR_CAM1)   # ours against itself: the comparison code path
    assert rep["same"] is True


def test_tool_D_shifts_the_tip_across_the_socket_axis():
    fr = FE.Frames()
    tcp = TAUGHT["insert"]["tcp_pose"]
    D = fr.tool_D(tcp, {"dx_mm": 1.0, "dy_mm": 0.0, "rx_deg": 0.0, "ry_deg": 0.0, "rz_deg": 0.0})
    X = C.T_from_pose(tcp)
    tip = np.r_[fr.f.tip_in_tool("SFP"), 1]
    moved = ((X @ D @ tip) - (X @ tip))[:3] * 1000
    assert np.allclose(moved, fr.f.socket_R("SFP")[:, 0] * 1.0, atol=1e-6)
    D2 = fr.tool_D(tcp, {"dx_mm": 0.0, "dy_mm": 0.0, "rx_deg": 0.0, "ry_deg": 0.0, "rz_deg": 2.0})   # rotation about the tip: tip stays
    assert np.allclose((X @ D2 @ tip)[:3], (X @ tip)[:3], atol=1e-9)


def test_seated_pose_calibration_replaces_the_sim_tip_when_the_grasp_differs():
    fr = FE.Frames(seated_tcp=TAUGHT[IS.DEEP]["tcp_pose"])
    assert fr.calib["action"].startswith("TCP differs") or fr.calib["action"].startswith("board error")
    assert abs(fr.tip_height_mm(TAUGHT[IS.DEEP]["tcp_pose"])) < 1e-6   # seated: the tip is at the mouth


# ---------------------------------------------------------------- adapter shapes and the resize
def test_native_resizes_the_960x720_stream_to_1024x768_and_refuses_another_aspect():
    img, info = FE.native(np.zeros((720, 960, 3), np.uint8), "cam2")
    assert img.shape == (768, 1024, 3) and info["resized"] and info["in"] == [960, 720] and info["scale"] == pytest.approx(1024 / 960, abs=1e-3)
    img, info = FE.native(np.zeros((768, 1024, 3), np.uint8), "cam2")
    assert img.shape == (768, 1024, 3) and not info["resized"]
    img, info = FE.native(np.zeros((600, 960, 3), np.uint8), "cam1")
    assert img.shape == (1200, 1920, 3)
    with pytest.raises(ValueError):
        FE.native(np.zeros((720, 720, 3), np.uint8), "cam2")


class KosmaStageNet:
    """fusion_model.Estimator shape; records what it was given"""

    def __init__(self, mu=None, sigma=0.1):
        self.mu, self.sigma, self.seen = mu or {k: 0.0 for k in FE.KEYS}, sigma, []

    def estimate(self, cam2, cam1, centre):
        self.seen.append((None if cam2 is None else cam2.shape, None if cam1 is None else cam1.shape, centre))
        out = {**self.mu, "height_mm": 15.0}
        out["sigma"] = {k: self.sigma for k in (*FE.KEYS, "height_mm")}
        out["views_used"] = ["cam1", "cam2"]
        return out


def test_the_networks_get_native_frames_and_the_answer_has_the_estimator_shape():
    fr = FE.Frames(seated_tcp=TAUGHT[IS.DEEP]["tcp_pose"])
    fine = KosmaStageNet({"dx_mm": 0.3, "dy_mm": -0.2, "rx_deg": 0.0, "ry_deg": 0.0, "rz_deg": 0.5})
    k = FE.KosmaNet(frames=fr, nets={"coarse": KosmaStageNet(), "fine": fine})
    seen = []

    def michal(bgr):
        seen.append(bgr.shape)
        return np.array([0.35, -0.15, 0.0, 0.0, 0.0, 0.4])
    m = FE.MichalNet(predictor=michal, kind="relative192", frames=fr)
    net = FE.load(nets=[k, m], frames=fr)
    tcp = above(15.0)   # fine stage, Michal's range
    a = net.estimate(np.zeros((720, 960, 3), np.uint8), np.zeros((600, 960, 3), np.uint8), tcp)
    assert not a.get("error"), a
    assert set(a) >= {"dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "conf", "info"}
    assert np.array(a["info"]["D"]).shape == (4, 4)
    assert fine.seen[0][0] == (768, 1024, 3) and fine.seen[0][1] == (1200, 1920, 3)
    assert set(seen) == {(768, 1024, 3)} and len(seen) == len(FE.MICHAL_SHIFTS_PX)
    assert a["info"]["cam2"]["resized"] and a["info"]["combined"]["sources"] == ["kosma", "michal"]


def test_kosma_stage_follows_the_measured_height_and_answers_none_outside():
    fr = FE.Frames(seated_tcp=TAUGHT[IS.DEEP]["tcp_pose"])
    k = FE.KosmaNet(frames=fr, nets={"coarse": KosmaStageNet(), "fine": KosmaStageNet()})
    c2 = np.zeros((768, 1024, 3), np.uint8)
    at = above
    assert k.estimate(c2, None, at(12))["stage"] == "fine"
    assert k.estimate(c2, None, at(35))["stage"] == "coarse"
    assert "outside" in k.estimate(c2, None, at(80))["error"]


def test_missing_weights_make_the_net_unavailable_not_an_exception(tmp_path):
    net = FE.load({"fusion_kosma_weights": str(tmp_path), "fusion_michal_weights": None})
    a = net.estimate(np.zeros((768, 1024, 3), np.uint8), None, TAUGHT["insert"]["tcp_pose"])
    assert "no network answer" in a["error"] and "weights missing" in a["error"]
    assert FE.gate(a, TRUE)["decision"] == "fallback"


def test_michal_confidence_comes_from_the_shift_spread_and_the_range_gate():
    fr = FE.Frames(seated_tcp=TAUGHT[IS.DEEP]["tcp_pose"])
    tcp = above(15.0)
    c2 = np.zeros((768, 1024, 3), np.uint8)
    steady = FE.MichalNet(predictor=lambda b: np.array([0.2, 0.1, 0.0]), kind="jitter256", frames=fr).estimate(c2, None, tcp)
    calls = iter(range(100))
    shaky = FE.MichalNet(predictor=lambda b: np.array([0.2 + 0.5 * (next(calls) % 2), 0.1, 0.0]), kind="jitter256", frames=fr).estimate(c2, None, tcp)
    assert steady["conf"] == pytest.approx(1.0) and shaky["conf"] < steady["conf"]
    assert steady["mu"]["rx_deg"] == 0.0 and steady["tilt_observed"] is False
    far = FE.MichalNet(predictor=lambda b: np.array([14.0, 0.0, 0.0]), kind="jitter256", frames=fr).estimate(c2, None, tcp)
    assert "training range" in far["error"]


# ---------------------------------------------------------------- combining the two networks
def _ans(who, dx=0.0, dy=0.0, rx=0.0, ry=0.0, rz=0.0, s=0.1, tilt=True):
    return {"who": who, "mu": {"dx_mm": dx, "dy_mm": dy, "rx_deg": rx, "ry_deg": ry, "rz_deg": rz},
            "sigma": {k: s for k in FE.KEYS}, "conf": FE.conf_of({k: s for k in FE.KEYS}), "tilt_observed": tilt}


def test_combine_both_agree_one_alone_and_disagree():
    c = FE.combine([_ans("kosma", 1.0, 0.0, 0.5, 0.0), _ans("michal", 1.2, 0.0, 0.7, 0.0)])
    assert c["mu"]["dx_mm"] == pytest.approx(1.1) and c["mu"]["rx_deg"] == pytest.approx(0.6) and c["tilt"].startswith("applied")
    c = FE.combine([_ans("kosma", 1.0, rx=0.8), {"who": "michal", "error": "no weights"}])
    assert c["sources"] == ["kosma"] and c["mu"]["rx_deg"] == 0.0 and c["tilt"].startswith("zeroed")
    c = FE.combine([_ans("kosma", 1.0), _ans("michal", 2.0)])
    assert "disagree" in c["error"]
    c = FE.combine([_ans("kosma", 1.0, rx=0.5), _ans("michal", 1.1, tilt=False)])
    assert c["mu"]["rx_deg"] == 0.0 and "does not observe" in c["tilt"]


# ---------------------------------------------------------------- the gate
def _net(dx, dy, yaw=0.0, conf=0.9):
    return {"dx_mm": dx, "dy_mm": dy, "dz_mm": 0.0, "dyaw_deg": yaw, "conf": conf, "info": {}}


def test_gate_agree_applies_disagree_and_low_confidence_fall_back():
    ours = {"dx_mm": 1.0, "dy_mm": -0.5, "dz_mm": 0.0, "dyaw_deg": 0.3}
    assert FE.gate(_net(1.2, -0.4, 0.5), ours)["decision"] == "apply"
    g = FE.gate(_net(1.6, -0.5, 0.3), ours)
    assert g["decision"] == "fallback" and "disagree" in g["reason"] and g["d_xy_mm"] == pytest.approx(0.6)
    assert FE.gate(_net(1.0, -0.5, 1.5), ours)["decision"] == "fallback"           # yaw 1.2 deg apart
    g = FE.gate(_net(1.0, -0.5, 0.3, conf=0.3), ours)
    assert g["decision"] == "fallback" and "confidence" in g["reason"]
    assert FE.gate({"error": "x"}, ours)["decision"] == "fallback"
    assert FE.FUSION_MIN_CONF == pytest.approx(0.427, abs=1e-3)


def test_clamp_D_scales_translation_and_rotation_together():
    D = C.tool_delta_T(6.0, 0.0, 0.0, 2.0)
    Dc, hit = FE.clamp_D(D)
    assert hit and np.linalg.norm(Dc[:3, 3]) * 1000 == pytest.approx(3.0, abs=1e-6)
    assert FE.clamp_D(C.tool_delta_T(1.0, 0, 0, 0.5))[1] is False


def test_cosmos_veto_and_no_answer(tmp_path):
    a, b = tmp_path / "c1.jpg", tmp_path / "c2.jpg"
    a.write_bytes(b"x")
    b.write_bytes(b"y")
    assert FE.cosmos_pre_insert(a, b, judge=lambda *x, **k: {"good": False, "reasons": ["touching the cage"]})["veto"] is True
    assert FE.cosmos_pre_insert(a, b, judge=lambda *x, **k: {"good": True})["veto"] is False
    assert FE.cosmos_pre_insert(a, b, judge=lambda *x, **k: None)["veto"] is False            # unreachable: no veto
    assert FE.cosmos_pre_insert(a, b, judge=lambda *x, **k: {"good": None})["veto"] is False   # unsure: no veto
    seen = {}

    def judge(imgs, what, port=False, **k):
        seen.update(port=port, images=list(imgs))
        return {"good": True}
    FE.cosmos_pre_insert(a, b, judge=judge)
    assert seen == {"port": True, "images": ["cam1", "cam2"]}


# ---------------------------------------------------------------- the stage with --fusion
class StubNet:
    """answers the true correction from the current TCP (like the fake port estimator) plus an offset / tilt; tilt only once"""
    min_conf = FE.FUSION_MIN_CONF

    def __init__(self, cell, true=TRUE, off=(0.0, 0.0, 0.0), conf=0.9, tilt_deg=0.0):
        self.cell, self.true, self.off, self.conf, self.tilt, self.calls = cell, true, off, conf, tilt_deg, 0

    def describe(self):
        return {"stub": True}

    def estimate(self, cam2, cam1=None, tcp_pose=None):
        self.calls += 1
        target = C.T_from_pose(TAUGHT[LOOK]["tcp_pose"]) @ C.tool_delta_T(**self.true)
        D = C.inv(C.T_from_pose(tcp_pose)) @ target
        D[:3, 3] += np.array(self.off[:2] + (0.0,)) / 1000
        D = D @ C.tool_delta_T(dyaw_deg=self.off[2])
        if self.tilt and self.calls == 1:
            c, s = math.cos(math.radians(self.tilt)), math.sin(math.radians(self.tilt))
            Rx = np.eye(4)
            Rx[1:3, 1:3] = [[c, -s], [s, c]]
            D = D @ Rx
        d = C.delta_of_T(D)
        return {"dx_mm": d["dx_mm"], "dy_mm": d["dy_mm"], "dz_mm": d["dz_mm"], "dyaw_deg": d["dyaw_deg"], "conf": self.conf,
                "info": {"D": D.tolist(), "tilt_deg": d["tilt_deg"], "answers": [], "combined": {"sources": ["stub"]}}}


def fusion_round(tmp_path, monkeypatch, cosmos=None, **net_kw):
    r, cell, pe = make_insert_round(tmp_path, true=TRUE, monkeypatch=monkeypatch, fusion=True)
    stub = StubNet(cell, **net_kw)
    monkeypatch.setattr(FE, "load", lambda cfg=None, nets=None, frames=None: stub)
    calls = []

    def cos(c1, c2, judge=None, log_path=None):
        calls.append((c1, c2))
        return cosmos or {"veto": False, "verdict": {"good": True}}
    monkeypatch.setattr(FE, "cosmos_pre_insert", cos)
    return r, cell, stub, calls


def test_default_without_fusion_builds_no_network_and_asks_no_cosmos(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not be called without --fusion")
    monkeypatch.setattr(FE, "load", boom)
    monkeypatch.setattr(FE, "cosmos_pre_insert", boom)
    r, cell, pe = make_insert_round(tmp_path, true=TRUE, monkeypatch=monkeypatch)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    ins = rec["insert"]
    assert "fusion" not in ins and all(c.get("source") is None for t in ins["tries"] for c in t["corrections"])
    assert all("fusion" not in lk for t in ins["tries"] for lk in t["looks"])
    import argparse
    ap = argparse.ArgumentParser()
    IS.add_cli(ap)
    assert "fusion" not in IS.cfg_from_args(ap.parse_args([]))
    cf = IS.cfg_from_args(ap.parse_args(["--fusion", "--fusion-kosma-weights", "/w"]))
    assert cf["fusion"] and cf["fusion_kosma_weights"] == "/w" and cf["fusion_cosmos"] is True


def test_fusion_agree_applies_the_network_correction_and_inserts(tmp_path, monkeypatch):
    r, cell, stub, calls = fusion_round(tmp_path, monkeypatch, off=(0.2, -0.1, 0.3))
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    tr = rec["insert"]["tries"][0]
    assert tr["corrections"] and tr["corrections"][0]["source"] == "network"
    assert tr["result"] == "inserted and released" and len(calls) == 1
    looks = rec["insert"]["fusion"]["looks"]
    assert looks[0]["gate"]["decision"] == "apply" and looks[0]["net"] and looks[0]["ours"]   # side by side
    assert "FUSION" in "\n".join(IS.report_lines(rec, __import__("rounds").fmt))


def test_fusion_disagree_falls_back_to_ours_and_logs_it(tmp_path, monkeypatch):
    r, cell, stub, calls = fusion_round(tmp_path, monkeypatch, off=(0.9, 0.0, 0.0))
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    tr = rec["insert"]["tries"][0]
    assert tr["corrections"] and all(c.get("source") is None for c in tr["corrections"])
    g = rec["insert"]["fusion"]["looks"][0]["gate"]
    assert g["decision"] == "fallback" and "disagree" in g["reason"]


def test_fusion_low_confidence_falls_back(tmp_path, monkeypatch):
    r, cell, stub, calls = fusion_round(tmp_path, monkeypatch, conf=0.2)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    assert all(c.get("source") is None for c in rec["insert"]["tries"][0]["corrections"])
    assert "confidence" in rec["insert"]["fusion"]["looks"][0]["gate"]["reason"]


def test_cosmos_veto_means_no_insert(tmp_path, monkeypatch):
    r, cell, stub, calls = fusion_round(tmp_path, monkeypatch, cosmos={"veto": True, "verdict": {"good": False, "reasons": ["touching"]}})
    rec = r.run(1)
    ops = [(o["op"], o["decision"]) for o in rec["ops"]]
    assert ("before_insert", "abort") in ops and ("before_insert", "proceed") not in ops
    assert not [o for o in rec["ops"] if o["op"] in ("insert_step", "after_insert")]
    assert "Cosmos" in rec["insert"]["tries"][0]["result"]


def test_network_tilt_is_carried_along_the_insert_path(tmp_path, monkeypatch):
    r, cell, stub, calls = fusion_round(tmp_path, monkeypatch, tilt_deg=1.0)
    plans = []
    orig = IS.PortInsert.plan_insert

    def spy(self, total):
        p = orig(self, total)
        plans.append((p, list(self._net_X) if self._net_X is not None else None))
        return p
    monkeypatch.setattr(IS.PortInsert, "plan_insert", spy)
    rec = r.run(1)
    assert rec["outcome"] == "success", rec["reason"]
    tr = rec["insert"]["tries"][0]
    assert tr["corrections"][0]["source"] == "network" and tr["corrections"][0]["tilt_deg"] == pytest.approx(1.0, abs=0.05)
    p, Xn = plans[0]
    assert p["from_network"] and Xn is not None
    Xlook = C.T_from_pose(Xn)
    assert IS.ang_deg(Xlook, C.T_from_pose(TAUGHT[LOOK]["tcp_pose"])) > 0.9    # the reached look pose holds the tilt
    first = C.T_from_pose(p["transfer"][0]["target_tcp"])
    assert np.linalg.norm(first[:3, 3] - Xlook[:3, 3]) * 1000 <= IS.TRANSFER_STEP_MM + 1e-6
    # the entry pose is the taught entry moved by the same rigid L: its tilt vs the taught entry equals the look's
    entry = C.T_from_pose(p["entry_tcp"])
    assert IS.ang_deg(entry, C.T_from_pose(TAUGHT[IS.ENTRY]["tcp_pose"])) == pytest.approx(
        IS.ang_deg(Xlook, C.T_from_pose(TAUGHT[LOOK]["tcp_pose"])), abs=0.05)
