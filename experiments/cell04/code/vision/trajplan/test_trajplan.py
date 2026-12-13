"""Offline tests of code/vision/trajplan (no sim, no Cosmos, no network):
    ~/venvs/sim/bin/python -m pytest code/vision/trajplan/test_trajplan.py -q     # pc1-test-ok: offline unit suite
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
import candidates as C  # noqa: E402
import cosmos_judge as J  # noqa: E402
import geometry as G  # noqa: E402
import render  # noqa: E402
import search as S  # noqa: E402


# ---------------------------------------------------------------- geometry
def test_box_box_distance_axis_aligned_and_rotated():
    a = G.Box("a", np.eye(4), (0, 0, 0), (0.01, 0.01, 0.01))
    T = np.eye(4)
    T[:3, 3] = (0.05, 0, 0)
    b = G.Box("b", T, (0, 0, 0), (0.01, 0.01, 0.01))
    assert G.box_box(a, b) == pytest.approx(0.03, abs=1e-6)
    T[:3, 3] = (0.015, 0, 0)
    assert G.box_box(G.Box("a", np.eye(4), (0, 0, 0), (0.01, 0.01, 0.01)), G.Box("b", T, (0, 0, 0), (0.01, 0.01, 0.01))) < 0


def test_capsule_box_distance():
    box = G.Box("b", np.eye(4), (0, 0, 0), (0.01, 0.01, 0.01))
    assert G.capsule_box((0.03, -0.05, 0), (0.03, 0.05, 0), 0.001, box) == pytest.approx(0.019, abs=1e-3)


@pytest.fixture(scope="module")
def real():
    scene = G.Scene()
    kps = C.load_keypoints(scene)
    return scene, kps, C.baseline(scene, kps)


def test_obstacles_follow_the_real_holders(real):
    scene, _, _ = real
    h = scene.obstacles["holder_sfp"][0]
    centre_board = h.center[:2]
    real_xy = scene.w.T("board", "holder_sfp")[:2, 3]
    assert np.allclose(centre_board, real_xy, atol=1e-3)


def test_taught_program_passes_every_gate(real):
    """the gates are calibrated so that the taught program itself is valid (else the gate definition is wrong)"""
    scene, kps, base = real
    for kp in kps:
        c = C.make_candidates(scene, kp, offsets=[(0, 0, 0, 0)])[0]
        C.check(scene, c, kps, {}, base)
        assert c.ok, (kp.name, c.failed(), c.metrics)


def test_contact_keypoints_get_only_the_taught_pose(real):
    scene, kps, _ = real
    for kp in kps:
        cs = C.make_candidates(scene, kp)
        if kp.name in ("pre_connector1", "lift_up", "approach1", "pull_out", "lin_at_port2", "insert", "lin_insert_final", "lin_insert_deep"):
            assert [c.offset for c in cs] == [(0, 0, 0, 0)]
        else:
            assert len(cs) == len(C.COARSE)


def test_ik_hits_the_offset_target_and_keeps_the_turn(real):
    scene, kps, _ = real
    kp = next(k for k in kps if k.name == "side_w1_retreat")
    T, q, e_mm, e_deg = C.solve(scene, kp, (10, -5, 8, 4))
    assert e_mm < 0.5 and e_deg < 0.3
    assert np.max(np.abs(q - kp.q)) < math.radians(30)       # same branch, no J4/J6 spin
    assert np.allclose((kp.A @ scene.w.fk_tcp(q))[:3, 3], kp.T[:3, 3] + np.array([10, -5, 8]) / 1000, atol=1e-3)


def test_an_obstacle_on_a_candidate_fails_the_clearance_gate(real):
    """synthetic geometry: a box put where the +x candidate of lift_up carries the plug"""
    scene, kps, base = real
    kp = next(k for k in kps if k.name == "side_w1_retreat")
    cs = C.make_candidates(scene, kp, offsets=[(0, 0, 0, 0), (15, 0, 0, 0)])
    plug = scene.plug_box(cs[1].q)
    T = np.eye(4)
    T[:3, 3] = (plug.T @ np.r_[plug.center, 1])[:3] + np.array([0.012, 0, 0])
    obst = dict(scene.obstacles)
    obst["synthetic"] = [G.Box("synthetic", T, (0, 0, 0), (0.008, 0.02, 0.02))]
    sc2 = G.Scene(scene.w, obstacles=obst)
    sc2.set_grasp(kps[1].q)
    for c in cs:
        C.check(sc2, c, kps, {}, base)
    assert cs[1].gates["clear"] is False and not cs[1].ok
    assert cs[1].metrics["clear_obj"].startswith("synthetic")


def test_joint_limit_and_j5_gates(real):
    scene, kps, base = real
    kp = next(k for k in kps if k.name == "lin_pre_insert")
    c = C.make_candidates(scene, kp, offsets=[(0, 0, 0, 0)])[0]
    c.q = c.q.copy()
    c.q[4] = 0.0                      # J5 on the singularity
    C.check(scene, c, kps, {}, base)
    assert c.gates["j5"] is False
    c.q[4] = kp.q[4]
    c.q[2] = 0.5                      # J3 above its 0.061 rad limit
    C.check(scene, c, kps, {}, base)
    assert c.gates["limits"] is False


def test_tool_wind_counts_a_full_tool_turn():
    q0 = np.array([0, -0.5, -1.0, 0, -0.8, 0.0])
    q1 = q0.copy()
    q1[5] = math.radians(150)
    scene = G.Scene()
    assert C.tool_wind_deg(scene, [q0, q1], n=40) == pytest.approx(150, abs=1)


def test_cable_proxy_strain_and_wrap(real):
    scene, kps, _ = real
    kp = next(k for k in kps if k.name == "lin_pre_insert")
    cab = scene.cable(kp.q, kp.width, True)
    assert cab["mode"] == "carried" and not cab["strained"] and not cab["wrapped"]
    far = scene.sc_boot.copy()
    scene2 = G.Scene(scene.w)
    scene2.set_grasp(kps[1].q)
    scene2.sc_boot = far + np.array([0, 0, -1.0])        # SC end 1 m away: the chord is longer than the cable
    assert scene2.cable(kp.q, kp.width, True)["strained"]


# ---------------------------------------------------------------- Cosmos parser
def _ans(obj, think="The gripper is above the board."):
    return f"<think>{think}</think>\n```json\n{json.dumps(obj)}\n```"


def test_parse_good_clear_vote():
    v = J.parse_vote(_ans({"closest": "nic", "gap": "large", "aligned": None, "cable_bad": False, "reason": "clear"}))
    assert v["good"] is True and v["closest"] == "nic"


def test_parse_touching_is_bad_unless_expected():
    a = _ans({"closest": "nic", "gap": "touching", "aligned": None, "cable_bad": False, "reason": "plug hits the bracket"})
    assert J.parse_vote(a)["good"] is False
    assert J.parse_vote(a, port=True, expected=("nic", "port"))["good"] is True


def test_parse_misaligned_only_counts_at_a_port():
    a = _ans({"closest": "none", "gap": "large", "aligned": "false", "cable_bad": None, "reason": "tilted"})
    assert J.parse_vote(a, port=False)["good"] is True
    assert J.parse_vote(a, port=True)["good"] is False


def test_parse_cable_bad_and_garbage():
    assert J.parse_vote(_ans({"closest": "cable", "gap": "small", "aligned": None, "cable_bad": True, "reason": "wrapped"}))["good"] is False
    assert J.parse_vote("<think>never finished")["good"] is None
    assert J.parse_vote("no json here")["good"] is None
    assert J.parse_vote(_ans({"closest": "board", "gap": "huge"}))["good"] is None


def test_fuse_majority_veto_and_unsure():
    g = {"good": True, "reason": "ok"}
    b = {"good": False, "reason": "touch"}
    u = {"good": None, "reason": ""}
    assert J.fuse([g, g, b])["good"] is True and J.fuse([g, g, b])["confidence"] == pytest.approx(0.67, abs=0.01)
    assert J.fuse([b, b, g])["good"] is False
    assert J.fuse([g, b, u])["good"] is None


def test_judge_with_a_canned_transport_logs_raw_answers(tmp_path):
    canned = [_ans({"closest": "none", "gap": "large", "aligned": None, "cable_bad": False, "reason": f"clear {i}"}) for i in range(3)]
    calls = []

    def post(endpoint, body, timeout):
        calls.append(body)
        return {"choices": [{"message": {"content": t}} for t in canned[:body["n"]]]}
    jpg = b"\xff\xd8\xff\xd9"
    log = tmp_path / "raw.jsonl"
    v = J.judge({"cam1": jpg, "cam2": jpg, "overview": jpg}, "carry", post=post, log_path=log, tag="x")
    assert v["good"] is True and v["n_good"] == 3 and len(calls) == 1 and calls[0]["temperature"] == 0.3 and calls[0]["n"] == 3
    rec = json.loads(log.read_text().splitlines()[0])
    assert len(rec["answer"]["raw"]) == 3


def test_judge_asks_again_when_the_server_ignores_n():
    def post(endpoint, body, timeout):
        return {"choices": [{"message": {"content": _ans({"closest": "none", "gap": "large", "reason": "x"})}}]}
    v = J.judge({"cam1": b"\xff\xd8\xff\xd9"}, "carry", post=post)
    assert len(v["votes"]) == 3


# ---------------------------------------------------------------- render layout
def test_render_program_layout():
    q0, q1 = np.zeros(6), np.ones(6) * 0.1
    prog, kmap = render.build_program([{"cid": "a:c0", "joints": q0, "width": 0.0959},
                                       {"cid": None, "label": "grasp1 close", "joints": q0, "width": 0.012},
                                       {"cid": "b:c0", "joints": q1, "width": 0.012}])
    assert sorted(kmap.values()) == ["a:c0", "b:c0"]
    labs = [s["label"] for s in prog["samples"]]
    assert all(prog["samples"][k]["label"].startswith("cand ") for k in kmap)
    i_close = labs.index("grasp1 close")
    assert all(s["gripper_width_m"] == pytest.approx(0.0959) for s in prog["samples"][:i_close])   # open until the close
    assert [s["k"] for s in prog["samples"]] == list(range(len(prog["samples"])))


# ---------------------------------------------------------------- search
def _fake_render(stills, tag):
    return {"images": {s["cid"]: {"cam1": b"x"} for s in stills if s.get("cid")}, "contacts": {}, "meta": {"fake": True}}


def test_search_picks_the_valid_candidate_cosmos_marks_good(real):
    scene, kps, _ = real
    want = "side_w1_retreat:c4"   # -15 mm y: numerically valid, not the first in score order
    seen = []

    def judge(images, what, port, expected, cand):
        seen.append(cand.cid)
        good = cand.cid == want or cand.kp != "side_w1_retreat"
        return {"good": good, "n_good": 3 if good else 0, "n_bad": 0 if good else 3, "confidence": 1.0, "reasons": ["fake"]}
    res = S.search(scene, kps, _fake_render, judge, log=lambda *a: None, fine=False)
    assert res["picks"]["side_w1_retreat"].cid == want
    assert res["picks"]["side_w1_retreat"].ok
    # early stop: every other keypoint was decided by its first (best) candidate
    for kp in kps:
        if kp.name != "side_w1_retreat":
            assert sum(1 for s in seen if s.startswith(kp.name + ":")) == 1, kp.name


def test_search_never_picks_a_gate_failing_candidate(real):
    scene, kps, _ = real

    def judge(images, what, port, expected, cand):
        return {"good": True, "n_good": 3, "n_bad": 0, "confidence": 1.0, "reasons": ["fake"]}
    res = S.search(scene, kps, _fake_render, judge, log=lambda *a: None, fine=True)
    for name, c in res["picks"].items():
        assert c.ok, (name, c.failed())
        assert res["final_ok"][name]
    failing = [c for c in res["all"].values() if not c.ok and not c.cid.startswith("control")]
    assert failing                                  # there are gate failures to avoid
    picked = {c.cid for c in res["picks"].values()}
    assert not picked & {c.cid for c in failing}


def test_search_keeps_the_taught_pose_when_cosmos_vetoes_everything(real):
    scene, kps, _ = real

    def judge(images, what, port, expected, cand):
        bad = cand.kp == "side_w1a_reorient"
        return {"good": not bad, "n_good": 0 if bad else 3, "n_bad": 3 if bad else 0, "confidence": 1.0, "reasons": ["fake"]}
    res = S.search(scene, kps, _fake_render, judge, log=lambda *a: None, fine=True)
    assert res["picks"]["side_w1a_reorient"].offset == (0, 0, 0, 0)
    assert res["why"]["side_w1a_reorient"].startswith("VETOED")
