"""Tests for the board-shift retargeting (no cell, no camera)."""
import math, pathlib, sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import board_shift as BS  # noqa: E402
import retarget_program as RP  # noqa: E402


def test_shift_matrix_rotates_about_pivot():
    D = RP.shift_matrix(0.0, 0.0, 90.0, pivot=(1.0, 0.0))
    assert np.allclose(D @ [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0])
    assert np.allclose(D @ [2.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0])


def test_ik_moves_tcp_by_the_shift_and_identity_keeps_joints():
    w = RP.W.World.load()
    q0 = np.radians([-9.5, -60.1, -97.4, -291.2, -71.7, 308.8])   # the taught 'insert' pose
    q, err, rot = RP.move_q(w, np.eye(4), q0, q0)
    assert np.abs(q - q0).max() < 1e-6 and err < 1e-3
    D = RP.shift_matrix(0.02, -0.01, 0.0)
    q, err, rot = RP.move_q(w, D, q0, q0)
    d = w.fk_tcp(q)[:3, 3] - w.fk_tcp(q0)[:3, 3]
    assert np.allclose(d, [0.02, -0.01, 0.0], atol=5e-4) and rot < 0.1


def test_rigid2d_recovers_motion():
    a = np.array([[0, 0], [0.3, 0], [0.3, 0.2], [0, 0.2]])
    th = math.radians(4); R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    b = (R @ a.T).T + [0.015, -0.02]
    R2, t2 = BS.rigid2d(a, BS.order_like(a, np.roll(b, 2, axis=0)))
    assert np.allclose(R2, R, atol=1e-9) and np.allclose(t2, [0.015, -0.02], atol=1e-9)


def _board_image():
    rng = np.random.default_rng(1)
    img = np.full((1200, 1920, 3), 230, np.uint8)
    cv2.rectangle(img, (900, 400), (1500, 1050), (40, 40, 40), -1)
    for _ in range(250):   # texture (tape, holders, slots) for the feature matching
        x, y = rng.integers(910, 1460), rng.integers(410, 1010); v = int(rng.integers(90, 200))
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(8, 40)), int(y + rng.integers(8, 40))), (v, v, v), -1)
    return img


def test_segment_zero_and_known_shift_on_a_synthetic_board():
    img = _board_image()
    box, _, _ = BS.segment_board(img)
    assert abs(box[:, 0].min() - 900) < 3 and abs(box[:, 1].max() - 1050) < 3
    r = BS.board_shift(img, img)
    assert np.allclose(r["centre_shift_mm"], 0, atol=0.05) and abs(r["dyaw_deg"]) < 0.01
    M = cv2.getRotationMatrix2D((1200.0, 725.0), 2.0, 1.0); M[:, 2] += [40, 25]
    moved = cv2.warpAffine(img, M, (1920, 1200), borderValue=(230, 230, 230))
    K, D, T = BS.load_cam1(); z = BS.TABLE_Z + BS.BOARD_TOP_DZ
    a = BS.to_plane(box, K, D, T, z)[:, :2]
    b = BS.to_plane(((M[:, :2] @ box.T).T + M[:, 2]).astype(np.float32), K, D, T, z)[:, :2]
    r = BS.board_shift(img, moved)
    assert np.allclose(r["centre_shift_mm"], (b.mean(0) - a.mean(0)) * 1000, atol=0.5)


# ---- station-now retarget (coordinator 2026-12-13, option b): continuity, side vias, board_ref, gate
PROG = RP.ROOT / "programs" / "pullplace-reference-j6short"


def _wrist_segment(n=25):
    """a synthetic segment through the wrist singularity: J5 from +6 to -6 deg while J4 and J6 counter-turn (the wrist trade)"""
    a = np.radians([9.5, -23.0, -50.6, -246.9, 6.0, 162.1])
    b = np.radians([9.5, -21.0, -49.0, -306.9, -6.0, 222.1])
    return [{"t_s": float(i), "position": (a + (b - a) * i / (n - 1)).tolist()} for i in range(n)]


def test_trajectory_continuity_seed_through_a_near_singular_segment():
    w = RP.W.World.load()
    D = RP.shift_matrix(-0.05, -0.02, -3.0, pivot=(0.6, 0.06))
    samples = _wrist_segment()
    st = RP.retarget_trajectory(w, D, samples, [True] * len(samples))
    assert st["bad_spans"] == [], st
    assert st["worst_mm"] <= RP.TRAJ_MAX_MM and st["worst_step_deg"] <= RP.TRAJ_MAX_STEP_DEG
    q = np.array([s["position"] for s in samples])
    assert np.degrees(np.abs(np.diff(q, axis=0))).max() < RP.TRAJ_MAX_STEP_DEG + 3.0   # no branch jump between neighbours


def test_trajectory_step_jump_is_reported_as_a_span():
    w = RP.W.World.load()
    samples = _wrist_segment(6)
    calls = []

    def fake_ik(T, seed, ref):   # a solver that flips J6 by 90 deg on the 4th sample (a branch jump)
        calls.append(1)
        q = np.array(seed, float)
        if len(calls) == 4:
            q[5] += math.radians(90)
        return q, 0.0, 0.0
    st = RP.retarget_trajectory(w, np.eye(4), samples, [True] * 6, ik_fn=fake_ik)
    assert st["bad_spans"] and st["bad_spans"][0][0] == 3.0, st


def _retarget_key_poses(w, D, names=("lift_up", "lin_pre_insert")):
    import json
    kp = json.loads((PROG / "key_poses.json").read_text())
    out = {}
    for it in kp["items"]:
        if it.get("kind") == "pose" and it["name"] in names:
            q0 = np.array(it["joints"]); q, err, rot = RP.move_q(w, D, q0, q0)
            out[it["name"]] = (list(q0), q.tolist())
    return out


def test_side_vias_board_relative_moved_free_space_kept():
    import json
    w = RP.W.World.load()
    D = RP.to_world_shift(RP.board_ref.program_board(PROG), RP.board_ref.world_board())
    side = json.loads((PROG / "side_approach.json").read_text())
    old = {v["name"]: list(v["joints"]) for v in side["via"]}
    report, problems = RP.retarget_side_vias(w, D, side, _retarget_key_poses(w, D))
    assert problems == [], problems
    for v in side["via"]:
        if v["name"] in RP.FREE_SPACE_VIAS:
            assert v["joints"] == old[v["name"]] and v["retarget"]["moved"] is False
        else:
            assert v["retarget"]["moved"] and v["retarget"]["ik_err_mm"] <= RP.VIA_TRADE_MAX_MM
            moved = w.fk_tcp(np.array(v["joints"]))[:3, 3]
            assert np.allclose(moved, (D @ w.fk_tcp(np.array(old[v["name"]])))[:3, 3], atol=RP.VIA_TRADE_MAX_MM / 1000)
    # the designed wrist-trade counter-turn survives (cable wind, KIT-ADR-004 am.7): no joint turns > 120 deg between neighbouring vias
    qs = [np.array(v["joints"]) for v in side["via"]]
    assert max(float(np.degrees(np.abs(b - a)).max()) for a, b in zip(qs, qs[1:])) < 120.0
    assert {v["name"] for v in side["via"] if v["retarget"]["moved"]} >= {"side_w0a_wrist_trade", "side_w0b_wrist_trade", "side_w0c_wrist_trade"}
    assert any("swept lift_up" in r for r in report)


def test_retargeted_program_declares_its_board_and_passes_the_gate_an_old_one_is_refused(tmp_path, monkeypatch):
    import json
    import shutil
    src = tmp_path / "src"
    src.mkdir()
    for f in ("key_poses.json", "side_approach.json", "stages.json"):
        shutil.copy(PROG / f, src / f)
    tr = json.loads((PROG / "trajectory.json").read_text())
    tr["samples"] = tr["samples"][:40]   # a short head of the recording (robot-relative start) keeps the test fast
    (src / "trajectory.json").write_text(json.dumps(tr))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["retarget_program.py", str(src), "--to-world", "--out", str(out)])
    assert RP.main() == 0
    rec = json.loads((out / "board_ref.json").read_text())
    assert rec["world_yaml_sha256"] and rec["trajectory_for_replay"] is True and "xy" in rec and "yaw_deg" in rec
    ok, info = RP.board_ref.check_program_board(out)
    assert ok, info["reason"]
    assert (out / "side_approach.json").exists() and "RETARGETED" in json.loads((out / "side_approach.json").read_text())["note"]
    ok_old, info_old = RP.board_ref.check_program_board(PROG)   # the run-5 program (no board_ref.json) stays refused on the moved board
    assert not ok_old and "retarget" in info_old["reason"]


def test_trajectory_marked_not_for_replay_is_refused_by_the_replay_gate(tmp_path):
    import json
    (tmp_path / "board_ref.json").write_text(json.dumps({"xy": [0.0, 0.0], "yaw_deg": 0.0, "trajectory_for_replay": False}))
    assert RP.board_ref.trajectory_for_replay(tmp_path) is False
    assert RP.board_ref.trajectory_for_replay(PROG) is True   # no file: the flag does not apply


def test_anchor_groups_move_holder_and_port_poses_by_their_own_frames(tmp_path, monkeypatch):
    """--anchor-groups with the CURRENT yaml as the old world: holder_sfp and port_a did not move between the two, so the holder- and
    port-group poses keep their joints, while a pure board transform (--to-world from the OLD run-5 board) would move them ~16 cm"""
    import json
    import shutil
    src = tmp_path / "src"
    src.mkdir()
    for f in ("key_poses.json", "side_approach.json", "stages.json"):
        shutil.copy(PROG / f, src / f)
    tr = json.loads((PROG / "trajectory.json").read_text())
    tr["samples"] = tr["samples"][:20]
    (src / "trajectory.json").write_text(json.dumps(tr))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["retarget_program.py", str(src), "--to-world", "--anchor-groups", "--old-world",
                                      str(RP.ROOT / "code/sim/world/cell04_world.yaml"), "--out", str(out)])
    assert RP.main() == 0
    old = {i["name"]: i["joints"] for i in json.loads((PROG / "key_poses.json").read_text())["items"] if i["kind"] == "pose"}
    new = {i["name"]: i["joints"] for i in json.loads((out / "key_poses.json").read_text())["items"] if i["kind"] == "pose"}
    for n in ("approach1", "lift_up", "lin_pre_insert", "lin_insert_deep"):
        assert np.allclose(new[n], old[n], atol=1e-4), n
    assert "--anchor-groups" in json.loads((out / "retarget.json").read_text())["shift_how"]


def test_anchor_groups_need_the_old_world(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["retarget_program.py", str(PROG), "--to-world", "--anchor-groups", "--out", str(tmp_path / "o")])
    assert RP.main() == 3
