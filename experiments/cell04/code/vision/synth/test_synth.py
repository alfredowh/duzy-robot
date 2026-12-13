"""Tests of the synthetic-data generator that need no Isaac Sim: ~/venvs/sim/bin/python -m pytest -q test_synth.py
(numpy, scipy, pyyaml; cv2 and usd-core are used when present, their tests skip otherwise)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth_core as sc  # noqa: E402
import to_coco as tc  # noqa: E402

geo = sc.geo


@pytest.fixture(scope="module")
def cfg():
    return sc.load_config()


@pytest.fixture(scope="module")
def rig(cfg):
    return sc.Rig(cfg)


# ------------------------------------------------------------------ config and camera math
def test_config_objects_complete(cfg):
    names = {o["category"] for o in cfg["objects"]}
    assert names == set(cfg["categories"])
    for o in cfg["objects"]:
        assert o["bbox_source"] in ("replicator", "analytic")
        assert len(o["dims_mm"]) == 3 and "guessed" in o
        for k in o.get("guessed_keypoints", []):
            assert k in o["keypoints"]


def test_scale_intrinsics_matches_world_yaml_1024(rig):
    ref = rig.world.K("cam2")
    assert np.abs(rig.cam["cam2"]["K"] - ref).max() < 1e-3  # the half-pixel convention reproduces cell04_world.yaml
    assert rig.cam["cam1"]["K"][0, 0] == pytest.approx(1345.283352 / 2, abs=0.01)  # team cam1 calibration after the 2026-12-13 re-mount (b24fe30)


def test_scale_intrinsics_rejects_other_aspect():
    with pytest.raises(AssertionError):
        sc.scale_intrinsics(np.eye(3), (2048, 1536), (1024, 700))


def test_project_matches_opencv_rational(rig):
    cv2 = pytest.importorskip("cv2")
    m = rig.cam["cam2"]
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-0.25, 0.25, (200, 2)), rng.uniform(0.15, 0.5, 200)]
    uv, front = sc.project(m["K"], m["D"], P)
    ref, _ = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), m["K"], m["D"])
    assert front.all()
    assert np.abs(uv - ref.reshape(-1, 2)).max() < 1e-6


def test_distortion_field_cam2_fold_and_corners(rig):
    m = rig.cam["cam2"]
    f = sc.distortion_field(m["K"], m["D"], m["size"])
    assert 70 < f["fold_half_angle_deg"] < 80
    assert 500 < f["valid_radius_px"] < 560
    assert f["covers_corners"] is False  # the calibrated model does not reach the image corners: documented limitation
    f0 = sc.distortion_field(rig.cam["cam1"]["K"], rig.cam["cam1"]["D"], rig.cam["cam1"]["size"], r_max=5.0)
    assert f0["covers_corners"] is True


def test_kelvin_to_rgb():
    warm, day = sc.kelvin_to_rgb(2700), sc.kelvin_to_rgb(6500)
    assert warm[0] > warm[2] + 0.3
    assert min(day) > 0.9


# ------------------------------------------------------------------ plan and labels
def test_spec_reproducible_and_independent_of_count(cfg):
    a = sc.make_plan(cfg, 5, seed=3)
    b = sc.make_plan(cfg, 12, seed=3)
    assert json.dumps(a) == json.dumps(b[:5])
    assert sc.make_spec(cfg, 7, 3) == sc.make_plan(cfg, 3, 3, start=7)[0]
    assert sc.make_spec(cfg, 7, 4) != sc.make_spec(cfg, 7, 3)


def test_plan_respects_bounds(cfg):
    of, bs = cfg["cameras"]["cam2"]["offsets"], cfg["randomization"]["board_shift"]
    plan = sc.make_plan(cfg, 300, seed=5)
    assert max(abs(s["offset"]["dx_mm"]) for s in plan) <= of["xyz_mm"]
    assert max(abs(s["offset"]["dyaw_deg"]) for s in plan) <= of["yaw_deg"]
    assert max(abs(s["offset"]["roll_deg"]) for s in plan) <= of["tilt_deg"]
    assert max(abs(s["board_shift"]["dx_mm"]) for s in plan) <= bs["xy_mm"]
    assert max(abs(s["board_shift"]["dyaw_deg"]) for s in plan) <= bs["yaw_deg"]
    yaw_only = sum(1 for s in plan if s["offset"]["roll_deg"] == 0 and s["offset"]["pitch_deg"] == 0)
    assert 0.35 < yaw_only / len(plan) < 0.65
    assert {s["look_pose"] for s in plan} == {"approach1", "lin_at_port2"}
    assert {s["plug_state"] for s in plan} == {"holder", "gripper"}


def test_label_sign_convention_of_c1(cfg, rig):
    """label = correction(cur, taught'): displace(cur, label) returns to the (board-relative) taught pose; same as collect_c1.py"""
    n = 0
    for s in sc.make_plan(cfg, 60, seed=2):
        g = sc.frame_geometry(rig, s)
        back = geo.displace(g["tcp_pose"], g["label"])
        if g["tilt_deg"] < 1e-6:
            n += 1
            t, a = geo.distance(back, g["taught_retargeted_tcp"])
            assert t < 1e-6 and a < 1e-6
            lab = np.array([g["label"][k] for k in ("dx_mm", "dy_mm", "dz_mm")])
            cmd = np.array([g["offset_cmd"][k] for k in ("dx_mm", "dy_mm", "dz_mm")])
            assert np.linalg.norm(lab) == pytest.approx(np.linalg.norm(cmd), rel=1e-9)
            assert g["label"]["dyaw_deg"] == pytest.approx(-g["offset_cmd"]["dyaw_deg"], abs=1e-6)
    assert n > 10


def test_zero_offset_gives_taught_camera_pose_and_sees_the_holder(cfg, rig):
    s = sc.make_spec(cfg, 0, 1)
    s["look_pose"], s["plug_state"] = "approach1", "holder"
    s["offset"] = {k: 0.0 for k in s["offset"]}
    s["board_shift"] = {k: 0.0 for k in s["board_shift"]}
    s["handeye_jitter"] = {"dxyz_mm": [0, 0, 0], "rotvec_deg": [0, 0, 0]}
    g = sc.frame_geometry(rig, s)
    T = rig.T_board_base @ sc.T_from_pose7(rig.taught("approach1")) @ rig.T_tcp_cam2
    assert np.abs(g["T_board_cam2"] - T).max() < 1e-9
    assert max(abs(v) for v in g["label"].values()) < 1e-6
    m = rig.cam["cam2"]
    uv, front = sc.project_world(m["K"], m["D"], g["T_board_cam2"], [rig.world.point("holder_sfp", "board")])
    assert front[0] and 0 < uv[0, 0] < 1024 and 0 < uv[0, 1] < 768


def test_board_shift_retargets_taught_pose(cfg, rig):
    s = sc.make_spec(cfg, 0, 1)
    s["offset"] = {k: 0.0 for k in s["offset"]}
    s["board_shift"] = {"dx_mm": 20.0, "dy_mm": -10.0, "dyaw_deg": 5.0}
    g = sc.frame_geometry(rig, s)
    assert max(abs(v) for v in g["label"].values()) < 1e-6  # on the board-relative taught pose: label zero
    assert abs(g["label_vs_nominal_taught"]["dx_mm"]) + abs(g["label_vs_nominal_taught"]["dy_mm"]) > 5  # but not on the nominal one


def test_distractors_stay_on_table_and_off_the_board(cfg):
    rz = cfg["randomization"]
    keep = sc.board_keepout(rz["board_shift"], margin=rz["distractors"]["keep_out_margin_mm"])
    tr = rz["distractors"]["table_rect_mm"]
    seen = 0
    for i in range(80):
        for d in sc.make_spec(cfg, i, 9)["distractors"]:
            x0, x1, y0, y1 = d["aabb"]
            seen += 1
            assert tr["x"][0] <= x0 and x1 <= tr["x"][1] and tr["y"][0] <= y0 and y1 <= tr["y"][1]
            assert x1 < keep[0] or x0 > keep[1] or y1 < keep[2] or y0 > keep[3]
    assert seen > 40


def test_cable_points_lie_on_table():
    pts = sc.cable_points(np.random.default_rng(1), [0.0, 0.0, 0.03], [1.0, 0.0], 0.25, 0.0015)
    assert pts.shape == (18, 3) and pts[:, 2].min() >= 0.0015 - 1e-12 and pts[0, 2] == pytest.approx(0.03)
    assert pts[-1, 2] < 0.004


# ------------------------------------------------------------------ USD scene edits and labels, offline with usd-core
@pytest.fixture(scope="module")
def offline_scene(cfg, rig):
    pytest.importorskip("pxr")
    cs = sc.find_cable_sim(cfg)
    if cs is None:
        pytest.skip("cable-sim checkout not found (CABLE_SIM_DIR)")
    from pxr import Usd
    import replicator_cell04 as rc
    stage = Usd.Stage.Open(str(cs / cfg["paths"]["scene_usd"]))
    return rc.Scene(cfg, rig, cs, argparse.Namespace(allow_pinhole_fallback=False), stage=stage), rc


def _obj(cfg, name):
    return [o for o in cfg["objects"] if o["name"] == name][0]


def _zero(s):
    s["offset"] = {k: 0.0 for k in s["offset"]}
    s["board_shift"] = {k: 0.0 for k in s["board_shift"]}
    return s


def test_sfp_holder_and_plug_moved_to_the_real_cell(cfg, rig, offline_scene):
    S, _ = offline_scene
    w = rig.world
    assert np.linalg.norm(S.world_T("/World/Station/Baseplate/SFPPark")[:3, 3] - w.point("holder_sfp", "board")) < 1e-4
    grip = S.world_T("/World/Station/Baseplate/ParkedSFP/Geometry/Grip")[:3, 3]
    assert np.linalg.norm(grip - w.point("sfp_grip_parked", "board")) < 1e-4


def test_plug_held_in_gripper_is_near_port_a_at_pre_insert(cfg, rig, offline_scene):
    S, _ = offline_scene
    s = _zero(sc.make_spec(cfg, 1, 1))
    s["look_pose"], s["plug_state"] = "lin_at_port2", "gripper"
    g = sc.frame_geometry(rig, s)
    S.apply(s, g)
    tip = S.object_points(_obj(cfg, "sfp_plug"), s)[0]["tip"]
    mouth = np.mean(list(S.object_points(_obj(cfg, "port_a"), s)[0].values()), axis=0)
    d = np.linalg.norm(tip - mouth) * 1000
    assert 10 < d < 40, d  # taught pre-insert stand-off in front of the cage (measured 21 mm)


def test_board_shift_moves_board_items_and_the_parked_plug(cfg, rig, offline_scene):
    S, _ = offline_scene
    s = _zero(sc.make_spec(cfg, 2, 1))
    s["plug_state"] = "holder"
    s["board_shift"] = {"dx_mm": 25.0, "dy_mm": 0.0, "dyaw_deg": 0.0}
    S.apply(s, sc.frame_geometry(rig, s))
    a = S.object_points(_obj(cfg, "port_b"), s)[0]["mouth_tl"]
    p1 = S.world_T("/World/Station/Baseplate/ParkedSFP")[:3, 3]
    s["board_shift"] = {"dx_mm": 0.0, "dy_mm": 0.0, "dyaw_deg": 0.0}
    S.apply(s, sc.frame_geometry(rig, s))
    b = S.object_points(_obj(cfg, "port_b"), s)[0]["mouth_tl"]
    p0 = S.world_T("/World/Station/Baseplate/ParkedSFP")[:3, 3]
    assert np.linalg.norm((a - b) * 1000 - [25.0, 0, 0]) < 0.05
    assert np.linalg.norm((p1 - p0) * 1000 - [25.0, 0, 0]) < 0.05  # the plug is not a child of the board prim and is moved by hand


def _fake_bbox(cats_boxes, id_of):
    dt = np.dtype([("semanticId", "<u4"), ("x_min", "<i4"), ("y_min", "<i4"), ("x_max", "<i4"), ("y_max", "<i4"), ("occlusionRatio", "<f4")])
    arr = np.array([(id_of[c], *b, 0.0) for c, b in cats_boxes], dtype=dt)
    return {"data": arr, "info": {"idToLabels": {str(v): {"class": k} for k, v in id_of.items()}}}


def test_build_annotations_with_fake_annotator_output(cfg, rig, offline_scene):
    S, rc = offline_scene
    s = _zero(sc.make_spec(cfg, 1, 1))
    s["look_pose"], s["plug_state"] = "approach1", "holder"
    g = sc.frame_geometry(rig, s)
    S.apply(s, g)
    m = rig.cam["cam2"]
    W, H = m["size"]
    ids = {"sfp_plug": 1, "plug_holder": 2, "port_b": 3}
    bbox = _fake_bbox([("sfp_plug", (440, 250, 540, 380)), ("plug_holder", (440, 200, 560, 300)), ("plug_holder", (600, 250, 700, 330))], ids)
    inst = np.zeros((H, W), np.uint32)
    rows = rc.build_annotations(S, cfg, "cam2", s, g, bbox, inst, {"idToLabels": {}}, m["size"], m["K"], m["D"], g["T_board_cam2"])
    cats = [r["category"] for r in rows]
    assert cats.count("plug_holder") == 2 and cats.count("sfp_plug") == 1
    plug = [r for r in rows if r["category"] == "sfp_plug"][0]
    assert [k["name"] for k in plug["keypoints"]] == ["tip", "tab_end"]
    assert all(k["v"] == 2 for k in plug["keypoints"])  # empty instance mask: nothing occludes
    assert plug["bbox_source"] == "replicator"
    board = [r for r in rows if r["category"] == "board"]
    assert board and board[0]["bbox_source"] == "analytic" and len(board[0]["keypoints"]) == 4


def test_keypoint_occluded_by_robot_mask(cfg, rig, offline_scene):
    S, rc = offline_scene
    s = _zero(sc.make_spec(cfg, 1, 1))
    s["look_pose"], s["plug_state"] = "approach1", "holder"
    g = sc.frame_geometry(rig, s)
    S.apply(s, g)
    m = rig.cam["cam2"]
    W, H = m["size"]
    inst = np.full((H, W), 7, np.uint32)
    info = {"idToLabels": {"7": "/World/Cell/UF850/Arm/link6"}}
    rows = rc.build_annotations(S, cfg, "cam2", s, g, _fake_bbox([("sfp_plug", (440, 250, 540, 380))], {"sfp_plug": 1}), inst, info,
                                m["size"], m["K"], m["D"], g["T_board_cam2"])
    plug = [r for r in rows if r["category"] == "sfp_plug"][0]
    assert all(k["v"] == 1 for k in plug["keypoints"])  # inside the image but behind the robot


# ------------------------------------------------------------------ to_coco on a fake run
def _fake_run(tmp_path, cfg, rig, n=12):
    cv2 = pytest.importorskip("cv2")
    run = tmp_path / "run"
    (run / "frames").mkdir(parents=True)
    meta = {"schema": "cell04-synth-out/1", "seed": 1, "categories": [{"name": c, "keypoints": sc.kp_names(cfg)[c]} for c in cfg["categories"]],
            "offsets": cfg["cameras"]["cam2"]["offsets"], "look_poses": ["approach1:grasp", "lin_at_port2:pre_insert"], "started": "2026-12-13T10:00:00"}
    (run / "meta.json").write_text(json.dumps(meta))
    for i, s in enumerate(sc.make_plan(cfg, n, 1)):
        g = sc.frame_geometry(rig, s)
        cams = {}
        for cam, size in (("cam1", (960, 600)), ("cam2", (1024, 768))):
            rel = f"{cam}/{i:06d}.png"
            (run / cam).mkdir(exist_ok=True)
            cv2.imwrite(str(run / rel), np.full((size[1], size[0], 3), 90 + i, np.uint8))
            anns = [{"category": "sfp_plug", "bbox_xyxy": [100.0, 120.0, 180.0, 300.0], "bbox_source": "replicator", "occlusion": 0.1,
                     "keypoints": [{"name": "tip", "x": 110.0, "y": 125.0, "v": 2}, {"name": "tab_end", "x": 0.0, "y": 0.0, "v": 0}], "outside_valid_lens": False},
                    {"category": "port_a", "bbox_xyxy": [10.0, 10.0, 50.0, 40.0], "bbox_source": "analytic", "occlusion": None, "keypoints": [],
                     "outside_valid_lens": True}]
            cams[cam] = {"image": rel, "size": list(size), "annotations": anns, "lens_rendered": "pinhole"}
        mt = {k: g[k] for k in ("tcp_pose", "taught_nominal_tcp", "taught_retargeted_tcp", "offset_cmd", "label", "tilt_deg")}
        mt["board_shift"] = s["board_shift"]
        rec = {"frame": i, "spec": s, "look_pose": s["look_pose"], "stage": s["stage"], "plug_state": s["plug_state"], "meta": sc.to_jsonable(mt), "cameras": cams}
        (run / "frames" / f"{i:06d}.json").write_text(json.dumps(sc.to_jsonable(rec)))
    return run


def test_to_coco_keypoints_and_split(tmp_path, cfg, rig):
    run = _fake_run(tmp_path, cfg, rig, 20)
    meta, frames = tc.load_run(run)
    tr, va = tc.to_coco(meta, frames, "cam2", 0.1)
    assert len(tr["images"]) + len(va["images"]) == 20 and len(va["images"]) == 2  # frames 0 and 10
    cats = {c["name"]: c for c in tr["categories"]}
    assert cats["sfp_plug"]["keypoints"] == ["tip", "tab_end"] and cats["port_a"]["keypoints"][0] == "mouth_tl"
    a = [x for x in tr["annotations"] if x["category_id"] == cats["sfp_plug"]["id"]][0]
    assert a["bbox"] == [100.0, 120.0, 80.0, 180.0] and a["keypoints"] == [110.0, 125.0, 2, 0, 0, 0] and a["num_keypoints"] == 1
    assert all(x["category_id"] != cats["port_a"]["id"] for x in tr["annotations"])  # outside the valid lens: dropped
    tr2, _ = tc.to_coco(meta, frames, "cam2", 0.1, keep_outside_valid=True, keypoints=False)
    assert any(x["category_id"] == cats["port_a"]["id"] for x in tr2["annotations"]) and "keypoints" not in tr2["annotations"][0]


def test_merge_coco(tmp_path, cfg, rig):
    run = _fake_run(tmp_path, cfg, rig, 10)
    meta, frames = tc.load_run(run)
    tr, va = tc.to_coco(meta, frames, "cam2", 0.2)
    m = tc.merge_coco([tr, va], ["real/", "synth/"])
    assert len(m["images"]) == len(tr["images"]) + len(va["images"])
    assert len({x["id"] for x in m["annotations"]}) == len(m["annotations"])
    assert m["images"][0]["file_name"].startswith("real/") and m["images"][-1]["file_name"].startswith("synth/")
    bad = json.loads(json.dumps(va))
    bad["categories"][0]["keypoints"] = ["x"]
    with pytest.raises(SystemExit):
        tc.merge_coco([tr, bad])


def test_c1_export_format(tmp_path, cfg, rig):
    run = _fake_run(tmp_path, cfg, rig, 30)
    meta, frames = tc.load_run(run)
    made = tc.write_c1(run, tmp_path / "c1", meta, frames, max_tilt=0.1)
    assert made, "no C1 dataset written"
    n = 0
    for d in map(Path, made):
        m = json.loads((d / "meta.json").read_text())
        assert m["kind"] == "c1-offset" and m["synthetic"] is True and set(m["bounds"]) == {"xy_mm", "z_mm", "yaw_deg"}
        assert m["stage"] in ("grasp", "pre_insert")
        for line in (d / "labels.jsonl").read_text().splitlines():
            r = json.loads(line)
            n += 1
            assert set(r["label"]) == set(geo.KEYS) and r["tilt_deg"] <= 0.1
            assert (d / r["cam2"]).is_file() and (d / r["cam1"]).is_file() and r["stage"] == m["stage"]
            fr = frames[r["source_frame"]]
            assert r["label"] == {k: fr["meta"]["label"][k] for k in geo.KEYS}
            back = geo.displace(r["target_tcp"], r["label"])
            assert geo.distance(back, fr["meta"]["taught_retargeted_tcp"])[0] < 1e-6  # the label brings the arm back
    ok = {"grasp": "holder", "pre_insert": "gripper"}
    assert n == sum(1 for f in frames if f["meta"]["tilt_deg"] <= 0.1 and f["plug_state"] == ok[f["stage"]])


def test_train_c1_can_read_the_export(tmp_path, cfg, rig):
    """the folder is readable with the loader functions of train_c1.py (no torch needed for load_rows / scales_from)"""
    pytest.importorskip("cv2")
    run = _fake_run(tmp_path, cfg, rig, 24)
    meta, frames = tc.load_run(run)
    made = tc.write_c1(run, tmp_path / "c1", meta, frames)
    sys.path.insert(0, str(sc.ROOT / "code" / "vision" / "c1"))
    try:
        import train_c1 as t
    except ImportError as e:  # torch missing in this venv
        pytest.skip(f"train_c1 not importable here: {e}")
    rows = t.load_rows(made)
    assert rows and t.scales_from(rows) == [10.0, 10.0, 10.0, 8.0]


# ------------------------------------------------------------------ dry run
def test_dry_run_prints_plan_without_omni():
    r = subprocess.run([sys.executable, str(HERE / "replicator_cell04.py"), "--dry-run", "--config", str(HERE / "scene_config.yaml"), "--frames", "50"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "DRY RUN" in out and "aspect 1.3333 = 1.3333, ok" in out and "#4 " in out and "dist_to_board_centre" in out
    assert "omni" not in r.stderr


def test_zlib_png_fallback_roundtrip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import replicator_cell04 as rc
    rgb = (np.random.default_rng(0).random((20, 30, 3)) * 255).astype(np.uint8)
    rc._png_zlib(tmp_path / "a.png", rgb)
    assert (cv2.imread(str(tmp_path / "a.png"))[:, :, ::-1] == rgb).all()
    u = (np.random.default_rng(1).random((20, 30)) * 60000).astype(np.uint16)
    rc._png_zlib(tmp_path / "u.png", u)
    assert (cv2.imread(str(tmp_path / "u.png"), cv2.IMREAD_UNCHANGED) == u).all()


def test_c1_export_keeps_only_stage_consistent_plug_states(tmp_path, cfg, rig):
    run = _fake_run(tmp_path, cfg, rig, 60)
    meta, frames = tc.load_run(run)
    made = tc.write_c1(run, tmp_path / "c1", meta, frames)
    for d in map(Path, made):
        m = json.loads((d / "meta.json").read_text())
        for line in (d / "labels.jsonl").read_text().splitlines():
            r = json.loads(line)
            assert r["plug_state"] == {"grasp": "holder", "pre_insert": "gripper"}[m["stage"]]
    allf = tc.write_c1(run, tmp_path / "c1all", meta, frames, all_plug_states=True)
    n_all = sum(len((Path(d) / "labels.jsonl").read_text().splitlines()) for d in allf)
    n_def = sum(len((Path(d) / "labels.jsonl").read_text().splitlines()) for d in made)
    assert n_all > n_def


def test_held_plug_has_closed_jaws(cfg, rig):
    s = sc.make_spec(cfg, 3, 1)
    s["look_pose"], s["plug_state"] = "approach1", "gripper"
    assert sc.frame_geometry(rig, s)["gripper_width_m"] < 0.02  # not the open 0.096 m of approach1
    s["plug_state"] = "holder"
    assert sc.frame_geometry(rig, s)["gripper_width_m"] > 0.09


def test_plug_slide_and_board_correction(cfg, rig, offline_scene):
    import copy
    S, _ = offline_scene
    s = _zero(sc.make_spec(cfg, 2, 1))
    s["plug_state"], s["plug_slide_mm"] = "holder", 0.0
    g = sc.frame_geometry(rig, s)
    S.apply(s, g)
    tip0 = S.object_points(_obj(cfg, "sfp_plug"), s)[0]["tip"]
    s["plug_slide_mm"] = 8.0
    S.apply(s, g)
    tip1 = S.object_points(_obj(cfg, "sfp_plug"), s)[0]["tip"]
    assert np.linalg.norm(tip1 - tip0) * 1000 == pytest.approx(8.0, abs=1e-3)  # along the plug axis
    s["plug_slide_mm"] = 0.0
    S.cfg = copy.deepcopy(S.cfg)
    S.cfg["randomization"]["board_correction"] = {"dx_mm": 5.0, "dy_mm": 0.0, "dyaw_deg": 0.0}
    S.apply(s, g)
    b1 = S.object_points(_obj(cfg, "board"), s)[0]["corner_0"]
    S.cfg["randomization"]["board_correction"] = {"dx_mm": 0.0, "dy_mm": 0.0, "dyaw_deg": 0.0}
    S.apply(s, g)
    b0 = S.object_points(_obj(cfg, "board"), s)[0]["corner_0"]
    assert np.linalg.norm((b1 - b0) * 1000 - [5.0, 0, 0]) < 1e-6


# ---------------------------------------------------------------- pull-out benchmark (plan pose-pullout-benchmark, P.T4)
def test_bench_plan_design_offsets_and_states(cfg):
    n = 660
    plan = sc.make_bench_plan(cfg, n, 3)
    assert len(plan) == n and {s["look_pose"] for s in plan} == {"approach1"}
    kinds = [s["bench_kind"] for s in plan]
    assert kinds.count("grid") == 81 and kinds.count("zero") == 60 and kinds.count("random") == n - 141
    lim = cfg["bench_pullout"]["offset_limits"]
    for s in plan:
        o = s["offset"]
        assert abs(o["dx_mm"]) <= lim["xy_mm"] and abs(o["dy_mm"]) <= lim["xy_mm"] and abs(o["dz_mm"]) <= lim["z_mm"] and abs(o["dyaw_deg"]) <= lim["yaw_deg"]
        assert o["roll_deg"] == 0.0 and o["pitch_deg"] == 0.0 and s["board_shift"] == {"dx_mm": 0.0, "dy_mm": 0.0, "dyaw_deg": 0.0}
    assert all(all(v == 0.0 for k, v in s["offset"].items()) for s in plan if s["bench_kind"] == "zero")
    assert sum(1 for s in plan if s["plug_state"] == "empty") == round(0.15 * n)
    assert {s["empty_variant"] for s in plan if s["plug_state"] == "empty"} == {"table", "absent"}
    assert sc.make_bench_plan(cfg, n, 3)[200] == plan[200] and sc.make_bench_plan(cfg, n, 3, start=200)[0] == plan[200]


def test_bench_label_is_the_c1_label(cfg, rig):
    for s in sc.make_bench_plan(cfg, 150, 3)[::17]:
        g = sc.frame_geometry(rig, s)
        back = sc.geo.displace(g["tcp_pose"], g["label"])
        assert np.allclose(back, g["taught_retargeted_tcp"], atol=1e-9)
        if s["bench_kind"] == "zero":
            assert all(abs(v) < 1e-9 for v in g["label"].values())


def test_cam1_pose_override_is_used(cfg, rig):
    assert rig.cam1_pose_source != "calibration"
    d = np.linalg.norm(rig.T_board_cam1[:3, 3])
    assert 0.8 < d < 0.95  # the refit puts cam1 about 0.85 m above the board (1.6 px/mm in the real frame at f = 1365)
    R_ = rig.T_board_cam1[:3, :3]
    assert np.allclose(R_ @ R_.T, np.eye(3), atol=2e-3) and np.linalg.det(R_) > 0
    m = rig.cam["cam1"]
    uv, front = sc.project_world(m["K"], m["D"], rig.T_board_cam1, np.array([[-0.10625, -0.125, 0.012], [0.10625, 0.125, 0.012]]))
    assert front.all()
    px_per_mm = np.linalg.norm(uv[0] - uv[1]) * 2 / np.hypot(212.5, 250)  # uv is at the 960 px render size: x2 -> 1920 px
    assert 1.5 < px_per_mm < 1.8


def test_bench_export(tmp_path, cfg, rig):
    pytest.importorskip("cv2")
    run = _fake_run(tmp_path, cfg, rig, 6)
    for p in sorted((run / "frames").glob("*.json")):
        fr = json.loads(p.read_text())
        fr["plug_state"] = "empty" if fr["frame"] % 3 == 0 else "holder"
        fr["meta"]["label"] = {"dx_mm": 1.0, "dy_mm": -2.0, "dz_mm": 0.5, "dyaw_deg": 3.0}
        fr["meta"]["bench"] = {"kind": "grid", "empty_variant": "absent" if fr["plug_state"] == "empty" else None, "plug_state": fr["plug_state"]}
        p.write_text(json.dumps(fr))
    dst = tmp_path / "jpg"
    tc.write_bench(run, dst, quality=90, name="t")
    rows = [json.loads(line) for line in (dst / "bench_labels.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and rows[0]["state"] == "EMPTY" and rows[1]["state"] == "FULL"
    r = rows[1]
    assert {"id", "source", "look_pose", "dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "state", "cam1", "cam2"} <= set(r) and r["source"] == "synth" and r["cam1_provisional"]
    assert r["dy_mm"] == -2.0 and (dst / r["cam1"]).is_file() and (dst / r["cam2"]).suffix == ".jpg"
    raw = [json.loads(line) for line in (run / "bench_labels.jsonl").read_text().splitlines()]
    assert raw[0]["cam2"].endswith(".png") and (run / raw[0]["cam2"]).is_file()
    assert json.loads((dst / "frames" / "000001.json").read_text())["cameras"]["cam2"]["image"] == "cam2/000001.jpg"
    assert (dst / "coco" / "cam1_train.json").is_file() and "jpg" in json.loads((dst / "coco" / "cam2_train.json").read_text())["images"][0]["file_name"]
    assert json.loads((dst / "bench_meta.json").read_text())["cam1_provisional"] is True
