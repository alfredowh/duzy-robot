"""Offline tests of the pull-out benchmark harness: ~/venvs/cell/bin/python -m pytest -q test_bench.py   # pc1-test-ok: offline bench suite
A tiny synthetic dataset is made in the test: one real cam2 frame shifted / rotated by known pixels, labels from a known Jacobian."""
import json
import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset as ds  # noqa: E402
import method as mt  # noqa: E402
import run_bench as rb  # noqa: E402

cv2 = pytest.importorskip("cv2")
J_TRUE = np.array([[3.2, 0.4], [-0.3, 3.0]])  # px per mm: [dx_px, dy_px] = J @ [tx_mm, ty_mm]


def real_frame():
    p = ds.find_task_file(f"{ds.RUNS_REL}/2026-12-12-16-teach-run5/frames/06_approach1_t0505522ms_cam2.jpg")
    if p is None:
        pytest.skip("real run 5 frame not available")
    return cv2.imread(str(p))


def shifted(goal, c_xy_mm, dyaw_deg, J=J_TRUE, k=1.0):
    """the view after the gripper is displaced so that the correction is c: scene shifts by -J c, rotates by -k dyaw (cv2 sense)"""
    o = -(J @ np.array(c_xy_mm))
    h, w = goal.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -k * dyaw_deg, 1.0)
    M[:, 2] += o
    return cv2.warpAffine(goal, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    goal = real_frame()
    rng = np.random.default_rng(3)
    w = ds.Writer(tmp_path_factory.mktemp("tiny"), "tiny", "approach1", notes=["test"])
    w.set_goal("cam2", goal)
    for i in range(24):
        c = rng.uniform(-4, 4, 2)
        yaw = float(rng.uniform(-3, 3))
        w.add(f"s{i:02d}", "synth", "approach1", {"dx_mm": c[0], "dy_mm": c[1], "dyaw_deg": yaw}, cam2=shifted(goal, c, yaw), state="holder")
    w.add("goal", "real", "approach1", {}, cam2=goal, tags=["goal_frame"])
    return w.close()


def test_dataset_roundtrip(tiny):
    d = ds.Dataset(tiny.root)
    assert len(d.samples) == 25 and d.samples[0].gt["dx_mm"] == tiny.samples[0].gt["dx_mm"]
    v = d.samples[0].view({"cam2", "goal"})
    assert v.cam2.shape == v.goal_cam2.shape and v.cam1 is None
    assert not hasattr(v, "gt")
    cal, ev = ds.split_calibration(d.samples, 0.3, 0)
    assert len(cal) + len(ev) == 25 and all("goal_frame" not in s.tags for s in cal) and 3 <= len(cal) <= 14


def test_view_hides_unrequested(tiny):
    v = tiny.samples[0].view(set())
    assert v.cam1 is None and v.cam2 is None and v.goal_cam2 is None


def test_null_and_metrics(tiny):
    rows, info = rb.run_method(mt.discover(["null"])["null"], tiny, tiny.samples[:24], [], {}, "/tmp")
    m = rb.metrics(rows)
    assert m["answered_pct"] == 100 and info["baseline"]
    assert m["mae_dx"] == pytest.approx(np.mean([abs(s.gt["dx_mm"]) for s in tiny.samples[:24]]))
    assert rb.winner({"null": m}, {"null"}) is None


def test_winner_order():
    a = {"answered": 5, "success_pct": 80.0, "mae_dx": 2, "mae_dy": 2, "mae_yaw": 1}
    b = {"answered": 5, "success_pct": 80.0, "mae_dx": 1, "mae_dy": 1, "mae_yaw": 3}
    c = {"answered": 5, "success_pct": 90.0, "mae_dx": 9, "mae_dy": 9, "mae_yaw": 9}
    assert rb.winner({"a": a, "b": b}) == "b" and rb.winner({"a": a, "b": b, "c": c}) == "c"


def test_goal_image_fit_from_dataset(tiny, tmp_path):
    out = tmp_path / "rep"
    assert rb.main(["--dataset", str(tiny.root), "--methods", "goal_image,null", "--out", str(out), "--opt", "goal_image.jacobian=fit"]) == 0
    res = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    gi = [r for r in res if r["method"] == "goal_image"]
    assert len(gi) >= 10 and all(r["answered"] for r in gi)
    exy = [math.hypot(r["err"]["dx_mm"], r["err"]["dy_mm"]) for r in gi]
    assert np.mean(exy) < 0.5, exy
    assert np.mean([abs(r["err"]["dyaw_deg"]) for r in gi]) < 0.6
    rep = (out / "report.md").read_text()
    assert "FITTED" in rep and "Winner" in rep and "goal_image" in rep and (out / "hist_goal_image.png").is_file() and (out / "scatter_goal_image.png").is_file()


def test_goal_image_measured_jacobian(tiny, tmp_path):
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps({"J": J_TRUE.tolist(), "Jinv": np.linalg.inv(J_TRUE).tolist(), "cond": 1.0, "rms_px": 0.0}))
    cls = mt.discover(["goal_image"])["goal_image"]
    ev = [s for s in tiny.samples if "goal_frame" not in s.tags][:8]
    rows, info = rb.run_method(cls, tiny, ev, [], {"jacobian": str(jf), "yaw_k": "1.0"}, tmp_path)
    assert "MEASURED" in " ".join(info["notes"])
    exy = [math.hypot(r["err"]["dx_mm"], r["err"]["dy_mm"]) for r in rows if r["answered"]]
    assert len(exy) == 8 and np.mean(exy) < 0.3, exy


def test_zero_offset_gives_zero(tiny, tmp_path):
    """the taught-pose situation: the current frame equals the goal -> the answer is ~0 whatever the Jacobian"""
    s = [x for x in tiny.samples if "goal_frame" in x.tags][0]
    cls = mt.discover(["goal_image"])["goal_image"]
    rows, _ = rb.run_method(cls, tiny, [s], [], {}, tmp_path)
    assert rows[0]["answered"] and abs(rows[0]["err"]["dx_mm"]) < 0.05 and abs(rows[0]["err"]["dy_mm"]) < 0.05


def test_failing_method_counts_as_no_answer(tiny, tmp_path):
    class Boom(mt.Method):
        name, needs = "boom", {"cam2"}

        def estimate(self, s):
            raise RuntimeError("x")
    rows, _ = rb.run_method(Boom, tiny, tiny.samples[:3], [], {}, tmp_path)
    m = rb.metrics(rows)
    assert m["answered"] == 0 and m["success_pct"] == 0 and "RuntimeError" in rows[0]["error"]


def _jpg(p, v=100):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), np.full((48, 64, 3), v, np.uint8))


def test_from_c1_loader(tmp_path):
    src = tmp_path / "c1-approach1-x"
    rows = []
    for i in range(2):
        _jpg(src / f"images/{i:04d}_cam2.jpg")
        _jpg(src / f"images/{i:04d}_cam1.jpg")
        rows.append({"i": i, "pose": "approach1", "stage": "grasp", "cam2": f"images/{i:04d}_cam2.jpg", "cam1": f"images/{i:04d}_cam1.jpg",
                     "offset_cmd": {"dx_mm": 1.0, "dy_mm": 0, "dz_mm": 0, "dyaw_deg": 0},
                     "label": {"dx_mm": -1.0 * (i + 1), "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.5}, "tilt_deg": 0.0})
    (src / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    d = ds.from_c1(src, tmp_path / "out", with_goal=False)
    assert [s.source for s in d.samples] == ["real", "real"] and d.samples[1].gt["dx_mm"] == -2.0 and d.samples[0].state == "holder"
    assert d.samples[0].cam1_path.is_file() and d.samples[0].offset_cmd["dx_mm"] == 1.0


def test_from_synth_run_loader(tmp_path):
    src = tmp_path / "run"
    (src / "frames").mkdir(parents=True)
    (src / "meta.json").write_text(json.dumps({"seed": 1, "look_poses": ["approach1:grasp"]}))
    _jpg(src / "cam2/000000.jpg")
    fr = {"frame": 0, "look_pose": "approach1", "stage": "grasp", "plug_state": "holder",
          "meta": {"label": {"dx_mm": 2.0, "dy_mm": -1.0, "dz_mm": 0.0, "dyaw_deg": 3.0}, "offset_cmd": {"dx_mm": -2.0}, "tilt_deg": 0.0},
          "cameras": {"cam2": {"image": "cam2/000000.jpg", "annotations": [
              {"category": "sfp_plug", "bbox_xyxy": [1, 2, 3, 4], "keypoints": [{"name": "tip", "x": 5.0, "y": 6.0, "v": 2}]}]}}}
    (src / "frames/000000.json").write_text(json.dumps(fr))
    d = ds.from_synth_run(src, tmp_path / "out", with_goal=False)
    s = d.samples[0]
    assert s.source == "synth" and s.gt["dyaw_deg"] == 3.0 and s.keypoints["cam2"]["sfp_plug.tip"] == [5.0, 6.0] and s.boxes["cam2"][0]["xyxy"] == [1, 2, 3, 4]
