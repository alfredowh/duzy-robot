"""Tests of adapters/michal_edge.py. Run: ~/venvs/sim/bin/python -m pytest -q test_adapter_michal_edge.py
Needs Michal's code (third_party/fetch_team_code.sh) and the template cache (third_party/build_michal_templates.py); skipped otherwise."""
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "adapters"))
sys.path.insert(0, str(HERE))
import michal_edge as me  # noqa: E402

CACHE = me.TASK / "local-only" / "cache"
MAIN = pathlib.Path("TASK-realization")
RUN = MAIN / "_tasks/2026-12-12-c03-kitting/01-cell-grasp/part-1/runs/2026-12-12-repeat-pull-2239/cam1"


def _ctx(**opt):
    return SimpleNamespace(options=opt, workdir=str(CACHE), calibration=[], log=lambda *_: None, notes=[])


@pytest.fixture(scope="module")
def method():
    if not (me.DEFAULT_SRC / "parked_pose.py").exists() or not list(CACHE.glob("michal_templates_*.pkl")):
        pytest.skip("Michal's code or the template cache is missing (third_party/README.md)")
    m = me.MichalEdge()
    m.setup(_ctx(mode="window"))
    return m


def test_projection_puts_world_holder_on_the_image(method):
    uv = method.mp.project(method.P, np.array([[method.holder_nom[0, 3], method.holder_nom[1, 3], method.holder_height]]))[0]
    assert 1250 < uv[0] < 1420 and 380 < uv[1] < 500          # the right-hand clamp of the real cam1 frames (about u 1300, v 435)
    assert method.size == (1920, 1200)


def test_no_displacement_gives_no_correction(method):
    c = method.offset_from_plug(method.M_ref)
    assert max(abs(c["dx_mm"]), abs(c["dy_mm"]), abs(c["dz_mm"]), abs(c["dyaw_deg"])) < 1e-6


def test_plug_shift_is_a_tool_frame_correction_of_the_same_size(method):
    D = np.eye(4)
    D[:3, 3] = [0.005, -0.003, 0.0]                              # 5 mm, -3 mm in the board frame
    c = method.offset_from_plug(D @ method.M_ref)
    assert np.hypot(c["dx_mm"], c["dy_mm"]) == pytest.approx(np.hypot(5, 3), abs=0.3)    # tool z is about vertical: the xy length is kept
    assert abs(c["dz_mm"]) < 1.0


def test_plug_yaw_about_board_z_is_a_tool_yaw(method):
    from scipy.spatial.transform import Rotation as R
    D = np.eye(4)
    D[:3, :3] = R.from_euler("z", 3.0, degrees=True).as_matrix()
    c = method.offset_from_plug(D @ method.M_ref)
    assert abs(abs(c["dyaw_deg"]) - 3.0) < 0.6                    # tool z is only about parallel to the board normal at the taught pose


def test_tcp_pose_of_the_sample_is_the_current_pose(method):
    D = np.eye(4)
    D[:3, 3] = [0.004, 0.0, 0.0]
    M = D @ method.M_ref
    c0 = method.offset_from_plug(M)
    cur = method.geo.displace(method.taught, {"dx_mm": 2.0, "dy_mm": 0.0, "dz_mm": 0.0, "dyaw_deg": 0.0})
    c1 = method.offset_from_plug(M, cur)
    assert np.hypot(c1["dx_mm"] - c0["dx_mm"], c1["dy_mm"] - c0["dy_mm"]) == pytest.approx(2.0, abs=0.05)


def test_real_still_with_the_plug_upright_is_answered(method):
    import cv2
    f = RUN / "r2_0b_approach1.jpg"
    if not f.exists():
        pytest.skip("real still not available")
    m = me.MichalEdge()
    m.setup(_ctx(mode="window", min_holder="0.3", min_plug="0.3"))
    a = m.estimate(SimpleNamespace(cam1=cv2.imread(str(f))))
    assert set(("dx_mm", "dy_mm", "dyaw_deg")) <= set(a)
    assert abs(a["dx_mm"]) < 40 and abs(a["dy_mm"]) < 40 and abs(a["dyaw_deg"]) < 30
    assert m.last["seconds"] < 5


def test_decoy_clamp_is_refused_by_the_gate(method):
    import cv2
    f = RUN / "r1_0_start.jpg"        # the plug leans out of the clamp in this still: the window fit lands on the other clamp
    if not f.exists():
        pytest.skip("real still not available")
    m = me.MichalEdge()
    m.setup(_ctx(mode="window", min_holder="0.3", min_plug="0.3"))
    with pytest.raises(RuntimeError):
        m.estimate(SimpleNamespace(cam1=cv2.imread(str(f))))


def test_wrong_frame_size_is_an_error(method):
    with pytest.raises(ValueError):
        method.estimate(SimpleNamespace(cam1=np.zeros((100, 100, 3), np.uint8)))
