"""Tests of the cell 04 world model (pytest; ~/venvs/sim). USD tests are skipped without the cable-sim checkout."""
import json
from pathlib import Path

import numpy as np
import pytest

from world import World, fk_flange, inv, make_T

HERE = Path(__file__).resolve().parent
LAYER = HERE / "trajectories/pullplace_ref.usda"
TRAJ = HERE / "trajectories/pullplace_ref.json"


@pytest.fixture(scope="module")
def w():
    return World.load()


def test_frames_compose(w):
    for a in ("board", "port_a", "cam1"):
        np.testing.assert_allclose(w.T(a, "base") @ w.T("base", a), np.eye(4), atol=1e-9)
    np.testing.assert_allclose(w.T("port_a", "board"), inv(w.T("board", "port_a")), atol=1e-9)


def test_grasp_contact_lands_on_grip_point(w):
    kp = json.load(open(HERE.parents[2] / "programs/pullplace-reference/key_poses.json"))
    g = next(i for i in kp["items"] if i.get("name") == "grasp1")
    # 8.4 mm since the table z is fixed by the measurement (refit_board_z.py residual: 6 mm in x and z at the grasp)
    assert np.linalg.norm(w.point("sfp_grip_parked") - np.array(g["tcp_pose"][:3])) < 0.010


def test_home_fk_close_to_controller(w):
    tcp = np.array(w.data["robot"]["home"]["tcp_pose"][:3])
    assert np.linalg.norm(w.fk_tcp(w.home_joints)[:3, 3] - tcp) < 0.015  # nominal URDF FK, see fit_report fk


def test_cam1_sees_port_a_inside_image(w):
    u, v = w.project("cam1", w.point("port_a"))
    assert 0 < u < 1920 and 0 < v < 1200


def test_retarget_follows_a_moved_port(w):
    traj = json.load(open(TRAJ))
    ins = next(k for k in traj["key_poses"] if k.get("name") == "lin_insert_deep")
    T_rel = make_T(ins["tcp_in_anchor"][:3], ins["tcp_in_anchor"][3:])
    np.testing.assert_allclose(w.retarget(T_rel, "port_a")[:3, 3], ins["tcp_base"][:3], atol=1e-6)
    moved = w.T("base", "port_a") @ make_T((0.01, -0.02, 0.0))
    new = w.retarget(T_rel, "port_a", moved)
    # the TCP keeps its pose relative to the port
    np.testing.assert_allclose(inv(moved) @ new, T_rel, atol=1e-9)


def test_usd_layer_tcp_matches_trajectory(w):
    pxr = pytest.importorskip("pxr")
    if not LAYER.exists():
        pytest.skip("layer not written")
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(LAYER))
    if not stage.GetPrimAtPath("/World/Cell/UF850/Arm/link6"):
        pytest.skip("cable-sim checkout (local-only) not found")
    traj = json.load(open(TRAJ))["trajectory"]["samples"]
    from world import make_T
    sb = w.data["robot"]["sim_base_in_board"]
    T_board_base = make_T(sb["xyz"], sb["quat_xyzw"])
    for k in (0, len(traj) // 3, len(traj) - 1):
        M = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/Cell/UF850/Arm/link6")).ComputeLocalToWorldTransform(Usd.TimeCode(k))).T
        expect = T_board_base @ fk_flange(traj[k]["joints_rad"])
        np.testing.assert_allclose(M[:3, 3], expect[:3, 3], atol=1e-5)


def test_sim_gripper_lands_on_holder_and_port(w):
    """In the sim (nominal FK) the grasp1 / lin_insert_deep TCP must land where the real one did, relative to the board."""
    from world import make_T
    kp = json.load(open(HERE.parents[2] / "programs/pullplace-reference/key_poses.json"))
    sb = w.data["robot"]["sim_base_in_board"]
    T_bs = make_T(sb["xyz"], sb["quat_xyzw"])
    for name in ("grasp1", "lin_insert_deep"):
        k = next(i for i in kp["items"] if i.get("name") == name)
        sim = (T_bs @ w.fk_tcp(k["joints"]))[:3, 3]
        real = (w.T("board", "base") @ np.r_[k["tcp_pose"][:3], 1])[:3]
        # 1.2 mm at grasp1; 3.9 mm at insert, along the port axis (the free plug-depth parameter differs between the two fits)
        assert np.linalg.norm(sim - real) < 0.005, (name, np.linalg.norm(sim - real))
