"""Offline tests of plug_axis.py and insert_planner.py (KIT-ADR-008 am.17). No robot, no network.

# pc1-test-ok: offline unit suite
    ~/venvs/sim/bin/python -m pytest code/vision/adaptive/test_plug_axis.py -q          (from TASK-realization/)

Synthetic drawn frames always run; tests on today's real frames skip when the run folders are not in the checkout.
"""
from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import insert_planner as IP  # noqa: E402
import plug_axis as PA  # noqa: E402

RUNS = PA.RUNS


def frame(run, name, cam="cam2"):
    p = RUNS / f"2026-12-13-adaptive-{run}" / cam / f"{name}.jpg"
    if not p.is_file():
        pytest.skip(f"real frame not in this checkout: {p}")
    return cv2.imread(str(p))


def synth(board_deg=0.0, plug_dx=0.0):
    """960x720: dark board above a straight front edge (through (420, 322), angle board_deg), white table below, a grey 35 px plug"""
    im = np.full((720, 960, 3), 250, np.uint8)
    t = np.tan(np.radians(board_deg))
    yy, xx = np.mgrid[0:720, 0:960]
    im[yy < 322 + (xx - 420) * t] = 25
    x0 = int(470 + plug_dx)
    im[330:450, x0:x0 + 35] = 70
    im[250:315, x0 - 10:x0 + 45] = 100                  # holder block
    return cv2.GaussianBlur(im, (3, 3), 0)


def rotate(img, deg, centre=(488, 330)):
    M = cv2.getRotationMatrix2D(centre, deg, 1.0)       # + = counterclockwise on the screen
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------ geometry
def test_robust_line_rejects_outliers():
    y = np.arange(100.0)
    pts = np.c_[0.05 * y + 10, y]
    pts[::10, 0] += 8.0
    m, c, n, sd = PA.robust_line(pts)
    assert abs(m - 0.05) < 1e-3 and n >= 85 and sd < 0.05


def test_undistort_identity_scale_and_centre():
    K = PA.scaled_K(960)
    p = PA.undistort([[K[0, 2], K[1, 2]]], 960)
    assert np.allclose(p, [[K[0, 2], K[1, 2]]], atol=1e-3)
    assert abs(PA.scaled_K(1024)[0, 0] / PA.scaled_K(960)[0, 0] - 1024 / 960) < 1e-9


def test_synthetic_board_rotation_sign_and_gain():
    ref = PA.measure_cam2(synth(0.0))
    ref["path"] = "synthetic"
    assert ref["plug"] and ref["board"], ref["notes"]
    for deg in (-2.0, 1.0, 3.0):
        a = PA.analyse_cam2(synth(deg), ref=ref)
        assert a["ok"], a["notes"]
        # a board line turned clockwise on the screen (positive pixel slope) reads as a negative yaw; the undistortion changes the gain a little
        assert np.sign(a["yaw_deg"]) == -np.sign(deg)
        assert abs(abs(a["yaw_deg"]) - abs(deg)) < 0.35 * abs(deg) + 0.1


def test_synthetic_plug_centre_shift():
    ref = PA.measure_cam2(synth())
    ref["path"] = "synthetic"
    jac = {"Jinv": [[1.0, 0.0], [0.0, 1.0]]}
    a = PA.analyse_cam2(synth(plug_dx=6.0), ref=ref, jac=jac)
    assert abs(a["centre_offset_px"][0] - 6.0) < 0.6 and abs(a["centre_offset_px"][1]) < 0.6
    assert a["mm_source"] == "measured Jinv"
    assert PA.analyse_cam2(synth(plug_dx=6.0), ref=ref)["mm_source"].startswith("NOMINAL")


def test_missing_features_are_not_ok():
    blank = np.full((720, 960, 3), 128, np.uint8)
    a = PA.analyse_cam2(blank, ref=PA.measure_cam2(synth()) | {"path": "synthetic"})
    assert not a["ok"] and a["yaw_deg"] is None and a["conf"] < 0.2 and a["notes"]


# ------------------------------------------------------------------ real frames (skip when absent)
@pytest.mark.parametrize("deg", [-4.0, -2.0, 2.0, 4.0, 8.0])
def test_real_frame_rotated_reads_its_rotation(deg):
    base = frame("0325", "r1_1_approach1_i1")
    a0 = PA.analyse_cam2(base)["yaw_deg"]
    a = PA.analyse_cam2(rotate(base, deg))
    assert a["ok"]
    assert abs((a["yaw_deg"] - a0) - deg) < 0.3 + 0.05 * abs(deg)   # counterclockwise on the screen -> positive yaw


def test_real_commanded_yaw_is_measured_0254():
    """run 0254 commanded tool yaw totals 0, -0.35, -0.85, -1.75 deg at looks 0..3 (the diverging assumed sign of am.15)"""
    cmd = [0.0, -0.35, -0.85, -1.75]
    got = [PA.analyse_cam2(frame("0254", f"r1_1_approach1_i{i}"))["yaw_deg"] for i in range(4)]
    gain = np.polyfit(cmd, got, 1)[0]
    assert 0.7 < gain < 1.0 and abs(got[3] - IP.LOG_GAIN * cmd[3]) < 0.3


def test_real_0325_r2_tool_not_rotated():
    """0325 r1 and r2 commanded the same yaw total (-0.04 deg): the board line agrees within 0.15 deg; the logged ECC -1.3 deg is not a tool turn"""
    r1 = PA.analyse_cam2(frame("0325", "r1_1_approach1_i1"))["yaw_deg"]
    for i in range(4):
        assert abs(PA.analyse_cam2(frame("0325", f"r2_1_approach1_i{i}"))["yaw_deg"] - r1) < 0.15


def test_real_cam1_states():
    assert PA.analyse_cam1(frame("0325", "r2_3_put_back", "cam1"))["state"] == "LYING"
    up = PA.analyse_cam1(frame("0325", "r1_3_put_back", "cam1"))
    lean = PA.analyse_cam1(frame("0310", "r1_3_put_back", "cam1"))
    assert up["state"] == lean["state"] == "UPRIGHT_BODY"
    assert lean["tilt_deg"] < up["tilt_deg"] - 2.5     # 0310's put-back left the plug leaning (am.16 evidence)


# ------------------------------------------------------------------ planner
J3_OK = {"J3": [[1.0, 0.0, 0.0], [0.0, 1.6, 0.0], [0.0, 0.0, -1.0]], "J3inv": [[1.0, 0.0, 0.0], [0.0, 0.625, 0.0], [0.0, 0.0, -1.0]],
         "cond3": 1.0, "rms3_px": 0.2, "rms3_deg": 0.05}


def G(angle, ok=True, conf=0.9):
    return {"ok": ok, "yaw_deg": angle if ok else None, "conf": conf, "lean_deg": 0.0, "centre_offset_mm": [0.1, 0.0], "notes": []}


def COS(direction, mag="1-2"):
    sign = {"clockwise": -1, "counterclockwise": 1, "none": 0, None: None}[direction]
    return {"aligned": direction == "none" if direction else None, "direction": direction, "magnitude_bin": mag, "sign": sign,
            "votes": [{"aligned": direction == "none", "direction": direction, "magnitude_bin": mag}] * 3}


ECC = {"dx_mm": 0.3, "dy_mm": -0.1, "dyaw_deg": -1.2}


def test_plan_small_angle_proceeds():
    p = IP.plan(G(0.3), ECC, COS("none"))
    assert p["decision"] == "PROCEED" and [s["step"] for s in p["steps"]] == ["rotate", "centre", "push"]
    assert p["steps"][1]["command"] == {"dx_mm": 0.3, "dy_mm": -0.1}


def test_plan_agreement_rotates_only_with_measured_j3():
    p = IP.plan(G(-1.4), ECC, COS("clockwise"))
    r = p["steps"][0]
    assert p["decision"] == "ROTATE_FIRST" and r["execute"] is False and "NOT executed" in r["why"]
    p = IP.plan(G(-1.4), ECC, COS("clockwise"), response=J3_OK)
    r = p["steps"][0]
    assert r["execute"] is True and abs(r["command"]["dyaw_deg"] - 1.4) < 1e-9     # rotate by -angle through J3
    p = IP.plan(G(-1.4), ECC, COS("clockwise"), response=J3_OK, allow_rotate=False)
    assert p["steps"][0]["execute"] is False and p["decision"] == "ROTATE_FIRST"


def test_plan_disagreement_is_unsure():
    p = IP.plan(G(-1.4), ECC, COS("counterclockwise"), response=J3_OK)
    assert p["decision"] == "UNSURE" and p["steps"][0]["execute"] is False and "disagree" in p["steps"][0]["why"]


@pytest.mark.parametrize("cos", [COS("none"), None, {"aligned": None, "direction": None, "magnitude_bin": None, "sign": None, "votes": []}])
def test_plan_no_confirmation_policy(cos):
    assert IP.plan(G(0.8), ECC, cos)["decision"] == "PROCEED"
    p = IP.plan(G(1.4), ECC, cos, response=J3_OK)
    assert p["decision"] == "UNSURE" and p["policy"] == "NO_CONFIRMATION" and p["steps"][0]["execute"] is False


def test_plan_abort_and_unusable():
    assert IP.plan(G(6.0), ECC, COS("counterclockwise", ">5"))["decision"] == "ABORT"
    assert IP.plan(G(None, ok=False), ECC, COS("none"))["decision"] == "UNSURE"
    assert IP.plan(G(0.1, conf=0.2), ECC, COS("none"))["decision"] == "UNSURE"
    assert IP.plan(G(0.1), ECC, COS("none"), cam1={"state": "LYING", "lying_angle_deg": 25.0})["decision"] == "ABORT"
    assert IP.plan(G(0.1), None, COS("none"))["decision"] == "UNSURE"        # no ECC translation: re-look


def test_plan_lines_are_report_style():
    p = IP.plan(G(-1.4), ECC, COS("clockwise"), response=J3_OK)
    assert p["lines"][0].startswith("- insert plan at approach1: ROTATE_FIRST")
    assert any("1. rotate" in l and "execute True" in l for l in p["lines"])
