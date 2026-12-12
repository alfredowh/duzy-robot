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
