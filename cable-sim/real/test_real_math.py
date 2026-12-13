"""Check the real-cell pose math against relative_servo.py (scipy). Run with the simulation environment."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import relative_servo
from real_common import (Live, action_of, apply_relative, load_grip, matrix_to_pose, pose_to_matrix, true_action)

# Use the cell API contract without a connection or a background thread.
from unittest.mock import Mock
live = Live.__new__(Live)
live.cell = Mock()
rng = np.random.default_rng(1)
for _ in range(200):
    m = np.eye(4)
    m[:3, :3] = Rotation.random(random_state=rng.integers(1 << 30)).as_matrix()
    m[:3, 3] = rng.normal(0, .3, 3)
    np.testing.assert_allclose(pose_to_matrix(matrix_to_pose(m)), m, atol=1e-9)
    q = Rotation.from_matrix(m[:3, :3]).as_quat()
    np.testing.assert_allclose(pose_to_matrix([*m[:3, 3], *q]), m, atol=1e-9)
    live.cell.state.return_value = {"tcp_pose": matrix_to_pose(m)}
    repaired = live.tcp()
    np.testing.assert_allclose(repaired[:3, 3], m[:3, 3] - .005*m[:3, 0], atol=1e-9)
    live.move_tcp(repaired, speed=.005)
    sent = live.cell.move_l.call_args.args[0]
    np.testing.assert_allclose(pose_to_matrix(sent), m, atol=1e-9)
    for plug in ("SFP", "SC"):
        g = load_grip(plug)
        a = np.r_[rng.normal(0, 2, 3), rng.normal(0, 3, 3)]
        np.testing.assert_allclose(apply_relative(m, g, a, .7), relative_servo.apply_relative(m, g, a, .7), atol=1e-12)
        # true_action inverts apply_relative, and matches relative_label for any grasp X.
        target = apply_relative(m, g, a)
        np.testing.assert_allclose(true_action(m, target, g), a, atol=1e-9)
        X = np.eye(4); X[:3, :3] = Rotation.random(random_state=1).as_matrix(); X[:3, 3] = rng.normal(0, .01, 3)
        v, vt = m @ np.linalg.inv(g), target @ np.linalg.inv(g)
        np.testing.assert_allclose(relative_servo.relative_label(v, v @ X, vt @ X), a, atol=1e-9)
        np.testing.assert_allclose(action_of(np.linalg.inv(v) @ vt), a, atol=1e-9)
print("pose math: all checks passed")
