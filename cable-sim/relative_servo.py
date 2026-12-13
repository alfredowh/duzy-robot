"""Express wrist corrections at a fixed virtual point on the gripper."""
import numpy as np
from scipy.spatial.transform import Rotation


def relative_label(virtual, tip, desired):
    # The rigid displacement maps the true tip to the socket at unchanged height.
    delta = np.linalg.inv(virtual) @ desired @ np.linalg.inv(tip) @ virtual
    return np.r_[1000 * delta[:3, 3], Rotation.from_matrix(delta[:3, :3]).as_rotvec(degrees=True)]


def apply_relative(tcp, grip, action, gain=1.):
    # grip maps TCP coordinates to the nominal tip frame. No live plug pose is needed.
    step = np.eye(4)
    step[:3, 3] = gain * action[:3] / 1000
    step[:3, :3] = Rotation.from_rotvec(gain * action[3:], degrees=True).as_matrix()
    return tcp @ np.linalg.inv(grip) @ step @ grip


def checkpoint_kind(weights, plug):
    for kind in ("relative192","relative256","jitter256"):
        if (weights/f"{plug}_{kind}.pt").is_file():
            return kind
    raise FileNotFoundError(f"Missing {plug} checkpoint in {weights}")
