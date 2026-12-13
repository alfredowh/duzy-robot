"""Gripper and extraction axes in the local CAD frames of the plugs."""
import numpy as np
from scipy.spatial.transform import Rotation


def pull_axis(label):
    # The guide direction stays fixed when the wrist tilts.
    return np.array({"SFP": [0, 1, 0], "SC": [-1, 0, 0]}[label])


def grasp_axes(label):
    if label == "SFP":
        # Tilt about the closing axis to clear the overhead camera with link 4.
        closing, tilt = [-1, 0, 0], 8
    else:
        # Reverse the jaws by 180 degrees to clear the NIC. Tilt away from the post.
        closing, tilt = [0, 0, -1], -4
    z = pull_axis(label)
    axes = np.column_stack((closing, np.cross(z, closing), z))
    return axes @ Rotation.from_euler("x", tilt, degrees=True).as_matrix()
