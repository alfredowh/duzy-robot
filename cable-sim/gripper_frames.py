"""Gripper positions in metres, measured along the housing axes."""
import numpy as np

# Housing +X points left in the calibrated wrist image.
HOUSING_WIDTH = .146
MIDPOINT_FROM_IMAGE_LEFT = .078
JAW_CENTER_X = HOUSING_WIDTH / 2 - MIDPOINT_FROM_IMAGE_LEFT
GRASP_POINT = (JAW_CENTER_X, 0., -.074)

# The cell API still uses its calibrated flange axes and 172 mm axial offset.
# Its X axis agrees with the housing X axis.
CONTROLLER_FROM_REPAIRED_TCP = np.eye(4)
CONTROLLER_FROM_REPAIRED_TCP[0, 3] = JAW_CENTER_X
REPAIRED_TCP_FROM_CONTROLLER = np.linalg.inv(CONTROLLER_FROM_REPAIRED_TCP)


def housing_for_current_grasp(housing, recorded_center_x):
    """Keep the recorded fingers and plug in place as the housing moves."""
    result = housing.copy()
    result[:3, 3] += housing[:3, 0] * (recorded_center_x - JAW_CENTER_X)
    return result


def recorded_center(data):
    """Recordings made before the repair used centred jaws."""
    return float(data["jaw_center_x_m"]) if "jaw_center_x_m" in data else 0.
