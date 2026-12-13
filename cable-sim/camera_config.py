"""Image sizes and USD paths of the mounted RGB cameras."""
import json
from pathlib import Path

CALIBRATIONS = Path(__file__).resolve().parents[1] / "calibrations"


def load_calibration(filename):
    return json.loads((CALIBRATIONS / filename).read_text())


MAST_CALIBRATION = load_calibration("overhead_camera_calibration.json")
MAST = "/World/Cell/CameraPost/Camera/RGB"
WRIST = "/World/Cell/UF850/WSG50/WristCamera/RGB"
MAST_SIZE = tuple(MAST_CALIBRATION["image_size"])
WRIST_SIZE = (1024, 768)
CABLE = "/World/Station/Cable"


def disable_cable(stage):
    """Remove all cable links and their joints from the current session."""
    stage.GetPrimAtPath(CABLE).SetActive(False)
