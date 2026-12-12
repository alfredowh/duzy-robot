"""Image sizes and USD paths of the mounted RGB cameras."""
MAST = "/World/Cell/CameraPost/Camera/RGB"
WRIST = "/World/Cell/UF850/WSG50/WristCamera/RGB"
MAST_SIZE = (1920, 1200)
WRIST_SIZE = (1024, 768)
CABLE = "/World/Station/Cable"


def disable_cable(stage):
    """Remove all cable links and their joints from the current session."""
    stage.GetPrimAtPath(CABLE).SetActive(False)
