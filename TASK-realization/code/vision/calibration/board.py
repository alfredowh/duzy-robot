"""ChArUco board of cell 04 and corner detection (KIT-ADR-011).

The board on the table is the organisers' pattern: 5 x 7 squares (OpenCV size (5, 7), lying rotated), DICT_4X4_50, markers 0..16.
Sizes from the organisers' calibration.yaml ("big": 30 mm squares, 22 mm markers, printed 15 x 21 cm); the square
size used for the solve is read from BOARD_SQUARE_M / BOARD_MARKER_M below and must match a caliper measurement.
"""
import cv2
import numpy as np

BOARD_SQUARES = (5, 7)        # OpenCV size; verified 2026-12-12: (5, 7) gives 24/24 corners on both cameras, (7, 5) none
BOARD_SQUARE_M = 0.0285       # BB, calipers 2026-12-12: squares 28.5 mm (nominal 30, print ~95 %)
BOARD_MARKER_M = 0.021        # BB, calipers 2026-12-12: markers 21 mm (nominal 22)
DICT = cv2.aruco.DICT_4X4_50


def make_board(square=BOARD_SQUARE_M, marker=BOARD_MARKER_M):
    b = cv2.aruco.CharucoBoard(BOARD_SQUARES, square, marker, cv2.aruco.getPredefinedDictionary(DICT))
    return b


def detect(img_bgr, board=None):
    """Return (charuco_corners Nx1x2 float32, charuco_ids Nx1 int32, marker_corners, marker_ids); None when absent."""
    board = board or make_board()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    cparams = cv2.aruco.CharucoParameters()
    cparams.minMarkers = 1
    det = cv2.aruco.CharucoDetector(board, cparams, params)
    cc, cids, mc, mids = det.detectBoard(gray)
    if cc is not None and len(cc) > 0:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
        cc = cv2.cornerSubPix(gray, cc.astype(np.float32), (5, 5), (-1, -1), crit)
    return cc, cids, mc, mids


def overlay(img_bgr, cc, cids, mc, mids, text=""):
    out = img_bgr.copy()
    if mids is not None and len(mids):
        cv2.aruco.drawDetectedMarkers(out, mc, mids)
    if cc is not None and len(cc):
        for p, i in zip(cc.reshape(-1, 2), cids.ravel()):
            cv2.circle(out, (int(p[0]), int(p[1])), 7, (0, 0, 255), 3)
            cv2.putText(out, str(int(i)), (int(p[0]) + 8, int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    n = 0 if cc is None else len(cc)
    cv2.putText(out, f"{text} corners {n}/24", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
    return out
