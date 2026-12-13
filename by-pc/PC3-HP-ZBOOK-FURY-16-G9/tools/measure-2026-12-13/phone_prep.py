import json, sys
import cv2, numpy as np
D = "/home/eeschner/duzy-robot/local-only/phone-s24/2026-12-13-real2sim"
OUT = "/home/eeschner/.claude/jobs/5a522b00/tmp/measure/phone"
cal = json.load(open(f"{D}/camera_intrinsics_s24_photo4000x2252.json"))
K = np.array(cal["camera_matrix"]); dist = np.array(cal["dist_coeffs"])
for name in sys.argv[1:]:
    img = cv2.imread(f"{D}/{name}.jpg", cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)  # stored landscape
    und = cv2.undistort(img, K, dist)
    up = cv2.rotate(und, cv2.ROTATE_90_CLOCKWISE)  # EXIF 6 -> portrait, as the phone showed it (2252 x 4000)
    cv2.imwrite(f"{OUT}/{name}_und.png", up)
    small = cv2.resize(up, (up.shape[1] // 4, up.shape[0] // 4))
    for x in range(0, small.shape[1], 50):
        cv2.line(small, (x, 0), (x, small.shape[0]), (0, 255, 255), 1); cv2.putText(small, str(x * 4), (x + 2, 12), 0, 0.35, (0, 255, 255), 1)
    for y in range(0, small.shape[0], 50):
        cv2.line(small, (0, y), (small.shape[1], y), (0, 255, 255), 1); cv2.putText(small, str(y * 4), (2, y - 2), 0, 0.35, (0, 255, 255), 1)
    cv2.imwrite(f"{OUT}/{name}_grid.jpg", small)
    print(name, up.shape)
